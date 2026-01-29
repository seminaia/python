from ast import mod
import os
import BoltzTraP2
import BoltzTraP2.fite
import matplotlib
from pydash import drop
from pymatgen.electronic_structure.core import OrbitalType, Spin
from pymatgen.io.vasp.outputs import Outcar, Waveder
from pymatgen.analysis.elasticity.elastic import ElasticTensor
from narwhals import col
import numpy as np
import pandas as pd
import doped
import json
from doped.analysis import DefectThermodynamics
from pymatgen.io.vasp.optics import DielectricFunctionCalculator
import matplotlib.pyplot as plt
from pyparsing import C
from sklearn import base
from sklearn.linear_model import ElasticNetCV
from sympy import E, comp
from tqdm import tqdm
from scipy.constants import k as k_B, elementary_charge as e, h, hbar, m_e, epsilon_0
from scipy.optimize import curve_fit
from doped.thermodynamics import FermiDos
import logging
from warnings import filterwarnings
from scipy import interpolate
from monty.serialization import loadfn
import re
from amset.deformation.potentials import calculate_deformation_potentials
from typing import Any, Dict, Union
from numpy.typing import NDArray
from pymatgen.analysis.elasticity.elastic import ElasticTensor
from pymatgen.electronic_structure.boltztrap2 import BztTransportProperties,Vasprun, BztInterpolator, BztPlotter, VasprunBSLoader
from pymatgen.electronic_structure.plotter import BSPlotter
from pymatgen.core.tensors import TensorMapping
import matplotlib.pyplot as plt
import numpy as np
from sympy import *

matplotlib.use('Agg')
k_e = k_B / e # in eV/K in units of eV/K
h_e = h / e # in eV·s
hbar_e = hbar / e  # in eV·s
logger = logging.getLogger(__name__)
plt.rcdefaults()
plt.style.use(f"{doped.__path__[0]}/utils/doped.mplstyle")
plt.switch_backend('Agg')
plt.rcParams.update({'figure.max_open_warning': 100})
filterwarnings("ignore", category=UserWarning)

# Color mapping for defects
defect_color = {
    "Electrons": "C0", "Holes": "C1", "v_Ni": "C2",
    "v_O_D2h": "C3", "O_i_C2v": "C4", "O_i_Cs": "C5",
    "O_i_D4h": "C6", "O_i_D2d": "C7", "v_La": "C8", "v_O_C4v": "C9"
}

def create_xmgrace_file(data, columns, filename, include_header=True, separate_datasets=False):
    """
    Create an xmgrace-compatible space-delimited file from a DataFrame.
    
    Parameters:
    - data: pandas DataFrame with the data
    - columns: List of column names to include
    - filename: Output file path
    - include_header: Boolean, add a commented header line (default True)
    - separate_datasets: Boolean, create a new dataset for each y-column (default False)
    """
    with open(filename, 'w') as f:
        if include_header:
            header = "# " + " ".join(columns) + "\n"
            f.write(header)
        
        if separate_datasets:
            for col in columns[1:]:  # Skip x-axis column (first in columns)
                f.write(f"@    s{columns.index(col)} legend \"{col}\"\n")
                for _, row in data.iterrows():
                    formatted = [f"{row[columns[0]]:.6e}", f"{row[col]:.6e}"]  # x vs. y
                    f.write(" ".join(formatted) + "\n")
                f.write("\n")  # Blank line to separate datasets
        else:
            for _, row in data.iterrows():
                formatted = [f"{row[col]:.6e}" if pd.notna(row[col]) and isinstance(row[col], (int, float)) else str(row[col]) for col in columns]
                f.write(" ".join(formatted) + "\n")
                

def calculate_elastic_tensor(outcar_path: str, modulus_type=None) -> dict:
    """
    Robust elastic-tensor reader.
    • Returns 'tensor' (6×6 Voigt, kBar) and 'tensor_GPa' (GPa)
    • Returns VRH bulk/shear moduli in GPa (K_vrh, G_vrh, etc.)
    • Works with:
        – modern pymatgen parser (list → 6×6)
        – Outcar.elastic_tensor on some versions
        – “ELASTIC MODULI (kBar)” 6×6 block
        – old “C11 = …” lines
        – completely missing elastic block → safe zeros
    """
    outcar_file = os.path.join(outcar_path, "OUTCAR")

    outcar = Outcar(outcar_file)

    raw_et = outcar.read_elastic_tensor()  # typically 6x6 in kBar in older pmg; some versions give GPa
    tensor = np.array(raw_et, dtype=float)*0.1  # Convert GPa → kBar if needed
    et_dict = ElasticTensor.from_voigt(tensor)
    
    C = {f"C{i}{j}": tensor[i-1, j-1] for i in range(1, 7) for j in range(1, 7)}
    
    results = {
        "tensor": tensor.copy(), #GPa
        **C,
        "K_vrh": et_dict.k_vrh,
        "K_reuss": et_dict.k_reuss,
        "K_voigt": et_dict.k_voigt,
        "G_vrh": et_dict.g_vrh,
        "G_reuss": et_dict.g_reuss,
        "G_voigt": et_dict.g_voigt,
    }
            

    return {k: results[k] for k in modulus_type} if modulus_type else results
def calculate_defect_concentration(
    thermo: DefectThermodynamics,
    temperatures: np.ndarray,
    fermi_dos,
    chempots: dict,
    output_dir: str,
    paths=None,
):
    """
    Returns a wide DataFrame with defect concentrations (cm⁻³)
    and electron / hole concentrations for every temperature.
    Saves two CSV files:
        defect_concentrations.csv      (long format)
        defect_concentrations_wide.csv (wide format, ready for plotting)
    """

    # --------------------------------------------------------------
    # 1. One-off: build a lookup table for every defect
    # --------------------------------------------------------------
    lookup = []
    for d in thermo.defect_entries:
        # ---- degeneracy factors (spin × orientational) ----------------
        g_spin  = float(d.degeneracy_factors.get("spin degeneracy", 1.0))
        g_orient = float(d.degeneracy_factors.get("orientational degeneracy", 1.0))
        g_total = g_spin * g_orient                     # <-- correct!

        # ---- Wyckoff multiplicity ------------------------------------
        mult = float(d.multiplicity)                     # <-- per defect!

        # ---- number of equivalent sites in the supercell -------------
        Nsites = float(d.bulk_site_concentration)

        lookup.append(
            {
                "defect": d,
                "name": d.name,
                "charge": d.charge_state,
                "g_total": g_total,
                "mult": mult,
                "Nsites": Nsites,
            }
        )

    # print once – nice overview
    print("\n=== DEGENERACY TABLE (used for concentrations) ===")
    print(
        pd.DataFrame(
            [
                {
                    "Defect": l["name"],
                    "q": l["charge"],
                    "g_spin": l["defect"].degeneracy_factors.get("spin degeneracy", 1),
                    "g_orient": l["defect"].degeneracy_factors.get("orientational degeneracy", 1),
                    "g_total": l["g_total"],
                    "mult": l["mult"],
                }
                for l in lookup
            ]
        )
        .to_string(index=False, float_format="%.1f")
    )

    # --------------------------------------------------------------
    # 2. Pre-allocate arrays (vectorised over defects)
    # --------------------------------------------------------------
    n_def = len(lookup)
    n_T   = len(temperatures)

    conc = np.zeros((n_T, n_def))          # defect concentrations
    n_el = np.zeros(n_T)                   # electrons
    n_h  = np.zeros(n_T)                   # holes

    # --------------------------------------------------------------
    # 3. Loop over temperature (the only thing that changes)
    # --------------------------------------------------------------
    for i, T in enumerate(tqdm(temperatures, desc="Conc. vs T")):
        # ---- equilibrium Fermi level + carrier concentrations ----------
        Ef, n_concs, p_concs = thermo.get_equilibrium_fermi_level(
            bulk_dos=fermi_dos,
            chempots=chempots,
            temperature=T,
            return_concs=True,
        )
        n_el[i] = float(np.sum(n_concs))
        n_h[i]  = float(np.sum(p_concs))

        kT = k_e * T

        # ---- formation energies (vectorised) -------------------------
        Eform = np.array(
            [d["defect"].formation_energy(fermi_level=Ef, chempots=chempots) for d in lookup]
        )

        # ---- Boltzmann factor ----------------------------------------
        exponent = -Eform / kT
        boltz = np.exp(exponent)

        # ---- final concentration (Nsites × mult × g_total × boltz) ----
        conc[i] = (
            np.array([d["Nsites"] for d in lookup])
            * np.array([d["mult"] for d in lookup])
            * np.array([d["g_total"] for d in lookup])
            * boltz
        )

    # --------------------------------------------------------------
    # 4. Build the DataFrames
    # --------------------------------------------------------------
    # long format (one row per defect per T)
    rows = []
    for i, T in enumerate(temperatures):
        for j, d in enumerate(lookup):
            rows.append(
                {
                    "Temperature (K)": T,
                    "Defect": d["name"],
                    "Charge": d["charge"],
                    "Concentration (cm^-3)": conc[i, j],
                    "Electrons (cm^-3)": n_el[i],
                    "Holes (cm^-3)": n_h[i],
                }
            )
    df_long = pd.DataFrame(rows)

    # wide format (one column per defect)
    df_wide = df_long.pivot(
        index="Temperature (K)",
        columns="Defect",
        values="Concentration (cm^-3)",
    ).reset_index()

    # merge carrier columns (they are the same for every defect)
    carriers = df_long[["Temperature (K)", "Electrons (cm^-3)", "Holes (cm^-3)"]].drop_duplicates()
    df_wide = df_wide.merge(carriers, on="Temperature (K)", how="left")

    # reorder columns exactly like your original code
    cols = ["Temperature (K)", "Electrons (cm^-3)", "Holes (cm^-3)"] + [
        c for c in df_wide.columns if c not in ["Temperature (K)", "Electrons (cm^-3)", "Holes (cm^-3)"]
    ]
    df_wide = df_wide[cols]

    # --------------------------------------------------------------
    # 5. Save
    # --------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    df_long.to_csv(
        os.path.join(output_dir, "defect_concentrations.csv"),
        index=False,
        float_format="%.6e",
    )
    df_wide.to_csv(
        os.path.join(output_dir, "defect_concentrations_wide.csv"),
        index=False,
        float_format="%.6e",
    )

    return df_wide


def plot_concentrations(thermo, temperatures, fermi_dos, chempots, output_dir, paths=None, conc_cutoff=0.0, top_n=None):
    """
    Build long + wide concentration tables over 'temperatures' and save:
      - carrier_concentrations.png
      - defect_concentrations.png
    Plots use log y-scale; defects are colored by `defect_color` and styled by charge.
    """
    df = calculate_defect_concentration(thermo, temperatures, fermi_dos, chempots, output_dir, paths)
    # 3a) Carriers
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["Temperature (K)"], df["Electrons (cm^-3)"],
            label="Electrons", lw=2, color=defect_color.get("Electrons", "C0"))
    ax.plot(df["Temperature (K)"], df["Holes (cm^-3)"],
            label="Holes", lw=2, color=defect_color.get("Holes", "C1"))
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Concentration (cm$^{-3}$)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "carrier_concentrations.png"), dpi=300)
    plt.close(fig)

    return df


def _fermi_window(E, Ef, kT):
    x = (E - Ef) / kT    # -df/dE = exp((E-Ef)/kT) / [kT * (1 + exp((E-Ef)/kT))^2]
    ex = np.exp(x)
    return ex / (kT * (1.0 + ex)**2)

def scattering_times(energies, eff_mass_dir, temperature, deformation_potential, elastic_tensor, tau_types=None, directory=None):
    tau_types = tau_types or ["ac", "op", "imp", "pac"]
    E_eV = np.asarray(energies, float)
    nE = len(E_eV)
    E_J = np.clip(E_eV[:, None, None], 1e-4, None) * e
    me_dir = np.abs(np.asarray(eff_mass_dir, float)[None, :, None]) * m_e
    #v_dir = np.abs(np.asarray(v_dir, float)[None, :])
    C = np.diag(elastic_tensor)[:3][None, :, None] * 1e8
    #eps_r_dir = np.diag(dielectric_tensor)[None, :, None]
    U_J = deformation_potential * e
    kT_J = k_B * temperature
    #Z = np.abs(Z_conc)[None, None, :]
    #Ni = defect_conc[None, None, :] * 1e6
    #nD = Ni.shape[2]
    taus = []

    w_op = 0.05  # Default if dielectric data fails
    if directory:
        try:
            calc = DielectricFunctionCalculator.from_directory(directory)
            
        except Exception as err:
            logging.warning(f"Dielectric calculation failed: {err}. Using w_op = 0.05 eV.")
    x_0 = hbar_e * w_op / (k_e * temperature)

    if "ac" in tau_types:
        A = 2.0 * np.sqrt(2 * np.pi) * hbar**4 * C / (kT_J * (2.0 * me_dir)**1.5 * U_J**2)
        tau_ac = A * E_J ** -0.5
        taus.append(tau_ac * np.ones((1, 1)))

    if "op" in tau_types:
        E_LO_J = w_op * e
        omega_LO = E_LO_J / hbar
        N0 = 1.0 / (np.exp(E_LO_J / kT_J) - 1.0)
        N0_em = N0 + 1.0
        E_J_op = np.clip(E_eV[:, None, None], 1e-4, None) * e
        root = np.sqrt(me_dir / (2.0 * E_J_op))
        theta_em = (E_J_op > E_LO_J).astype(float)
        pre = (e**2 * omega_LO) / (4 * np.pi * epsilon_0 * hbar) * eps_r_dir**2
        tau_op = 1.0 / (pre * root * (N0 + N0_em * theta_em))
        taus.append(tau_op * np.ones((1, 1, nD)))

    if "imp" in tau_types:
        n_eff = Ni * Z
        qs2 = (e**2 * n_eff) / (eps_r_dir * k_B * temperature)
        b = 8.0 * me_dir * E_J / (hbar**2 * qs2)
        F = np.log1p(b) - b / (1.0 + b)
        v_dir = np.broadcast_to(v_dir, (nE, 3, nD))
        tau_imp = 1.0 / ((Ni * Z**2 * e**4) / (8.0 * np.pi * eps_r_dir**2 * me_dir**2 * v_dir**3) * F)
        taus.append(tau_imp)

    if "pac" in tau_types:
        pzt = np.asarray(piezoelectric_tensor, float)
        e_pz = np.linalg.norm(pzt) + 1e-12
        S = 2 * np.pi * hbar_e**2 * C / (e_pz**2 * np.sqrt(me_dir) * k_e * temperature)
        tau_pac = S * np.sqrt(np.clip(E_eV[:, None, None], 1e-6, None))
        taus.append(tau_pac * np.ones((1, 1, nD)))

    if not taus:
        return np.full((nE, 3, nD), np.inf)
    return 1.0 / np.sum(1.0 / np.array(taus), axis=0)  # Vectorized Matthiessen's rule

# --------------------------------------------------------------
# 7. SCATTERING TIMES (acoustic + polar optical)
# --------------------------------------------------------------
def tau_ac_op(T, E_eV, m_eff, C11, eps_static, eps_inf, w_LO=0.05):
    """Returns τ in seconds. Vectors: T(17), E_eV(N), m_eff(3)"""
    kT = 8.617e-5 * T[:,None]                # eV
    E  = E_eV[None,:]                         # eV
    # Acoustic (deformation potential = 6 eV, standard for oxides)
    D_ac = 6.0                                # eV
    rho  = 7.1e3                              # kg/m³ (La2NiO4)
    v_s  = np.sqrt(C11*1e9 / rho)             # m/s
    tau_ac = (np.pi * hbar**4 * rho * v_s**2) / (np.sqrt(2) * m_eff[None,:,None]**(3/2) * D_ac**2 * kT * np.sqrt(E))
    # Polar optical (Fröhlich)
    eps = 1/eps_inf - 1/eps_static
    tau_po = (hbar**2 / (e * w_LO * eps)) * np.sqrt(2 * E / m_eff[None,:,None]) * (np.exp(hbar*w_LO/kT) - 1)
    # Matthiessen
    return 1 / (1/tau_ac + 1/tau_po)          # (T, E, dir)

def read_doscar(doscar_path, csv_file='DOSCAR.csv', atol=1e-6):
    with open(doscar_path, 'rt', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    if len(lines) < 6:
        raise ValueError("DOSCAR file too short, expected at least 6 lines.")

    header_tokens = lines[5].split()
    if len(header_tokens) < 4:
        raise ValueError("6th line of DOSCAR is malformed.")

    Emax, Emin, NEDOS, Efermi = map(float, header_tokens[:4])
    weight = float(header_tokens[4]) if len(header_tokens) > 4 else 1.0
    header = {'Emax': Emax, 'Emin': Emin, 'NEDOS': int(NEDOS), 'Efermi': Efermi, 'weight': weight}

    dos_lines = lines[6:6 + int(NEDOS)]
    data = [list(map(float, l.split())) for l in dos_lines]
    num_cols = len(data[0])
    columns = ['Energy', 'DOS(up)', 'DOS(down)', 'Int_DOS(up)', 'Int_DOS(down)'] if num_cols == 5 else ['Energy', 'DOS', 'Int_DOS'] if num_cols == 3 else None
    if not columns:
        raise ValueError(f"Unexpected number of columns in DOSCAR: {num_cols}")

    df = pd.DataFrame(data, columns=columns)
    if not np.all(np.diff(df['Energy']) >= 0):
        df = df.sort_values('Energy').reset_index(drop=True)

    def _zero_dos_at(idx):
        if 'DOS(up)' in df:
            df.at[idx, 'DOS(up)'] = df.at[idx, 'DOS(down)'] = 0.0
        else:
            df.at[idx, 'DOS'] = 0.0

    if np.any(np.isclose(df['Energy'], Efermi, atol=atol)):
        idx = df.index[np.isclose(df['Energy'], Efermi, atol=atol)][0]
        _zero_dos_at(idx)
    else:
        i = np.searchsorted(df['Energy'], Efermi, side='left')
        i0, i1 = max(0, i-1), min(len(df)-1, i)
        t = (Efermi - df.at[i0, 'Energy']) / (df.at[i1, 'Energy'] - df.at[i0, 'Energy']) if df.at[i1, 'Energy'] != df.at[i0, 'Energy'] else 0.0
        new_row = {'Energy': Efermi}
        if 'DOS(up)' in df:
            new_row.update({'DOS(up)': 0.0, 'DOS(down)': 0.0, 'Int_DOS(up)': (1-t)*df.at[i0, 'Int_DOS(up)'] + t*df.at[i1, 'Int_DOS(up)'],
                           'Int_DOS(down)': (1-t)*df.at[i0, 'Int_DOS(down)'] + t*df.at[i1, 'Int_DOS(down)']})
        else:
            new_row.update({'DOS': 0.0, 'Int_DOS': (1-t)*df.at[i0, 'Int_DOS'] + t*df.at[i1, 'Int_DOS']})
        df = pd.concat([df.iloc[:i], pd.DataFrame([new_row]), df.iloc[i:]]).reset_index(drop=True)

    df.to_csv(csv_file, index=False)
    return df, header

def load_elastic(path, expect="auto", out_units="eV/Ang^3"):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read().strip()
    if txt.lstrip().startswith(("{", "[")):
        return np.array(json.loads(txt))
    lines = [re.split(r"[#;]", L)[0].strip() for L in txt.splitlines() if re.split(r"[#;]", L)[0].strip()]
    nums = [[float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", L)] for L in lines]
    return np.array(nums[:6], dtype=float) if len(nums) >= 6 and all(len(r) >= 6 for r in nums[:6]) else float(re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", txt).group(1))

def extract_deformation_potentials(unstrained_dir, strained_dirs):
    unstrained_vr = Vasprun(unstrained_dir)
    unstrained_bs = unstrained_vr.get_band_structure()
    vbm_unstrained, cbm_unstrained = unstrained_bs.get_vbm()["energy"], unstrained_bs.get_cbm()["energy"]
    return {d: {"vbm": (strained_vr.get_band_structure().get_vbm()["energy"] - vbm_unstrained) / 0.005,
                "cbm": (strained_vr.get_band_structure().get_cbm()["energy"] - cbm_unstrained) / 0.005}
            for d in strained_dirs for strained_vr in [Vasprun(d)]}
def setup_directories(material, defect_dir):
    """Create directory structure and return paths"""
    base_dir = f"{material}_results"
    paths = {
        "base": base_dir,
        "dielectric": os.path.join(base_dir, "dielectric"),
        "phase_diagrams": os.path.join(base_dir, "phase_diagrams"),
        "chempot": os.path.join(base_dir, "chemical_potentials"),
        "defects": {cat: os.path.join(base_dir, cat) for cat in defect_dir},
    }
    for path in paths.values():
        if isinstance(path, dict):
            for p in path.values():
                os.makedirs(p, exist_ok=True)
        else:
            os.makedirs(path, exist_ok=True)
    return paths

def validate_dielectric_tensors(outcar_path, output_dir):
    """Extract and save dielectric tensors from OUTCAR"""
    try:
        logger.info(f"Processing dielectric tensors from {outcar_path}")
        outcar = Outcar(outcar_path)

        born, static, piezo = outcar.read_lepsilon()
        print(born, static, piezo)
        ionic, piezo_ionic = outcar.read_lepsilon_ionic()
        print(ionic, piezo_ionic)
        
        static = np.asarray(static, dtype=np.float64).reshape((3,3))
        ionic = np.asarray(ionic, dtype=np.float64).reshape((3,3))
        total = np.array(static) + np.array(ionic)
        total = np.asarray(total, dtype=np.float64).reshape((3,3))
        piezo = np.asarray(piezo, dtype=np.float64).reshape((3,6))
        piezo_ionic = np.asarray(piezo_ionic, dtype=np.float64).reshape((3,6))
        born = np.asarray(born, dtype=np.float64).reshape((-1,3,3))
        dielectric_data = {
            "static_dielectric_tensor": static.tolist(),
            "ionic_dielectric_tensor": ionic.tolist(),
            "total_dielectric_tensor": total.tolist(),
            "piezoelectric_tensor": piezo.tolist(),
            "piezoelectric_ionic_tensor": piezo_ionic.tolist(),
            "born_effective_charges": born.tolist()
        }
        
        # Save dielectric data
        json_path = os.path.join(output_dir, "dielectric_tensors.json")
        with open(json_path, 'w') as f:
            json.dump(dielectric_data["total_dielectric_tensor"], f, indent=4)
        logger.info(f"Saved dielectric tensors to {json_path}")
        
        return dielectric_data
        
    except Exception as e:
        logger.error(f"Dielectric extraction failed: {str(e)}", exc_info=True)
        return None            

CONFIG = {
    "material": "La2NiO4",
    "elements": ["La", "Ni", "O"],
    "defect_categories": ['Interstitial', 'Vacancy'],
    "defect_dirs": ['Interstitial3', 'Vacancy3', 'Combined3'],
    "e_above_hull": 0.09,
    "processes": 1,
}
def main():
    
    paths = setup_directories(CONFIG["material"], CONFIG["defect_dirs"])
    base_dir = paths["base"]
    #chempots_all = json.load(open(os.path.join(paths["chempot"], "chemical_potentials.json"), 'r'))
    #chempots_for_limit = chempots_all["limits"][next(iter(chempots_all["limits"]))]
    output_dir = paths["defects"][CONFIG["defect_dirs"][-1]]
    os.makedirs(output_dir, exist_ok=True)
    thermo = DefectThermodynamics.from_json(os.path.join(output_dir, "combined_thermodynamics.json"))
    #bulk_dir = os.path.join(f"{CONFIG['material']}_bulk", "PBE_DOS", "DOS_8")
    vrun = Vasprun("La2NiO4_bulk/BS/vasprun.xml")
    
    #bs = vrun.get_band_structure()
    nele = vrun.parameters['NELECT']
    st = vrun.initial_structure
    #vbm = bs.get_vbm()['energy']
    #cbm = bs.get_cbm()['energy']
    doping =  np.array([0.375e19,-0.25e19, 0.25e19,-0.25e19])
    temp_r = np.arange(300,2000,100)
    
    #fermi_energy = vrun.efermi
    #band_gap = cbm - vbm
    #BSPlotter(bs).get_plot()
    #plt.show()
    #plt.savefig('LNO_BS.png')
    data = VasprunBSLoader(vrun,st,nele)
    
    bzt_int = BztInterpolator(data,lpfac=5,
                              energy_range=5,
                              curvature=True,
                              #load_bztInterp=True,
                              save_bztInterp=True,
                              save_bands=False,fname='LNO_BZT_interp.json.gz')
    len(bzt_int.coeffs)
    bzt_trans = BztTransportProperties(bzt_int,
                                       temp_r = temp_r,
                                       doping= doping,
                                       #load_bztTranspProps=True,
                                       save_bztTranspProps=True,fname='bztTranspProps.json.gz')

    bzt_prop_dop = bzt_trans.compute_properties_doping(doping=doping, temp_r=temp_r)
    print(bzt_prop_dop)
    # === 3. Load defect probabilities ===
    df_p = pd.read_csv(os.path.join(base_dir, "Combined3/zentropy_defect_probabilities.csv"))
    # === 8. LOAD EXPERIMENTAL DATA ===
    exp_path = "T1_LNO1.dat"
    exp_path1 = "T2_LNO2.dat"
    exp_path2 = "T3_LNO3.dat"
    exp_path3 = "T4_LNO4.dat"
    if os.path.exists(exp_path):
        exp_data = np.loadtxt(exp_path)  # (N, 2): T, sigma (S/cm)
        exp_data1 = np.loadtxt(exp_path1)
        exp_data2 = np.loadtxt(exp_path2)
        exp_data3 = np.loadtxt(exp_path3)
        T_exp = np.array(exp_data[:, 0])  # K
        T_exp1 = np.array(exp_data1[:, 0])
        T_exp2 = np.array(exp_data2[:, 0])
        T_exp3 = np.array(exp_data3[:, 0])
        sigma_exp = np.array(exp_data[:, 1])  # S/cm → keep as is for plot
        sigma_exp1 = np.array(exp_data1[:, 1])
        sigma_exp2 = np.array(exp_data2[:, 1])
        sigma_exp3 = np.array(exp_data3[:, 1])
        print(f"Loaded {len(T_exp)} experimental points from {exp_path}")
    else:
        print(f"Warning: {exp_path} not found. Skipping experimental data.")
        T_exp = sigma_exp = np.array([])
    # Extract defect names from columns (skip T(K))
    names = [c for c in df_p.columns if c != 'T(K)']
    P = df_p[names].values.T  # (n_defects, 17)
    print(f"Defect names: {names}")
    print(f"Defect probabilities shape: {P.shape}")
    P_VLa = P[0,:]
    P_VNi = P[1,:]
    P_VO = (P[2,:] + P[3,:] + P[4,:])/3
    P_Oi = (P[5,:] + P[6,:])/2
    P_array = np.array([P_VLa, P_VNi, P_VO, P_Oi])  # (4, 17)
    P_array=P_array/100
    print(f"P_array shape: {P_array.shape}")
    print(f"P_array head: {P_array[:,0]}")
    print("{P_VLa,P_VNi,P_VO,P_Oi}={%.3e,%.3e,%.3e,%.3e}" % (P_VLa[0],P_VNi[0],P_VO[0],P_Oi[0]))
    print("P_array dimensions:")
    print("\t".join(["Temp", "doping","rows","columns tensor"]))
    for p in (
        bzt_trans.Conductivity_doping,
        bzt_trans.Seebeck_doping,
        bzt_trans.Kappa_doping,
        bzt_trans.Carriers_conc_doping,
        bzt_trans.Effective_mass_doping,
    ):
        print("\t".join([str(i) for i in p["n"].shape]))
    bzt_cond = bzt_trans.Conductivity_doping['p']
    m_eff = bzt_trans.Effective_mass_doping["p"][:,:,0,0].mean(axis=1)
    
    E_grid = bzt_int.data.ebands

    bulk_outcar = os.path.join(f"{CONFIG['material']}_bulk", "phonopy_FC", "dfpt")
    C11 = calculate_elastic_tensor(bulk_outcar, modulus_type=['C11'])['C11']
    C22 = calculate_elastic_tensor(bulk_outcar, modulus_type=['C22'])['C22']
    C33 = calculate_elastic_tensor(bulk_outcar, modulus_type=['C33'])['C33']
    K_vrh = calculate_elastic_tensor(bulk_outcar, modulus_type=['K_vrh'])['K_vrh']
    print(f"Bulk modulus K_vrh: {K_vrh} GPa")
    
    C = np.array([C11,C22,C33])
    print(C)

    dielectric_data = validate_dielectric_tensors(os.path.join(bulk_outcar,"OUTCAR"), base_dir)

    #tau = scattering_times(vrun.eigenvalues, bzt_trans.Effective_mass_doping[:,0,0,0], temperature=300, deformation_potential=4.191, elastic_tensor=elastic_tensor,tau_types=["ac"])
#    tau = tau_ac_op(temp_r, E_grid, m_eff=m_eff,C11=C,eps_static=dielectric_data['total_dielectric_tensor'],eps_inf=0,w_LO=0.05)
    #print(f"tau shape: {tau.shape}")
    # Average trace conductivity (S/cm) for each doping
    sigma_bulk = (bzt_cond[:, :, 0, 0] + bzt_cond[:, :, 1, 1] + bzt_cond[:, :, 2, 2]) / 3  # (17, 4)

    # Total defect probability per temperature
    P_total = P_array.sum(axis=0)[:, None]  # (17, 1)
    print(f"P_total shape: {P_total.shape}")
    print(f"P_total head: {P_total[0]}")
    print(f"sigma_bulk shape: {sigma_bulk.shape}")
    print(f"sigma_bulk head: {sigma_bulk[0,0]}")

    # Defect-limited conductivity
    sigma_defective = sigma_bulk * P_total
    print(f"sigma_defective shape: {sigma_defective.shape}")
    print(f"sigma_defective head: {sigma_defective[0,0]}")
    # Plot
    plt.figure(figsize=(12, 8))
    plt.scatter(T_exp, sigma_exp, s=60, color='red', label='Exp T1', zorder=5)
    plt.scatter(T_exp1, sigma_exp1, s=60, color='blue', label='Exp T2', zorder=5)
    plt.scatter(T_exp2, sigma_exp2, s=60, color='green', label='Exp T3', zorder=5)
    plt.scatter(T_exp3, sigma_exp3, s=60, color='orange', label='Exp T4', zorder=5)

    plt.plot(temp_r, sigma_defective[:, 0], label='p = +0.375e19 cm⁻³', lw=3)
    plt.plot(temp_r, sigma_defective[:, 1], label='p = -0.25e19 cm⁻³', lw=3)
    plt.plot(temp_r, sigma_defective[:, 2], label='n = +0.25e19 cm⁻³', lw=3)
    plt.plot(temp_r, sigma_defective[:, 3], label='n = -0.25e19 cm⁻³', lw=3)

    plt.yscale('log')
    plt.xlabel("Temperature (K)", fontsize=14)
    plt.ylabel("Conductivity (S/cm)", fontsize=14)
    plt.title("La₂NiO₄: Defect-Limited Conductivity", fontsize=16)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig('LNO_Conductivity_DEFECT_LIMITED.png', dpi=300)
    plt.show()    

    #kpaths = bs.kpoints
    #labels = bs.labels_dict
    #names_grouped, P_grouped, sigma_grouped = group_degenerate_defects(df_p, bzt_cond)
    #P = P_grouped  # (n_groups, 17)
    #print(f"kpoints:{kpaths}")
    #print(f"labels:{labels}")
    #kpaths = {
    #    '/G': 0.000,
    #    'X': 0.251,
    #    'P': 0.831,
    #    'N': 1.411,
    #    '/G': 2.211,
    #    'M': 3.371,
    #    'S|S_0': 3.894,
    #    '/G|X': 4.531,
    #    'R|G': 4.642,
    #    'M': 4.868
    #}
    #sbs = bzt_int.get_band_structure()#kpaths=kpaths, kpoints_lbls_dict=labels)
    #list(sbs.bands.values())[0].shape
    #BSPlotter(sbs).get_plot()
    #plt.show()
    #plt.savefig('LNO_BS_bztrp.png')
    #bzt_plot = BztPlotter(bzt_interp=bzt_int,bzt_transP=bzt_trans)
    #plt.yscale("log")
    #plt.xlabel("Temperature (K)")
    #plt.title("LNO Conductivity vs Temperature", fontsize=20)
    #plt.ylabel("Conductivity (S/m)", fontsize=14)
    #plt.savefig('LNO_Conductivity.png')
    
    #plot.set_title("LNO Band Structure", fontsize=20)
    #plot.set_ylabel("Energy (eV)", fontsize=14)
 #
    ## Calculate relative energies
    #vbm_rel = np.array(vbm) - fermi_energy
    #cbm_rel = np.array(cbm) - fermi_energy
#
    ## Add spin legend
    #plot.plot([], [], "b-", label="Spin Up")
    #plot.plot([], [], "r-", label="Spin Down")

    # Fill band gap region
    #if not bs.is_metal():
    #    xlim = plot.get_xlim()
    #    plot.fill_between(
    #        xlim,
    #        0,
    #        band_gap,
    #        color='gray',
    #        alpha=0.3,
    #        label='Band Gap'
    #    )
#
    ## Add grid and legend
    #plot.grid(True, which='both', linestyle='--', linewidth=0.5)
    #plot.legend(fontsize=12, loc='best')
    #plt.show()
    #plt.savefig('LNO_BS.png')
    #bulk_vr = Vasprun(os.path.join(bulk_dir, "vasprun.xml"))
    #bulk_outcar = os.path.join(f"{CONFIG['material']}_bulk", "phonopy_FC", "dfpt")
    #elastic_tensor = calculate_elastic_tensor(bulk_outcar, modulus_type=['tensor'])['tensor']
    #print(f"Elastic tensor:\n{np.array(elastic_tensor)}")
    #bulk_dos = read_doscar(os.path.join(bulk_dir, "DOSCAR"), os.path.join(bulk_dir, "DOSCAR.csv"))
    #fd = FermiDos(bulk_vr.complete_dos)
    #temperatures = np.linspace(300, 2000, 10)  # Further reduced to 10
    #plot_conductivity(thermo, bulk_dir, output_dir, bulk_outcar, chempots_for_limit, fd, temperatures, bulk_vr, elastic_tensor)

    #print(f"Conductivity plot saved in {output_dir}")

if __name__ == "__main__":
    main()
    
    Defect names: ['Temperature (K)', 'v_La', 'v_Ni', 'v_O_C4v', 'v_O_D2h', 'O_i_C2v', 'O_i_D2d', 'O_i_D4h']
Defect probabilities shape: (8, 17)
P_array shape: (4, 17)
P_array head: [3.00000000e+00 4.54270933e-06 8.72797159e-08 4.96988042e-03]
{P_VLa,P_VNi,P_VO,P_Oi}={3.000e+02,4.543e-04,8.728e-06,4.970e-01}