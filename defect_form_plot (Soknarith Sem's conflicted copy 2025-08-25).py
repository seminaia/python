import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
import re
import os
from pymatgen.io.vasp.outputs import Vasprun

# --- Config ---
CONFIG = {
    "material": "La2NiO4",
    "elements": ["La", "Ni", "O"],
    "defect_categories": ['Interstitial', 'Vacancy'],
    "e_above_hull": 0.09,
    "processes": 1,
    "plot_style": {
        "interstitials": {"color": "blue", "marker": "o"},
        "vacancies": {"color": "red", "marker": "s"}
    }
}

# Load the CSV data
csv_path = "La2NiO4_results/combined_formation_energy.csv"  # Adjusted to match your context
df = pd.read_csv(csv_path)

# Predefined color scheme for defects
defect_color = {
    "Electrons": "C0", "Holes": "C1", "v_Ni": "C2",
    "v_O_D2h": "C3", "O_i_C2v": "C4", "O_i_Cs": "C5",
    "O_i_D4h": "C6", "O_i_D2d": "C7", "v_La": "C8", "v_O_C4v": "C9"
}

# Extract base defect names (without charge states)
def get_base_defect_name(defect_name):
    match = re.match(r'^(.*?)_[+-]?\d+$', defect_name)
    return match.group(1) if match else defect_name

# Get band gap information from bulk calculation
bulk_dir = os.path.join("La2NiO4_bulk", "PBE_DOS", "DOS_8")
bulk_vasprun_path = os.path.join(bulk_dir, "vasprun.xml")
bulk_vr = Vasprun(bulk_vasprun_path)
band_gap = bulk_vr.complete_dos.get_gap(1e-4)
vbm = 0.0  # VBM at 0 eV by convention
cbm = vbm + band_gap

print(f"Band gap: {band_gap:.3f} eV")
print(f"VBM: {vbm:.3f} eV, CBM: {cbm:.3f} eV")

# Get unique base defects
base_defects = set(get_base_defect_name(defect) for defect in df['Defect'].unique())
base_defects = sorted([d for d in base_defects if d in defect_color])

# Fermi level range
fermi_range = np.linspace(max(-0.5, vbm - 0.5), cbm + 0.5, 500)

# Initialize plot
plt.figure(figsize=(12, 8))

# Process each base defect
for base_defect in base_defects:
    color = defect_color[base_defect]
    
    # Get all charge states for this defect
    defect_entries = df[df['Defect'].str.startswith(base_defect)]
    if defect_entries.empty:
        continue
    
    # Extract charge states and formation energies
    charges = defect_entries['q'].values
    energies = defect_entries['Eᶠᵒʳᵐ'].values
    
    # Calculate formation energy as function of Fermi level
    energy_curves = [E0 + q * fermi_range for E0, q in zip(energies, charges)]
    
    # Find the minimum energy at each Fermi level
    min_energy = np.min(energy_curves, axis=0)
    
    # Find transition points
    transition_points = []
    prev_charge_idx = np.argmin([curve[0] for curve in energy_curves])
    for i in range(1, len(fermi_range)):
        current_charge_idx = np.argmin([curve[i] for curve in energy_curves])
        if current_charge_idx != prev_charge_idx:
            # Linear interpolation for exact transition
            E1_prev = energy_curves[prev_charge_idx][i-1]
            E2_prev = energy_curves[current_charge_idx][i-1]
            E1_current = energy_curves[prev_charge_idx][i]
            E2_current = energy_curves[current_charge_idx][i]
            if E1_current != E1_prev and E2_current != E2_prev:
                x = (E2_prev - E1_prev) / ((E1_current - E1_prev) - (E2_current - E2_prev))
                trans_fermi = fermi_range[i-1] + x * (fermi_range[i] - fermi_range[i-1])
                trans_energy = E1_prev + x * (E1_current - E1_prev)
                transition_points.append((trans_fermi, trans_energy, f'{charges[prev_charge_idx]}/{charges[current_charge_idx]}'))
            prev_charge_idx = current_charge_idx
    
    # Plot the minimum energy curve
    plt.plot(fermi_range, min_energy, color=color, linewidth=2, label=base_defect)
    
    # Mark transition points
    for trans_x, trans_y, label in transition_points:
        plt.plot(trans_x, trans_y, 'o', color=color, markersize=6)
        plt.annotate(label, xy=(trans_x, trans_y), xytext=(trans_x + 0.05, trans_y + 0.1),
                     fontsize=10, color='purple', ha='left', arrowprops=dict(facecolor='black', shrink=0.05))

# Add vertical lines for VBM and CBM
plt.axvline(x=vbm, color='gray', linestyle='--', alpha=0.7, label='VBM')
plt.axvline(x=cbm, color='gray', linestyle='--', alpha=0.7, label='CBM')

# Shade the band gap region
plt.axvspan(vbm, cbm, color='gray', alpha=0.1, label='Band Gap')

# Customize plot
plt.xlabel('Fermi Level (eV wrt VBM)', fontsize=12)
plt.ylabel('Formation Energy (eV)', fontsize=12)
plt.title('Defect Formation Energy Diagram (O-rich, Δμ_O = 0)', fontsize=14, pad=15)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10, frameon=True)
plt.grid(True, linestyle='--', alpha=0.7)
plt.axhline(0, color='k', linestyle='-', linewidth=1)  # Reference line
plt.xlim(fermi_range[0], fermi_range[-1])
ymin, ymax = plt.ylim()
plt.ylim(ymin, min(ymax, 10))  # Cap at 10 eV

plt.tight_layout()
plt.savefig('defect_formation_energy_diagram.png', dpi=300, bbox_inches='tight')
plt.close()

print("Defect formation energy diagram saved as defect_formation_energy_diagram.png")