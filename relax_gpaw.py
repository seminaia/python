import re
from ase.build import bulk
import ase.build
import ase.lattice
from ase.spacegroup import crystal
from ase.optimize import BFGS
from ase.visualize import view
from ase.vibrations import Vibrations
from ase.filters import UnitCellFilter, FrechetCellFilter
from ase.transport.calculators import TransportCalculator
from gpaw import GPAW, PW, Mixer, restart
from ase.eos import calculate_eos
import numpy as np
from atomistics.calculators.ase import evaluate_with_ase
from atomistics.workflows import ElasticMatrixWorkflow
from atomistics.workflows import EnergyVolumeCurveWorkflow
import atomistics
from ase import Atoms
import os
from ase.io import Trajectory, read

def relax(atoms: Atoms, 
          calculator_params,
          fmax=0.01,
          fixcell=True,
          logname='opt.log',
          trajname='opt.traj',
          gpwname='rlx.gpw'):

    # -------------------------
    # Restart or initialize GPAW
    # -------------------------
    if os.path.exists(gpwname) and os.path.getsize(gpwname) > 100:
        try:
            atoms, calc_dft = restart(gpwname)
            atoms.calc = calc_dft
            print(f"Restarted from {gpwname}")
        except Exception as e:
            print(f"Restart failed: {e}. Starting fresh.")
            calc_dft = GPAW(**calculator_params)
            atoms.calc = calc_dft
    else:
        calc_dft = GPAW(**calculator_params)
        atoms.calc = calc_dft
        print(f"Starting fresh calculation")

    # -------------------------
    # Choose relaxation mode
    # -------------------------
    if fixcell:
        # ISIF = 2 equivalent - only relax atoms
        opt_atoms = atoms
    else:
        # ISIF = 3 equivalent - relax both atoms and cell
        opt_atoms = UnitCellFilter(atoms)

    # -------------------------
    # Run optimizer
    # -------------------------
    opt = BFGS(opt_atoms, logfile=logname, trajectory=trajname)  # REMOVED restart parameter
    opt.run(fmax=fmax)
    
    # Write final state
    atoms.calc.write(gpwname)
    
    return atoms

# Structure setup
a0 = 3.84
c0 = 12.30
cell = [
    [a0, 0, 0],
    [0, a0, 0],
    [0, 0, c0]
]

symbols = ('La','La','La','La','Ni','Ni','O','O','O','O','O','O','O','O')
scaled_positions = [  
  (0.50,  0.50,  0.14),
  (0.00,  0.00,  0.36),
  (0.00,  0.00,  0.64),
  (0.50,  0.50,  0.86),
  (0.00,  0.00,  0.00),
  (0.50,  0.50,  0.50),
  (0.50,  0.00,  0.00),
  (0.00,  0.50,  0.00),
  (0.00,  0.00,  0.18),
  (0.50,  0.50,  0.32),
  (0.50,  0.00,  0.50),
  (0.00,  0.50,  0.50),
  (0.50,  0.50,  0.68),
  (0.00,  0.00,  0.82)
] 
magmoms = [0.6, 0.6, 0.6, 0.6, 2.0, -2.0, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]

atoms = Atoms(symbols=symbols,
              scaled_positions=scaled_positions,
              magmoms=magmoms,
              cell=cell,
              pbc=True)
atoms.set_initial_magnetic_moments(magmoms)
atoms.write('La2NiO4_initial.cif', format='cif')
view(atoms, repeat=(2, 2, 1))

# Open trajectory file for writing
traj = Trajectory('La2NiO4_opt.traj', 'w') 

calculator_params = {
    "xc": "PBE",
    "mode": {"name": "pw", "ecut": 520},
    "kpts": {"size": [3, 3, 2], "gamma": True},
    "convergence": {"eigenstates": 1e-6, "density": 1e-4, "forces": 1e-2},
    "occupations": {"name": "fermi-dirac", "width": 0.05},
    "mixer": {"method": "fullspin", "backend": "pulay"},
    "setups": {"Ni": ':d,6.2'},
    "txt": "rlx.txt",
}

# Run relaxation
relaxed_atoms = relax(atoms, calculator_params,
                      fmax=0.01,
                      fixcell=False, 
                      logname='La2NiO4_opt.log',
                      trajname='La2NiO4_opt.traj',
                      gpwname='La2NiO4_rlx.gpw')

# Get results
E = relaxed_atoms.get_potential_energy()
d = relaxed_atoms.get_positions()
relax_cell = relaxed_atoms.cell
relaxed_atoms.write('La2NiO4_relaxed.cif', format='cif')

print("Relaxed cell:")
print(relax_cell)
print("Potential energy (eV):", E)
print("All positions (Angstrom):")
print(d)

# Lattice constant scan
print("\nStarting lattice constant scan...")
eps = 0.1 

# Create new atoms object with scaled cell

# Reopen or create new trajectory for scan results
scan_traj = Trajectory('La2NiO4_scan.traj', 'w')
for a in a0 * np.linspace(1-eps, 1+eps, 3):
    for c in c0 * np.linspace(1-eps, 1+eps, 3):
        logname = f'La2NiO4_scan_a{a:.3f}_c{c:.3f}.log'
        trajname = f'La2NiO4_scan_a{a:.3f}_c{c:.3f}.traj'
        scan_atoms = relaxed_atoms.copy()
        scan_atoms.set_cell([[a, 0, 0], [0, a, 0], [0, 0, c]], scale_atoms=True)
        scan_atoms.calc = GPAW(**calculator_params)
        # Calculate energy
        E = scan_atoms.get_potential_energy()
        print(f"a={a:.3f} c={c:.3f} E={E:.6f} eV")
        scan_atoms.write(f'La2NiO4_scan_a{a:.3f}_c{c:.3f}.cif', format='cif')
        scan_traj.write(scan_atoms)

scan_traj.close()

# Fit EOS
print("\nFitting equation of state...")
configs = read('La2NiO4_scan.traj@:')
energies = [config.get_potential_energy() for config in configs]
a = np.array([config.get_cell()[0, 0] for config in configs])
c = np.array([config.get_cell()[2, 2] for config in configs])

# Fit quadratic surface
func = np.array([a**0, a, c, a**2, a*c, c**2])
p = np.linalg.lstsq(func.T, energies, rcond=-1)[0]
p0 = p[0]
p1 = p[1:3]
p2 = np.array([(2*p[3], p[4]), (p[4], 2*p[5])])
p0,p1a,p1c,p3,p4,p5 = p
A = np.array([[2*p3, p4],
              [p4, 2*p5]])
b = np.array([p1a, p1c])
# Find minimum
aeq, ceq = -np.linalg.solve(A, b)
Veq = aeq * aeq * ceq
Eeq = p0 + p1a*aeq + p1c*ceq + p3*aeq**2 + p4*aeq*ceq + p5*ceq**2

print(f"Equilibrium a={aeq:.3f} Angstrom")
print(f"Equilibrium c={ceq:.3f} Angstrom")
print(f"Equilibrium volume={Veq:.3f} Angstrom^3")
print(f"Minimum energy={Eeq:.6f} eV")
