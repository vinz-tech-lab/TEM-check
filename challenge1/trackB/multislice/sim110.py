"""Multislice (abTEM, frozen phonons) STEM of SrTiO3 [110], 200 kV, 20.4 mrad, aberration-free probe.
Saves the scanned intensity for every 5-mrad detector ring so any annular range can be integrated afterwards."""
import sys, numpy as np, abtem, ase
abtem.config.set({'device': 'cpu', 'fft': 'numpy'})
th_nm = float(sys.argv[1]); nph = int(sys.argv[2]) if len(sys.argv) > 2 else 6
a = 3.905
sto = ase.Atoms('SrTiO3', scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)], cell=[a, a, a], pbc=True)
from ase.build import make_supercell
sc = make_supercell(sto, [[1, -1, 0], [0, 0, 1], [1, 1, 0]]); sp = sc.get_scaled_positions(wrap=True)
slab = ase.Atoms(sc.get_chemical_symbols(), scaled_positions=sp, cell=[a * 2 ** .5, a, a * 2 ** .5], pbc=True)
nz = int(round(th_nm * 10 / slab.cell[2, 2]))
cell = slab * (3, 4, nz)
print('cell', np.round(cell.cell.lengths(), 3), 'atoms', len(cell), 'layers', nz, flush=True)
fp = abtem.FrozenPhonons(cell, num_configs=nph, sigmas={'Sr': 0.088, 'Ti': 0.073, 'O': 0.085}, seed=1)  # rms displacement, Å, room temperature (literature-typical)
pot = abtem.Potential(fp, sampling=0.04, slice_thickness=2.0, projection='infinite', parametrization='lobato')
probe = abtem.Probe(energy=200e3, semiangle_cutoff=20.4)
probe.grid.match(pot)
L = slab.cell.lengths()
scan = abtem.GridScan(start=(0, 0), end=(L[0], L[1]), sampling=0.2, endpoint=False)
det = abtem.FlexibleAnnularDetector(step_size=5)
meas = probe.scan(pot, scan=scan, detectors=det)
meas = meas.compute(progress_bar=False)
arr = np.asarray(meas.array); print('result shape', arr.shape, flush=True)
np.savez(f'sto110_{th_nm:g}nm.npz', rings=arr, unit=L[:2], scan_sampling=0.2, ring_step_mrad=5)
print('cutoff angles (mrad):', probe.cutoff_angles, flush=True)
