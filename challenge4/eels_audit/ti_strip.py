"""Ti L2,3 across the SrTiO3 Sigma5 boundary: spectra summed along vertical strips of spectrum-image pixels
(0.39 A pixels; the twin turns Ti within 4 A of the boundary into Ti3+, whose L3 sits 1.2 eV lower)."""
import sys, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); res = {}
def strip(x):
    acc = None
    for yp in range(0, 128, 4):
        tem.set(mode='eels', specimen='sto', kV=200, eels_offset_eV=440, eels_dispersion=0.05, eels_current_pA=1000, eels_exposure_s=1, eels_probe=[x, yp])
        a = tem.acquire(); y = np.asarray(a.arrays['spectrum'], float); acc = y if acc is None else acc + y
    c = a.meta['calibration']; E = c['energy_start_eV'] + c['energy_eV_per_channel'] * (np.arange(len(acc)) + 0.5); return E, acc
for x in [int(v) for v in sys.argv[1:]] or (10, 30, 50, 58, 62, 64, 66, 70, 78, 98, 118):
    E, y = strip(x); pre = (E > 445) & (E < 453)
    A = np.polyfit(np.log(E[pre]), np.log(y[pre]), 1); s = y - np.exp(np.polyval(A, np.log(E))); s = np.convolve(s, np.ones(7) / 7, 'same')
    w = (E > 454) & (E < 461); pk = E[w][np.argmax(s[w])]; half = s[w].max() / 2; on = E[w][np.argmax(s[w] > half)]
    print(f'strip x {x:3d} ({(x-64)*0.39:+5.1f} A from centre): Ti L3 max {pk:.2f} eV, half-height onset {on:.2f} eV, edge counts {s[w].max():.0f}', flush=True)
