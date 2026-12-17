"""(a) ZLP settings that never saturate, and dE recovered as sqrt(FWHM^2 - 0.05^2) over 0.05-1.5 eV;
(b) realistic mode: the acquired spectrum is the mean of all readouts since the last reset, so ZLP drift (5 meV/s)
broadens and lags it; a reset (any EELS setting change) before each reading removes that."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
from zlp_check import fwhm
out = {'a': [], 'b': {}}
dEs = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
for cur, exp in ((0.1, 0.01), (1, 0.001), (0.1, 0.001)):
    tem = tk.connect(); base = tem.profile()
    tem.set(mode='eels', specimen='si', kV=200, eels_offset_eV=-6, eels_dispersion=0.01, eels_current_pA=cur, eels_exposure_s=exp, eels_beta_mrad=20, eels_detector='direct')
    for dE in dEs:
        p = dict(base); p['dE'] = dE; tem.set_profile(p)
        v = []
        for r in range(3):
            a = tem.acquire(steps=4); c = a.meta['calibration']; E = c['energy_start_eV'] + c['energy_eV_per_channel'] * np.arange(len(a.arrays['spectrum']))
            v.append((*fwhm(E, np.asarray(a.arrays['spectrum'], float)), c['saturated_channels'], float(np.max(a.arrays['spectrum']))))
        v = np.array(v); F = v[:, 0].mean(); est = np.sqrt(max(F**2 - 0.05**2, 0))
        out['a'].append(dict(current_pA=cur, exposure_s=exp, dE=dE, fwhm=F, fwhm_sd=v[:, 0].std(), dE_est=est, err=est - dE, sat=int(v[:, 3].max()), peak=v[:, 4].mean()))
        print(f'{cur} pA {exp} s: dE {dE:.2f} FWHM {F:.4f}+-{v[:,0].std():.4f} -> dE_est {est:.4f} (err {est-dE:+.4f}) sat {int(v[:,3].max())} peak {v[:,4].mean():.0f} e/ch', flush=True)
    tem.close()
for reset in (False, True):
    tem = tk.connect(); base = tem.profile(); p = dict(base); p['dE'] = 0.3
    tem.set(mode='eels', specimen='si', kV=200, realistic=True, eels_offset_eV=-6, eels_dispersion=0.01, eels_current_pA=0.1, eels_exposure_s=0.01, eels_detector='direct'); tem.set_profile(p)
    rows = []; tog = 0
    for tt in (0, 10, 30, 60, 120):
        now = tem.step(1)['time_s']
        if tt > now: tem.step(int((tt - now) / 0.05))
        if reset: tog ^= 1; tem.set(eels_exposure_s=0.01 + 0.0001 * tog)
        a = tem.acquire(steps=4); c = a.meta['calibration']; E = c['energy_start_eV'] + c['energy_eV_per_channel'] * np.arange(len(a.arrays['spectrum']))
        F, pk, cen = fwhm(E, np.asarray(a.arrays['spectrum'], float)); rows.append((tt, F, cen, c['readouts']))
    tem.close(); out['b'][str(reset)] = rows
    print(f'realistic, reset before reading = {reset}: ' + ' | '.join(f't {r[0]:>3} s FWHM {r[1]:.3f} centre {r[2]:+.3f} readouts {r[3]}' for r in rows), flush=True)
json.dump(out, open('zlp_fix.json', 'w'), indent=1, default=float)
