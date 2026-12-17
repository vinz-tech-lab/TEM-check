"""Zero-loss peak as a measure of the energy spread dE: FWHM versus the profile's dE, at two dispersions, in the
educational and realistic modes; ZLP drift rate in realistic mode. Twin model (js/eels.js): ZLP FWHM = hypot(dE, 0.05 eV
spectrometer), asymmetric (loss side 1.15x) with 6 % Lorentzian, then the detector PSF (direct: sigma 0.3 channel)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk

def fwhm(E, y):
    y = y - np.median(y[:20]); k = int(np.argmax(y)); h = y[k] / 2
    i = k
    while i > 0 and y[i] > h: i -= 1
    j = k
    while j < len(y) - 1 and y[j] > h: j += 1
    El = E[i] + (h - y[i]) / (y[i + 1] - y[i]) * (E[i + 1] - E[i]); Er = E[j - 1] + (h - y[j - 1]) / (y[j] - y[j - 1]) * (E[j] - E[j - 1])
    c = (y[max(0, k - 40):k + 41] * E[max(0, k - 40):k + 41]).sum() / y[max(0, k - 40):k + 41].sum()
    return Er - El, E[k], c

out = {'sweep': [], 'drift': {}}
dEs = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
for real in (False, True):
    for disp in (0.01, 0.05):
        tem = tk.connect(); base = tem.profile()
        tem.set(mode='eels', specimen='si', kV=200, realistic=real, eels_offset_eV=-6 if disp == 0.01 else -10, eels_dispersion=disp, eels_current_pA=1, eels_exposure_s=0.01, eels_beta_mrad=20, eels_detector='direct')
        for dE in dEs:
            p = dict(base); p['dE'] = dE; tem.set_profile(p)
            v = []
            for r in range(3):
                a = tem.acquire(steps=1); c = a.meta['calibration']
                E = c['energy_start_eV'] + c['energy_eV_per_channel'] * np.arange(len(a.arrays['spectrum']))
                v.append(fwhm(E, np.asarray(a.arrays['spectrum'], float)) + (c.get('saturated_channels', 0), c.get('zero_loss_fwhm_eV')))
            v = np.array(v, float); F = v[:, 0].mean(); exp_ = np.hypot(dE, 0.05)
            row = dict(realistic=real, disp=disp, dE=dE, fwhm=F, fwhm_sd=v[:, 0].std(), expected=exp_, sat=int(v[:, 3].max()), meta_zlp=v[0, 4], centre=v[:, 2].mean())
            out['sweep'].append(row)
            print(f'real={real!s:5} disp {disp}: dE {dE:.2f} -> FWHM {F:.4f} (sd {row["fwhm_sd"]:.4f}) expected hypot(dE,0.05) {exp_:.4f} ratio {F/exp_:.3f} | sat {row["sat"]} | meta {row["meta_zlp"]} | centre {row["centre"]:+.3f}', flush=True)
        tem.close()
# drift in realistic mode: ZLP centre over 2 minutes of simulated time
tem = tk.connect(); tem.set(mode='eels', specimen='si', kV=200, realistic=True, eels_offset_eV=-6, eels_dispersion=0.01, eels_current_pA=1, eels_exposure_s=0.01, eels_detector='direct')
t, cen = [], []
for k in range(13):
    a = tem.acquire(steps=1); c = a.meta['calibration']; E = c['energy_start_eV'] + c['energy_eV_per_channel'] * np.arange(len(a.arrays['spectrum']))
    cen.append(fwhm(E, np.asarray(a.arrays['spectrum'], float))[2]); t.append(tem.step(200)['time_s'])
tem.close(); t = np.array(t); cen = np.array(cen); sl = np.polyfit(t, cen, 1)[0]
out['drift'] = dict(t=t.tolist(), centre=cen.tolist(), slope_eV_per_s=sl)
print(f'ZLP drift (realistic): {sl*1000:.2f} meV/s; centres ' + ' '.join(f'{x:+.3f}' for x in cen))
json.dump(out, open('zlp_check.json', 'w'), indent=1, default=float)
