"""Other detectors: TEM screen vs direct electron detector (DED); EELS scintillator CCD vs counting detector;
EDS silicon drift detector (line widths vs the Fano law, kV dependence); 4D-STEM pixel calibration vs camLCal;
repeatability (is the exported array noisy?)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); base = tem.profile(); out = {}
def fwhm(E, y, c, w):
    m = (E > c - w) & (E < c + w); e, v = E[m], y[m] - np.min(y[m]); k = np.argmax(v); h = v[k] / 2
    i = k
    while i > 0 and v[i] > h: i -= 1
    j = k
    while j < len(v) - 1 and v[j] > h: j += 1
    return (e[j - 1] + (h - v[j - 1]) / (v[j] - v[j - 1]) * (e[j] - e[j - 1])) - (e[i] + (h - v[i]) / (v[i + 1] - v[i]) * (e[i + 1] - e[i])), e[k]
# 1) TEM cameras: 'camera' is not a scripting setting (screen vs DED only in the exhibit UI); see camera_probe.mjs
# 2) EELS detectors: zero-loss FWHM (dE 0.3), noise in a flat region, channel-to-channel pattern
e = {}
for det in ('ccd', 'direct'):
    p = dict(base); p['dE'] = 0.3; tem.set_profile(p)
    tem.set(mode='eels', specimen='si', kV=200, realistic=False, eels_offset_eV=-6, eels_dispersion=0.01, eels_current_pA=1, eels_exposure_s=0.001, eels_detector=det)
    a = tem.acquire(steps=4); c = a.meta['calibration']; y = np.asarray(a.arrays['spectrum'], float); E = c['energy_start_eV'] + c['energy_eV_per_channel'] * np.arange(len(y))
    F, _ = fwhm(E, y, 0, 3)
    tem.set(eels_offset_eV=40, eels_dispersion=0.05, eels_exposure_s=0.01); ys = [np.asarray(tem.acquire(steps=1).arrays['spectrum'], float) for _ in range(2)]
    seg = slice(400, 800); m = ys[0][seg].mean(); dif = (ys[0] - ys[1])[seg]
    trend = np.polyval(np.polyfit(np.arange(400), ys[0][seg], 3), np.arange(400))
    e[det] = dict(zlp_fwhm=F, mean_counts=m, noise_over_poisson=float(dif.std() / np.sqrt(2 * m)), fixed_pattern=float(np.std((ys[0][seg] + ys[1][seg]) / 2 - trend) / m), sat=c['saturated_channels'])
    print(f'EELS {det}: ZLP FWHM {F:.4f} eV (dE 0.3 -> hypot 0.304) | repeat noise / sqrt(N) {e[det]["noise_over_poisson"]:.2f} | fixed pattern {e[det]["fixed_pattern"]:.4f} of the mean at {m:.0f} e/ch', flush=True)
tem.set_profile(base); out['eels_detectors'] = e
# 3) EDS: SrTiO3 lines vs the Fano law with edsFWHM 128 eV; peak / background vs kV
fano = lambda E, f=128: np.sqrt(max(0, f * f - 2.355**2 * 0.115 * 3.8 * 5899) + 2.355**2 * 0.115 * 3.8 * E * 1000)
ed = {}
for kV in (80, 200, 300):
    tem.set(mode='eds', specimen='sto', kV=kV); a = tem.acquire(steps=40); y = np.asarray(a.arrays['spectrum'], float); dE = a.meta['calibration']['energy_keV_per_bin']; E = (np.arange(len(y)) + 0.5) * dE
    row = {}
    for name, Ec in (('Sr L', 1.806), ('Ti Ka', 4.51), ('Sr Ka', 14.165)):
        F, pk = fwhm(E, y, Ec, 0.25); m = (E > Ec - 0.15) & (E < Ec + 0.15); bg = np.median(y[(E > Ec + 0.4) & (E < Ec + 0.8)])
        row[name] = dict(fwhm_eV=F * 1000, fano_eV=float(fano(Ec)), peak=float(pk), P_over_B=float((y[m].sum() - bg * m.sum()) / max(bg * m.sum(), 1e-9)))
    ed[kV] = row
    print(f'EDS {kV} kV: ' + ' | '.join(f'{k} FWHM {v["fwhm_eV"]:.0f} eV (Fano {v["fano_eV"]:.0f}) P/B {v["P_over_B"]:.1f}' for k, v in row.items()), flush=True)
out['eds'] = ed
# 4) 4D-STEM detector calibration
f4 = {}
for cal in (1.0, 1.1):
    p = dict(base); p['camLCal'] = cal; tem.set_profile(p); tem.set(mode='4d', specimen='sto', kV=200)
    c = tem.acquire().meta['calibration']; f4[cal] = dict(true=c['detector_mrad_per_px'], nominal=c['detector_mrad_per_px_nominal'])
    print(f'4D-STEM camLCal {cal}: mrad/px true {c["detector_mrad_per_px"]:.4f}, nominal {c["detector_mrad_per_px_nominal"]:.4f}', flush=True)
tem.set_profile(base); out['4d'] = f4
tem.close(); json.dump(out, open('other_detectors.json', 'w'), indent=1, default=float)
