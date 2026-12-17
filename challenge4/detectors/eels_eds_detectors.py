"""EELS detectors (noise factor and fixed pattern) and EDS line widths, with enough counts.
EELS: Si 40 nm plasmon region; two spectra of m readouts each; exported value = mean per readout, so the shot-noise
expectation is sqrt(2 lambda / m) for the difference; ratio = excess noise factor (twin: CCD 1.4, direct 1.0).
Fixed pattern: covariance of the two spectra's residuals about a 2 eV Savitzky-Golay smooth (shared = fixed pattern).
EDS: Gaussian fits to Sr L, Ti Ka, Sr Ka against the Fano law for edsFWHM = 128 eV."""
import sys, json, numpy as np
from scipy.optimize import curve_fit
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); out = {'eels': {}, 'eds': {}}
for det in ('ccd', 'direct'):
    tem.set(mode='eels', specimen='hesi', kV=200, thickness_nm=40, eels_offset_eV=5, eels_dispersion=0.05, eels_current_pA=20, eels_exposure_s=0.01, eels_detector=det)
    S = []
    for k in range(2):
        tem.set(eels_exposure_s=0.01 + 0.0001 * k); a = tem.acquire(steps=2); S.append(np.asarray(a.arrays['spectrum'], float)); m = a.meta['calibration']['readouts']
    seg = slice(200, 600); lam = S[0][seg]; d = (S[0] - S[1])[seg]
    excess = float(np.std(d / np.sqrt(2 * lam / m)))
    from scipy.signal import savgol_filter
    r = [(s_[seg] - savgol_filter(s_[seg], 41, 3)) / savgol_filter(s_[seg], 41, 3) for s_ in S]
    fp = float(np.sqrt(max(np.mean(r[0] * r[1]), 0)))  # shot noise is independent between the two spectra; a fixed pattern is shared
    out['eels'][det] = dict(readouts=m, mean_e_per_ch=float(lam.mean()), excess=excess, fixed_pattern=fp, sat=a.meta['calibration']['saturated_channels'])
    print(f'EELS {det}: {m} readouts, {lam.mean():.0f} e/ch per readout; noise / shot noise {excess:.2f} (twin 1.4 CCD, 1.0 direct + read noise); fixed pattern {100*fp:.2f} % (twin 1.5 % CCD, 0 direct)', flush=True)
fano = lambda E, f=128: np.sqrt(max(0, f * f - 2.355**2 * 0.115 * 3.8 * 5899) + 2.355**2 * 0.115 * 3.8 * E * 1000)
g = lambda x, a, c, s, b0, b1: a * np.exp(-0.5 * ((x - c) / s) ** 2) + b0 + b1 * (x - c)
for kV in (80, 200, 300):
    tem.set(mode='eds', specimen='sto', kV=kV); a = tem.acquire(steps=2000); y = np.asarray(a.arrays['spectrum'], float)
    dE = a.meta['calibration']['energy_keV_per_bin']; E = (np.arange(len(y)) + 0.5) * dE; row = {'total_counts': float(y.sum())}
    for name, Ec in (('Sr L', 1.806), ('Ti Ka', 4.51), ('Sr Ka', 14.165)):
        m = (E > Ec - 0.3) & (E < Ec + 0.3)
        p, cov = curve_fit(g, E[m], y[m], p0=[y[m].max(), Ec, 0.05, np.median(y[m]), 0], maxfev=20000)
        F = 2.355 * abs(p[2]) * 1000; bg = p[3]; area = p[0] * abs(p[2]) * 2.5066 / dE
        row[name] = dict(fwhm_eV=F, fwhm_err=2.355 * np.sqrt(cov[2, 2]) * 1000, fano_eV=float(fano(Ec)), centre=p[1], area=area, P_over_B=float(area / max(bg * (2.355 * abs(p[2]) / dE), 1e-9)))
    out['eds'][kV] = row
    print(f'EDS {kV} kV ({y.sum():.0f} counts): ' + ' | '.join(f'{k} FWHM {v["fwhm_eV"]:.0f}+-{v["fwhm_err"]:.0f} eV (Fano {v["fano_eV"]:.0f}) P/B {v["P_over_B"]:.1f}' for k, v in row.items() if k != 'total_counts'), flush=True)
tem.close(); json.dump(out, open('eels_eds_detectors.json', 'w'), indent=1, default=float)
