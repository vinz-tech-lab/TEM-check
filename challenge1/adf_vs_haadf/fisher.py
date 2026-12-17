"""Can an ADF image calibrate the instrument better than HAADF? Cramer-Rao bounds from the twin's own forward model:
Fisher matrix of a Poisson image with mean mu = N * (s * img + b) (200 counts per pixel on average, as mystery-A),
for magCal, scanAspect, scanShear, sourceSize and camLCal, with the scale s and background b as nuisance parameters.
Derivatives by central finite differences of noise-free twin images (SrTiO3 [001], 200 kV, alpha 22 mrad, 5 nm).
Detectors: HAADF preset (66-200 mrad), ADF preset (24-66), ABF (11-22), BF (0-13). Base profile: our mystery-A estimate."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
P0 = json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))
tem = tk.connect(); base = {**tem.profile(), **{k: v for k, v in P0.items() if k in tem.profile()}}
pars = {'magCal': 0.002, 'scanAspect': 0.002, 'scanShear': 0.1, 'sourceSize': 0.05, 'camLCal': 0.01}
tol = {'magCal': 0.005, 'scanAspect': 0.005, 'scanShear': 0.3, 'sourceSize': 0.1, 'camLCal': 0.005}
def img(det, pr):
    tem.set_profile(pr); tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector=det, corrector=True)
    return np.asarray(tem.acquire().arrays['image'], float)
out = {}
for det in ('haadf', 'adf', 'abf', 'bf'):
    I0 = img(det, base); st = tem.state(); N = 200 / I0.mean()
    mu = N * I0; cols = [N * I0.ravel(), np.full(I0.size, N)]  # d mu / d s, d mu / d b (s = 1, b = 0)
    names = []
    for p, h in pars.items():
        up = img(det, {**base, p: base[p] + h}); dn = img(det, {**base, p: base[p] - h})
        cols.append(N * (up - dn).ravel() / (2 * h)); names.append(p)
    J = np.array(cols).T; F = J.T @ (J / mu.ravel()[:, None]); C = np.linalg.pinv(F)
    sd = np.sqrt(np.diag(C))[2:]
    row = {p: dict(crlb=float(s), score_if_at_bound=float(100 * np.exp(-s * np.sqrt(2 / np.pi) / tol[p]))) for p, s in zip(names, sd)}
    corr = C[2:, 2:] / np.outer(sd, sd)
    out[det] = dict(detector_mrad=st['detector_mrad'], params=row, corr=corr.round(3).tolist(), contrast=float(I0.std() / I0.mean()))
    print(f"{det.upper():6s} {st['detector_mrad']} mrad, contrast {I0.std()/I0.mean():.3f}: " + ' | '.join(f"{p} +-{v['crlb']:.2g} (exp. score {v['score_if_at_bound']:.0f})" for p, v in row.items()), flush=True)
tem.close(); json.dump(out, open('fisher.json', 'w'), indent=1)
