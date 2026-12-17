"""Closed-loop check of the Cramer-Rao result: random hidden instruments (within the allowed ranges), Poisson data at
200 counts/px recorded with the HAADF and with the ADF preset, the same maximum-likelihood fit (Nelder-Mead, 160
evaluations, start at our mystery-A estimate) for magCal, scanAspect, scanShear, sourceSize; errors and scores."""
import sys, json, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); BASE = tem.profile(); P0 = json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))
START = {**BASE, **{k: v for k, v in P0.items() if k in BASE}}
tol = {'magCal': 0.005, 'scanAspect': 0.005, 'scanShear': 0.3, 'sourceSize': 0.1}
def img(det, pr):
    tem.set_profile(pr); tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector=det, corrector=True)
    return np.asarray(tem.acquire().arrays['image'], float)
def nll(sim, d):
    mu = np.clip(sim, 1e-9, None); mu = mu / mu.mean() * d.mean(); return float((mu - d * np.log(mu)).sum())
rng = np.random.default_rng(7); out = []
for trial in range(4):
    T = {**START, 'magCal': rng.uniform(0.95, 1.05), 'scanAspect': rng.uniform(0.97, 1.03), 'scanShear': rng.uniform(-2, 2), 'sourceSize': rng.uniform(0.4, 1.4), 'camLCal': rng.uniform(0.92, 1.08)}
    row = {'truth': {k: T[k] for k in tol}}
    for det in ('haadf', 'adf'):
        clean = img(det, T); d = rng.poisson(clean / clean.mean() * 200).astype(float)
        f = lambda x: nll(img(det, {**T, 'magCal': x[0], 'scanAspect': x[1], 'scanShear': x[2], 'sourceSize': max(0.05, x[3])}), d)  # camLCal known (diffraction)
        x0 = [START['magCal'], START['scanAspect'], START['scanShear'], START['sourceSize']]
        r = minimize(f, x0, method='Nelder-Mead', options=dict(initial_simplex=[x0] + [np.array(x0) + np.eye(4)[i] * s for i, s in enumerate([0.004, 0.004, 0.2, 0.1])], maxfev=220, xatol=1e-6, fatol=0.01))
        est = dict(zip(tol, [r.x[0], r.x[1], r.x[2], max(0.05, r.x[3])]))
        err = {k: est[k] - T[k] for k in tol}; sc = {k: 100 * np.exp(-abs(err[k]) / tol[k]) for k in tol}
        row[det] = dict(est=est, err=err, score=sc, mean_score=float(np.mean(list(sc.values()))), nfev=r.nfev)
        print(f'trial {trial} {det.upper():5s}: ' + ' | '.join(f'{k} err {err[k]:+.4f} ({sc[k]:.0f})' for k in tol) + f' | mean {row[det]["mean_score"]:.1f}', flush=True)
    out.append(row)
for det in ('haadf', 'adf'):
    print(f'{det.upper()}: mean score over trials {np.mean([r[det]["mean_score"] for r in out]):.1f}')
tem.close(); json.dump(out, open('closed_adf.json', 'w'), indent=1, default=float)
