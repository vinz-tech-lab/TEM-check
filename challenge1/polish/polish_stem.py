"""Polish the STEM parameters of mystery-A: the closed-loop errors (~1e-4 in magCal/scanAspect) are 5-10x the
Cramer-Rao bound (2e-5), so the fit stopped on the optimiser, not on the noise. Restart Nelder-Mead from the submitted
values with a small simplex and 400 evaluations; keep the result only if the Poisson NLL drops."""
import sys, json, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
D = '/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A/'
st = np.load(D + 'stem_haadf_sto.npz')['image'].astype(float)
tem = tk.connect(); BASE = tem.profile(); P0 = json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))
P = {**BASE, **{k: v for k, v in P0.items() if k in BASE}}
def img(pr):
    tem.set_profile(pr); tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True); return np.asarray(tem.acquire().arrays['image'], float)
def nll(sim, d): mu = np.clip(sim, 1e-9, None); mu = mu / mu.mean() * d.mean(); return float((mu - d * np.log(mu)).sum())
keys = ['magCal', 'scanAspect', 'scanShear', 'sourceSize']
f = lambda x: nll(img({**P, **dict(zip(keys, [x[0], x[1], x[2], max(0.05, x[3])]))}), st)
x0 = np.array([P[k] for k in keys]); n0 = f(x0)
r = minimize(f, x0, method='Nelder-Mead', options=dict(initial_simplex=[x0] + [x0 + np.eye(4)[i] * s for i, s in enumerate([3e-4, 3e-4, 0.02, 0.01])], maxfev=400, xatol=1e-7, fatol=1e-3))
print('submitted', dict(zip(keys, x0.round(5))), f'NLL {n0:.2f}')
print('polished ', dict(zip(keys, r.x.round(5))), f'NLL {r.fun:.2f}  (drop {n0 - r.fun:.2f}, {r.nfev} evaluations)')
print('change   ', dict(zip(keys, (r.x - x0).round(5))))
json.dump(dict(keys=keys, submitted=x0.tolist(), polished=r.x.tolist(), nll_submitted=n0, nll_polished=r.fun), open('polish_stem.json', 'w'), indent=1)
tem.close()
