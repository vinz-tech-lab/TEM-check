import sys, json, numpy as np
sys.path.insert(0, '/home/claude/ml'); import mlfit
D = '/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A/'
ims = np.load(D + 'tem_focal_series.npz')['images'].astype(float); pat = np.load(D + 'diffraction_au.npz')['pattern'].astype(float); st = np.load(D + 'stem_haadf_sto.npz')['image'].astype(float)
cur = json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))
keys = ('CsUnc', 'Cc', 'dE', 'convTEM', 'magCal', 'camLCal', 'ellip', 'ellipAng', 'sourceSize', 'scanAspect', 'scanShear')
m = mlfit.fit(ims, pat, st, {k: cur[k] for k in keys})
# second pass from the refined point (Nelder-Mead restarts help convergence)
m2 = mlfit.fit(ims, pat, st, {**{k: m[k] for k in keys if k in m}, 'Cc': m['Cc_eq'], 'dE': 0.7})
rel = mlfit.rel; Cc = m2['focal'] / (1e7 * rel * np.sqrt((0.7 / 2.355 / 200e3) ** 2 + 1e-12 + 4 * (5e-7) ** 2))
m2['Cc'] = float(Cc); m2['dE'] = 0.7
for k in keys: print(f"{k:10s} previous {cur[k]:9.4f}  likelihood pass1 {m.get(k, float('nan')):9.4f}  pass2 {m2[k]:9.4f}")
print('focal spread pass1 %.2f pass2 %.2f A' % (m['focal'], m2['focal']))
json.dump({k: float(m2[k]) for k in keys} | {'focal_A': m2['focal']}, open('mystery_ml.json', 'w'), indent=1)
