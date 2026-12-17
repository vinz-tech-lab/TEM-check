import numpy as np, sys, json
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); base = tem.profile(); mine = {**base, **json.load(open('/home/claude/work/mystery-A.profile.json'))}
def acq(pr, **s):
    tem.set_profile(pr); tem.set(**s); a = tem.acquire().arrays; return np.asarray(a.get('image', a.get('pattern')), float)
for lab, st in [('stem', dict(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True)), ('diff', dict(mode='diff', specimen='au', kV=200))]:
    a = acq(mine, **st); b = acq({**mine, 'Cc': 1.0, 'dE': 1.2}, **st); print(lab, 'Cc/dE changed: max|diff|/mean', np.abs(a - b).max() / a.mean())
