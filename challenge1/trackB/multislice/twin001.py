"""Twin SrTiO3 [001] column sigma vs sourceSize at a set thickness (for a like-for-like comparison with multislice)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
sys.path.insert(0, '/home/claude/tb'); from sourcesize_fn import colwidth
PIX = 0.12443924564929287
tem = tk.connect(); prof = {**json.load(open('/home/claude/work/mystery-A.profile.json')), 'magCal': 1, 'scanAspect': 1, 'scanShear': 0}
rng = np.random.default_rng(0)
for th in (10, 25):
    out = []
    for s in [0.05, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3]:
        tem.set_profile({**prof, 'sourceSize': s})
        tem.set(mode='stem', specimen='sto', kV=200, fov_nm=2.8, convergence_mrad=20.4, detector='haadf', corrector=True, thickness_nm=th)
        im = np.asarray(tem.acquire().arrays['image'], float); px = 28 / im.shape[0]
        out.append((s, colwidth(rng.poisson(np.clip(im, 0, None) / im.mean() * 400).astype(float), px, 1.5 * PIX / px)))
    print(f'twin [001] {th} nm: ' + ' '.join(f'{a:.2f}:{b:.3f}' for a, b in out), flush=True)
