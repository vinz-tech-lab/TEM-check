"""Parametric bootstrap at the mystery-A estimate: simulate the pattern with the fitted projector values as truth,
refit, and see how far the fit lands (bias + scatter)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/work'); import temview_kit as tk, difffit
tem = tk.connect(); B = tem.profile(); M = json.load(open('/home/claude/final/challenge1/mystery-A.profile.json')); rng = np.random.default_rng(11)
D = np.load('/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A/diffraction_au.npz')['pattern']
f0 = difffit.fit_diffraction(D); print('mystery data fit:', {k: round(f0[k], 4) for k in ('camLCal', 'ellip', 'ellipAng', 'n_spots')})
for dang in (-10, -5, 0, 5, 10):
    t = dict(camLCal=M['camLCal'], ellip=M['ellip'], ellipAng=M['ellipAng'] + dang)
    tem.set_profile({**M, **t}); tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='room')
    p = np.asarray(tem.acquire().arrays['pattern'], float); r = []
    for s in range(4):
        f = difffit.fit_diffraction(rng.poisson(p / p.mean() * 200).astype(float)); r.append((f['camLCal'] - t['camLCal'], f['ellip'] - t['ellip'], (f['ellipAng'] - t['ellipAng'] + 90) % 180 - 90))
    r = np.array(r); print(f'truth ang {t["ellipAng"]:5.1f}: error camLCal {r[:,0].mean():+.4f}±{r[:,0].std():.4f}  ellip {r[:,1].mean():+.4f}±{r[:,1].std():.4f}  ang {r[:,2].mean():+.1f}±{r[:,2].std():.1f}')
