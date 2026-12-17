import sys, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/work'); import temview_kit as tk, difffit
tem = tk.connect(); B = tem.profile(); rng = np.random.default_rng(3)
t = dict(camLCal=1.0495, ellip=0.0169, ellipAng=3.77)
for lab, extra in [('conv 0.03', dict(convTEM=0.03)), ('conv 0.08', dict(convTEM=0.08)), ('conv 0.15', dict(convTEM=0.15)), ('Cs 2.5', dict(CsUnc=2.5)), ('Cc 3 dE 1.2', dict(Cc=3.0, dE=1.2))]:
    tem.set_profile({**B, **t, **extra}); tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='room')
    p = np.asarray(tem.acquire().arrays['pattern'], float); r = []
    for s in range(3):
        f = difffit.fit_diffraction(rng.poisson(p / p.mean() * 200).astype(float)); r.append((f['camLCal'], f['ellip'], f['ellipAng'], f['n_spots']))
    r = np.array(r); print(f'{lab:12s} camLCal {r[:,0].mean():.4f} ellip {r[:,1].mean():.4f}±{r[:,1].std():.4f} ang {r[:,2].mean():6.1f} spots {r[:,3].mean():.0f}  (true {t})')
