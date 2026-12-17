import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/work'); import temview_kit as tk, difffit
tem = tk.connect(); M = json.load(open('/home/claude/final/challenge1/mystery-A.profile.json')); rng = np.random.default_rng(21)
for lab, t in [('uncorrected (submitted)', dict(camLCal=1.0459, ellip=0.0365, ellipAng=20.2)), ('bias-corrected', dict(camLCal=1.0472, ellip=0.0387, ellipAng=25.4))]:
    tem.set_profile({**M, **t}); tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='room')
    p = np.asarray(tem.acquire().arrays['pattern'], float)
    r = np.array([[difffit.fit_diffraction(rng.poisson(p / p.mean() * 200).astype(float))[k] for k in ('camLCal', 'ellip', 'ellipAng')] for _ in range(8)])
    print(f'{lab:24s} truth {t} -> fit mean camLCal {r[:,0].mean():.4f}±{r[:,0].std()/8**.5:.4f} ellip {r[:,1].mean():.4f}±{r[:,1].std()/8**.5:.4f} ang {r[:,2].mean():.1f}±{r[:,2].std()/8**.5:.1f}   (data fit: 1.0459, 0.0365, 20.2)')
