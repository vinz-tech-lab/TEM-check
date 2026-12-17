import numpy as np, sys, json
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '.'); sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit')
import temview_kit as tk, alt_a, difffit, stemfit
tem = tk.connect(); base = tem.profile(); rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 11)
rows = []
for i in range(8):
    t = dict(camLCal=rng.uniform(0.9, 1.1), ellip=rng.uniform(0, 0.04), ellipAng=rng.uniform(-90, 90),
             magCal=rng.uniform(0.92, 1.08), scanAspect=rng.uniform(0.95, 1.05), scanShear=rng.uniform(-3, 3))
    tem.set_profile({**base, **t}); tem.set(mode='diff', specimen='au', kV=200)
    p = np.asarray(tem.acquire().arrays['pattern'], float); p = rng.poisson(p / p.mean() * 200).astype(float)
    im = stemfit.simulate_stem(tem, {**base, **t}, rng=rng)
    fo, fa = difffit.fit_diffraction(p), alt_a.diff_alt(p); so, sa = stemfit.fit_stem(im), alt_a.stem_alt(im)
    r = dict(truth=t, diff_orig={k: fo[k] for k in ('camLCal', 'ellip', 'ellipAng')}, diff_alt=fa,
             stem_orig={k: so[k] for k in ('magCal', 'scanAspect', 'scanShear')}, stem_alt=sa); rows.append(r)
    print(i, ' '.join(f"{k}: T {t[k]:.4f} O {({**fo,**so})[k]:.4f} A {({**fa,**sa})[k]:.4f}" for k in t))
tem.set_profile(base)
json.dump(rows, open('closedloop_a.json', 'w'), indent=1, default=float)
