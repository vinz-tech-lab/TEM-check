"""Closed loop: same hidden instruments as before (pipeline.py seed 2026), feature estimates refined by likelihood."""
import sys, json, time, numpy as np
sys.path.insert(0, '/home/claude/closed'); sys.path.insert(0, '/home/claude/ml'); sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality')
import mlfit, pipeline as PL
from score_profile import score, TOL
R = json.load(open('/home/claude/closed/closed_2026.json')); out = []
for i, r in enumerate(R[:int(sys.argv[1])]):
    t0 = time.time(); rng = np.random.default_rng(500 + i)
    ims, pat, st = PL.make_data({**PL.BASE, **r['truth']}, rng)
    m = mlfit.fit(ims, pat, st, {k: v for k, v in r['est'].items()})
    cc, de = 0, 0.7
    s2 = (m['focal'] / (1e7 * PL.rel)) ** 2
    # dE 0.7 and Cc from the focal spread; if that Cc leaves the allowed 1-3 mm, pin Cc at the bound and move dE so
    # the measured focal spread is kept (clipping Cc alone changed the focal spread: the bug found on trial 3)
    K = 1e7 * PL.rel; cc = m['focal'] / (K * np.sqrt((0.7 / 2.355 / 200e3) ** 2 + 1e-12 + 4 * (5e-7) ** 2)); de = 0.7
    if cc > 3 or cc < 1:
        cc = min(max(cc, 1.0), 3.0); de = float(np.clip(np.sqrt(max((m['focal'] / (cc * K)) ** 2 - 2e-12, 0)) * 2.355 * 200e3, 0.3, 1.2))
    m['Cc'] = float(cc); m['dE'] = de
    sc = score(m, r['truth']); sc0 = score(r['est'], r['truth'])
    out.append(dict(truth=r['truth'], ml=m, score=sc, score_feature=sc0, focal_true=r['focal_true']))
    print(f"trial {i}: feature {sc0['total']:.1f} -> likelihood {sc['total']:.1f}   focal true {r['focal_true']:.1f} est {m['focal']:.1f}  ({time.time()-t0:.0f}s)", flush=True)
    for k in TOL:
        e0 = r['est'][k] - r['truth'][k]; e1 = m[k] - r['truth'][k]
        if k == 'ellipAng': e0 = (e0 + 90) % 180 - 90; e1 = (e1 + 90) % 180 - 90
        print(f"   {k:10s} true {r['truth'][k]:9.4f}  err feature {e0:+9.4f} -> likelihood {e1:+9.4f}   score {sc0['per_parameter'][k]:5.1f} -> {sc['per_parameter'][k]:5.1f}", flush=True)
    json.dump(out, open('closed_ml.json', 'w'), indent=1, default=float)
