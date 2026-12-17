"""Cc and dE for mystery-A: the data fix only the focal spread D = 38.83 A (+-0.4 %, from the closed-loop test).
1) Posterior: every (Cc, dE) in the allowed box that reproduces D, weighted by a Gaussian of the D mismatch.
2) Random search: many random candidate pairs, keep the one with the best expected score (challenge formula) and
   the smallest expected error, then refine with random steps around it.
3) Validation: 20 000 simulated instruments drawn from the allowed box (D measured with 0.4 % noise) - which rule
   gives the best Cc + dE score on average: dE = 0.7, the curve's centre, or the random-search optimum per instrument."""
import numpy as np, json
rel = (1 + 200e3 / 511e3) / (1 + 100e3 / 511e3); K = 1e7 * rel
def D(Cc, dE): return Cc * K * np.sqrt((dE / 2.355 / 200e3) ** 2 + 1e-12 + 4 * (5e-7) ** 2)
TOLC, TOLE = 0.15, 0.08; BOX = dict(Cc=(1.0, 3.0), dE=(0.3, 1.2)); SIGD = 0.004
def posterior(Dm, n=400_000, rng=None):
    rng = rng or np.random.default_rng(0)
    c = rng.uniform(*BOX['Cc'], n); e = rng.uniform(*BOX['dE'], n); w = np.exp(-0.5 * ((D(c, e) / Dm - 1) / SIGD) ** 2)
    keep = w > 1e-3; return c[keep], e[keep], w[keep] / w[keep].sum()
def exp_score(cc, de, c, e, w):
    return 50 * (np.exp(-np.abs(c[None] - cc[:, None]) / TOLC) + np.exp(-np.abs(e[None] - de[:, None]) / TOLE)) @ w
def random_search(Dm, rng, ncand=3000, rounds=6):
    c, e, w = posterior(Dm, rng=rng)
    cc = rng.uniform(*BOX['Cc'], ncand); de = rng.uniform(*BOX['dE'], ncand)
    s = exp_score(cc, de, c, e, w); best = (s.max(), cc[s.argmax()], de[s.argmax()]); step = np.array([0.3, 0.15]); hist = [best]
    for _ in range(rounds):
        cc = np.clip(best[1] + rng.normal(0, step[0], 1000), *BOX['Cc']); de = np.clip(best[2] + rng.normal(0, step[1], 1000), *BOX['dE'])
        s = exp_score(cc, de, c, e, w)
        if s.max() > best[0]: best = (s.max(), cc[s.argmax()], de[s.argmax()])
        step /= 2; hist.append(best)
    return best, (c, e, w), hist
if __name__ == '__main__':
    rng = np.random.default_rng(1); Dm = 38.83
    best, (c, e, w), hist = random_search(Dm, rng)
    mc, me = (c * w).sum(), (e * w).sum(); sc, se = np.sqrt(((c - mc) ** 2 * w).sum()), np.sqrt(((e - me) ** 2 * w).sum())
    print(f'Mystery-A: focal spread {Dm} A. Pairs that reproduce it: Cc {c.min():.2f}-{c.max():.2f} mm, dE {e.min():.2f}-{e.max():.2f} eV')
    print(f'  posterior mean Cc {mc:.3f} +- {sc:.3f} mm, dE {me:.3f} +- {se:.3f} eV  (irreducible: the data contain no more information)')
    print('  random search, best expected (Cc+dE)/2 score per round:', [f'{h[0]:.2f} at ({h[1]:.3f}, {h[2]:.3f})' for h in hist])
    for lab, (cc, de) in (('random-search optimum', (best[1], best[2])), ('current (dE 0.7 on the curve)', (1.627, 0.7)), ('posterior mean', (mc, me))):
        s = exp_score(np.array([cc]), np.array([de]), c, e, w)[0]
        ec = np.sqrt((((c - cc) ** 2) * w).sum()); ee = np.sqrt((((e - de) ** 2) * w).sum())
        print(f'  {lab:30s} Cc {cc:.3f} dE {de:.3f}: expected score {s:5.1f}, expected rms error Cc {ec:.3f} mm ({ec/TOLC:.2f} tol), dE {ee:.3f} eV ({ee/TOLE:.2f} tol), D {D(cc,de):.2f} A')
    # validation on simulated instruments
    rng = np.random.default_rng(7); N = 1500; res = {k: [] for k in ('dE 0.7', 'curve centre', 'random-search optimum')}
    for i in range(N):
        ct, et = rng.uniform(*BOX['Cc']), rng.uniform(*BOX['dE']); Dmeas = D(ct, et) * (1 + rng.normal(0, SIGD))
        ccq = Dmeas / D(1, 0.7); pick = {}
        if 1 <= ccq <= 3: pick['dE 0.7'] = (ccq, 0.7)
        else:
            cq = min(max(ccq, 1), 3); s2 = (Dmeas / (cq * K)) ** 2 - 2e-12; pick['dE 0.7'] = (cq, float(np.clip(np.sqrt(max(s2, 0)) * 2.355 * 200e3, 0.3, 1.2)))
        gr = [(abs((c0 - 2) / TOLC) + abs((np.sqrt(max((Dmeas / (c0 * K)) ** 2 - 2e-12, 0)) * 2.355 * 200e3 - 0.75) / TOLE), c0) for c0 in np.linspace(1, 3, 201)
              if 0.3 <= np.sqrt(max((Dmeas / (c0 * K)) ** 2 - 2e-12, 0)) * 2.355 * 200e3 <= 1.2]
        c0 = min(gr)[1] if gr else pick['dE 0.7'][0]; pick['curve centre'] = (c0, float(np.sqrt(max((Dmeas / (c0 * K)) ** 2 - 2e-12, 0)) * 2.355 * 200e3))
        b, _, _ = random_search(Dmeas, np.random.default_rng(i), ncand=600, rounds=4); pick['random-search optimum'] = (b[1], b[2])
        for k, (cc, de) in pick.items(): res[k].append((50 * (np.exp(-abs(cc - ct) / TOLC) + np.exp(-abs(de - et) / TOLE)), abs(cc - ct), abs(de - et)))
    print(f'\nValidation on {N} simulated instruments (true Cc, dE uniform in the allowed box, D measured to 0.4 %):')
    for k, v in res.items():
        v = np.array(v); print(f'  {k:24s} mean (Cc+dE)/2 score {v[:,0].mean():5.1f} | median |error| Cc {np.median(v[:,1]):.3f} mm, dE {np.median(v[:,2]):.3f} eV')
    json.dump(dict(best=[float(x) for x in best], posterior_mean=[mc, me], posterior_sd=[sc, se]), open('ccde_result.json', 'w'), indent=1)
