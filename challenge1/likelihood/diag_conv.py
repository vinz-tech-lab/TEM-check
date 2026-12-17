"""Why is convTEM off in trials 3 and 4? Compare the likelihood at the truth with the likelihood at the estimate,
and scan it along convTEM (others at their estimates, focal spread re-optimised at each step)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/closed'); sys.path.insert(0, '/home/claude/ml'); import mlfit, pipeline as PL
from scipy.optimize import minimize_scalar
R = json.load(open('closed_ml.json'))
for i in (3, 4, 0):
    r = R[i]; rng = np.random.default_rng(500 + i); ims, pat, st = PL.make_data({**PL.BASE, **r['truth']}, rng)
    T = {**PL.BASE, **r['truth']}; E = {**PL.BASE, **r['truth'], 'CsUnc': r['ml']['CsUnc'], 'Cc': r['ml']['Cc_eq'], 'dE': 0.7, 'convTEM': r['ml']['convTEM']}
    L = lambda pr: sum(mlfit.nll(s, d) for s, d in zip(mlfit.tem_imgs(pr), ims))
    lt, le = L(T), L(E)
    print(f'trial {i}: NLL at truth {lt:.2f}, at estimate {le:.2f}  (difference {le-lt:+.2f}; negative = the estimate fits the data better than the truth)')
    for cv in np.linspace(r['truth']['convTEM'] - 0.02, r['truth']['convTEM'] + 0.02, 9):
        f = lambda cc: L({**E, 'convTEM': cv, 'Cc': cc})
        o = minimize_scalar(f, bracket=(r['ml']['Cc_eq'] * 0.9, r['ml']['Cc_eq'] * 1.1), tol=1e-3, options=dict(maxiter=25))
        print(f'   conv {cv:.4f}: best NLL {o.fun - lt:+8.2f} (vs truth)  at Cc_eq {o.x:.3f} -> focal {mlfit.focal(o.x, 0.7):.1f} A' + ('   <- true conv' if abs(cv - r['truth']['convTEM']) < 1e-6 else ''), flush=True)
