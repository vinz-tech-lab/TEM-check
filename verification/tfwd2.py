import numpy as np, sys, json, itertools
exec(open('tfwd.py').read().split("t = time.time()")[0])
def series2(pr, off=0.0):
    tem.set_profile(pr); out = []
    for d in dfn:
        tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=float(d + off), corrector=False, dose=400)
        out.append(radial(np.asarray(tem.acquire().arrays['image'], float)))
    return np.array(out)
def C(M): return np.mean([corr(M[i, m], S[i, m]) for i in range(5)])
res = []
for Cs, mc, off in itertools.product(np.arange(2.26, 2.42, 0.02), [0.96, 0.9687, 0.98, 1.0], [-2, 0, 2]):
    res.append((Cs, mc, off, C(series2({**mine, 'CsUnc': Cs, 'magCal': mc}, off))))
res = np.array(res); b = res[res[:, 3].argmax()]; print('best Cs %.2f magCal %.4f offset %.0f corr %.4f' % tuple(b))
for j, nm in enumerate(['Cs', 'magCal', 'off']):
    u = np.unique(res[:, j]); print(nm, ' '.join('%.4g:%.3f' % (v, res[res[:, j] == v, 3].max()) for v in u))
# magCal = 1 check: where would Cs peak if TEM pixel were nominal?
r1 = [(Cs, C(series2({**mine, 'CsUnc': Cs, 'magCal': 1.0}))) for Cs in np.arange(2.2, 2.7, 0.04)]
print('magCal=1 Cs scan:', ' '.join('%.2f:%.3f' % t for t in r1))
np.save('tfwd2.npy', res)
