import numpy as np, sys, json, itertools
exec(open('tfwd.py').read().split("t = time.time()")[0])
def rawrad(im):
    w = np.outer(np.hanning(n), np.hanning(n)); F = np.abs(np.fft.fftshift(np.fft.fft2((im / im.mean() - 1) * w))) ** 2
    y, x = np.indices(F.shape) - n // 2; rb = np.round(np.hypot(x, y)).astype(int)
    return np.log(np.bincount(rb.ravel(), F.ravel())[:n // 2] / np.bincount(rb.ravel())[:n // 2])
R = np.array([rawrad(i) for i in ims]); mk = np.zeros(n // 2, bool); mk[6:100] = True
def raw_series(pr):
    tem.set_profile(pr); out = []
    for d in dfn:
        tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=float(d), corrector=False, dose=400)
        out.append(rawrad(np.asarray(tem.acquire().arrays['image'], float)))
    return np.array(out)
# data carry Poisson noise (200 counts/px): its flat floor adds to the PSD; add the same expectation to the model
floor = np.log(1 / 200 * (np.hanning(n) ** 2).sum() ** 2)
def chi(pr):
    M = raw_series(pr); Mn = np.log(np.exp(M) + np.exp(floor)); return float(((Mn - R)[:, mk] ** 2).mean())
base = {**mine, 'CsUnc': 2.32}
print('noise floor check: data high-k level %.2f, floor %.2f' % (R[:, 105:112].mean(), floor))
res = []
for Cs, Cc, cv in itertools.product(np.arange(2.32, 2.365, 0.01), np.arange(1.5, 2.21, 0.1), np.arange(0.07, 0.111, 0.01)):
    res.append((Cs, Cc, cv, chi({**base, 'CsUnc': Cs, 'Cc': Cc, 'convTEM': cv})))
res = np.array(res); b = res[res[:, 3].argmin()]; print('best Cs %.2f Cc %.1f (dE 0.7) conv %.2f chi %.5f' % tuple(b))
for j, nm in enumerate(['Cs', 'Cc', 'conv']):
    u = np.unique(res[:, j]); print(nm, ' '.join('%.3g:%.5f' % (v, res[res[:, j] == v, 3].min()) for v in u))
np.save('tfwd4.npy', res)
