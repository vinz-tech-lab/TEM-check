import numpy as np, sys, json, time
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
from scipy.ndimage import uniform_filter1d
tem = tk.connect(); base = tem.profile(); mine = {**base, **json.load(open('/home/claude/work/mystery-A.profile.json'))}
z = np.load('/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A/tem_focal_series.npz')
ims, dfn = z['images'].astype(float), z['defocus_nm_nominal']; n = 224
def radial(im):
    w = np.outer(np.hanning(n), np.hanning(n)); F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * w))) ** 2
    y, x = np.indices(F.shape) - n // 2; rb = np.round(np.hypot(x, y) * 2).astype(int)
    cnt = np.bincount(rb.ravel())[:n]; ps = np.bincount(rb.ravel(), F.ravel())[:n]; g = cnt > 0
    L = np.log(np.interp(np.arange(n), np.nonzero(g)[0], ps[g] / cnt[g])); return L - uniform_filter1d(L, 31)
S = np.array([radial(i) for i in ims]); m = np.zeros(n, bool); m[12:200] = True
def series(pr):
    tem.set_profile(pr); out = []
    for d in dfn:
        tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=float(d), corrector=False, dose=400)
        out.append(radial(np.asarray(tem.acquire().arrays['image'], float)))
    return np.array(out)
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
t = time.time(); M = series(mine); print('one series %.1fs' % (time.time() - t))
print('corr with my profile', np.mean([corr(M[i, m], S[i, m]) for i in range(5)]))
import itertools
res = []
for Cs, Cc, cv in itertools.product(np.arange(2.0, 2.91, 0.05), np.arange(1.2, 2.81, 0.2), np.arange(0.05, 0.131, 0.02)):
    M = series({**mine, 'CsUnc': round(Cs, 3), 'Cc': round(Cc, 2), 'convTEM': round(cv, 3)})
    res.append((Cs, Cc, cv, np.mean([corr(M[i, m], S[i, m]) for i in range(5)])))
res = np.array(res); np.save('tfwd_grid.npy', res)
b = res[res[:, 3].argmax()]; print('best Cs %.2f Cc %.1f (dE 0.7) conv %.2f corr %.4f' % tuple(b))
for j, nm in enumerate(['Cs', 'Cc', 'conv']):
    u = np.unique(res[:, j]); print(nm, ' '.join('%.2f:%.3f' % (v, res[res[:, j] == v, 3].max()) for v in u))
