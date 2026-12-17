"""sourceSize from the Sr-column width: twin SrTiO3 [001] HAADF at 200 kV, 20.4 mrad vs the data's Sr column sigma."""
import sys, json, numpy as np, h5py
from scipy import ndimage
from scipy.optimize import least_squares
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
def colwidth(im, pix, sig):
    s = ndimage.gaussian_filter(im, sig); k = max(3, int(round(1.2 / pix))); mx = ndimage.maximum_filter(s, size=2 * k + 1)
    ys, xs = np.nonzero((s == mx) & (s > np.percentile(s, 80))); r = max(4, int(round(0.7 / pix)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float); out = []
    for y, x in zip(ys, xs):
        if not (r <= x < im.shape[1] - r and r <= y < im.shape[0] - r): continue
        w = im[y - r:y + r + 1, x - r:x + r + 1]
        f = lambda p: (p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - w).ravel()
        q = least_squares(f, [np.ptp(w), 0, 0, r / 2, w.min()], bounds=([0, -2, -2, 0.3, -np.inf], [np.inf, 2, 2, 3 * r, np.inf])).x
        out.append((q[0], q[3]))
    out = np.array(out); b = out[:, 0] > np.median(out[:, 0]); return float(np.median(out[b, 1]) * pix)
with h5py.File('/mnt/user-data/uploads/trackB/s007_ADF.hdf5', 'r') as f:
    d = f['Experiments/__unnamed__/data'][...].astype(float); PIX = f['Experiments/__unnamed__/axis-0'].attrs['scale'] * 10
wd = colwidth(d, PIX, 1.5); print(f'data Sr-column sigma {wd:.3f} Å')
tem = tk.connect(); prof = {**json.load(open('/home/claude/work/mystery-A.profile.json')), 'magCal': 1, 'scanAspect': 1, 'scanShear': 0}
rng = np.random.default_rng(0); curve = []
for ss in [0.3, 0.5, 0.7, 0.9, 1.1, 1.4]:
    tem.set_profile({**prof, 'sourceSize': ss})
    tem.set(mode='stem', specimen='sto', kV=200, fov_nm=2.8, convergence_mrad=20.4, detector='haadf', corrector=True)
    ws = []
    for _ in range(3):
        im = np.asarray(tem.acquire().arrays['image'], float); px = 28 / im.shape[0]
        ws.append(colwidth(rng.poisson(np.clip(im, 0, None) / im.mean() * 400).astype(float), px, 1.5 * PIX / px))
    curve.append((ss, np.mean(ws), np.std(ws))); print(f'sourceSize {ss:.1f} Å -> sigma {np.mean(ws):.3f} ± {np.std(ws):.3f} Å')
c = np.array(curve); est = float(np.interp(wd, c[:, 1], c[:, 0])); slope = np.gradient(c[:, 1], c[:, 0])
print(f'sourceSize estimate {est:.2f} Å; d(sigma)/d(size) ≈ {np.interp(est, c[:,0], slope):.3f}')
json.dump(dict(data_sigma_A=wd, curve=c.tolist(), sourceSize=est), open('sourcesize.json', 'w'), indent=1)
