import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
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
