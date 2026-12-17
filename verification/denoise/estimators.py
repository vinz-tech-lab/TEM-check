"""Column-position estimators compared on the same synthetic images (clean and at the data's dose): the systematic
error on clean images shows the estimator's own bias; the noisy rms shows bias + noise."""
import sys, numpy as np
from scipy.optimize import least_squares
from scipy import ndimage
sys.path.insert(0, '.'); import synth, measure
def gauss_fit(img, T, R):
    YY, XX = np.mgrid[-R:R + 1, -R:R + 1].astype(float); out = []
    for x0, y0 in T[:, :2]:
        ix, iy = int(round(x0)), int(round(y0)); w = img[iy - R:iy + R + 1, ix - R:ix + R + 1]
        f = lambda p: (p[0] * np.exp(-((XX - p[1]) ** 2 + (YY - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - w).ravel()
        q = least_squares(f, [np.ptp(w), x0 - ix, y0 - iy, 3.5, w.min()], bounds=([0, -3, -3, 1, -np.inf], [np.inf, 3, 3, 9, np.inf])).x
        out.append((ix + q[1], iy + q[2]))
    return np.array(out)
def template_fit(img, T, R=7, it=2, up=10):
    """mean column template from the image itself (columns aligned on the current estimates), then each column is
    located by the peak of its upsampled cross-correlation with the template; iterated"""
    P = gauss_fit(img, T, 5); YY, XX = np.mgrid[-R:R + 1, -R:R + 1].astype(float)
    for _ in range(it):
        stack = [ndimage.shift(img[int(round(y)) - R - 2:int(round(y)) + R + 3, int(round(x)) - R - 2:int(round(x)) + R + 3], (round(y) - y, round(x) - x), order=3)[2:-2, 2:-2] for x, y in P]
        tpl = np.mean(stack, 0); tpl -= tpl.mean(); new = []
        for (x, y), s in zip(P, stack):
            best = (-np.inf, 0, 0)
            for dy in np.arange(-1, 1.01, 1 / up * 2):
                for dx in np.arange(-1, 1.01, 1 / up * 2):
                    c = (ndimage.shift(tpl, (dy, dx), order=3) * (s - s.mean())).sum()
                    if c > best[0]: best = (c, dx, dy)
            new.append((x + best[1], y + best[2]))
        P = np.array(new)
    return P
for lab, img_fn in [('clean', lambda n, c: c), ('dose 280', lambda n, c: n)]:
    noisy, clean, T = synth.make(0.01, 600, 280, seed=2); img = img_fn(noisy, clean)
    for name, est in [('Gaussian, 11x11 window', lambda: gauss_fit(img, T, 5)), ('Gaussian, 7x7 window', lambda: gauss_fit(img, T, 3)), ('self-template cross-correlation', lambda: template_fit(img, T))]:
        P = est(); e = P - T[:, :2]; e -= np.nanmean(e, 0)
        sl = measure.slab_exx(np.column_stack([P, np.zeros(len(P))]), T)
        print(f'{lab:9s} {name:32s} position rms {np.sqrt(np.nanmean((e**2).sum(1))):.3f} px   slab exx (%) {np.round(100*sl[:,1],2)}', flush=True)
