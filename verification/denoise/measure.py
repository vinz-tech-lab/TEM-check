"""Column positions and widths (2D Gaussian fits at each truth-site neighbourhood) and slab strain exx(x)."""
import numpy as np
from scipy.optimize import least_squares
R = 5; YY, XX = np.mgrid[-R:R + 1, -R:R + 1].astype(float)
def fit_columns(img, truth):
    out = []
    for x0, y0 in truth[:, :2]:
        ix, iy = int(round(x0)), int(round(y0)); w = img[iy - R:iy + R + 1, ix - R:ix + R + 1]
        if w.shape != (2 * R + 1, 2 * R + 1): out.append((np.nan,) * 3); continue
        f = lambda p: (p[0] * np.exp(-((XX - p[1]) ** 2 + (YY - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - w).ravel()
        q = least_squares(f, [np.ptp(w), x0 - ix, y0 - iy, 3.5, w.min()], bounds=([0, -3, -3, 1, -np.inf], [np.inf, 3, 3, 9, np.inf])).x
        out.append((ix + q[1], iy + q[2], q[3]))
    return np.array(out)
def slab_exx(P, truth, W=811, width=100):
    """local exx per 100-px slab: d(specimen lattice X)/d(measured pixel x), relative to the whole image -
    as on real data, where the lattice is the ruler (truth[:, 2] = the column's undistorted lattice x, px)"""
    ok = np.isfinite(P[:, 0]); g = np.polyfit(P[ok, 0], truth[ok, 2], 1)[0]; out = []
    for x0 in range(0, W - 60, width):
        m = ok & (P[:, 0] >= x0) & (P[:, 0] < x0 + width)
        out.append((x0 + width / 2, np.polyfit(P[m, 0], truth[m, 2], 1)[0] / g - 1))
    return np.array(out)
