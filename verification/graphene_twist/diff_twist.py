"""Twist angle from selected-area diffraction of the bilayer: each of the six {100} spots is a pair (one per
layer) split by theta; fit two 2D Gaussians to every pair and average their angular separation."""
import sys, json, time, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, '.'); sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit')
import temview_kit as tk, build
G = 2 / (np.sqrt(3) * 2.46)
def pair_fit(p, kpx, c0):
    out = []
    H, W = p.shape; cx = cy = (W - 1) / 2
    for j in range(6):
        phi = np.radians(c0 + 60 * j); x0, y0 = cx + G / kpx * np.cos(phi), cy + G / kpx * np.sin(phi)
        R = 7; ix, iy = int(round(x0)), int(round(y0)); w = p[iy - R:iy + R + 1, ix - R:ix + R + 1]; yy, xx = np.mgrid[-R:R + 1, -R:R + 1] + np.array([iy, ix])[:, None, None]
        def model(q):
            a1, a2, th, ph0, sg, b = q
            r = G / kpx; f = 0
            for a, ang in ((a1, ph0 - th / 2), (a2, ph0 + th / 2)):
                px, py = cx + r * np.cos(ang), cy + r * np.sin(ang); f = f + a * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * sg ** 2))
            return f + b
        best = None
        for th0 in (0.005, 0.015, 0.03):
            q = least_squares(lambda q: (model(q) - w).ravel(), [w.max(), w.max(), th0, phi, 1.0, np.median(w)], bounds=([0, 0, 0, phi - 0.1, 0.3, -np.inf], [np.inf, np.inf, 0.2, phi + 0.1, 4, np.inf]))
            if best is None or q.cost < best.cost: best = q
        out.append(np.degrees(best.x[2]))
    return np.array(out)
if __name__ == '__main__':
    tem = tk.connect(); R = float(sys.argv[1]); res = []
    for theta in [float(t) for t in sys.argv[2:]]:
        txt, nat = build.tbg_xyz(theta, R); tem.load_xyz(txt)
        tem.set(mode='diff', specimen='xyz', kV=80, camera_length_mm=1000)
        a = tem.acquire(); p = np.asarray(a.arrays['pattern'], float); kpx = a.meta['calibration']['k_per_px_invA']
        # the pair centre direction: layer 1 at 0 deg, layer 2 at theta -> centre theta/2 (unknown in practice: search)
        y, x = np.indices(p.shape) - 127.5; ang = np.degrees(np.arctan2(y, x)); k = np.hypot(x, y) * kpx
        ring = (np.abs(k - G) < 0.02); c0 = np.degrees(np.angle(np.sum(p[ring] * np.exp(6j * np.radians(ang[ring]))))) / 6
        vals = []
        for dose in (None, 1000, 200):
            q = p if dose is None else np.random.default_rng(int(theta * 1000)).poisson(np.clip(p, 0, None) / p.mean() * dose).astype(float)
            t = pair_fit(q, kpx, c0); vals.append((dose, float(np.mean(t)), float(np.std(t) / np.sqrt(6))))
        res.append(dict(theta=theta, atoms=nat, kpx=kpx, fits=vals))
        print(f'true {theta:5.2f} deg ({nat} atoms): ' + '  '.join(f'{"noise-free" if d is None else f"dose {d}"} {m:.3f} ± {e:.3f}' for d, m, e in vals), flush=True)
    json.dump(res, open(f'diff_twist_R{int(R)}.json', 'w'), indent=1)
