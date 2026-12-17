"""Is there a period-doubled (superlattice) structure in the NTNU image, and where?
1) Fourier: intensity at half-order positions of the pseudocubic [110] reciprocal lattice (g001/2, g1-10/2, their
   sums) relative to the local background, in windows across the image (ADF and ABF).
2) Real space: does the Sr-column displacement field alternate in sign between neighbours (antiphase), as an
   A-site modulation would? Fourier component of the residual displacements at half-integer lattice wavevectors."""
import json, numpy as np, h5py
from scipy import ndimage
PIX = 0.12443924564929287
I = {n: h5py.File(f'/mnt/user-data/uploads/trackB/s007_{n}.hdf5', 'r')['Experiments/__unnamed__/data'][...].astype(float) for n in ('ADF', 'ABF')}
# global reciprocal vectors (1/px) from the Track B fit: g1 = (001)pc, g2 = (1-10)pc
g1 = np.array([np.cos(np.radians(-119.54)), np.sin(np.radians(-119.54))]) * PIX / 3.9010
g2 = np.array([np.cos(np.radians(-30.09)), np.sin(np.radians(-30.09))]) * PIX / 2.7644
FUND = {'g001': g1, 'g1-10': g2, 'g001+g1-10': g1 + g2}
HALF = {'½g001': g1 / 2, '½g1-10': g2 / 2, '½(g001+g1-10)': (g1 + g2) / 2, '½(g001-g1-10)': (g1 - g2) / 2, 'g001+½g1-10': g1 + g2 / 2, '½g001+g1-10': g1 / 2 + g2}
def amp(sub, k):
    h, w = sub.shape; y, x = np.mgrid[:h, :w]; s = (sub - sub.mean()) * np.outer(np.hanning(h), np.hanning(w))
    return abs((s * np.exp(-2j * np.pi * (k[0] * x + k[1] * y))).sum())
def rel(sub, k):
    """amplitude at k over the median amplitude at 16 nearby random k (background), so ~1 = nothing there"""
    rng = np.random.default_rng(int(1e6 * abs(k[0]) + 1e3 * abs(k[1])))
    bg = [amp(sub, k + rng.uniform(-0.012, 0.012, 2)) for _ in range(16)]
    return amp(sub, k) / np.median(bg)
B = 160; out = {}
for det, img in I.items():
    H, W = img.shape; rows = []
    for y0 in range(0, H - B + 1, 150):
        for x0 in range(0, W - B + 1, 130):
            sub = img[y0:y0 + B, x0:x0 + B]
            rows.append(dict(x=x0 + B / 2, y=y0 + B / 2, mean=float(sub.mean()), **{n: float(rel(sub, k)) for n, k in {**FUND, **HALF}.items()}))
    out[det] = rows
    print(f'{det}: windows {len(rows)}; fundamental reflections (median over windows, x background):', {n: round(np.median([r[n] for r in rows]), 1) for n in FUND})
    print(f'      half-order positions: median / max over windows:', {n: (round(np.median([r[n] for r in rows]), 2), round(max(r[n] for r in rows), 2)) for n in HALF})
json.dump(out, open('superlattice_windows.json', 'w'), indent=1)
# 2) antiphase test on the Sr-column displacement residuals
z = np.load('/home/claude/tb/trackb_cols.npz'); P, R = z['B_P'], z['B_R']
X = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1], P[:, 0] ** 2, P[:, 0] * P[:, 1], P[:, 1] ** 2, P[:, 0] ** 3, P[:, 0] ** 4])
Rs = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]
F = P @ np.array([g1, g2]).T     # lattice coordinates (fractional) of each Sr column
def comp(q, v): return abs(np.mean(v * np.exp(2j * np.pi * (F @ q))))
rng = np.random.default_rng(0)
print('\nresidual displacement modulation (pm), observed vs 99th percentile of shuffled columns:')
for q, lab in [((0.5, 0), 'half along [001]'), ((0, 0.5), 'half along [1-10]'), ((0.5, 0.5), 'half along [001]+[1-10]'), ((0.25, 0.25), 'control (quarter)')]:
    for c, cl in ((0, 'dx'), (1, 'dy')):
        obs = comp(np.array(q), Rs[:, c]) * PIX * 100 * 2
        null = [comp(np.array(q), rng.permutation(Rs[:, c])) * PIX * 100 * 2 for _ in range(300)]
        print(f'  {lab:26s} {cl}: {obs:5.2f} pm   (shuffled 99%: {np.percentile(null, 99):.2f} pm){"  <-- significant" if obs > np.percentile(null, 99) else ""}')
