"""Challenge 1 Track B: TEM-view profile fit to real STEM data (NTNU, Zenodo 3476745, s007_ADF/ABF.hdf5,
JEOL ARM200CF probe-corrected, 200 kV, 20.4 mrad), and the discrepancies the twin cannot reproduce."""
import h5py, json, sys, numpy as np
from scipy import ndimage, stats
from scipy.optimize import least_squares
DATA = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/trackB/'
A_STO = 3.905
DET = sys.argv[2] if len(sys.argv) > 2 else 'ADF'
I = {}
for n in ['ADF', 'ABF']:
    with h5py.File(DATA + f's007_{n}.hdf5', 'r') as f:
        I[n] = f['Experiments/__unnamed__/data'][...].astype(float)
        PIX = f['Experiments/__unnamed__/axis-0'].attrs['scale'] * 10   # file is in nm -> Å/px
d = (I['ABF'].max() - I['ABF']) if DET == 'ABF' else I['ADF']; H, W = d.shape
print(f'ADF {d.shape}, nominal pixel {PIX:.5f} Å')

def refine(sub, k0):
    h, w = sub.shape; y, x = np.mgrid[:h, :w]; s = (sub - sub.mean()) * np.outer(np.hanning(h), np.hanning(w))
    amp = lambda k: abs((s * np.exp(-2j * np.pi * (k[0] * x + k[1] * y))).sum())
    k = np.array(k0, float); st = 3e-4
    while st > 2e-7:
        best, ba = k, amp(k)
        for dk in ((st, 0), (-st, 0), (0, st), (0, -st)):
            a = amp(k + np.array(dk))
            if a > ba: best, ba = k + np.array(dk), a
        if best is k: st /= 2
        k = best
    return k
G1 = refine(d, (np.cos(np.radians(-119.54)) * 0.0319, np.sin(np.radians(-119.54)) * 0.0319))  # (001) planes
G2 = refine(d, (np.cos(np.radians(-30.09)) * 0.0450, np.sin(np.radians(-30.09)) * 0.0450))    # (1-10) planes
print(f'Fourier: d001 {PIX/np.hypot(*G1):.4f} Å, d1-10 {PIX/np.hypot(*G2):.4f} Å')

# ---- atomic columns (2D Gaussian fits)
s = ndimage.gaussian_filter(d, 1.5); mx = ndimage.maximum_filter(s, size=13)
yy, xx = np.mgrid[-5:6, -5:6].astype(float); cols = []
for y, x in zip(*np.nonzero(s == mx)):
    if not (6 <= x < W - 6 and 6 <= y < H - 6): continue
    win = d[y - 5:y + 6, x - 5:x + 6]
    g = lambda p: (p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - win).ravel()
    r = least_squares(g, [np.ptp(win), 0, 0, 2.5, win.min()], bounds=([0, -3, -3, 0.8, -np.inf], [np.inf, 3, 3, 8, np.inf]))
    cols.append((x + r.x[1], y + r.x[2], r.x[0], r.x[3]))
C = np.array(cols); F = C[:, :2] @ np.array([G1, G2]).T; fr = F - np.floor(F)
wrap = lambda v: (v + 0.5) % 1 - 0.5
res = {}
for name, c0 in [('A', 0.44), ('B', 0.94)]:
    m = (np.abs(wrap(fr[:, 0] - c0)) < 0.12) & (np.abs(wrap(fr[:, 1] - 0.19)) < 0.12)
    idx = np.nonzero(m)[0]; N = np.round(F[idx] - [c0, 0.19])
    for _ in range(3):
        X = np.column_stack([np.ones(len(idx)), N])
        cx, *_ = np.linalg.lstsq(X, C[idx, 0], rcond=None); cy, *_ = np.linalg.lstsq(X, C[idx, 1], rcond=None)
        Rr = np.column_stack([C[idx, 0] - X @ cx, C[idx, 1] - X @ cy]); ok = np.hypot(*Rr.T) < 2.5
        idx, N = idx[ok], N[ok]
    X = np.column_stack([np.ones(len(idx)), N])
    cx, *_ = np.linalg.lstsq(X, C[idx, 0], rcond=None); cy, *_ = np.linalg.lstsq(X, C[idx, 1], rcond=None)
    Rr = np.column_stack([C[idx, 0] - X @ cx, C[idx, 1] - X @ cy])
    res[name] = dict(P=C[idx, :2], N=N, R=Rr, amp=C[idx, 2], w=C[idx, 3], cx=cx, cy=cy)
    print(f'sublattice {name}: {len(idx)} columns, median amp {np.median(C[idx,2]):.3g}, sigma {np.median(C[idx,3]):.3f} px, rms residual {np.sqrt((Rr**2).mean()):.3f} px')
SR = max(res, key=lambda k: np.median(res[k]['amp'])); print('Sr sublattice (brighter):', SR)

# ---- global TEM-view scan calibration (js/sim.js scanDistort: pixel (x,y) shows (x + y tanγ, a·y)·pix·magCal)
def solve(u, v):
    def eq(p):
        t, asp = p; Qu = np.array([u[0] + t * u[1], asp * u[1]]); Qv = np.array([v[0] + t * v[1], asp * v[1]])
        return [Qu @ Qv / (np.hypot(*Qu) * np.hypot(*Qv)), np.hypot(*Qu) / np.hypot(*Qv) - np.sqrt(2)]
    t, asp = least_squares(eq, [0.0, 1.0]).x
    Qu = np.array([u[0] + t * u[1], asp * u[1]]); Qv = np.array([v[0] + t * v[1], asp * v[1]])
    return A_STO / ((np.hypot(*Qu) + np.hypot(*Qv) * np.sqrt(2)) / 2 * PIX), asp, np.degrees(np.arctan(t))
glob = {}
for k in 'AB':
    S = res[k]; X = np.column_stack([np.ones(len(S['P'])), S['N']])
    rr = np.concatenate([S['R'][:, 0], S['R'][:, 1]]); cov = np.linalg.inv(X.T @ X) * (rr ** 2).sum() / (2 * len(S['P']) - 6)
    sd = np.sqrt(np.diag(cov))[1:]; u = np.array([S['cx'][1], S['cy'][1]]); v = np.array([S['cx'][2], S['cy'][2]])
    rng = np.random.default_rng(1); mc = np.array([solve(u + rng.normal(0, sd[0], 2), v + rng.normal(0, sd[1], 2)) for _ in range(300)])
    glob[k] = (np.array(solve(u, v)), mc.std(0))
    print(f'  {k}: magCal {glob[k][0][0]:.4f}  scanAspect {glob[k][0][1]:.4f}  scanShear {glob[k][0][2]:.3f}°  (stat ± {mc.std(0)[0]:.4f}, {mc.std(0)[1]:.4f}, {mc.std(0)[2]:.3f})')
b = np.array([glob[k][0] for k in 'AB']); e = np.array([glob[k][1] for k in 'AB']); w_ = 1 / e ** 2
comb = (b * w_).sum(0) / w_.sum(0); stat = 1 / np.sqrt(w_.sum(0)); sysA = np.abs(b[0] - b[1]) / 2

# ---- local strain maps from the Sr sublattice: image frame vs crystal frame
S = res[SR]; P, N = S['P'], S['N']
def aff(idx):
    X = np.column_stack([np.ones(len(idx)), N[idx]])
    cx, *_ = np.linalg.lstsq(X, P[idx, 0], rcond=None); cy, *_ = np.linalg.lstsq(X, P[idx, 1], rcond=None)
    return np.array([[cx[1], cx[2]], [cy[1], cy[2]]])
M0 = aff(np.arange(len(P))); uh = M0[:, 0] / np.hypot(*M0[:, 0]); vh = M0[:, 1] / np.hypot(*M0[:, 1])
def strain(M):
    D = M @ np.linalg.inv(M0) - np.eye(2); e = (D + D.T) / 2
    return np.array([e[0, 0], e[1, 1], e[0, 1], uh @ e @ uh, vh @ e @ vh])
rng = np.random.default_rng(2)
def slab(lo, hi, ax):
    idx = np.nonzero((P[:, ax] >= lo) & (P[:, ax] < hi))[0]
    return strain(aff(idx)), np.std([strain(aff(rng.choice(idx, len(idx)))) for _ in range(300)], 0), len(idx)
SX = [(x + 50, *slab(x, x + 100, 0)) for x in range(0, W - 60, 100)]
SY = [(y + 50, *slab(y, y + 100, 1)) for y in range(0, H - 60, 100)]
print('x-slabs (fast scan): centre, exx, eyy, exy, e[001], e[1-10] (%) ± err of exx')
for c, e_, s_, n in SX: print(f'  {c:4d} ' + ' '.join(f'{100*v:6.2f}' for v in e_) + f'  ±{100*s_[0]:.2f}  n={n}')
print('y-slabs (slow scan): centre, exx, eyy, exy, e[001], e[1-10] (%) ± err of eyy')
for c, e_, s_, n in SY: print(f'  {c:4d} ' + ' '.join(f'{100*v:6.2f}' for v in e_) + f'  ±{100*s_[1]:.2f}  n={n}')
ex = np.array([s[1][0] for s in SX]); exe = np.array([s[2][0] for s in SX]); eyx = np.array([s[1][1] for s in SX])
ey = np.array([s[1][1] for s in SY]); eye = np.array([s[2][1] for s in SY]); exy_ = np.array([s[1][0] for s in SY])
chi = lambda v, e: ((v - np.average(v, weights=1 / e**2)) ** 2 / e ** 2).sum()
cx2, cy2 = chi(ex, exe), chi(ey, eye)
print(f'exx constant along x? chi2 {cx2:.0f}/{len(ex)-1} dof, p={stats.chi2.sf(cx2,len(ex)-1):.1e};  rms eyy in the same slabs {100*np.sqrt((eyx**2).mean()):.2f}%')
print(f'eyy constant along y? chi2 {cy2:.0f}/{len(ey)-1} dof, p={stats.chi2.sf(cy2,len(ey)-1):.1e};  rms exx in the same slabs {100*np.sqrt((exy_**2).mean()):.2f}%')

# ---- line-to-line (scan) jitter: per scan-row mean x residual vs per-row noise expectation
R = S['R']; yb = np.round(P[:, 1]).astype(int)
def binned(v, key, width):
    kb = np.floor(key / width).astype(int); ks = [k for k in np.unique(kb) if (kb == k).sum() >= 5]
    mean = np.array([v[kb == k].mean() for k in ks]); within = np.sqrt(np.mean([v[kb == k].var(ddof=1) for k in ks])); n = np.mean([(kb == k).sum() for k in ks])
    return mean.std(), within / np.sqrt(n)
jx = binned(R[:, 0] - ndimage.gaussian_filter1d(R[:, 0], 1), P[:, 1], 6)  # crude: per 6-row band
print(f'row-band mean x-shift sd {jx[0]:.3f} px vs noise expectation {jx[1]:.3f} px')

# ---- intensity noise between scan lines (row means vs column means after background removal)
def rowcol(img, sig):
    bg = ndimage.gaussian_filter(img, sig); z = (img - bg) / bg; rm, cm = z.mean(1), z.mean(0)
    hf = lambda a: a - ndimage.uniform_filter1d(a, 9)
    return hf(rm).std(), hf(cm).std()
r_adf = rowcol(d, 40); print(f'ADF row-mean / column-mean HF noise: {r_adf[0]:.4f} / {r_adf[1]:.4f} (ratio {r_adf[0]/r_adf[1]:.2f})')

json.dump(dict(PIX=PIX, comb=comb.tolist(), stat=stat.tolist(), sys_sublattice=sysA.tolist(), glob={k: [glob[k][0].tolist(), glob[k][1].tolist()] for k in glob},
               SX=[[c, e_.tolist(), s_.tolist(), n] for c, e_, s_, n in SX], SY=[[c, e_.tolist(), s_.tolist(), n] for c, e_, s_, n in SY],
               chi_x=[cx2, len(ex) - 1], chi_y=[cy2, len(ey) - 1], jitter=jx, rowcol=r_adf,
               sigma_px={k: float(np.median(res[k]['w'])) for k in res}, n_cols={k: len(res[k]['P']) for k in res}, SR=SR),
          open(f'trackb_results_{DET}.json', 'w'), indent=1)
np.savez(f'trackb_cols_{DET}.npz', **{f'{k}_{q}': res[k][q] for k in res for q in ('P', 'R', 'amp', 'w')})
print('combined profile: magCal %.4f ± %.4f(stat) ± %.4f(sublattice); scanAspect %.4f ± %.4f ± %.4f; scanShear %.3f ± %.3f ± %.3f deg' % (comb[0], stat[0], sysA[0], comb[1], stat[1], sysA[1], comb[2], stat[2], sysA[2]))
