"""From the multislice ring stack: ADF image for a detector range, tiled and resampled at the data's 0.12444 Å
pixel, blurred by a Gaussian source of FWHM s (as TEM-view's sourceSize), then the Sr-column sigma measured with
exactly the function used on the real data. The data value (0.541 Å) is read off the resulting curve."""
import sys, json, glob, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/claude/tb'); from sourcesize_fn import colwidth
PIX = 0.12443924564929287; DATA_SIGMA = json.load(open('/home/claude/tb/sourcesize.json'))['data_sigma_A']
def adf(z, lo, hi):
    r = z['rings']; r = r[..., 0] if r.ndim == 4 else r; step = float(z['ring_step_mrad'])
    i0, i1 = int(lo // step), int(hi // step); return r[:, :, i0:i1].sum(-1)   # (nx, ny) over one unit cell
def field(cellimg, unit, size_A=60.0, fine=0.02):
    nx, ny = cellimg.shape; Fx, Fy = int(round(unit[0] / fine)), int(round(unit[1] / fine))
    F = np.fft.fft2(cellimg); G = np.zeros((Fx, Fy), complex)             # Fourier interpolation of the periodic cell
    kx = np.fft.fftfreq(nx) * nx; ky = np.fft.fftfreq(ny) * ny
    for i, a in enumerate(kx.astype(int)):
        for j, b in enumerate(ky.astype(int)): G[a % Fx, b % Fy] += F[i, j]
    fineimg = np.real(np.fft.ifft2(G)) * Fx * Fy / (nx * ny)
    n = int(size_A / PIX); y, x = np.mgrid[:n, :n] * PIX                  # data pixel grid, x along [1-10], y along [001]
    return np.clip(ndimage.map_coordinates(fineimg, [(x / fine) % Fx, (y / fine) % Fy], order=1, mode="wrap").T, 0, None)
def blur(img, fwhm): return ndimage.gaussian_filter(img, fwhm / 2.355 / PIX) if fwhm > 0 else img
rows = []
for f in sorted(glob.glob('sto110_*nm.npz')):
    z = np.load(f); th = f.split('_')[1]
    for lo, hi in [(45, 200), (68, 200), (90, 200)]:
        base = field(adf(z, lo, hi), z['unit'])
        rng = np.random.default_rng(0); curve = []
        for s in [0.0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3]:
            im = blur(base, s); im = rng.poisson(im / im.mean() * 400).astype(float)   # 400 counts/px noise, as the twin calibration
            curve.append((s, colwidth(im, PIX, 1.5)))
        c = np.array(curve); est = float(np.interp(DATA_SIGMA, c[:, 1], c[:, 0])) if c[0, 1] < DATA_SIGMA < c[-1, 1] else float('nan')
        rows.append(dict(thickness=th, det=f'{lo}-{hi}', sigma0=c[0, 1], curve=c.tolist(), sourceSize=est))
        print(f'{th:6s} ADF {lo:3d}-{hi} mrad: sigma(s=0) {c[0,1]:.3f} A; curve ' + ' '.join(f'{a:.1f}:{b:.3f}' for a, b in c) + f'  -> sourceSize {est:.2f} A', flush=True)
json.dump(rows, open('sourcesize_110.json', 'w'), indent=1)
