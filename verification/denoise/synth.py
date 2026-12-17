"""Synthetic STEM ADF images with known truth, built like the real NTNU data: multislice SrTiO3 [110] (25 nm,
68-200 mrad), source 0.99 A FWHM, 0.1244 A pixels, 913 x 811, a known fast-scan distortion (strain wave of
amplitude A and period L along x), Poisson noise at a set dose."""
import numpy as np
from scipy import ndimage
PIX = 0.12443924564929287; H, W = 913, 811
z = np.load('/home/claude/msl/sto110_25nm.npz'); rings = z['rings'][..., 0] if z['rings'].ndim == 4 else z['rings']
cell = rings[:, :, 68 // 5:200 // 5].sum(-1); UNIT = z['unit']; FINE = 0.02
nx, ny = cell.shape; Fx, Fy = int(round(UNIT[0] / FINE)), int(round(UNIT[1] / FINE))
F = np.fft.fft2(cell); G = np.zeros((Fx, Fy), complex)
for i, a in enumerate((np.fft.fftfreq(nx) * nx).astype(int)):
    for j, b in enumerate((np.fft.fftfreq(ny) * ny).astype(int)): G[a % Fx, b % Fy] += F[i, j]
FINEIMG = np.clip(np.real(np.fft.ifft2(G)) * Fx * Fy / (nx * ny), 0, None)
SR = np.array([[0.0, 0.0], [UNIT[0] / 2, 0.0]])   # Sr(+O) columns in the cell, Angstrom (x along [1-10], y along [001])
def u_of(x, A, L): return A * L / (2 * np.pi) * np.sin(2 * np.pi * x / L)       # px; strain exx = A cos(2 pi x / L)
def make(A=0.01, L=600.0, dose=300.0, src=0.99, seed=0):
    y, x = np.mgrid[:H, :W].astype(float); X = (x + u_of(x, A, L)) * PIX; Y = y * PIX
    im = ndimage.map_coordinates(FINEIMG, [(X / FINE) % Fx, (Y / FINE) % Fy], order=1, mode='wrap')
    im = ndimage.gaussian_filter(im, src / 2.355 / PIX); clean = im / im.mean() * dose
    noisy = np.random.default_rng(seed).poisson(clean).astype(float)
    # truth: Sr column positions in pixels (invert x + u(x) = X/PIX by Newton)
    pts = []
    for i in range(int(W * PIX / UNIT[0]) + 2):
        for j in range(int(H * PIX / UNIT[1]) + 2):
            for s in SR:
                Xs = (i * UNIT[0] + s[0]) / PIX; Ys = (j * UNIT[1] + s[1]) / PIX; xp = Xs
                for _ in range(20): xp -= (xp + u_of(xp, A, L) - Xs) / (1 + A * np.cos(2 * np.pi * xp / L))
                if 8 < xp < W - 8 and 8 < Ys < H - 8: pts.append((xp, Ys, Xs))
    return noisy, clean, np.array(pts)
