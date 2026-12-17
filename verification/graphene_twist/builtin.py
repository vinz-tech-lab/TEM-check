"""Built-in graphene: does the twisted-bilayer region give the right moire? Expected for 5.00 deg:
period a/(2 sin(theta/2)) = 2.46/(2 sin 2.5 deg) = 28.19 A; second hexagon of spots rotated by 5.00 deg."""
import sys, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect()
def peaks(F, kpx, kmin, kmax, n=12):
    H, W = F.shape; y, x = np.indices(F.shape); k = np.hypot(x - W // 2, y - H // 2) * kpx
    G = np.where((k > kmin) & (k < kmax), ndimage.gaussian_filter(F, 1), 0); out = []
    for _ in range(n):
        j = np.unravel_index(np.argmax(G), G.shape); out.append(((j[1] - W // 2) * kpx, (j[0] - H // 2) * kpx, G[j])); G[max(0, j[0] - 4):j[0] + 5, max(0, j[1] - 4):j[1] + 5] = 0
    return np.array(out)
# diffraction of the whole flake: angle between the two hexagons of {100} spots
tem.set(mode='diff', specimen='gr', kV=80, camera_length_mm=2000)
a = tem.acquire(); p = np.asarray(a.arrays['pattern'], float); kpx = a.meta['calibration']['k_per_px_invA']
pk = peaks(p, kpx, 0.40, 0.55, 12); ang = np.degrees(np.arctan2(pk[:, 1], pk[:, 0])) % 60; k = np.hypot(pk[:, 0], pk[:, 1])
print('diffraction {100} spots: |g| %.4f 1/A (expected %.4f); azimuths mod 60:' % (k.mean(), 2 / (np.sqrt(3) * 2.46)), np.round(np.sort(ang), 2))
# STEM HAADF over the bilayer region: moire period from the image FFT
tem.set(mode='stem', specimen='gr', kV=80, fov_nm=8, convergence_mrad=25, detector='haadf', corrector=True)
tem.move(dx_nm=4.0, dy_nm=0)
im = np.asarray(tem.acquire().arrays['image'], float); n = im.shape[0]; pix = 80 / n
F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
pm = peaks(F, 1 / (n * pix), 0.02, 0.08, 6); km = np.hypot(pm[:, 0], pm[:, 1])
print('image moire peaks |k| (1/A):', np.round(km, 4), '-> period %.2f A (expected 28.19)' % (1 / np.median(km)), ' pixel %.3f A' % pix)
np.save('builtin_stem.npy', im)
