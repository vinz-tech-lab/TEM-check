"""TEM drift: a 1 s exposure blurs along the drift direction (the twin's motion blur). Lattice contrast of Si [110]
({111} fringes, 3.14 A) right after inserting each holder, and 300 s later, relative to the room-temperature holder."""
import sys, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
def fringe(im, pix):
    n = im.shape[0]; F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    y, x = np.indices(F.shape) - n // 2; k = np.hypot(x, y) / (n * pix); return F[np.abs(k - 1 / 3.135) < 0.02].sum() / F[(k > 0.05) & (k < 0.6)].sum()
ref = None
for hold in ('room', 'ln2', 'lhe', 'heat'):
    tem = tk.connect(); tem.set(mode='tem', specimen='si', kV=200, fov_nm=6, defocus_nm=-10, corrector=True, holder=hold); r = []
    for t in (0, 300):
        if t: tem.step(int(t / 0.05))
        im = np.asarray(tem.acquire().arrays['image'], float); r.append(fringe(im, 60 / im.shape[0]))
    if ref is None: ref = r[0]
    print(f'{hold:5s}: {{111}} fringe power right after insertion {r[0]/ref:.2f}, after 300 s {r[1]/ref:.2f} (room = 1)', flush=True); tem.close()
