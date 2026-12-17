"""Independent of TEM-view: does a strong phase object shift the Thon rings? Random amorphous phase screen of rms
phi, exact lens transfer chi = pi*lam*k^2*df + pi/2*Cs*lam^3*k^4 (200 kV, Cs 1.2 mm), intensity |psi|^2, then the same
weak-phase CTF fit. Linear (weak-phase) theory predicts no offset at any phi."""
import sys, numpy as np
sys.path.insert(0, ".."); sys.path.insert(0, "."); import ctffit as C   # ctffit.py from Challenge 3, in the notebooks folder
from scipy import ndimage
lam = C.wavelength_A(200); Cs = 1.2e7; n = 256; c = 224; dx = 200 / 224
k = np.fft.fftfreq(n, dx); KX, KY = np.meshgrid(k, k); K2 = KX ** 2 + KY ** 2
def image(phase, df_nm):
    chi = np.pi * lam * K2 * df_nm * 10 + 0.5 * np.pi * Cs * lam ** 3 * K2 ** 2
    psi = np.fft.ifft2(np.fft.fft2(np.exp(1j * phase)) * np.exp(-1j * chi) * (np.sqrt(K2) < 0.55))
    I = np.abs(psi[:c, :c]) ** 2; return I / I.mean()
rng = np.random.default_rng(0)
screens = [ndimage.gaussian_filter(rng.standard_normal((n, n)), 1.2, mode="wrap") for _ in range(3)]
for rms in (0.02, 0.1, 0.3, 0.6, 1.0, 1.5):
    errs = []
    for s in screens:
        ph = s / s.std() * rms
        for df in (-60, -90, -120, -140):
            errs.append(C.fit(image(ph, df), dx, kmax=0.5)["defocus_nm"] - df)
    e = np.array(errs); good = np.abs(e) < 8
    print(f"phase rms {rms:4.2f} rad: image contrast {image(screens[0]/screens[0].std()*rms,-90).std():.3f}, median defocus error {np.median(e[good]):+.2f} nm ({good.sum()}/{len(e)} fits within 8 nm)")
