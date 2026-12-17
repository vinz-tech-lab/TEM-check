"""Benchmark of noise filters on synthetic STEM with known truth (dose 280 counts/px, like the NTNU ADF image).
For each filter: column-position error, column-width bias (what sourceSize is read from), and the fast-scan strain
profile it recovers (exx per 100-px slab vs the true strain wave, amplitude 1 %)."""
import sys, json, numpy as np
from scipy import ndimage, signal
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle, denoise_wavelet, estimate_sigma
import bm3d
sys.path.insert(0, '.'); import synth, measure
A, L, DOSE = 0.01, 600.0, 280
def ans(x): return 2 * np.sqrt(np.clip(x, 0, None) + 3 / 8)            # Anscombe: Poisson -> unit-variance Gaussian
def ians(y): return np.clip((y / 2) ** 2 - 3 / 8 + 0.25 * np.sqrt(1.5) / y - 11 / 8 / y ** 2 + 5 / 8 * np.sqrt(1.5) / y ** 3, 0, None)  # exact unbiased inverse (Makitalo & Foi)
def bandlimit(img, kmax=1.75):
    H, W = img.shape; ky = np.fft.fftfreq(H)[:, None] / synth.PIX; kx = np.fft.fftfreq(W)[None, :] / synth.PIX; k = np.hypot(kx, ky)
    m = 1 / (1 + (k / kmax) ** 16)                                       # Butterworth at the probe's transfer limit 2*alpha/lambda
    return np.real(np.fft.ifft2(np.fft.fft2(img) * m))
def bragg(img, rad=3):
    F = np.fft.fft2(img); P = np.abs(F); Pl = ndimage.maximum_filter(np.fft.fftshift(P), 9)
    S = np.fft.fftshift(P); pk = (S == Pl) & (S > 50 * np.median(S)); mask = ndimage.binary_dilation(pk, iterations=rad)
    return np.real(np.fft.ifft2(F * np.fft.ifftshift(mask)))
FILTERS = {
    'none': lambda x: x,
    'Gaussian 1 px': lambda x: ndimage.gaussian_filter(x, 1.0),
    'Wiener 5x5': lambda x: signal.wiener(x, 5),
    'band-limit 1.75/A (probe cutoff)': bandlimit,
    'wavelet BayesShrink (Anscombe)': lambda x: ians(denoise_wavelet(ans(x), method='BayesShrink', mode='soft', rescale_sigma=True)),
    'total variation (Anscombe)': lambda x: ians(denoise_tv_chambolle(ans(x), weight=0.4)),
    'non-local means (Anscombe)': lambda x: ians(denoise_nl_means(ans(x), h=0.8, sigma=1.0, patch_size=5, patch_distance=8, fast_mode=True)),
    'BM3D (Anscombe)': lambda x: ians(bm3d.bm3d(ans(x), sigma_psd=1.0)),
    'Bragg (periodic) mask': bragg,
}
_, clean, T = synth.make(A, L, DOSE, seed=0)
Pc = measure.fit_columns(clean, T); sig_clean = np.nanmedian(Pc[:, 2]); off = np.nanmean(Pc[:, :2] - T[:, :2], 0); print('noise-free fit floor: position rms %.3f px' % np.sqrt(np.nanmean(((Pc[:, :2] - T[:, :2] - off) ** 2).sum(1))))
xs = measure.slab_exx(Pc, T)[:, 0]; true_slab = measure.slab_exx(Pc, T)[:, 1]; print('true (noise-free) slab strain %:', np.round(100 * true_slab, 2))
res = {}
for name, f in FILTERS.items():
    pos, sig, sl = [], [], []
    for seed in range(3):
        noisy, _, _ = synth.make(A, L, DOSE, seed=seed + 1)
        P = measure.fit_columns(f(noisy), T)
        e = P[:, :2] - T[:, :2] - off; pos.append(np.sqrt(np.nanmean((e ** 2).sum(1)))); sig.append(np.nanmedian(P[:, 2]))
        sl.append(measure.slab_exx(P, T)[:, 1])
    sl = np.array(sl); err = sl - true_slab
    amp = np.mean([np.polyfit(np.cos(2 * np.pi * xs / L), s, 1)[0] for s in sl])
    res[name] = dict(pos_rms_px=float(np.mean(pos)), sigma_bias_px=float(np.mean(sig) - sig_clean), sigma_bias_A=float((np.mean(sig) - sig_clean) * synth.PIX),
                     slab_err_rms_pct=float(100 * np.sqrt((err ** 2).mean())), strain_amp_pct=float(100 * amp))
    r = res[name]; print(f"{name:34s} position rms {r['pos_rms_px']:.3f} px | width bias {r['sigma_bias_A']:+.3f} A | slab-strain error {r['slab_err_rms_pct']:.3f} % | strain amplitude {r['strain_amp_pct']:.2f} % (true 1.00)", flush=True)
json.dump(dict(dose=DOSE, sigma_clean_px=float(sig_clean), results=res), open('bench.json', 'w'), indent=1)
