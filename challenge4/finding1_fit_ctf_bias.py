"""Finding 1: TEM-view's CTF fitter (tem.fit_ctf_image / analyze('fit_ctf')) reads defocus ~1.2 nm too far
underfocus, and slips by whole Thon rings near focus. Noise-free gold-on-carbon images, 200 kV, Cs 1.2 mm."""
import numpy as np
from common import tk, tem_image
tem = tk.connect()
rng = np.random.default_rng(1)
rows = []
for df in (-140, -120, -100, -80, -65.8, -50, -40, -30, -25, -20):
    for a1 in (0.0, 10.0):
        ang = float(rng.uniform(0, 180))
        r = tem.fit_ctf_image(tem_image(tem, df, a1, ang).astype(np.float32), 200 / 224, 200, 1.2)
        rows.append((df, a1, r["defocus_nm"], r["astigmatism_nm"], r["score"]))
        print(f"set {df:7.1f} nm, A1 {a1:4.1f} nm -> fit {r['defocus_nm']:7.1f} nm, A1 {r['astigmatism_nm']:5.1f} nm, fit score {r['score']:.2f}")
e = np.array([r[2] - r[0] for r in rows]); ok = np.abs(e) < 5
print(f"\nmedian defocus error of the good fits: {np.median(e[ok]):+.2f} nm;  fits off by > 10 nm: {np.sum(np.abs(e) > 10)} of {len(e)}")
tem.close()
