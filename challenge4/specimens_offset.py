"""Defocus offset of CTF fits by specimen: noise-free TEM images, 200 kV, Cs 1.2 mm, no astigmatism, 20 nm field."""
import sys, numpy as np
from common import tk
sys.path.insert(0, ".."); sys.path.insert(0, "."); import ctffit as C   # ctffit.py from Challenge 3, in the notebooks folder
tem = tk.connect()
DFS = (-40, -60, -90, -120, -140)
for spec in ("au", "si", "sto", "gr", "mof", "bio", "lib", "hesi", "cspb", "mapb"):
    try:
        tem.fresh_specimen()
        tem.set(mode="tem", specimen=spec, kV=200, corrector=False, fov_nm=20); tem.aberrations(A1=(0.0, 0.0))
        e1, e2, e3, con = [], [], [], []
        for df in DFS:
            tem.set(defocus_nm=float(df)); im = np.asarray(tem.acquire().arrays["image"], float); im = im / im.mean(); con.append(im.std())
            r = tem.fit_ctf_image(im.astype(np.float32), 200 / 224, 200, 1.2); e1.append(r["defocus_nm"] - df)
            e2.append(C.fit(im, 200 / 224, kmax=0.42)["defocus_nm"] - df)          # no Bragg mask: generic
            e3.append(C.fit(im, 200 / 224, kmax=0.30)["defocus_nm"] - df)          # low frequencies only
        f = lambda e: f"{np.median(e):+6.2f} {np.round(e,1)}"
        print(f"{spec:5s} contrast {np.mean(con):.3f} | fit_ctf {f(e1)} | indep k<0.42 {f(e2)} | indep k<0.30 {f(e3)}", flush=True)
    except Exception as ex:
        print(f"{spec:5s} failed: {str(ex)[:120]}", flush=True)
tem.close()
