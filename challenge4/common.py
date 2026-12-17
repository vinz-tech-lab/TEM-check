"""Shared helpers for the Challenge 4 reproductions. Run from the notebooks folder (or set TEMVIEW_ROOT)."""
import os, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(here, "..", "kit"), os.environ.get("KIT_PATH", "")):
    if os.path.isdir(p): sys.path.insert(0, p)
import temview_kit as tk

def tem_image(tem, df_nm, a1_nm=0.0, a1_deg=0.0, thickness_nm=15):
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, thickness_nm=thickness_nm)
    tem.aberrations(A1=(float(a1_nm), float(a1_deg) % 180)); tem.set(defocus_nm=float(df_nm))
    im = np.asarray(tem.acquire().arrays["image"], float); return im / im.mean()
