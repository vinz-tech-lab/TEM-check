"""Ch4 Finding 1, independent test: if the defocus bias of TEM-view's CTF fitter comes from nonlinear imaging,
it must grow with the specimen's phase strength. Vary thickness (stronger phase) at fixed true defocus and fit."""
import numpy as np, sys
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); rng = np.random.default_rng(0)
for spec in ['gr', 'au', 'si']:
    for th in [2, 5, 10, 20, 40]:
        b = []
        for df in (-60, -90, -120):
            try:
                tem.set(mode='tem', specimen=spec, kV=200, fov_nm=20, defocus_nm=df, corrector=False, thickness_nm=th)
            except Exception as e:
                print(spec, th, 'error', str(e)[:80]); break
            im = np.asarray(tem.acquire().arrays['image'], float); im = rng.poisson(im / im.mean() * 1000).astype(float)
            r = tem.fit_ctf_image(im, pixel_A=200 / im.shape[0], kV=200, Cs_mm=tem.profile()['CsUnc'] if not tem.profile().get('corrector') else 1.2)
            b.append(r.get('defocus_nm', np.nan) - df)
        if b: print(f'{spec} thickness {th:3d} nm: fit_ctf defocus bias {np.mean(b):+.2f} nm (per df {np.round(b,2)})', flush=True)
