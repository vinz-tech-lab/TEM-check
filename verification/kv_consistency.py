"""Are the calibrations consistent across accelerating voltage? For each kV and each instrument profile:
 - diffraction (Au, Si, SrTiO3; L = 1000 mm): lattice parameter from the pattern, with k/px = 2*22/(L*lambda(kV))/256
   and camLCal divided out;
 - STEM HAADF of SrTiO3 [001] (corrected, 22 mrad, 5 nm): magCal, scanAspect, scanShear from the column lattice;
 - TEM of Au on carbon (uncorrected, set defocus -80 nm): TEM-view's own CTF fitter, pixel = nominal x magCal.
All with Poisson noise (200 counts/px in images, 1000 in patterns)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/c3'); sys.path.insert(0, '/home/claude/work')
import temview_kit as tk, diffid as Df, stemfit, ctffit
tem = tk.connect(); base = tem.profile()
prof = {'default (generic200)': base, 'mystery-A fit': {**base, **json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))}}
rng = np.random.default_rng(7); rows = []
for pname, pr in prof.items():
    tem.set_profile(pr); P = tem.profile()
    for kV in (80, 200, 300):
        lam = ctffit.wavelength_A(kV); r = dict(profile=pname, kV=kV, lam_pm=lam * 100)
        for spec in ('au', 'si', 'sto'):
            tem.set(mode='diff', specimen=spec, kV=kV, camera_length_mm=1000, holder='room', tilt_x_deg=0, tilt_y_deg=0)
            p = np.asarray(tem.acquire().arrays['pattern'], float); p = rng.poisson(p / p.mean() * 1000).astype(float)
            m = Df.measure(p, 2 * 22 / (1000 * lam) / 256 / P['camLCal'])
            r[f'{spec}_id'] = m['specimen']; r[f'{spec}_a'] = m['a_A']
        tem.set(mode='stem', specimen='sto', kV=kV, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True)
        im = np.asarray(tem.acquire().arrays['image'], float); im = rng.poisson(np.clip(im, 0, None) / im.mean() * 200).astype(float)
        s = stemfit.fit_stem(im, pix_nom=50 / im.shape[0]); r.update(magCal=s['magCal'], scanAspect=s['scanAspect'], scanShear=s['scanShear'])
        tem.set(mode='tem', specimen='au', kV=kV, fov_nm=20, defocus_nm=-80, corrector=False, dose=400)
        im = np.asarray(tem.acquire().arrays['image'], float); im = rng.poisson(np.clip(im, 0, None) / im.mean() * 200).astype(float)
        c = tem.fit_ctf_image(im, pixel_A=200 / im.shape[0] * P['magCal'], kV=kV, Cs_mm=P['CsUnc'])
        r['df_fit'] = c.get('defocus_nm', np.nan); r['ctf_score'] = c.get('score', c.get('fit_score', np.nan))
        rows.append(r)
        print(f"{pname:22s} {kV:3d} kV  a(Au) {r['au_a']:.4f} [{r['au_id']}]  a(Si) {r['si_a']:.4f} [{r['si_id']}]  a(STO) {r['sto_a']:.4f} [{r['sto_id']}]  "
              f"magCal {r['magCal']:.4f} asp {r['scanAspect']:.4f} shear {r['scanShear']:+.3f}  defocus fit {r['df_fit']:+.1f} nm (set -80)", flush=True)
json.dump(rows, open('kv_consistency.json', 'w'), indent=1, default=float)
