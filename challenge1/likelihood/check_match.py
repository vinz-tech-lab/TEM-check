import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
D = '/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A/'
tem = tk.connect(); M = {**tem.profile(), **json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))}; tem.set_profile(M)
ims = np.load(D + 'tem_focal_series.npz')['images']; pat = np.load(D + 'diffraction_au.npz')['pattern']; st = np.load(D + 'stem_haadf_sto.npz')['image']
c = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
for i, d in enumerate([-150, -120, -90, -60, -30]):
    tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=d, corrector=False, dose=400)
    s = np.asarray(tem.acquire().arrays['image'], float); print('TEM', d, 'real-space corr %.3f' % c(s, ims[i]), 'data mean %.1f sim mean %.3f' % (ims[i].mean(), s.mean()))
tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='room'); p = np.asarray(tem.acquire().arrays['pattern'], float)
print('DIFF corr %.3f, log corr %.3f' % (c(p, pat), c(np.log1p(p / p.mean() * 200), np.log1p(pat))))
tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True); s = np.asarray(tem.acquire().arrays['image'], float)
print('STEM corr %.3f' % c(s, st))
