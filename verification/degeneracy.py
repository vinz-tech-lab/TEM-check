import numpy as np, sys, json
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); base = tem.profile()
mine = {**base, **json.load(open('/home/claude/work/mystery-A.profile.json'))}
print('dVV', base['dVV'], 'dII', base['dII'])
rel = (1 + 200e3 / 511e3) / (1 + 200e3 / 2 / 511e3)
def D(Cc, dE): return Cc * 1e7 * rel * np.sqrt((dE / 2.355 / 200e3) ** 2 + base['dVV'] ** 2 + 4 * base['dII'] ** 2)
D0 = D(mine['Cc'], mine['dE']); print('focal spread of my profile %.2f Å' % D0)
def img(pr):
    tem.set_profile(pr); tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=-90, corrector=False)
    return np.asarray(tem.acquire().arrays['image'], float)
a = img(mine); a2 = img(mine)
print('repeat identical:', np.abs(a - a2).max())
for Cc in [1.2, 1.6, 2.4, 2.8]:
    # dE that keeps D fixed
    s2 = (D0 / (Cc * 1e7 * rel)) ** 2 - base['dVV'] ** 2 - 4 * base['dII'] ** 2
    if s2 <= 0: print(Cc, 'no dE gives same D'); continue
    dE = np.sqrt(s2) * 2.355 * 200e3
    b = img({**mine, 'Cc': Cc, 'dE': dE}); c = img({**mine, 'Cc': Cc, 'dE': mine['dE']})
    print(f'Cc {Cc:.1f} dE {dE:.3f}: same-D max|diff| {np.abs(a-b).max():.2e} ; same-dE (D {D(Cc,mine["dE"]):.1f}) max|diff| {np.abs(a-c).max():.2e} (image mean {a.mean():.3f})')
