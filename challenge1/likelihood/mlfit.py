"""Maximum-likelihood refinement of all Track A parameters: the twin's image of the same specimen is compared
pixel by pixel with the data under Poisson statistics (NLL = sum(mu - d*log mu), mu = data mean x sim/mean(sim)).
Starts from the feature-based estimates (pipeline.py) and refines each dataset's parameters with Nelder-Mead."""
import sys, json, time, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); BASE = tem.profile(); DFN = [-150, -120, -90, -60, -30]
rel = (1 + 200e3 / 511e3) / (1 + 100e3 / 511e3)
def focal(Cc, dE): return Cc * 1e7 * rel * np.sqrt((dE / 2.355 / 200e3) ** 2 + BASE['dVV'] ** 2 + 4 * BASE['dII'] ** 2)
def nll(sim, d):
    mu = np.clip(sim, 1e-9, None); mu = mu / mu.mean() * d.mean(); return float((mu - d * np.log(mu)).sum())
def tem_imgs(pr):
    tem.set_profile(pr); out = []
    for z in DFN:
        tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=float(z), corrector=False, dose=400); out.append(np.asarray(tem.acquire().arrays['image'], float))
    return out
def diff_pat(pr):
    tem.set_profile(pr); tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='room'); return np.asarray(tem.acquire().arrays['pattern'], float)
def stem_img(pr):
    tem.set_profile(pr); tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True); return np.asarray(tem.acquire().arrays['image'], float)
def nm(f, x0, steps, it=120):
    x0 = np.asarray(x0, float); simplex = [x0] + [x0 + np.eye(len(x0))[i] * steps[i] for i in range(len(x0))]
    return minimize(f, x0, method='Nelder-Mead', options=dict(initial_simplex=simplex, maxfev=it, xatol=1e-5, fatol=0.05))
def fit(ims, pat, st, est):
    P = {**BASE, **est}; out = dict(est)
    # STEM: magCal, scanAspect, scanShear, sourceSize
    f = lambda x: nll(stem_img({**P, 'magCal': x[0], 'scanAspect': x[1], 'scanShear': x[2], 'sourceSize': max(0.05, x[3])}), st)
    r = nm(f, [P['magCal'], P['scanAspect'], P['scanShear'], P['sourceSize']], [0.002, 0.002, 0.05, 0.05], 160)
    out.update(magCal=r.x[0], scanAspect=r.x[1], scanShear=r.x[2], sourceSize=max(0.05, r.x[3])); P.update(out)
    # diffraction: camLCal, ellipticity as a 2-vector (e cos 2a, e sin 2a)
    a = np.radians(P['ellipAng']) * 2
    def fd(x):
        e = np.hypot(x[1], x[2]); ang = np.degrees(np.arctan2(x[2], x[1])) / 2
        return nll(diff_pat({**P, 'camLCal': x[0], 'ellip': e, 'ellipAng': ang}), pat)
    r = nm(fd, [P['camLCal'], P['ellip'] * np.cos(a), P['ellip'] * np.sin(a)], [0.002, 0.003, 0.003], 120)
    e = float(np.hypot(r.x[1], r.x[2])); out.update(camLCal=r.x[0], ellip=e, ellipAng=float((np.degrees(np.arctan2(r.x[2], r.x[1])) / 2 + 90) % 180 - 90)); P.update(out)
    # TEM: Cs, focal spread (as Cc at dE 0.7), convTEM
    ft = lambda x: sum(nll(s, d) for s, d in zip(tem_imgs({**P, 'CsUnc': x[0], 'Cc': max(0.05, x[1]), 'dE': 0.7, 'convTEM': max(0.005, x[2])}), ims))
    cc0 = focal(P['Cc'], P['dE']) / focal(1, 0.7)
    r = nm(ft, [P['CsUnc'], cc0, P['convTEM']], [0.02, 0.15, 0.01], 120)
    out.update(CsUnc=r.x[0], convTEM=max(0.005, r.x[2]), focal=float(focal(max(0.05, r.x[1]), 0.7)), Cc_eq=max(0.05, r.x[1]))
    return out
