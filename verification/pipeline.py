"""Closed-loop test of the full Track A pipeline: hidden random instruments -> simulated mystery-style data ->
automatic estimation of all 11 parameters -> scored with the challenge's score_profile.py."""
import sys, json, time, itertools, numpy as np
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/work')
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality')
import temview_kit as tk, stemfit, difffit
from score_profile import score, TOL
RANGES = json.load(open('/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A/README.json'))['fit_these']
DFN = np.array([-150, -120, -90, -60, -30.0]); n = 224; COUNTS = 200
tem = tk.connect(); BASE = tem.profile()
rel = (1 + 200e3 / 511e3) / (1 + 100e3 / 511e3)
def focal(Cc, dE, pr): return Cc * 1e7 * rel * np.sqrt((dE / 2.355 / 200e3) ** 2 + pr['dVV'] ** 2 + 4 * pr['dII'] ** 2)
def noisy(im, rng): return rng.poisson(np.clip(im, 0, None) / im.mean() * COUNTS).astype(float)
# ---------------------------------------------------------------- data, as in data/mystery-A
def make_data(pr, rng):
    tem.set_profile(pr); ims = []
    for d in DFN:
        tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=float(d), corrector=False, dose=400)
        ims.append(noisy(np.asarray(tem.acquire().arrays['image'], float), rng))
    tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='room')
    p = np.asarray(tem.acquire().arrays['pattern'], float); pat = rng.poisson(p / p.mean() * COUNTS).astype(float)
    tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True)
    st = noisy(np.asarray(tem.acquire().arrays['image'], float), rng)
    return np.array(ims), pat, st
# ---------------------------------------------------------------- TEM spectra
W2 = np.outer(np.hanning(n), np.hanning(n)); YY, XX = np.indices((n, n)) - n // 2
RB2 = np.round(np.hypot(XX, YY) * 2).astype(int); RB1 = np.round(np.hypot(XX, YY)).astype(int)
def hp(im):
    F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * W2))) ** 2
    cnt = np.bincount(RB2.ravel())[:n]; ps = np.bincount(RB2.ravel(), F.ravel())[:n]; g = cnt > 0
    L = np.log(np.interp(np.arange(n), np.nonzero(g)[0], ps[g] / cnt[g])); return L - uniform_filter1d(L, 31)
def raw(im):
    F = np.abs(np.fft.fftshift(np.fft.fft2((im / im.mean() - 1) * W2))) ** 2
    return np.log(np.bincount(RB1.ravel(), F.ravel())[:n // 2] / np.bincount(RB1.ravel())[:n // 2])
MH = np.zeros(n, bool); MH[12:200] = True; MR = np.zeros(n // 2, bool); MR[6:100] = True
FLOOR = np.log(1 / COUNTS * (np.hanning(n) ** 2).sum() ** 2)
def sim_series(pr):
    tem.set_profile(pr); out = []
    for d in DFN:
        tem.set(mode='tem', specimen='au', kV=200, fov_nm=20, defocus_nm=float(d), corrector=False, dose=400)
        out.append(np.asarray(tem.acquire().arrays['image'], float))
    return out
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
def fit_tem(ims, est):
    SH = [hp(i) for i in ims]; SR = np.array([raw(i) for i in ims])
    c_of = lambda pr: np.mean([corr(hp(m)[MH], s[MH]) for m, s in zip(sim_series(pr), SH)])
    def chi(pr):
        M = np.array([raw(m) for m in sim_series(pr)]); M = np.log(np.exp(M) + np.exp(FLOOR)); return float(((M - SR)[:, MR] ** 2).mean())
    p0 = {**BASE, **est, 'Cc': 1.2, 'dE': 0.7, 'convTEM': 0.08}
    coarse = [(c_of({**p0, 'CsUnc': cs}), cs) for cs in np.arange(0.8, 2.81, 0.05)]; cs0 = max(coarse)[1]
    fine = [(c_of({**p0, 'CsUnc': cs}), cs) for cs in np.arange(cs0 - 0.05, cs0 + 0.051, 0.01)]; cs1 = max(fine)[1]
    g = [(chi({**p0, 'CsUnc': cs1, 'Cc': cc, 'convTEM': cv}), cc, cv) for cc in np.arange(0.3, 5.51, 0.4) for cv in np.arange(0.03, 0.151, 0.02)]
    _, cc0, cv0 = min(g)
    g2 = [(chi({**p0, 'CsUnc': cs, 'Cc': cc, 'convTEM': cv}), cs, cc, cv) for cs in (cs1 - 0.01, cs1, cs1 + 0.01)
          for cc in np.arange(max(0.1, cc0 - 0.4), cc0 + 0.41, 0.1) for cv in np.arange(max(0.02, cv0 - 0.02), cv0 + 0.021, 0.005)]
    _, cs, cc, cv = min(g2)
    return dict(CsUnc=float(cs), Cc_eq=float(cc), convTEM=float(cv), focal=float(focal(cc, 0.7, BASE)))
def pick_cc_de(D, rng):
    """Cc and dE enter only through the focal spread: pick the pair on that curve with the best expected score
    under a uniform prior over the allowed ranges."""
    Cc = rng.uniform(*RANGES['Cc']['allowed'], 2_000_000); dE = rng.uniform(*RANGES['dE']['allowed'], 2_000_000)
    m = np.abs(focal(Cc, dE, BASE) / D - 1) < 0.03
    if m.sum() < 100: c = D / (1e7 * rel * np.sqrt((0.7 / 2.355 / 200e3) ** 2 + BASE['dVV'] ** 2 + 4 * BASE['dII'] ** 2)); return float(np.clip(c, 1, 3)), 0.7
    Cc, dE = Cc[m], dE[m]; best = None
    for c in np.arange(1.0, 3.001, 0.01):
        s2 = (D / (c * 1e7 * rel)) ** 2 - BASE['dVV'] ** 2 - 4 * BASE['dII'] ** 2
        if s2 <= 0: continue
        e = np.sqrt(s2) * 2.355 * 200e3
        if not (RANGES['dE']['allowed'][0] <= e <= RANGES['dE']['allowed'][1]): continue
        v = (np.exp(-np.abs(Cc - c) / TOL['Cc']) + np.exp(-np.abs(dE - e) / TOL['dE'])).mean()
        if best is None or v > best[0]: best = (v, c, e)
    return float(best[1]), float(best[2])
def estimate(ims, pat, st, rng):
    s = stemfit.fit_stem(st); d = difffit.fit_diffraction(pat)
    est = dict(magCal=s['magCal'], scanAspect=s['scanAspect'], scanShear=s['scanShear'], camLCal=d['camLCal'], ellip=d['ellip'], ellipAng=d['ellipAng'])
    est['sourceSize'] = float(stemfit.fit_source_size(tem, st, {**BASE, **est}, repeats=2, seed=int(rng.integers(1e6))))
    t = fit_tem(ims, est); cc, de = pick_cc_de(t['focal'], rng)
    est.update(CsUnc=t['CsUnc'], convTEM=t['convTEM'], Cc=cc, dE=de); return est, t
if __name__ == '__main__':
    N = int(sys.argv[1]); rng = np.random.default_rng(int(sys.argv[2])); out = []
    for i in range(N):
        t0 = time.time()
        truth = {k: float(rng.uniform(*v['allowed'])) for k, v in RANGES.items()}
        pr = {**BASE, **truth}; ims, pat, st = make_data(pr, rng)
        est, t = estimate(ims, pat, st, rng); sc = score(est, truth)
        D_true = focal(truth['Cc'], truth['dE'], BASE)
        out.append(dict(truth=truth, est=est, score=sc, focal_true=D_true, focal_est=t['focal']))
        print(f"trial {i}: total {sc['total']:.1f}  focal spread true {D_true:.1f} est {t['focal']:.1f} A  ({time.time()-t0:.0f}s)", flush=True)
        for k in TOL: print(f"   {k:10s} true {truth[k]:9.4f}  est {est[k]:9.4f}  score {sc['per_parameter'][k]:5.1f}", flush=True)
        json.dump(out, open(f'closed_{sys.argv[2]}.json', 'w'), indent=1)
