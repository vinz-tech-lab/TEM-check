"""UiO-66 critical dose from the C K edge by linear unmixing: each spectrum = a*S(q=0) + b*S(q=1) over 282-305 eV
(the twin's ELNES amplitudes are linear in q), q = b/(a+b). Fit q(D) = round(40(1-exp(-D/Dc)))/40, the twin's quantized
damage, by a 1-D scan of Dc; the spectrum is reset before each reading (EELS is not refreshed on damage, and the
acquired spectrum averages all readouts since the last reset)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
E = 270 + 0.05 * np.arange(2048); W = (E > 282) & (E < 305)
out = {}
for kV in (300, 200, 80):
    rate = 1.0; tem = tk.connect()
    tem.set(mode='eels', specimen='mof', kV=kV, dose=rate, eels_offset_eV=270, eels_dispersion=0.05, eels_current_pA=100, eels_exposure_s=1, eels_beta_mrad=20, eels_detector='direct')
    tog = [0]
    def read(n=4):
        tog[0] ^= 1; tem.set(eels_exposure_s=1 + 0.001 * tog[0]); v = []; Dc = None
        for _ in range(n):
            a = tem.acquire(steps=1); Dc = a.meta['footprint'].get('critical_dose_e_per_A2'); v.append(np.asarray(a.arrays['spectrum'], float))
        return np.mean(v, 0), Dc
    # end members: pristine, and fully damaged (D > 60 Dc)
    tem.fresh_specimen(); S0, Dc = read(8)
    tem.step(2000); tem.step(2000); tem.step(2000); tem.step(2000); S1, _ = read(8)
    tem.fresh_specimen(); t0 = tem.step(1)['time_s'] - 0.05
    D, q = [], []
    for tt in (0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80):
        now = tem.step(1)['time_s'] - t0
        if tt > now: now = tem.step(int(round((tt - now) / 0.05)))['time_s'] - t0
        y, _ = read(); tnow = tem.step(1)['time_s'] - t0 - 0.05
        A = np.vstack([S0[W], S1[W], np.ones(W.sum())]).T; (a, b, c), *_ = np.linalg.lstsq(A, y[W], rcond=None)
        D.append(0.5 * rate * 0.5 * (now + tnow)); q.append(b / (a + b))
    tem.close(); D = np.array(D); q = np.array(q)
    grid = np.linspace(0.7, 1.3, 1201) * Dc
    model = lambda dc: np.round(40 * (1 - np.exp(-D / dc))) / 40
    cont = lambda dc: 1 - np.exp(-D / dc)
    sse_q = np.array([np.sum((q - model(g)) ** 2) for g in grid]); sse_c = np.array([np.sum((q - cont(g)) ** 2) for g in grid])
    dq, dcn = grid[np.argmin(sse_q)], grid[np.argmin(sse_c)]
    # uncertainty: bootstrap the points
    rng = np.random.default_rng(1); bs = []
    for _ in range(300):
        k = rng.integers(0, len(D), len(D)); bs.append(grid[np.argmin([np.sum((q[k] - (1 - np.exp(-D[k] / g))) ** 2) for g in grid[::10]]) * 10])
    out[kV] = dict(Dc_twin=Dc, Dc_fit_continuous=float(dcn), Dc_fit_quantized=float(dq), Dc_boot_sd=float(np.std(bs)), D=D.tolist(), q=q.tolist(), rms=float(np.sqrt(np.min(sse_c) / len(D))))
    print(f'{kV} kV: twin Dc {Dc:.3f} | unmixing fit Dc {dcn:.3f} (+-{np.std(bs):.3f}, ratio {dcn/Dc:.4f}); with 1/40 quantization {dq:.3f} (ratio {dq/Dc:.4f}) | rms q {out[kV]["rms"]:.4f} | q ' + ' '.join(f'{x:.3f}' for x in q), flush=True)
json.dump(out, open('mof_eels_unmix.json', 'w'), indent=1)
