"""EELS audit of the twin: is each spectrum consistent with standard EELS physics?
 A) thickness: log-ratio t/lambda from the spectrum vs the twin's own t/lambda and vs Malis's mean free path for the
    set thickness; linearity in t; dependence on the collection angle beta.
 B) plasmons: first-plasmon energy of each specimen (from the Fourier-log single-scattering distribution) vs its
    Drude parameters and literature; double-to-single plasmon ratio vs Poisson (t/lambda)/2.
 C) core edges: onset energies seen in the spectra vs tabulated edge energies.
 D) chemistry: Ti L3 peak at the SrTiO3 Sigma5 boundary (Ti3+, oxygen vacancies) vs inside a grain."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
tem = tk.connect(); out = {}
def spectrum(spec, **kw):
    s = dict(mode='eels', specimen=spec, kV=200, eels_offset_eV=-10, eels_dispersion=0.05, eels_current_pA=1, eels_exposure_s=0.01, eels_beta_mrad=20, eels_detector='direct'); s.update(kw)
    tem.set(**s); a = tem.acquire(); c = a.meta['calibration']; y = np.asarray(a.arrays['spectrum'], float)
    E = c['energy_start_eV'] + c['energy_eV_per_channel'] * (np.arange(len(y)) + 0.5); return E, y, c
def log_ratio(E, y):
    i0 = np.argmax(y); j = i0 + np.argmin(y[i0:i0 + int(4 / (E[1] - E[0]))])   # first minimum after the zero loss
    return float(np.log(y.sum() / y[:j].sum())), j
def ssd(E, y, j):
    """Fourier-log deconvolution: single-scattering distribution S = Z * ln(J/Z) in Fourier space (Z = zero loss)."""
    n = 1 << int(np.ceil(np.log2(len(y) * 2))); Z = np.zeros(n); Z[:j] = y[:j]; J = np.zeros(n); J[:len(y)] = y
    FJ, FZ = np.fft.fft(J), np.fft.fft(Z); S = np.real(np.fft.ifft(FZ * np.log(FJ / FZ + 1e-30)))
    return S[:len(y)]
MALIS = lambda kV, zeff, beta: 106 * ((1 + kV / 1022) / (1 + kV / 511) ** 2) * kV / (7.6 * zeff ** 0.36 * np.log(2 * beta * kV / (7.6 * zeff ** 0.36)))  # nm
# A) thickness and beta (Si: zeff 14 in the twin's Si/SiO2; use the he-implanted Si, pure Si, zeff 14)
print('A) thickness: log-ratio t/lambda vs the twin and vs Malis (Si, 200 kV)')
rowsA = []
for t in (10, 20, 40, 80):
    E, y, c = spectrum('hesi', thickness_nm=t); tl, j = log_ratio(E, y); lam = MALIS(200, 14, 20)
    rowsA.append((t, tl, c['t_over_lambda'], t / lam)); print(f'   t {t:3d} nm: spectrum {tl:.4f}, twin meta {c["t_over_lambda"]:.4f}, Malis {t/lam:.4f}  (lambda {lam:.1f} nm)', flush=True)
rowsB = []
for beta in (5, 10, 20, 50, 100):
    E, y, c = spectrum('hesi', thickness_nm=40, eels_beta_mrad=beta); tl, j = log_ratio(E, y)
    rowsB.append((beta, tl, 40 / MALIS(200, 14, beta))); print(f'   beta {beta:3d} mrad: spectrum {tl:.4f}, Malis {40/MALIS(200,14,beta):.4f}', flush=True)
out['thickness'] = rowsA; out['beta'] = rowsB
# B) plasmons
print('B) plasmons (Fourier-log single scattering, 200 kV, 20 mrad)')
LIT = {'si': 'Si bulk plasmon 16.7 eV', 'gr': 'monolayer graphene pi ~4.7-5 eV, pi+sigma ~14-15 eV', 'au': 'Au: broad loss ~24-25 eV', 'sto': 'SrTiO3: ~28-30 eV main peak', 'mof': '-', 'bio': 'ice/protein ~21-22 eV'}
rowsP = []
for spec in ('si', 'hesi', 'gr', 'au', 'sto', 'mof', 'bio'):
    E, y, c = spectrum(spec); tl, j = log_ratio(E, y); S = ssd(E, y, j)
    m = (E > 3) & (E < 60); Ss = np.convolve(S, np.ones(9) / 9, 'same'); pk = E[m][np.argmax(Ss[m])]
    # double/single plasmon ratio straight from the raw spectrum at E_p and 2E_p (Poisson: ratio of areas = t/lambda / 2)
    rowsP.append((spec, float(pk), tl)); print(f'   {spec:4s}: main single-scattering peak {pk:5.1f} eV, t/lambda {tl:.3f}   [{LIT.get(spec, "")}]', flush=True)
out['plasmons'] = rowsP
# double plasmon check on Si (narrow plasmon): fit areas of single and double plasmon peaks in the raw spectrum
E, y, c = spectrum('hesi', thickness_nm=60); tl, j = log_ratio(E, y)
def area(lo, hi): m = (E > lo) & (E < hi); return y[m].sum()
s1, s2 = area(12, 21.5), area(29, 38.5); print(f'   Si 60 nm: double/single plasmon area {s2/s1:.3f}, Poisson (t/lambda)/2 = {tl/2:.3f} (t/lambda {tl:.3f}; rough windows)', flush=True)
out['double_plasmon'] = (s2 / s1, tl / 2)
# C) core edges: onset = steepest rise in the background-free edge region
print('C) core-edge onsets (steepest rise, 0.25 eV channels)')
EDGES = [('si', 'Si L2,3', 99.8, 80), ('sto', 'Sr M4,5', 133, 110), ('sto', 'Ti L3', 456, 430), ('sto', 'O K', 532, 505), ('gr', 'C K', 284, 260), ('mof', 'Zr M4,5', 180, 150), ('au', 'Au N6,7', 84, 65)]
rowsC = []
for spec, name, Eref, start in EDGES:
    E, y, c = spectrum(spec, eels_offset_eV=start, eels_dispersion=0.25, eels_current_pA=100, eels_exposure_s=1, eels_detector='direct')
    ys = np.convolve(y, np.ones(5) / 5, 'same'); d = np.gradient(ys); m = (E > Eref - 12) & (E < Eref + 12)
    on = float(E[m][np.argmax(d[m])]); rowsC.append((spec, name, Eref, on)); print(f'   {name:8s} ({spec}): steepest rise at {on:6.1f} eV, tabulated onset {Eref}', flush=True)
out['edges'] = rowsC
# D) Ti L3 at the boundary vs in a grain (spectrum-image pixels: the boundary is the middle column, x = 64)
print('D) Ti L3 position: boundary vs grain')
rowsD = []
for lab, px in (('grain A', [20, 64]), ('boundary', [64, 64]), ('grain B', [108, 64])):
    E, y, c = spectrum('sto', eels_offset_eV=450, eels_dispersion=0.05, eels_current_pA=100, eels_exposure_s=1, eels_probe=px)
    m = (E > 455) & (E < 461); pk = float(E[m][np.argmax(np.convolve(y, np.ones(5) / 5, 'same')[m])]); rowsD.append((lab, px, pk))
    print(f'   {lab:9s} pixel {px}: Ti L3 maximum at {pk:.2f} eV', flush=True)
out['ti_shift'] = rowsD
json.dump(out, open('eels_audit.json', 'w'), indent=1, default=float)
