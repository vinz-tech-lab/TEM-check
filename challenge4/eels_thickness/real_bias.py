"""What a real instrument would do that the twin does not: (1) true collection angle beta = beta_nominal/camLCal
when the camera length is miscalibrated; (2) the probe convergence alpha reduces the collected inelastic fraction
(incident directions spread over a disc of radius alpha). Lorentzian inelastic angular distribution 1/(theta^2 +
thetaE^2), thetaE = Em/(2 gamma T), Em = 7.6 Zeff^0.36 (Malis), with no cut-off inside the apertures, which reproduces Malis's ln(2 beta E0/Em) dependence on beta.
Collected fraction from a 2-D integral; t/lambda measured scales with it (single-scattering regime)."""
import numpy as np, json
kV, zeff = 200, 14
g = 1 + kV / 511; b2 = 1 - 1 / g**2; T = 0.5 * 511e3 * b2; Em = 7.6 * zeff**0.36
thE = Em / (2 * g * T) * 1e3; thC = 1000.0  # mrad: the Malis ln(2 beta E0/Em) form = this Lorentzian with no cut-off inside beta
th = np.logspace(-4, np.log10(thC), 4000); dth = np.gradient(th); ph = np.linspace(0, 2 * np.pi, 720, endpoint=False)
TH, PH = np.meshgrid(th, ph); W = TH * np.gradient(th)[None, :] / (TH**2 + thE**2) * (2 * np.pi / len(ph))
def collected(alpha, beta):
    # incident directions uniform in a disc of radius alpha; scattered direction = incident + theta (2-D); polar log grid
    X, Y = TH * np.cos(PH), TH * np.sin(PH)
    if alpha == 0: return W[TH <= beta].sum()
    rr = alpha * np.sqrt((np.arange(60) + 0.5) / 60)  # radial quadrature of the uniform disc; by symmetry the azimuth is free
    return np.mean([W[(X + r)**2 + Y**2 <= beta**2].sum() for r in rr])
out = {'thetaE_mrad': thE, 'thetaC_mrad': thC}
c0 = collected(0, 20)
print(f'thetaE {thE:.3f} mrad, thetaC {thC:.1f} mrad; collected fraction at alpha 0, beta 20: {c0:.4f}')
rows = []
for cal in (0.90, 0.95, 1.047, 1.10):
    cb = collected(0, 20 / cal); rows.append(dict(camLCal=cal, beta_true=20 / cal, t_over_lambda_ratio=cb / c0))
    print(f'camLCal {cal}: true beta {20/cal:.2f} mrad -> measured t/lambda x {cb/c0:.4f} (thickness error if nominal beta assumed {100*(cb/c0-1):+.2f} %)')
out['camLCal'] = rows; rows = []
for al in (5, 10, 22, 30, 40):
    ca = collected(al, 20); rows.append(dict(alpha=al, ratio=ca / c0))
    print(f'alpha {al} mrad, beta 20: measured t/lambda x {ca/c0:.4f} ({100*(ca/c0-1):+.1f} %)')
out['alpha'] = rows
json.dump(out, open('real_bias.json', 'w'), indent=1)
