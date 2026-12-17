"""Beam damage in the twin under the Challenge 5 protocol (5 TEM frames, 2 s apart, one 50 ms frame per acquisition):
apoferritin in ice (radiolysis, mass loss) at 300 kV and graphene (knock-on) at 80 and 200 kV. Change metrics relative to
frame 0: mean-intensity change (mass loss brightens a BF image) and the rms of the difference over the Poisson floor."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
out = {}
def series(spec, kV, rate, extra={}):
    tem = tk.connect(); tem.set(mode='tem', specimen=spec, kV=kV, dose=rate, **extra); tem.fresh_specimen()
    F = []; meta = None
    for k in range(5):
        a = tem.acquire(steps=1); meta = meta or a.meta
        F.append(np.asarray(a.arrays['image'], float))
        if k < 4: tem.step(40)
    st = tem.structure(); tem.close()
    F = np.array(F); f0 = F[0]
    dmean = [(f.mean() / f0.mean() - 1) * 100 for f in F]
    # rms of the difference over the rms contrast of frame 0 (fraction of the image structure that changed)
    z = [np.std(f - f0) / np.std(f0) if k else 0 for k, f in enumerate(F)]
    fp = meta.get('footprint', {})
    return dict(dmean_pct=dmean, diff_over_noise=z, Dc=fp.get('critical_dose_e_per_A2'), rate_fp=fp.get('dose_rate_e_per_A2_s'), sputtered=st.get('sputtered'), notes=st.get('notes'))
for rate in (0.5, 0.9, 1.5, 2.5, 4.0):
    r = series('bio', 300, rate); out[f'bio_{rate}'] = r
    print(f'bio 300 kV rate {rate}: Dc {r["Dc"]} | mean change % ' + ' '.join(f'{v:+.2f}' for v in r['dmean_pct']) + ' | rms(diff)/rms(contrast) ' + ' '.join(f'{v:.2f}' for v in r['diff_over_noise']), flush=True)
for kV, rate in ((80, 500), (80, 2000), (200, 500), (200, 2500), (200, 6700)):
    r = series('gr', kV, rate); out[f'gr_{kV}_{rate}'] = r
    print(f'gr {kV} kV rate {rate}: mean change % ' + ' '.join(f'{v:+.2f}' for v in r['dmean_pct']) + ' | rms(diff)/rms(contrast) ' + ' '.join(f'{v:.2f}' for v in r['diff_over_noise']) + f' | sputtered {r["sputtered"]}', flush=True)
json.dump(out, open('ch5_twin.json', 'w'), indent=1, default=str)
