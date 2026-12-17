"""Is the EELS spectrum refreshed when radiolysis advances? Compare the 288.5 eV peak after irradiation with and without
forcing a spectrum recompute (a harmless change of the exposure setting invalidates 'eels'). Several repeats average noise."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
def peak(y, E):
    pk = y[(E > 288.1) & (E < 288.9)].mean(); b = 0.5 * (y[(E > 286.6) & (E < 287.4)].mean() + y[(E > 290.0) & (E < 290.6)].mean())
    return pk - b, y[(E > 284.8) & (E < 285.4)].mean() / y[(E > 295) & (E < 305)].mean()
out = {}
for kV in (300, 80):
    tem = tk.connect(); rate = 4.0
    base = dict(mode='eels', specimen='mof', kV=kV, dose=rate, eels_offset_eV=270, eels_dispersion=0.05, eels_current_pA=100, eels_beta_mrad=20, eels_detector='direct')
    tem.set(**base, eels_exposure_s=1); tem.fresh_specimen()
    E = 270 + 0.05 * np.arange(2048)
    def spec(n=6):
        v = [peak(np.asarray(tem.acquire(steps=1).arrays['spectrum'], float), E[:]) for _ in range(n)]; return np.mean(v, 0)
    p0 = spec(); rows = [('pristine', 0.0, *p0)]
    for tt in (5, 15, 40):
        tem.step(int(tt / 0.05)); D = 0.5 * rate * tem.state().get('time_s', 0) if 'time_s' in tem.state() else None
        a = spec(); tem.set(eels_exposure_s=1.001); b = spec(); tem.set(eels_exposure_s=1)
        rows.append((f'after +{tt}s, served', D, *a)); rows.append((f'after +{tt}s, forced refresh', D, *b))
    tem.close(); out[kV] = rows
    for r in rows: print(f'{kV} kV {r[0]:28s} 288.5 peak {r[2]/p0[0]:.3f}  pi*/post {r[3]/p0[1]:.3f}', flush=True)
json.dump(out, open('mof_eels2.json', 'w'), indent=1, default=str)
