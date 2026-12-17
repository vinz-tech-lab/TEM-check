"""Au thermal expansion in the twin: measured lattice change vs its own law, at several temperatures, with two
independent estimators (spot indexing, and ring scale from difffit); and whether the particles sinter meanwhile."""
import sys, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/c3'); sys.path.insert(0, '/home/claude/work')
import temview_kit as tk, diffid, difffit
sys.path.insert(0, '/home/claude/repo/TEM-view/js')
tem = tk.connect(); kpx = 2 * 22 / (1000 * 0.0250793) / 256
hT = lambda T, th=80: T - th * (1 - np.exp(-T / th)); law = lambda T, a: a * (hT(T) - hT(293)) * 100
ref = None
for T in (293, 500, 700, 900):
    tem.set(mode='diff', specimen='au', kV=200, camera_length_mm=1000, holder='heat'); tem.set(temperature_K=T); tem.step(400)
    p = np.asarray(tem.acquire().arrays['pattern'], float); a = diffid.measure(p, kpx)['a_A']; c = difffit.fit_diffraction(p)['camLCal']
    st = tem.state(); sint = {k: v for k, v in (st.items() if isinstance(st, dict) else []) if 'sinter' in k.lower() or 'temp' in k.lower()}
    if ref is None: ref = (a, c)
    print(f'T {T} K: a {a:.4f} A ({100*(a/ref[0]-1):+.3f} %), ring scale {c:.4f} ({100*(ref[1]/c-1):+.3f} %), twin law {law(T, 1.42e-5):+.3f} %  {sint}', flush=True)
