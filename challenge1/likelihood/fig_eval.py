import glob as _glob, os, pathlib, json, numpy as np
_plugins = os.environ.get("CS_PLUGINS") or os.environ.get("HOME", "") + "/.claude/plugins/synced/*"
try:
    _h = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_h, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _h}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded"); apply_figure_style = lambda **k: None; check_figure = lambda *a, **k: None
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/challenges/01-twin-vs-reality'); from score_profile import TOL
apply_figure_style(sizes=(9, 8, 7))
R = json.load(open('closed_ml_final.json')); F = json.load(open('/home/claude/closed/closed_2026.json'))
keys = ['CsUnc', 'magCal', 'camLCal', 'ellip', 'ellipAng', 'sourceSize', 'scanAspect', 'scanShear', 'convTEM', 'Cc', 'dE']
lab = ['Cs', 'magCal', 'camLCal', 'ellip', 'ellip axis', 'source size', 'scan aspect', 'scan shear', 'convTEM', 'Cc', 'dE']
def rel(est, tru, k):
    d = est[k] - tru[k]; d = (d + 90) % 180 - 90 if k == 'ellipAng' else d; return max(abs(d) / TOL[k], 1e-3)
fig, ax = plt.subplots(figsize=(7.2, 3.2)); x = np.arange(len(keys)); rng = np.random.default_rng(0)
for j, k in enumerate(keys):
    a = [rel(r['est'], r['truth'], k) for r in F]; b = [rel(r['est'], r['truth'], k) for r in R]
    ax.scatter(j - 0.17 + rng.uniform(-0.05, 0.05, len(a)), a, s=14, marker='o', facecolors='none', edgecolors='#999999', label='Feature fit (first method)' if j == 0 else None)
    ax.scatter(j + 0.17 + rng.uniform(-0.05, 0.05, len(b)), b, s=16, marker='s', color='#0072B2', label='Whole-image likelihood fit' if j == 0 else None)
ax.axhline(1, color='#D55E00', lw=1); ax.text(6.5, 1.25, 'error = tolerance (score 37)', color='#D55E00', fontsize=7, ha='center')
ax.axvspan(8.5, 10.6, color='#EEEEEE', zorder=0); ax.text(9.55, 2e-3 * 1.3, 'not separable\nin the data', fontsize=7, ha='center', color='#6B6B6B')
ax.set_yscale('log'); ax.set_ylim(1e-3, 50); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=35, ha='center')
ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10]); ax.set_yticklabels(['0.001', '0.01', '0.1', '1', '10'])
ax.set_ylabel('|error| / tolerance'); ax.set_title('Recovered vs known values, 6 hidden instruments')
ax.legend(loc='upper left', fontsize=7, ncol=2); ax.set_xlim(-0.6, len(keys) - 0.4)
# Shows: Closed-loop accuracy: strip plot, 11 profile parameters across, |error|/tolerance up (log), feature fit vs likelihood fit, 6 trials. Likelihood fit within 0.03 tolerance for 8 parameters; Cc and dE median 0.9 tolerance.
# Methods:
# 1. Six hidden instruments drawn uniformly in the allowed ranges; the three mystery-A datasets simulated by the twin with 200-count Poisson noise.
# 2. Feature fit: column lattice (STEM), Au spot ellipse (diffraction), radial-spectrum matching (TEM).
# 3. Likelihood fit: Poisson likelihood of each whole image against the twin's image, Nelder-Mead from the feature estimates.
# 4. Cc and dE from the fitted focal spread with dE 0.7 eV (Cc kept in 1-3 mm by moving dE); error divided by the challenge tolerance.
fig.savefig('closed_loop_accuracy.png', dpi=300); check_figure(fig, 'closed_loop_accuracy.png', final_width_in=7.2, min_pt=7); plt.close(fig)
