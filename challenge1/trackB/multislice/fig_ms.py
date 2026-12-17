import glob as _glob, os, pathlib, json, numpy as np
_plugins = os.environ.get("CS_PLUGINS") or os.environ.get("HOME", "") + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded"); apply_figure_style = lambda **k: None; check_figure = lambda *a, **k: None
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
R = json.load(open('sourcesize_110.json')); data = json.load(open('/home/claude/tb/sourcesize.json'))['data_sigma_A']
twin = np.array([(0.05, .388), (0.3, .408), (0.5, .441), (0.7, .488), (0.9, .541), (1.1, .602), (1.3, .660)])
ms001 = np.array([(0.05, .309), (0.3, .336), (0.5, .379), (0.7, .437), (0.9, .504), (1.1, .573), (1.3, .643)])
c10 = np.array([r['curve'] for r in R if r['thickness'] == '10nm.npz' and r['det'] == '68-200'][0])
c25 = np.array([r['curve'] for r in R if r['thickness'] == '25nm.npz' and r['det'] == '68-200'][0])
fig, ax = plt.subplots(figsize=(3.3, 3.0))
ax.plot(twin[:, 0], twin[:, 1], 'o-', color='#009E73', ms=4, label='TEM-view twin, [001]')
ax.plot(ms001[:, 0], ms001[:, 1], 's--', color='#6B6B6B', ms=4, label='Multislice, [001], 10 nm')
ax.plot(c10[:, 0], c10[:, 1], '^-', color='#0072B2', ms=4, label='Multislice, [110], 10 nm')
ax.plot(c25[:, 0], c25[:, 1], 'v:', color='#56B4E9', ms=4, label='Multislice, [110], 25 nm')
ax.axhline(data, color='#D55E00', lw=1); ax.text(0.02, data + 0.006, f'ARM200CF data {data:.3f} Å', color='#D55E00', fontsize=7)
ax.set_xlabel('Source size, FWHM (Å)'); ax.set_ylabel('Sr column σ (Å)'); ax.set_title('Twin columns wider than multislice')
ax.legend(loc='upper left', fontsize=7); ax.margins(0.04)
# Shows: Source-size calibration: line plot, source FWHM across, Sr-column sigma up; twin [001], multislice [001] 10 nm, multislice [110] 10 and 25 nm, data line. Twin needs 0.90 A, multislice 0.98-1.01 A.
# Methods:
# 1. abTEM multislice, 200 kV, 20.4 mrad aberration-free probe, 3 frozen-phonon configurations, 0.04 A potential sampling, ADF 68-200 mrad.
# 2. One unit cell scanned at 0.2 A, Fourier-interpolated, tiled and resampled at the data pixel (0.1244 A).
# 3. Gaussian source blur of the stated FWHM, Poisson noise at 400 counts/px; twin curve from TEM-view at the same settings ([001] only).
# 4. Sr-column sigma measured with the same 2D Gaussian fit used on the real ADF image.
fig.savefig('sourcesize_multislice.png', dpi=300)
check_figure(fig, 'sourcesize_multislice.png', final_width_in=3.5, min_pt=7)
plt.close(fig)
