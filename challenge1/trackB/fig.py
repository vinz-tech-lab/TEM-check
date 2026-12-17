import glob as _glob, os, pathlib, json, numpy as np, h5py
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
R = json.load(open('trackb_results.json')); SS = json.load(open('sourcesize.json')); cols = np.load('trackb_cols.npz')
with h5py.File('/mnt/user-data/uploads/trackB/s007_ADF.hdf5', 'r') as f: d = f['Experiments/__unnamed__/data'][...]
PIX = R['PIX']
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.0), gridspec_kw=dict(hspace=0.45, wspace=0.35))
a = ax[0, 0]; a.imshow(d, cmap='gray', extent=[0, d.shape[1] * PIX / 10, d.shape[0] * PIX / 10, 0])
P = cols[R['SR'] + '_P']; a.plot(P[:, 0] * PIX / 10, P[:, 1] * PIX / 10, '.', ms=1.2, color='#E69F00')
a.set_xlabel('Fast scan x (nm)'); a.set_ylabel('Slow scan y (nm)'); a.set_title('ADF image, Sr columns found')
sx = np.array([[c, *e, s[0]] for c, e, s, n in R['SX']]); sy = np.array([[c, *e, s[1]] for c, e, s, n in R['SY']])
b = ax[0, 1]; xn = sx[:, 0] * PIX / 10
b.errorbar(xn, 100 * sx[:, 1], 100 * sx[:, 6], fmt='o-', color='#0072B2', ms=4, capsize=2, label='$\\varepsilon_{xx}$ (fast scan)')
b.plot(xn, 100 * sx[:, 2], 's--', color='#6B6B6B', ms=3.5, label='$\\varepsilon_{yy}$')
b.axhline(0, color='#BBBBBB', lw=0.6); b.set_xlabel('Slab centre x (nm)'); b.set_ylabel('Local strain vs mean lattice (%)')
b.set_title('Scale changes along each scan line'); b.legend(loc='lower left', fontsize=7)
c = ax[1, 0]; yn = sy[:, 0] * PIX / 10
c.errorbar(yn, 100 * sy[:, 2], 100 * sy[:, 6], fmt='o-', color='#D55E00', ms=4, capsize=2, label='$\\varepsilon_{yy}$ (slow scan)')
c.plot(yn, 100 * sy[:, 1], 's--', color='#6B6B6B', ms=3.5, label='$\\varepsilon_{xx}$')
c.axhline(0, color='#BBBBBB', lw=0.6); c.set_xlabel('Slab centre y (nm)'); c.set_ylabel('Local strain vs mean lattice (%)')
c.set_title('Smaller changes between lines'); c.legend(loc='lower right', fontsize=7)
e = ax[1, 1]; cv = np.array(SS['curve'])
e.errorbar(cv[:, 0], cv[:, 1], cv[:, 2], fmt='o-', color='#009E73', ms=4, capsize=2, label='Twin, SrTiO$_3$ [001]')
e.axhline(SS['data_sigma_A'], color='#0072B2', ls='--', lw=1); e.axvline(SS['sourceSize'], color='#0072B2', ls=':', lw=1)
e.text(0.32, SS['data_sigma_A'] + 0.008, f"data {SS['data_sigma_A']:.3f} Å", fontsize=7, color='#0072B2')
e.set_xlabel('Profile sourceSize (Å)'); e.set_ylabel('Sr column σ (Å)'); e.set_title(f"Column width gives sourceSize ≈ {SS['sourceSize']:.2f} Å")
e.legend(loc='lower right', fontsize=7)
for k, axx in zip('abcd', ax.ravel()): panel_letter(axx, k, dx=-0.26, dy=1.04); axx.margins(0.04)
# Shows: Track B: (a) ADF image with Sr columns; (b) local exx and eyy vs x; (c) eyy and exx vs y; (d) twin column sigma vs sourceSize with the data's sigma.
# Methods:
# 1. Atomic columns in the NTNU ADF image (s007, 0.1244 Å/px from the file) located by 2D Gaussian fits; Sr sublattice = brighter one.
# 2. Each 100-px slab fitted with its own affine lattice; strain is relative to the whole-image lattice, error bars from 300 bootstrap resamples of columns.
# 3. Strain split into image-frame components (exx along the fast scan, eyy along the slow scan).
# 4. (d) TEM-view twin HAADF of SrTiO3 [001] at 200 kV, 20.4 mrad, Poisson noise, 3 frames per sourceSize; Sr column sigma measured as on the data.
fig.savefig('trackB_figure.png', dpi=200)
check_figure(fig, 'trackB_figure.png', final_width_in=7.2, min_pt=7)
plt.close(fig)
