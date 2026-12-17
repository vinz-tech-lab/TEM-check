import glob as _glob, os, pathlib, json, numpy as np
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
E = json.load(open('mof_eels_unmix.json')); B = json.load(open('bragg_shell_summary.json'))
cols = {'300': '#1f4e79', '200': '#2e86c1', '80': '#a0a0a0'}; mk = {'300': 'o', '200': 's', '80': '^'}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.6))
# a: EELS carboxylate peak vs dose, with fits
for kV in ('300', '200', '80'):
    d = E[kV]; D = np.array(d['D']); h = 1 - np.array(d['q']); d['Dc_fit'] = d['Dc_fit_continuous']; d['residual'] = 0.0
    ax[0].plot(D, h, mk[kV], ms=3.5, color=cols[kV], mfc='white' if kV == '80' else cols[kV])
    x = np.linspace(0, 40, 200); ax[0].plot(x, d['residual'] + (1 - d['residual']) * np.exp(-x / d['Dc_fit']), '-', lw=1, color=cols[kV])
    ax[0].text(0.97, {'300': 0.80, '200': 0.70, '80': 0.60}[kV], f"{kV} kV: {d['Dc_fit']:.1f} ({d['Dc_twin']:.1f})", transform=ax[0].transAxes, ha='right', fontsize=7, color=cols[kV] if kV != '80' else '#6B6B6B')
ax[0].set_xlabel('accumulated dose (e$^-$/Å$^2$)'); ax[0].set_ylabel('undamaged fraction 1 − q (C K edge)')
ax[0].set_title('EELS gives Dc', loc='left'); ax[0].set_xlim(-1, 42); ax[0].margins(y=0.05)
ax[0].text(0.98, 0.98, 'fit Dc (twin Dc)', transform=ax[0].transAxes, ha='right', va='top', fontsize=7, color='#6B6B6B')
# b: Bragg 1/e dose by resolution vs the EELS dose scale (300 kV)
sh = B['300']; g = np.array([v['g_mean'] for v in sh.values()]); De = np.array([v['D_1e'] for v in sh.values()])
ax[1].plot(1 / g, De, 'o-', color='#1f4e79', ms=4, lw=1)
dd = np.linspace(1.3, 6, 50); ax[1].plot(dd, -12.08 * np.log(1 - dd / (14 * np.pi)), '--', color='#6B6B6B', lw=0.8)
ax[1].axhline(12.08, color='#c0392b', lw=0.8); ax[1].text(1.4, 10.6, 'Dc in metadata, 12.1', fontsize=7, color='#a93226')
ax[1].set_yscale('log'); ax[1].set_yticks([0.5, 1, 2, 5, 10]); ax[1].set_yticklabels(['0.5', '1', '2', '5', '10'])
ax[1].set_xlabel('reflection spacing d (Å)'); ax[1].set_ylabel('1/e Bragg-fading dose (e$^-$/Å$^2$)')
ax[1].set_title('Lattice dies 7-25× sooner', loc='left'); ax[1].set_ylim(0.3, 20); ax[1].set_xlim(1.2, 6.3)
ax[1].text(2.4, 0.4, 'dashed: 7q Å jitter', fontsize=7, color='#6B6B6B')
# c: graphene knock-on, atoms removed in 8 s from a 6 nm field
gr = {'80 kV': [0, 0, 0], '200 kV': [17, 100, 265], '300 kV': [None, 232, None]}; rates = [500, 2500, 6700]
ax[2].plot(rates, gr['200 kV'], 's-', color='#2e86c1', ms=4, lw=1); ax[2].plot([2500], [232], 'o', color='#1f4e79', ms=4)
ax[2].plot([500, 2000], [0, 0], '^', color='#a0a0a0', mfc='white', ms=4)
ax[2].text(4600, 60, '200 kV', fontsize=7, color='#2e86c1', ha='left', va='top'); ax[2].text(2700, 232, '300 kV', fontsize=7, color='#1f4e79', va='center')
ax[2].text(2100, 18, '80 kV: none', fontsize=7, color='#6B6B6B', va='bottom')
ax[2].set_xlabel('dose setting (e$^-$/Å$^2$ per image)'); ax[2].set_ylabel('C atoms sputtered in 8 s')
ax[2].set_title('Knock-on only above 86 kV', loc='left'); ax[2].margins(0.06)
for a_, l in zip(ax, 'abc'): panel_letter(a_, l)
fig.savefig('beam_damage.png')
check_figure(fig, 'beam_damage.png', final_width_in=7.2, min_pt=7)
