# Beam damage measured from EELS and diffraction (Challenge 5 bonus, Challenge 4 findings)

| Script | What it measures | Result |
| --- | --- | --- |
| `mof_eels_unmix.py` | UiO-66 C K edge unmixed into pristine + fully damaged spectra → damage q, versus accumulated dose, 300/200/80 kV | Dc 12.09±0.11 / 9.55±0.06 / 5.12±0.04 e⁻/Å² against the twin's 12.08 / 9.69 / 5.06 (0.1–1.4 %); q comes out in exact 1/40 steps |
| `mof_eels3.py` | first version: height of the 288.5 eV carboxylate peak | 12.3 / 9.4 / 5.3 (2–6 %, baseline bias from the overlapping π* and σ* features); superseded |
| `mof_eels2.py` | Is the spectrum refreshed while damage advances? | No: the served spectrum stays at the state of the last EELS-setting change (twin bug) |
| `probe6.mjs` + `bragg_shell_*.json` | Noise-free Bragg intensity by resolution shell versus damage q | 1/e fading at q = 1/(14πg): 0.04–0.14 Dc for d = 1.5–5.5 Å; jitter 6.8·q Å per axis |
| `bragg_track2.py` | Same, from scripted kit patterns | 1/e fading at 0.07–0.19 Dc (strongest reflections) |
| `probe5.mjs`, `ch5_twin.py` | Graphene knock-on and bio mass loss under the Challenge 5 protocol | 80 kV: no sputtering of pristine lattice; 200 kV ≈ 0.005 atoms/s per unit dose setting (6 nm field), 300 kV ×2.3; bio changes smoothly with dose, no threshold |

Dose axis: the twin's own accumulation, 0.5 × dose setting per simulated second (js/sim.js radiolysis), not the
footprint's `dose_rate_e_per_A2_s` (= dose setting per 1 s), which is twice as large.

Twin findings (TEM-view 54f8bba):
1. EELS is not recomputed when radiolysis advances: `invalidate('damage')` refreshes tem, stem, diff and probe but not
   eels. Workaround: toggle an EELS setting (e.g. exposure 1 ↔ 1.001 s) before each reading.
2. Dose bookkeeping differs by a factor 2 between the damage model (0.5·dose/s) and the footprint metadata (dose/s);
   `dose_over_critical` therefore overstates the damage by 2×.
3. The dose setting is clamped to 0.5–20000 (requests of 0 or 0.4 run at 0.5).
4. `acquire()` without `steps` advances 12 frames (0.6 s), so each default acquisition adds 0.3 × dose e⁻/Å² of damage.
5. The acquired EELS spectrum is the mean of all readouts since the last setting change; with the realistic-mode zero-loss drift (5 meV/s) it lags at half the drift and broadens 0.30 → 0.61 eV over 120 s. Reset (toggle a setting) before each reading. See `challenge4/zlp/`.
6. The critical dose in the metadata is the dose scale of the chemistry (q), not of the lattice: with 7·q Å of
   random displacement the Bragg spots fade 7–26× sooner, in proportion to d (the empirical form of resolution-dependent fading).
