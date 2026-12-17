# EELS thickness and the instrument calibration

Twin (`thickness_calib.py`, Si 40 nm, 200 kV, β 20 mrad, log-ratio t/λ = 0.3612):
- t/λ is unchanged (≤ 0.2 %) by camLCal 0.9–1.1, magCal, Cs, sourceSize, convTEM and the probe convergence α 5–40 mrad.
  The twin uses the nominal β and the Malis form λ ∝ 1/ln(2βE₀/E_m), with no camera-length calibration and no α.
- Only β (as set) and dE move it: β 10/40 mrad → ×0.890/×1.110 (Malis predicts 0.885/1.115); dE 1.2 eV → +0.55 %
  (zero-loss tail past the first minimum, a property of the log-ratio method).
- Metadata `t_over_lambda` (0.3575) stays fixed when β changes: it is the reference-β value, not what the spectrum measures.

What a real instrument adds (`real_bias.py`, Lorentzian angular distribution consistent with the twin's Malis form):
- β_true = β_nominal / camLCal. Mystery-A's camLCal 1.047 → β 19.1 mrad → t/λ −0.76 %; camLCal 0.9–1.1 → +1.8 to −1.7 %.
  Small: calibrate β (or the camera length) when thickness must be better than ~2 %.
- Convergence: at α = 22 mrad, β = 20 mrad (the twin's STEM-EELS default) a real spectrometer collects 20 % less
  inelastic scattering (α 30 → −53 %, α 10 → −1.2 %). The twin ignores this, so its thickness at α ≳ β is about 25 %
  higher than a real instrument would report. Use β ≥ 2α, or apply an α–β correction to the mean free path.
