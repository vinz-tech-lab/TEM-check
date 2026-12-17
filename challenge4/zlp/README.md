# Zero-loss peak as a measure of the energy spread dE

- FWHM = hypot(dE, 0.05 eV spectrometer) in the twin; dE = sqrt(FWHM² − 0.05²) recovers dE to ≤ 0.006 eV over
  0.05–1.5 eV at 0.01 eV/channel, 1 pA, **0.001 s** exposure (`zlp_fix.py`).
- At 1 pA and 0.01 s the peak saturates (saturated_channels 3–8) for dE < 0.2 eV at 0.01 eV/ch and dE < 0.8 eV at
  0.05 eV/ch, inflating the FWHM by up to 2.7×. Always check `saturated_channels == 0`. The current does not go below
  1 pA (0.1 pA gives the same counts), so shorten the exposure.
- Realistic mode: zero loss drifts 5 meV/s; the acquired spectrum averages all readouts since the last reset, so its
  centre moves at 2.5 meV/s and the FWHM grows 0.30 → 0.38 → 0.61 eV after 60 / 120 s. Toggling any EELS setting
  before each reading resets it (FWHM stays 0.304 eV, centre tracks 5 meV/s).
- Metadata `zero_loss_fwhm_eV` gives hypot(dE, 0.05) exactly, the true value, useful only for closed-loop checks.
- Challenge 1 Track A has no spectrum, so the ZLP cannot break the Cc/dE degeneracy there; on a real microscope
  (Track B) a ZLP at the same gun settings pins dE, and the image focal spread then gives Cc.
