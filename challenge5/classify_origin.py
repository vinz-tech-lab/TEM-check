"""Challenge 5: sample, instrument or beam?

    python classify_origin.py <data folder> predictions.csv

Each decision is a rule a microscopist would use, applied in this order:

1. BEAM, from the physics of damage (no image needed):
   - UiO-66 (mof) is radiolysis-sensitive at any dose used here.
   - Graphene at a voltage above the ~86 kV knock-on threshold of carbon in the lattice loses atoms; below it, only
     edge atoms can go and a pristine lattice survives.
   - Apoferritin in ice degrades once the series dose (dose rate x 10 s) passes ~12 e/A^2, the order of the critical
     dose of proteins in vitreous ice at 300 kV.
   - Au, Si and SrTiO3 are not beam-sensitive at these doses.
2. INSTRUMENT, from what does not follow the specimen:
   - hot pixels: brighter than all 8 neighbours and far above Poisson noise, at the same detector pixel in the last
     two frames;
   - a gain column or row: the same column or row off by >= 30 % with the same sign in the last two frames;
   - unlogged drift: after registering to the stage log, low-pass frames (lattice removed) still move by >= 1.2 A
     (not used for SrTiO3, whose coarse lattice makes the shift ambiguous);
   - an optical step (focus or astigmatism): the change of the power spectrum between two frames, with its
     separable part g(kx)+h(ky) removed (that part is interpolation blur from stage moves and gain), split into a
     rotationally symmetric part (focus: the Thon rings move) and a cos/sin 2phi part (astigmatism); for apoferritin
     also the change of image contrast (weak-phase contrast follows defocus). Each is compared with what is normal
     for the same specimen at the same point in the series (median and spread over all its non-beam series; no
     labels used) and flagged at a robust z >= 4.5.
3. SAMPLE otherwise.

The output adds three columns the scorer ignores: the evidence, the onset frame of an instrument event, and a
confidence ("clear" or "borderline", the latter within a factor 1.5 of a threshold).
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage

HOT_PIXELS, GAIN, DRIFT_A, Z_STEP = 3, 0.30, 1.2, 4.5
KNOCK_ON_KV, BIO_DOSE = 86.0, 12.0


# ------------------------------------------------------------------------------------------------ helpers
def fshift(a, dx, dy):
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def shift_between(a, b):
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    c = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)
    j, i = np.unravel_index(np.argmax(c), c.shape); n = c.shape[0]

    def p(m, z, q):
        d = m - 2 * z + q
        return 0.0 if d == 0 else 0.5 * (m - q) / d
    dy = j - n // 2 + p(c[j - 1, i], c[j, i], c[(j + 1) % n, i]); dx = i - n // 2 + p(c[j, i - 1], c[j, i], c[j, (i + 1) % n])
    return -dx, -dy


def power2d(a):
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return ndimage.gaussian_filter(np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * w))) ** 2, 2.0)


# ------------------------------------------------------------------------------------------------ features
def features(frames, stage_nm, pixel_A):
    f = frames.astype(float); n = f.shape[1]; px = stage_nm * 10 / pixel_A
    # detector defects
    hot = []
    for a in f:
        nb = ndimage.maximum_filter(a, footprint=np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])); med = ndimage.median_filter(a, 5)
        hot.append((a > 1.6 * nb) & ((a - med) > 8 * np.sqrt(np.maximum(med, 1))))
    hot = np.array(hot)
    nhot = int((hot[-1] & hot[-2]).sum())
    hot_onset = next((i for i in range(len(f)) if (hot[i] & hot[-1]).sum() >= HOT_PIXELS), None)

    def dev(a, ax):
        m = a.mean(ax); return m / ndimage.median_filter(m, 7) - 1
    cd = np.array([dev(a, 0) for a in f]); rd = np.array([dev(a, 1) for a in f])
    pers = lambda d: float(np.max(np.where(np.sign(d[-1]) == np.sign(d[-2]), np.minimum(abs(d[-1]), abs(d[-2])), 0)))
    gain = max(pers(cd), pers(rd))
    gi = int(np.argmax(np.abs(cd[-1]))) if pers(cd) >= pers(rd) else None
    gain_onset = None
    if gi is not None:
        gain_onset = next((i for i in range(len(f)) if abs(cd[i][gi]) >= 0.5 * abs(cd[-1][gi])), None)
    # unlogged drift, on low-pass frames
    lp = [ndimage.gaussian_filter(a / a.mean(), 3.0) for a in f]; t = int(np.ceil(np.abs(px).max())) + 6
    drift = []
    for j in range(1, len(f)):
        b = fshift(lp[j], *(px[j] - px[0])); dx, dy = shift_between(lp[0][t:-t, t:-t], b[t:-t, t:-t]); drift.append(np.hypot(dx, dy) * pixel_A)
    drift = np.array(drift)
    # optical changes between consecutive frames
    P = [np.log(power2d(a / a.mean()) + 1e-12) for a in f]
    y, x = np.indices((n, n)); r = np.hypot(x - n // 2, y - n // 2); m = (r > 4) & (r < n // 2 - 3)
    rb = r.astype(int); ph = np.arctan2(y - n // 2, x - n // 2); w = m.astype(float)
    cnt = np.maximum(np.bincount(rb.ravel(), w.ravel()), 1); sel = (np.arange(len(cnt)) > 4) & (np.arange(len(cnt)) < n // 2 - 3)
    ring, astig = [], []
    for i in range(len(f) - 1):
        R = np.where(m, P[i + 1] - P[i], np.nan)
        with warnings.catch_warnings():               # rows/columns outside the annulus are empty: their mean is NaN, masked below
            warnings.simplefilter("ignore", RuntimeWarning)
            res = R - np.nanmean(R, 0)[None, :] - np.nanmean(R, 1)[:, None] + np.nanmean(R)
        v = np.nan_to_num(np.where(m, res, 0))
        rad = np.bincount(rb.ravel(), (v * w).ravel()) / cnt
        c2 = np.bincount(rb.ravel(), (v * w * np.cos(2 * ph)).ravel()) / cnt * 2
        s2 = np.bincount(rb.ravel(), (v * w * np.sin(2 * ph)).ravel()) / cnt * 2
        ring.append(float(np.sqrt(np.mean(rad[sel] ** 2)))); astig.append(float(np.sqrt(np.mean((c2[sel] ** 2 + s2[sel] ** 2) / 2))))
    c = f.std((1, 2)) / f.mean((1, 2))
    return dict(nhot=nhot, hot_onset=hot_onset, gain=gain, gain_onset=gain_onset, drift=drift,
                ring=np.array(ring), astig=np.array(astig), contrast=np.log(c[1:] / c[:-1]))


# ------------------------------------------------------------------------------------------------ rules
def beam_prior(case):
    s, kV, rate = case["specimen"], float(case["kV"]), float(case["dose_e_per_A2_per_s"])
    if s == "mof": return True, "UiO-66 is radiolysis-sensitive"
    if s == "gr": return kV > KNOCK_ON_KV, f"graphene at {kV:.0f} kV ({'above' if kV > KNOCK_ON_KV else 'below'} the ~86 kV knock-on threshold)"
    if s == "bio":
        D = rate * 10; return D > BIO_DOSE, f"series dose {D:.1f} e/A^2 ({'above' if D > BIO_DOSE else 'below'} ~12 e/A^2 critical dose)"
    return False, f"{s} is not beam-sensitive at these doses"


def norms(cases, F):
    """per specimen and frame pair: median and robust spread of each optical change over its non-beam series"""
    out = {}
    for s in {c["specimen"] for c in cases}:
        ks = [c["case"] for c in cases if c["specimen"] == s and not beam_prior(c)[0]]
        if not ks: continue
        for key in ("ring", "astig", "contrast"):
            A = np.array([F[k][key] for k in ks]); med = np.median(A, 0); mad = 1.4826 * np.median(np.abs(A - med), 0)
            out[(s, key)] = (med, np.maximum(mad, 0.25 * np.abs(med) + 1e-3))
    return out


def decide(case, x, N):
    beam, why = beam_prior(case)
    if beam: return "beam", why, "", "clear"
    border = lambda v, t: "borderline" if v < 1.5 * t else "clear"
    if x["nhot"] >= HOT_PIXELS:
        return "instrument", f"{x['nhot']} hot pixels fixed in the detector frame", x["hot_onset"], border(x["nhot"], HOT_PIXELS)
    if x["gain"] >= GAIN:
        return "instrument", f"detector column/row off by {x['gain'] * 100:.0f} %", x["gain_onset"], border(x["gain"], GAIN)
    s = case["specimen"]
    if s != "sto" and x["drift"].max() >= DRIFT_A:
        j = int(np.argmax(x["drift"] >= DRIFT_A)) + 1
        return "instrument", f"unlogged drift of {x['drift'].max():.1f} A", j, border(x["drift"].max(), DRIFT_A)
    keys = ("ring", "astig", "contrast") if s == "bio" else ("ring", "astig")
    best = (0.0, None, None)
    for key in keys:
        med, mad = N[(s, key)]; z = np.abs(np.array(x[key]) - med) / mad
        if z.max() > best[0]: best = (float(z.max()), key, int(np.argmax(z)) + 1)
    z, key, onset = best
    if z >= Z_STEP:
        kind = {"ring": "focus step (Thon rings moved)", "astig": "astigmatism step", "contrast": "focus step (contrast changed)"}[key]
        return "instrument", f"{kind}, z = {z:.1f}", onset, border(z, Z_STEP)
    return "sample", f"everything follows the stage log (largest optical z = {z:.1f})", "", "borderline" if z >= Z_STEP / 1.5 else "clear"


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), sys.argv[2]
    cases = list(csv.DictReader(open(data / "cases.csv")))
    F = {}
    for c in cases:
        d = np.load(data / c["file"]); F[c["case"]] = features(d["frames"], d["stage_nm"], float(c["pixel_A"]))
    N = norms(cases, F)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "origin", "evidence", "onset_frame", "confidence"])
        for c in cases:
            w.writerow([c["case"], *decide(c, F[c["case"]], N)])
    print(f"wrote {len(cases)} predictions to {out}")
