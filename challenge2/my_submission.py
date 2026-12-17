"""Challenge 2 submission: automatic alignment.

corrector-ronch: aberration measurement from Ronchigram speckle displacement (shadow-image optics).
  At detector angle t the Ronchigram of a thin amorphous film shows the specimen at x = grad W(t), where W is the
  probe's aberration function (a length). Change the optics by a KNOWN amount dW (here a 2 nm defocus step) and a
  speckle feature moves from t to t' such that

        grad W(t) - grad W(t') = grad dW(t')

  which is LINEAR in W's coefficients (C1, A1, B2, A2, C3, A3; 10 numbers). Local cross-correlation of small
  patches gives t' - t at ~400 points across the 45 mrad aperture, and one least-squares solve gives all ten.
  Each measurement is made around a deliberate defocus bias of +150 nm and of -150 nm and the two are averaged:
  the shadow picture is only approximately right for the wave-optical speckle, and its error is odd in the bias,
  so it cancels. Measure, subtract with the corrector knobs, repeat until the measured residual is below the
  pi/4 phase tolerance at 30 mrad. Every term is measured at once, so the classic order (C1 and A1 first, then
  B2 and A2, then C3 and A3) is not needed for convergence; the measured residuals do shrink in that order.
  Only knob changes and images are used, so the same procedure would run on a real corrector.

tem-focus-stig: TEM-view's public example (Thon-ring CTF fit) plus one calibration: near Scherzer focus the
  fit_ctf analysis reads 1.32 +/- 0.12 nm too far underfocus (measured on 30 training seeds, 200-229, against the
  true defocus). A constant bias cannot be found by changing the knob, so it is calibrated once, as one would
  calibrate any defocus measurement against a known standard, and removed from the final reading.
"""
import math

import numpy as np

# ------------------------------------------------------------------------------------------------ Ronchigram
AP_MRAD = 45.0                 # Ronchigram aperture of the task (task["target"]["aperture_mrad"])
IMG_SPAN = 1.08                # the image spans +/- 1.08 x the aperture radius
BIAS_NM = 150.0                # deliberate defocus around which each measurement is made (both signs)
STEP_NM = 2.0                  # known defocus change that makes the speckle move
MAX_ITER = 7
STOP_E = 1.0                   # stop when the measured residual is below this (units of pi/4 inside 30 mrad)

# n-fold terms as vectors (m cos n·a, m sin n·a); knob unit -> Angstrom
VEC = (("A1", 2, 1, 2, 10.0), ("B2", 1, 3, 4, 10.0), ("A2", 3, 5, 6, 10.0), ("A3", 4, 8, 9, 1e4))


def _angles(n, ap_mrad):
    thd = ap_mrad * 1e-3 * IMG_SPAN
    return ((np.arange(n) + 0.5) / n * 2 - 1) * thd


def _grad_basis(tx, ty):
    """gradient of each term of W (coefficient 1 A); order C1, A1x, A1y, B2x, B2y, A2x, A2y, C3, A3x, A3y with
    W = 1/2 t^2 (C1 + A1 cos2(p-a1)) + t^3/3 (A2 cos3(p-a2) + 3 B2 cos(p-b)) + 1/4 t^4 (C3 + A3 cos4(p-a3))"""
    t2 = tx * tx + ty * ty
    gx = np.stack([tx, tx, ty, 3 * tx * tx + ty * ty, 2 * tx * ty, tx * tx - ty * ty, 2 * tx * ty,
                   t2 * tx, tx ** 3 - 3 * tx * ty * ty, 3 * tx * tx * ty - ty ** 3], -1)
    gy = np.stack([ty, -ty, tx, 2 * tx * ty, tx * tx + 3 * ty * ty, -2 * tx * ty, tx * tx - ty * ty,
                   t2 * ty, ty ** 3 - 3 * tx * tx * ty, tx ** 3 - 3 * tx * ty * ty], -1)
    return gx, gy


def _w_angstrom(c, tx, ty):
    t2 = tx * tx + ty * ty
    return (c[0] * 0.5 * t2 + c[1] * 0.5 * (tx * tx - ty * ty) + c[2] * tx * ty + t2 * (tx * c[3] + ty * c[4])
            + c[5] / 3 * (tx ** 3 - 3 * tx * ty * ty) + c[6] / 3 * (3 * tx * tx * ty - ty ** 3)
            + c[7] * 0.25 * t2 * t2 + c[8] * 0.25 * (tx ** 4 - 6 * tx * tx * ty * ty + ty ** 4)
            + c[9] * (tx ** 3 * ty - tx * ty ** 3))


def _phase_error(c, lam_A, ref_mrad=30.0):
    """largest |chi| inside ref_mrad, in units of pi/4 (the scoring quantity)"""
    r = np.linspace(0, ref_mrad * 1e-3, 25)[1:, None]; p = np.linspace(0, 2 * np.pi, 72, endpoint=False)[None]
    w = _w_angstrom(c, r * np.cos(p), r * np.sin(p))
    return float(np.max(np.abs(2 * np.pi / lam_A * w)) / (np.pi / 4))


def _patch_shift(a, b, cy, cx, h):
    A = a[cy - h:cy + h, cx - h:cx + h]; B = b[cy - h:cy + h, cx - h:cx + h]
    w = np.outer(np.hanning(2 * h), np.hanning(2 * h))
    A = (A - A.mean()) * w; B = (B - B.mean()) * w
    sa, sb = math.sqrt((A * A).sum()), math.sqrt((B * B).sum())
    if sa < 1e-12 or sb < 1e-12:
        return None
    X = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(B)).real) / (sa * sb)
    n = 2 * h; j, i = np.unravel_index(np.argmax(X), X.shape)
    if not (1 <= j < n - 1 and 1 <= i < n - 1):
        return None

    def para(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    return (j - h + para(X[j - 1, i], X[j, i], X[j + 1, i]), i - h + para(X[j, i - 1], X[j, i], X[j, i + 1]), X[j, i])


def _equations(a, b, dW, ap_mrad, step=10, h=12, qmin=0.5):
    """least-squares rows from the displacement field between Ronchigrams a and b (b = a's optics + dW)"""
    n = a.shape[0]; c = _angles(n, ap_mrad); pix = c[1] - c[0]; rmax = 0.95 * ap_mrad * 1e-3
    pts = []
    for cy in range(h, n - h + 1, step):
        for cx in range(h, n - h + 1, step):
            if math.hypot(c[cy], c[cx]) > rmax:
                continue
            r = _patch_shift(a, b, cy, cx, h)
            if r is not None and r[2] >= qmin:
                pts.append((c[cx], c[cy], r[1] * pix, r[0] * pix, r[2]))
    if len(pts) < 20:
        return None
    tx, ty, dx, dy, q = np.array(pts).T
    g1x, g1y = _grad_basis(tx, ty); g2x, g2y = _grad_basis(tx + dx, ty + dy)
    A = np.vstack([(g1x - g2x) * q[:, None], (g1y - g2y) * q[:, None]])
    y = np.concatenate([(g2x @ dW) * q, (g2y @ dW) * q])
    return A, y


class _Knobs:
    """the corrector knobs as vectors, read from and written to the microscope"""

    def __init__(self, tem):
        self.tem = tem
        s = tem.state(); ab = s["aberrations"]
        self.df = float(s["defocus_nm"])
        self.cs = float(tem.aberrations().get("Cs_knob_um", 0.0))
        self.v = {k: np.array([ab[k] * math.cos(math.radians(n * ab[k + "a"])), ab[k] * math.sin(math.radians(n * ab[k + "a"]))])
                  for k, n, *_ in VEC}

    def apply(self, extra_df=0.0):
        kw = {k: (float(np.hypot(*self.v[k])), float((math.degrees(math.atan2(self.v[k][1], self.v[k][0])) / n) % (360 / n)))
              for k, n, *_ in VEC}
        self.tem.aberrations(Cs_um=float(self.cs), **kw)
        self.tem.set(defocus_nm=float(self.df + extra_df))

    def subtract(self, c):
        self.df -= c[0] / 10; self.cs -= c[7] / 1e4
        for k, n, ix, iy, sc in VEC:
            self.v[k] = self.v[k] - np.array([c[ix], c[iy]]) / sc


def _acq(tem):
    return np.asarray(tem.acquire().arrays["pattern"], float)


def _measure(tem, K, ap_mrad):
    """aberrations of the current knob setting (Angstrom), from +/-BIAS_NM measurements averaged"""
    est = []
    for bias in (BIAS_NM, -BIAS_NM):
        K.apply(bias); a = _acq(tem); rows, rhs = [], []
        for s in (1, -1):
            K.apply(bias + s * STEP_NM); b = _acq(tem)
            eq = _equations(a, b, np.array([s * STEP_NM * 10] + [0] * 9), ap_mrad)
            if eq is not None:
                rows.append(eq[0]); rhs.append(eq[1])
        if rows:
            c, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
            c[0] -= bias * 10
            est.append(c)
    K.apply()
    return np.mean(est, 0) if est else None


def align_corrector(tem, task):
    ap = float(task.get("target", {}).get("aperture_mrad", AP_MRAD))
    lam_A = float(tem.state().get("wavelength_pm", 2.5079)) / 100.0
    K = _Knobs(tem)
    for it in range(MAX_ITER):
        c = _measure(tem, K, ap)
        if c is None or not np.all(np.isfinite(c)):
            break
        K.subtract(c); K.apply()
        if it >= 1 and _phase_error(c, lam_A) < STOP_E:
            break
    K.apply()


# ------------------------------------------------------------------------------------------------ TEM (baseline)
GOOD_FIT = 0.4
CTF_BIAS_NM = -1.32           # fit_ctf reading minus true defocus near Scherzer focus (200 kV, calibrated)


def _ctf(tem):
    r = tem.analyze("fit_ctf")["result"]
    ok = r["score"] >= GOOD_FIT and abs(r["defocus_nm"]) > 25
    return r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"], ok


def _signed(tem, step=20):
    df1, a, ang, ok = _ctf(tem)
    knob = tem.state()["defocus_nm"]
    tem.set(defocus_nm=knob + step)
    df2, _, _, ok2 = _ctf(tem)
    tem.set(defocus_nm=knob)
    if ok2 and abs((df2 - df1) + step) < abs((df2 - df1) - step):
        df1 = -df1
    return df1, a, ang, ok


def _stig(tem, a_nm, a_deg, cap=60):
    a_nm = min(a_nm, cap)
    k = tem.state()["aberrations"]
    kx, ky = k["A1"] * math.cos(math.radians(2 * k["A1a"])), k["A1"] * math.sin(math.radians(2 * k["A1a"]))
    mx, my = a_nm * math.cos(math.radians(2 * a_deg)), a_nm * math.sin(math.radians(2 * a_deg))
    nx, ny = kx - mx, ky - my
    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))


def _move(tem, target, measured):
    tem.set(defocus_nm=tem.state()["defocus_nm"] + (target - measured))


def align_tem(tem, task):
    target = task["target"]["df_true_nm"]
    start = tem.state()["defocus_nm"]
    for off in (0, -60, 60, -120, 120):
        tem.set(defocus_nm=start + off)
        df, a, ang, ok = _signed(tem)
        if ok:
            break
    else:
        return
    _move(tem, -80, df)
    last = None
    for _ in range(4):
        df, a, ang, ok = _ctf(tem)
        if ok:
            last = df
            if a > 0.3:
                _stig(tem, a, ang)
    if last is not None:
        _move(tem, target, last)
    df, a, ang, ok = _signed(tem)
    if ok:
        _move(tem, target, df - CTF_BIAS_NM)


def align(tem, task):
    if task["id"] == "corrector-ronch":
        align_corrector(tem, task)
    elif task["id"] == "tem-focus-stig":
        align_tem(tem, task)
