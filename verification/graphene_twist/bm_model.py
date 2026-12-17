"""Bistritzer-MacDonald continuum model of twisted bilayer graphene: central-band width and Dirac velocity at the
moire K point versus twist angle. hbar*v = 5.253 eV A (v ~ 0.8e6 m/s, a = 2.46 A), interlayer coupling w1 = 110 meV
(AB sites); w0 (AA sites) = w1 (rigid, original BM) or 0.8 w1 (with lattice relaxation)."""
import numpy as np, json
A = 2.46; HV = 5.253; W1 = 0.110; KD = 4 * np.pi / (3 * A)
def bands(theta_deg, w0, w1=W1, kpts=None, nshell=5, nb=2):
    kt = 2 * KD * np.sin(np.radians(theta_deg) / 2)
    q = kt * np.array([[0, -1], [np.sqrt(3) / 2, 0.5], [-np.sqrt(3) / 2, 0.5]])
    b1, b2 = q[1] - q[0], q[2] - q[0]
    G = np.array([i * b1 + j * b2 for i in range(-nshell, nshell + 1) for j in range(-nshell, nshell + 1) if abs(i) + abs(j) + abs(i + j) <= 2 * nshell])
    N = len(G); w = np.exp(2j * np.pi / 3)
    T = [w0 * np.eye(2) + w1 * np.array([[0, np.conj(w) ** j], [w ** j, 0]]) for j in range(3)]
    sx = np.array([[0, 1], [1, 0]]); sy = np.array([[0, -1j], [1j, 0]])
    # layer-2 sites are G + q1; coupling where (G_l1) - (G'_l2 + q1) = -q_j shifts: layer2 = layer1 site + q_j
    out = []
    for k in kpts:
        H = np.zeros((4 * N, 4 * N), complex)
        for i, g in enumerate(G):
            p1 = k + g; p2 = k + g + q[0]
            H[2 * i:2 * i + 2, 2 * i:2 * i + 2] = HV * (p1[0] * sx + p1[1] * sy)
            H[2 * N + 2 * i:2 * N + 2 * i + 2, 2 * N + 2 * i:2 * N + 2 * i + 2] = HV * (p2[0] * sx + p2[1] * sy)
        for i, g in enumerate(G):
            for jj in range(3):
                target = g + q[jj] - q[0]
                d = np.hypot(*(G - target).T); m = np.argmin(d)
                if d[m] < 1e-6 * kt:
                    H[2 * i:2 * i + 2, 2 * N + 2 * m:2 * N + 2 * m + 2] += T[jj]
        H[2 * N:, :2 * N] = H[:2 * N, 2 * N:].conj().T
        e = np.linalg.eigvalsh(H); mid = len(e) // 2; out.append(e[mid - nb // 2 * 1 - 1 + 1 - 1:mid + 1][-2:] if False else e[mid - 1:mid + 1])
    return np.array(out), q
def scan(w0, hv=None, w1=W1, grid=None):
    global HV
    if hv: HV = hv
    rows = []
    for th in (grid if grid is not None else np.round(np.arange(0.85, 1.40, 0.025), 3)):
        kt = 2 * KD * np.sin(np.radians(th) / 2)
        q = kt * np.array([[0, -1], [np.sqrt(3) / 2, 0.5], [-np.sqrt(3) / 2, 0.5]])
        Km, Kp = np.zeros(2), -q[0]                              # the two Dirac points (layer 1 at k = 0, layer 2 at k = -q1)
        Gm = np.array([kt * np.sqrt(3) / 2, kt / 2])             # centre of the moire Brillouin zone
        path = np.vstack([np.linspace(Km, Kp, 12), np.linspace(Kp, Gm, 12), np.linspace(Gm, Km, 12)])
        e, _ = bands(th, w0, w1=w1, kpts=path)
        width = (e.max() - e.min()) * 1000
        dk = 1e-4; ev = bands(th, w0, w1=w1, kpts=[Km + [dk, 0]])[0][0]
        vrel = (ev[1] - ev[0]) / 2 / (HV * dk)
        rows.append((th, width, abs(vrel)))
    return np.array(rows)
if __name__ == '__main__':
    res = {}; grid = np.round(np.arange(0.90, 1.36, 0.01), 3)
    for lab, hv, w1, r0 in (('BM, v 0.8e6 m/s, w1 110 meV, rigid', 5.253, 0.110, 1.0), ('BM, v 0.8e6 m/s, w1 110 meV, relaxed (w0 0.8 w1)', 5.253, 0.110, 0.8),
                            ('v 1.0e6 m/s, w1 110 meV, relaxed', 6.582, 0.110, 0.8), ('v 0.8e6 m/s, w1 97.5 meV, relaxed', 5.253, 0.0975, 0.8)):
        r = scan(r0 * w1, hv=hv, w1=w1, grid=grid); res[lab] = r.tolist(); i = np.argmin(r[:, 1]); j = np.argmin(r[:, 2])
        win = r[r[:, 1] < 10, 0]
        print(f'{lab:52s}: flattest bands {r[i,0]:.2f} deg ({r[i,1]:.1f} meV); v -> 0 at {r[j,0]:.2f} deg; bandwidth < 10 meV for {win.min():.2f}-{win.max():.2f} deg', flush=True)
    json.dump(res, open('bm_scan.json', 'w'), indent=1)
