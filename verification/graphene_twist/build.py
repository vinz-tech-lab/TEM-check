"""Rigid twisted bilayer graphene (no relaxation): layer 1 at 0 deg, layer 2 rotated by theta about the origin,
AA-stacked at the origin, 3.35 A apart, cut to a disk of radius R (A). Returns XYZ text."""
import numpy as np
def tbg_xyz(theta_deg, R=150.0, a=2.46, d=3.35):
    a1 = np.array([a, 0]); a2 = np.array([a / 2, a * np.sqrt(3) / 2]); basis = [np.zeros(2), (a1 + a2) / 3]
    n = int(R / a * 1.3) + 2; I, J = np.mgrid[-n:n + 1, -n:n + 1]; base = I.ravel()[:, None] * a1 + J.ravel()[:, None] * a2
    pts = np.vstack([base + b for b in basis]); pts = pts[np.hypot(*pts.T) < R]
    t = np.radians(theta_deg); Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    L1 = np.column_stack([pts, np.zeros(len(pts))]); L2 = np.column_stack([pts @ Rm.T, np.full(len(pts), d)])
    A = np.vstack([L1, L2]); lines = [str(len(A)), f'twisted bilayer graphene, {theta_deg} deg, rigid'] + [f'C {x:.4f} {y:.4f} {z:.4f}' for x, y, z in A]
    return '\n'.join(lines) + '\n', len(A)
