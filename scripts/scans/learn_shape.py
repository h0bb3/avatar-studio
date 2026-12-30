#!/usr/bin/env python3
"""Learns how real heads vary: mean and principal shapes of the collected scans (left-right mirrored
so the space is symmetric). Prints how well it describes people it has never seen, next to GNM's own modes.
Writes tmp/ava/shape_model.npz, which build_gnm_assets.py turns into the identity asset."""
import sys

import numpy as np

import ava
import shape

HELD_OUT = {'KJJ701', 'JPG686', 'DOT682', 'BUS250', 'HNU630', 'ZUS575', 'TXE513', 'IBQ026', 'QZP994', 'FPK790', 'HWN858', 'INQ807'}


def skull_align(X, ref, idx, w):
    """Rigid motion (no scale) of X onto ref, weighted over idx."""
    a, b = X[idx], ref[idx]
    ca, cb = np.average(a, 0, w), np.average(b, 0, w)
    U, _, Vt = np.linalg.svd(((a - ca) * w[:, None]).T @ (b - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def lip_gap(V, G):
    """How far the lips are apart, in m, as their points stand; below 0 they cut into each other."""
    near = [abs(V[:, 0] - x) < .002 for x in (-.012, -.006, 0, .006, .012)]
    return np.mean([V[n & G('upper_lip'), 1].min() - V[n & G('lower_lip'), 1].max() for n in near])


def relax(V, m, G):
    """Resting lips are closed (the registrations leave a slit of a millimetre) and the lids rest on the iris.
    The lips are pressed as far into each other as the template's: export_shape.py takes that back (`unpress`)."""
    names = [str(s) for s in m['expression_names']]; toward, lid_l, lid_r = (m['expression_basis'][names.index(k)] for k in ('lips_toward', 'eyes_closed_l', 'eyes_closed_r'))
    target = lip_gap(m['template_vertex_positions'], G)
    a = 0.
    for _ in range(4):
        g = lip_gap(V + a * toward, G); a += (g - target) / 30e-3
    return V + np.clip(a, -.15, .15) * toward + .06 * (lid_l + lid_r)


def people(m):
    """Everybody's resting head with lips and lids relaxed, laid on each other where the rig's head sits: heads, joints, ids."""
    T, mir = m['template_vertex_positions'].astype(float), m['mirror_indices']
    names = list(m['vertex_group_names']); G = lambda n: m['vertex_groups'][names.index(n)] > .5
    face = G('skin_exterior') & (T[:, 2] > .03) & (T[:, 1] > .19)
    X, J, ids = [], [], []
    for f in sorted((ava.CACHE / 'people').glob('*.npz')):
        z = np.load(f)
        if z['rms'] > 9:
            print('skip', f.stem, 'rms', float(z['rms'])); continue
        X.append(relax(z['rest'].astype(float), m, G)); J.append(z['joints'].astype(float)); ids.append(f.stem)
    X, J = np.array(X), np.array(J)
    print(len(X), 'people')
    idx = np.flatnonzero(face)
    ref = T.copy()
    for _ in range(3):
        for i in range(len(X)):
            R, t = skull_align(X[i], ref, idx, np.ones(len(idx)))
            X[i] = X[i] @ R.T + t; J[i] = J[i] @ R.T + t
        ref = X.mean(0); ref = (ref + ref[mir] * [-1, 1, 1]) / 2
        # keep the whole set where the rig's head sits
        R, t = skull_align(ref, T, idx, np.ones(len(idx))); ref = ref @ R.T + t
    return X, J, ids


def main():
    m = shape.load_model()
    T, mir = m['template_vertex_positions'].astype(float), m['mirror_indices']
    names = list(m['vertex_group_names']); G = lambda n: m['vertex_groups'][names.index(n)] > .5
    ext = G('skin_exterior')
    face = ext & (T[:, 2] > .03) & (T[:, 1] > .19)
    X, J, ids = people(m)
    train = np.array([i not in HELD_OUT for i in ids])
    flipJ = lambda j: j[:, [0, 1, 3, 2]] * [-1, 1, 1]
    A = np.concatenate([X[train], X[train][:, mir] * [-1, 1, 1]]); AJ = np.concatenate([J[train], flipJ(J[train])])
    # A head far from all others is a failed registration
    mean = np.median(A, 0)
    dist = np.sqrt(((A - mean) ** 2).sum(2)[:, face].mean(1)) * 1000
    ok = dist < np.median(dist) * 2.2
    print('left out as failed:', [np.array(ids)[train][i] for i in np.flatnonzero(~ok[:train.sum()])])
    A, AJ = A[ok], AJ[ok]
    mean, meanJ = A.mean(0), AJ.mean(0)
    w = np.where(ext, 1., .15); w[face] = 2.; w[T[:, 1] < .17] = .3
    D = ((A - mean) * w[:, None]).reshape(len(A), -1)
    val, vec = np.linalg.eigh(D @ D.T)
    o = np.argsort(-val); val, vec = val[o], vec[:, o]
    K = min(100, len(A) - 1)
    coef = vec[:, :K] * np.sqrt(len(A))                      # unit variance
    basis = np.tensordot(coef.T, A - mean, 1) / len(A)
    jbasis = np.tensordot(coef.T, AJ - meanJ, 1) / len(A)
    print('variance held by 16/32/64/100:', [round(float(val[:k].sum() / val.sum()), 4) for k in (16, 32, 64, 100)])

    if (~train).any():
        gi, gT = m['vertex_identity_basis'], T
        def recon(B, mu, x, k, lam):
            b = B[:k, face].reshape(k, -1).T; r = (x - mu)[face].ravel()
            c = np.linalg.solve(b.T @ b + lam * np.eye(k), b.T @ r)
            return np.sqrt(((r - b @ c).reshape(-1, 3) ** 2).sum(1).mean()) * 1000, np.abs(c).max()
        for name, B, mu in (('scans', basis, mean), ('GNM', gi, gT)):
            for k in (25, 64, 100):
                if k <= len(B):
                    e = np.array([min(recon(B, mu, x, k, l) for l in (1e-6, 1e-5))for x in X[~train]])
                    print(f'{name:5s} {k:3d} modes, unseen faces: {e[:,0].mean():.2f} mm (worst {e[:,0].max():.2f}), largest coefficient {e[:,1].mean():.1f}')
        print(f'mean face only: scans {np.mean([np.sqrt(((x-mean)[face]**2).sum(1).mean())*1000 for x in X[~train]]):.2f} mm, GNM {np.mean([np.sqrt(((x-T)[face]**2).sum(1).mean())*1000 for x in X[~train]]):.2f} mm')
    np.savez(ava.CACHE / 'shape_model.npz', mean=np.float32(mean), basis=np.float32(basis), joints=np.float32(meanJ), jbasis=np.float32(jbasis))


if __name__ == "__main__":
    main()
