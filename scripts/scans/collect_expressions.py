#!/usr/bin/env python3
"""How 256 people move their faces: every registered frame of Ava-256 without head pose and without the person's own
shape, into tmp/ava/moves/<id>.npz. Only the movement is left, in the rig's rest space.

  .venv/bin/python scripts/scans/collect_expressions.py        (a few minutes; finished people are skipped)
"""
import json
import multiprocessing as mp
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

import ava
import shape

OUT = ava.CACHE / 'moves'
M = None


def pose_and_weights(m, target, rest, joints, idx, iters=7, lam=3e-8):
    E = m['expression_basis']
    sub = dict(m, skinning_weights=m['skinning_weights'][:, idx])
    X, Y = rest[idx], target[idx]
    U, _, Vt = np.linalg.svd((X - X.mean(0)).T @ (Y - Y.mean(0)))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    pose = np.zeros(9)
    pose[:3] = ax / max(np.linalg.norm(ax), 1e-9) * a
    pose[6:9] = Y.mean(0) - (R @ (X.mean(0) - joints[0]) + joints[0])
    c = np.zeros(len(E))
    Es = E[:, idx].reshape(len(E), -1).T
    n = len(idx)
    reg = np.concatenate([[1e-9] * 3, [3e-6] * 3, [0] * 3, [lam] * len(E)]) * n
    for _ in range(iters):
        now = X + (Es @ c).reshape(-1, 3)
        f = lambda p: shape.apply(shape.blend(sub, *shape.transforms(p, joints)), now)
        P = f(pose)
        Jp = np.stack([(f(pose + h) - P).ravel() / 1e-5 for h in np.eye(9) * 1e-5], 1)
        Rm = shape.blend(sub, *shape.transforms(pose, joints))[:, :3, :3]
        A = np.concatenate([Jp, np.einsum('nij,njk->nik', Rm, Es.reshape(n, 3, -1)).reshape(n * 3, -1)], 1)
        dx = np.linalg.solve(A.T @ A + np.diag(reg + 1e-12), A.T @ (Y - P).ravel() - reg * np.concatenate([pose, c]))
        pose = pose + dx[:9]
        c = np.clip(c + dx[9:], 0, 1.2)
    return pose, c


def person(subject):
    out = OUT / f'{subject[-6:]}.npz'
    if out.exists():
        return subject[-6:], 0
    m = M
    skin = np.flatnonzero(m['vertex_groups'][list(m['vertex_group_names']).index('skin_exterior')] > 0.5)
    d = np.load(ava.mesh(subject))
    p = np.load(ava.CACHE / 'people' / out.name)
    rest, joints = p['rest'].astype(float), p['joints'].astype(float)
    seq = {i: q for q, i in ava.frames(subject)}
    moves, weights, names = [], [], []
    for k, frame in enumerate(d['frame_ids']):
        V = d['vertices_world'][k].astype(float) / 1000
        pose, c = pose_and_weights(m, V, rest, joints, skin[::6])
        T = shape.blend(m, *shape.transforms(pose, joints))[skin]
        moves.append(shape.apply(np.linalg.inv(T), V[skin]) - rest[skin])
        weights.append(c); names.append(seq.get(int(frame), ''))
    tmp = out.with_name(out.stem + '.part.npz')
    np.savez(tmp, moves=np.float16(np.array(moves) * 1000), weights=np.float32(weights), names=np.array(names))
    tmp.rename(out)
    return subject[-6:], len(moves)


def start():
    global M
    M = shape.load_model()


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    subs = json.loads((ava.CACHE / 'cameras.json').read_text())
    with mp.Pool(14, start) as pool:
        for k, (who, n) in enumerate(pool.imap_unordered(person, subs)):
            if k % 32 == 0:
                print(k, who, n, flush=True)
    print('done')
