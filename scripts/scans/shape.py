"""Turns one registered Ava-256 frame (GNM topology, world millimetres) into a rest shape for the rig.

The pose, identity and expression of GNM v4 are fitted to the frame. The frame is then unposed and
its expression taken away, so what is left is the person's own neutral head, vertex by vertex.
"""
import numpy as np

import ava

MODEL = ava.ROOT / 'raw_models' / 'gnm_openxr_head.npz'


def rodrigues(r):
    a = np.linalg.norm(r)
    if a < 1e-9:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def load_model():
    d = np.load(MODEL)
    return {k: d[k] for k in d.files}


def transforms(pose, joints):
    """World matrices of neck and head: pose = neck rot, head rot, translation."""
    Rn, Rh = rodrigues(pose[:3]), rodrigues(pose[3:6])
    A = np.eye(4); A[:3, :3] = Rn; A[:3, 3] = joints[0] - Rn @ joints[0] + pose[6:9]
    B = np.eye(4); B[:3, :3] = Rh; B[:3, 3] = joints[1] - Rh @ joints[1]
    return A, A @ B


def blend(m, A, H):
    w = m['skinning_weights']
    wn, wh = w[0], w[1] + w[2] + w[3]
    return wn[:, None, None] * A[None] + wh[:, None, None] * H[None]


def apply(T, V):
    return np.einsum('nij,nj->ni', T[:, :3, :3], V) + T[:, :3, 3]


def fit(m, target, iters=12, lam_id=2e-7, lam_ex=1e-4):
    """target in metres. Returns pose, identity, expression, fitted joints."""
    names = list(m['vertex_group_names'])
    grp = m['vertex_groups']
    skin = grp[names.index('skin_exterior')] > 0.5
    idx = np.flatnonzero(skin)[::3]
    T0, I, E = m['template_vertex_positions'], m['vertex_identity_basis'], m['expression_basis']
    nid, nex = len(I), len(E)
    c_id, c_ex, pose = np.zeros(nid), np.zeros(nex), np.zeros(9)
    # rigid start
    X, Y = T0[idx], target[idx]
    U, S, Vt = np.linalg.svd((X - X.mean(0)).T @ (Y - Y.mean(0)))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    pose[:3] = ax / max(np.linalg.norm(ax), 1e-9) * a
    J = m['template_joint_positions']
    pose[6:9] = Y.mean(0) - (R @ (X.mean(0) - J[0]) + J[0])
    Is = I[:, idx].reshape(nid, -1).T
    Es = E[:, idx].reshape(nex, -1).T
    sub = dict(m, skinning_weights=m['skinning_weights'][:, idx])
    for it in range(iters):
        joints = J + np.tensordot(c_id, m['joint_identity_basis'], 1)
        rest = T0[idx] + (Is @ c_id + Es @ c_ex).reshape(-1, 3)
        f = lambda p: apply(blend(sub, *transforms(p, joints)), rest)
        P = f(pose)
        r = (target[idx] - P).ravel()
        Jp = np.stack([(f(pose + h) - P).ravel() / 1e-5 for h in np.eye(9) * 1e-5], 1)
        Rm = blend(sub, *transforms(pose, joints))[:, :3, :3]
        rot = lambda Bm: np.einsum('nij,njk->nik', Rm, Bm.reshape(len(idx), 3, -1)).reshape(len(idx) * 3, -1)
        A = np.concatenate([Jp, rot(Is), rot(Es)], 1)
        n = len(idx)
        reg = np.concatenate([[1e-9] * 3, [3e-6] * 3, [0] * 3, [lam_id] * nid, [lam_ex] * nex]) * n
        x0 = np.concatenate([pose, c_id, c_ex])
        dx = np.linalg.solve(A.T @ A + np.diag(reg + 1e-12), A.T @ r - reg * x0)
        pose = pose + dx[:9]; c_id = c_id + dx[9:9 + nid]
        c_ex = np.clip(c_ex + dx[9 + nid:], 0, 1)
    joints = J + np.tensordot(c_id, m['joint_identity_basis'], 1)
    full = T0 + np.tensordot(c_id, I, 1) + np.tensordot(c_ex, E, 1)
    P = apply(blend(m, *transforms(pose, joints)), full)
    err = np.linalg.norm(P - target, axis=1)[skin]
    return pose, c_id, c_ex, joints, float(np.sqrt((err ** 2).mean()))


def rest_shape(m, target):
    pose, c_id, c_ex, joints, rms = fit(m, target)
    T = blend(m, *transforms(pose, joints))
    inv = np.linalg.inv(T)
    rest = apply(inv, target) - np.tensordot(c_ex, m['expression_basis'], 1)
    model = m['template_vertex_positions'] + np.tensordot(c_id, m['vertex_identity_basis'], 1)
    # Eyeballs keep the model's shape (the frame may look aside) at the scan's place
    w = m['skinning_weights']
    for j in (2, 3):
        e = w[j] > 0.5
        shift = rest[e].mean(0) - model[e].mean(0)
        # the mean of a slightly turned ball is still close to its centre
        rest[e] = model[e] + shift
        joints[j] += shift
    return rest, joints, dict(pose=pose, identity=c_id, expression=c_ex, rms_mm=rms * 1000)


if __name__ == '__main__':
    import json, sys, time
    m = load_model()
    subs = json.loads((ava.CACHE / 'cameras.json').read_text())
    for who in sys.argv[1:]:
        t = time.time()
        s = [x for x in subs if x.endswith(who)][0]
        d = np.load(ava.mesh(s))
        seq = {i: q for q, i in ava.frames(s)}
        ids = [int(x) for x in d['frame_ids']]
        k = ([k for k, i in enumerate(ids) if seq.get(i) == 'EXP_neutral_peak'] or [int(np.argmin(np.linalg.norm(d['expression'], axis=1)))])[0]
        rest, joints, info = rest_shape(m, d['vertices_world'][k] / 1000)
        ex = info['expression']
        print(who, ids[k], 'model rms mm', round(info['rms_mm'], 2), 'pose', info['pose'][:6].round(2),
              'expr', [(m['expression_names'][i], round(float(ex[i]), 2)) for i in np.argsort(-ex)[:8]],
              'offset rms mm', round(float(np.sqrt(((rest - m['template_vertex_positions']) ** 2).sum(1).mean())) * 1000, 2), round(time.time() - t, 1), 's')
