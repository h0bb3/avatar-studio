#!/usr/bin/env python3
"""Learns how real faces move from the frames of collect_expressions.py -> tmp/ava/moves_model.npz

Every frame is a mix of the rig's 68 expressions. Here the expressions themselves are corrected until they fit how
people really move (a smile lifts the cheeks). Only what all of them share is kept.

  .venv/bin/python scripts/scans/learn_moves.py       (about a minute)
"""
import json

import numpy as np

import ava
import shape
from learn_shape import HELD_OUT

STEPS = 80
PRICE = 0.12


def data(m, skin, mirror):
    """Every frame and its mirror image: movement (mm), first weights, person."""
    flip = np.array([1, 1, 1], np.float32) * [-1, 1, 1]
    D, C, who, test = [], [], [], []
    files = sorted(p for p in (ava.CACHE / 'moves').glob('*.npz') if 'part' not in p.name)
    for k, f in enumerate(files):
        d = np.load(f)
        x = d['moves'].astype(np.float32)
        w = d['weights']
        good = np.isfinite(x).all((1, 2))
        x, w = x[good], w[good]
        D.append(x.reshape(len(x), -1)); C.append(w); who.append(np.full(len(x), k)); test.append(np.full(len(x), f.stem in HELD_OUT))
    return np.concatenate(D), np.concatenate(C), np.concatenate(who), np.concatenate(test), len(files)


def weights(D, E, C, some, price=PRICE, allowed=1.2):
    """Weights 0..1.2 of the expressions E (shapes x coordinates) that give D, by projected gradient steps. Few and
    small: each has a price, or left and right, up and down cancel out and no expression means anything any more."""
    A = E[:, some] @ E[:, some].T
    own = np.maximum(np.diag(A), 1.0)
    b = D[:, some] @ E[:, some].T - price * own
    H = A + 0.03 * np.diag(own)
    d = np.sqrt(np.diag(H)); H = H / d[:, None] / d; b = b / d
    step = 1 / np.linalg.eigvalsh(H)[-1]
    x = C * d; y, t = x, 1.0
    for _ in range(STEPS):
        new = np.clip(y - step * (y @ H - b), 0, allowed * d)
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = new + (t - 1) / t2 * (new - x); x, t = new, t2
    x = (x / d).astype(np.float32)
    # The price chooses the expressions; how strong they are is then settled without it
    return weights(D, E, x, some, 0, np.where(x > .02, np.float32(1.2), 0)) if price else x


def ridge(F, R, lam):
    return np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1], dtype=np.float32), F.T @ R).astype(np.float32)


def rms(R):
    return float(np.sqrt((R ** 2).sum(1) / (R.shape[1] / 3)).mean())


def main():
    rng = np.random.default_rng(1)
    m = shape.load_model()
    names = [str(x) for x in m['expression_names']]
    grp = {str(n): g > .5 for n, g in zip(m['vertex_group_names'], m['vertex_groups'])}
    skin = np.flatnonzero(grp['skin_exterior'])
    T = m['template_vertex_positions'][skin]
    # Only the face moves here: not ears, back of the head or throat, where the registration is loose
    face = np.flatnonzero((T[:, 2] > .035) & (T[:, 1] > .160) & ~grp['ears'][skin])
    D, C, who, test, people = data(m, skin, m['mirror_indices'])
    cols = (face[:, None] * 3 + np.arange(3)).ravel()
    D = D[:, cols]
    E0 = (m['expression_basis'][:, skin][:, face] * 1000).reshape(len(names), -1).astype(np.float32)
    # Mirror image of every shape
    back = {v: i for i, v in enumerate(skin[face])}
    mir = np.array([back.get(v, -1) for v in m['mirror_indices'][skin[face]]])
    ok = mir >= 0; mir = np.where(ok, mir, np.arange(len(mir)))
    swap = lambda n: n.replace('left', '#').replace('right', 'left').replace('#', 'right') if 'left' in n or 'right' in n else \
        n[:-1] + ('r' if n[-1] == 'l' else 'l') if n[-2:] in ('_l', '_r') else \
        n[:-2] + ('r' if n[-2] == 'l' else 'l') + n[-1] if n[-3:] in ('_lt', '_rt', '_lb', '_rb') else n
    # look_left_l <-> look_right_r
    pair = [names.index(n2) if (n2 := (swap(n)[:-1] + {'l': 'r', 'r': 'l'}[n[-1]] if n.startswith('eyes_look_') and ('left' in n or 'right' in n) else swap(n))) in names else i for i, n in enumerate(names)]
    def mirrored(X):
        Y = X.reshape(len(X), -1, 3)[:, mir] * np.array([-1, 1, 1], np.float32)
        return Y.reshape(len(X), -1)
    train = ~test
    some = np.sort(rng.choice(len(cols), 6000, replace=False))
    E = E0.copy()
    C = weights(D, E, C, some)
    print('frames', len(D), 'people', people, 'movement', round(rms(D[test]), 2), 'mm; GNM leaves', round(rms(D[test] - C[test] @ E), 2), flush=True)
    for it in range(5):
        dE = ridge(C[train], D[train] - C[train] @ E0, 60.0)
        E = E0 + dE
        E = (E + mirrored(E)[pair]) / 2
        C = weights(D, E, C, some)
        print('  corrected expressions leave', round(rms(D[test] - C[test] @ E), 2), flush=True)

    np.savez(ava.CACHE / 'moves_model.npz', names=np.array(names), vertices=skin[face], mean=(E - E0) / 1000, weights=C, who=who, test=test)
    print('expressions in use per frame', round(float((C > .1).sum(1).mean()), 1))
    big = np.sqrt(((E - E0).reshape(len(names), -1, 3) ** 2).sum(2)).max(1)
    print('largest corrections (mm)', [(names[j], round(float(big[j]), 1)) for j in np.argsort(-big)[:16]])


if __name__ == '__main__':
    main()
