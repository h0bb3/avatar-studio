#!/usr/bin/env python3
"""Lays a fine ring of points round each eye, where src/rig/lids.js builds the eyelids -> public/assets/lids.bin

  .venv/bin/python scripts/build_lids.py     after build_gnm_assets.py (it reads the triangles of the skin from gnm_mesh.bin)

GNM has one to two millimetres between its points here, too coarse for the edge of a lid or for a fold. The ring runs
in COLS columns from the lid's contact with the eyeball out to a closed loop of GNM's own points, where it is sewn to
the rest of the skin. Every place on it is a mix of GNM's points, so it follows each head and expression.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'scans'))
import shape  # noqa: E402

COLS = 96                 # columns round the eye: 0 at the corner by the nose, COLS / 2 at the outer one
BASE = 13                 # rows of places on the head's own skin, from the contact with the eyeball to the edge of the ring
REACH = {'up': .0118, 'down': .0085, 'nose': .0125, 'temple': .0130}   # metres the ring reaches from the edge of the lids
CORNERS = (.0247, .4808)  # where people have the corners of the eye, in turns round the edge of GNM's lids (0 nearest the nose)
SMOOTH = 5                # rounds that take the facets of GNM's triangles out of the places
KEEP = 12                 # points a place is mixed from, at most


def loops(tris):
    """The closed borders of a set of triangles, as lists of points in order."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    have = {(a, b) for a, b in e}
    nxt = {a: b for a, b in have if (b, a) not in have}
    out = []
    while nxt:
        start, b = next(iter(nxt.items())); del nxt[start]; loop = [start]
        while b != start:
            loop.append(b); b = nxt.pop(b)
        out.append(loop)
    return out


def ring_of(T, tri, inner, centre):
    """The triangles between the edge of the lids and a smooth closed border round the eye, and that border."""
    P = T[inner]
    near = np.linalg.norm(T[:, None] - P[None], axis=2)
    k = near.argmin(1); d = near.min(1)
    way = T - P[k]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    side = np.where(way[:, 0] > 0, REACH['temple'], REACH['nose'])
    tall = np.where(way[:, 1] > 0, REACH['up'], REACH['down'])
    reach = np.sqrt((way[:, 0] * side) ** 2 + (way[:, 1] * tall) ** 2)
    inside = ((d < reach) | (d < .004)) & (T[:, 2] > centre[2])
    keep = inside[tri].all(1)
    # Without corners that hang on by a single point, or the border crosses itself
    for _ in range(20):
        cur = tri[keep]
        e = np.sort(np.concatenate([cur[:, [0, 1]], cur[:, [1, 2]], cur[:, [2, 0]]]), 1)
        u, n = np.unique(e, axis=0, return_counts=True)
        rim = u[n == 1]; deg = np.bincount(rim.ravel(), minlength=len(T)); bad = deg > 2
        single = {tuple(x) for x in rim}
        thin = np.array([sum(tuple(sorted((t[i], t[(i + 1) % 3]))) in single for i in range(3)) > 1 for t in cur])
        thin |= bad[cur].any(1) & ~np.isin(cur, inner).any(1)
        if not thin.any():
            break
        keep[np.flatnonzero(keep)[thin]] = False
    ls = loops(tri[keep])
    ls.sort(key=lambda l: -len(set(l) - set(inner)))
    assert len(ls) == 2 and set(ls[1]) == set(inner), [len(l) for l in ls]
    return np.flatnonzero(keep), ls[0], ls[1]


def chart(T, tri, inner, outer, angle):
    """Two coordinates for every point of the ring: how far out it lies (0 at the lids, 1 at the border), and round
    the eye which way (in turns). Both as even as heat spreads, so the columns leave the lids at right angles."""
    pts = np.unique(tri); at = -np.ones(len(T), int); at[pts] = np.arange(len(pts))
    W = sp.lil_matrix((len(pts),) * 2)
    for i in range(3):
        a, b, c = tri[:, i], tri[:, (i + 1) % 3], tri[:, (i + 2) % 3]
        u, v = T[a] - T[c], T[b] - T[c]
        cot = np.maximum((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), .05) / 2
        for x, y, w in zip(at[a], at[b], cot):
            W[x, y] += w; W[y, x] += w
    W = W.tocsr(); D = sp.diags(np.asarray(W.sum(1)).ravel())
    # Which way: known at the lids, free at the border; a step over the cut by the nose counts a whole turn
    rough = np.arctan2(T[pts, 1] - angle['centre'][1], angle['centre'][0] - T[pts, 0]) / (2 * np.pi) % 1
    lid = at[inner]; known = np.zeros(len(pts), bool); known[lid] = True
    turn = np.zeros(len(pts)); turn[lid] = angle['turn']
    rough[lid] = angle['turn']
    C = W.tocoo(); jump = np.round(rough[C.row] - rough[C.col])
    rhs = np.zeros(len(pts)); np.add.at(rhs, C.row, C.data * jump)
    L = (D - W).tocsr(); free = ~known
    turn[free] = spsolve(L[free][:, free].tocsc(), rhs[free] - L[free][:, known] @ turn[known])
    out = np.zeros(len(pts)); rim = np.zeros(len(pts), bool); rim[at[outer]] = True; out[rim] = 1
    f = ~(rim | known)
    out[f] = spsolve(L[f][:, f].tocsc(), -(L[f][:, ~f] @ out[~f]))
    return pts, at, turn, out


def places(tri, at, turn, out, want):
    """Three points and their shares for each wanted (turn, out)."""
    a, b, c = (at[tri[:, i]] for i in range(3))
    ta, tb, tc = turn[a], turn[b], turn[c]
    tb = tb - np.round(tb - ta); tc = tc - np.round(tc - ta)
    idx, share = [], []
    det = (tb - ta) * (out[c] - out[a]) - (tc - ta) * (out[b] - out[a])
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    for t, o in want:
        x = t - ta; x = x - np.round(x); y = o - out[a]
        v = (x * (out[c] - out[a]) - (tc - ta) * y) / det
        w = ((tb - ta) * y - x * (out[b] - out[a])) / det
        s = np.stack([1 - v - w, v, w], 1)
        k = int(np.argmax(s.min(1)))
        q = np.clip(s[k], 0, 1); share.append(q / q.sum()); idx.append(tri[k])
    return np.array(idx), np.array(share)


def main():
    m = shape.load_model()
    T = m['template_vertex_positions'].astype(float); mirror = m['mirror_indices'].astype(int)
    names = [str(n) for n in m['vertex_group_names']]; G = lambda n: m['vertex_groups'][names.index(n)] > .5
    meta = json.loads((ROOT / 'public/assets/gnm_meta.json').read_text()); raw = (ROOT / 'public/assets/gnm_mesh.bin').read_bytes()
    part = meta['parts']['skin']; read = lambda i: np.frombuffer(raw, i['dtype'], i['count'], i['offset']).astype(int)
    of = read(part['renderToOrig']); drawn = of[read(part['indices'])].reshape(-1, 3)
    eyes = json.loads((ROOT / 'public/assets/anchors.json').read_text())['eyeCenters']

    ext = G('skin_exterior'); left = T[:, 0] > 0
    socket = G('eye_sockets') & ~ext & left
    skin = drawn[(ext[drawn] & left[drawn]).all(1) & (np.linalg.norm(T[drawn] - T[socket].mean(0), axis=2) < .045).all(1)]
    centre = np.array(eyes['left']['center'])
    # The edge of the lids: where the skin goes over into the socket. It touches the eyeball
    e = np.concatenate([drawn[:, [0, 1]], drawn[:, [1, 2]], drawn[:, [2, 0]]])
    edge = np.unique(e[ext[e[:, 0]] & socket[e[:, 1]], 0])
    where, border, lids = ring_of(T, skin, edge, centre)
    tri = skin[where]
    # In order from the corner by the nose, over the upper lid to the outer corner and back along the lower one
    P = T[lids]; nose = int(np.argmin(P[:, 0])); lids = lids[nose:] + lids[:nose]
    if T[lids[len(lids) // 4], 1] < T[lids[3 * len(lids) // 4], 1]:
        lids = lids[:1] + lids[:0:-1]
    P = T[lids]; step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1))]
    outer = int(np.argmax(P[:, 0]))
    turn = np.where(np.arange(len(P)) <= outer, step[:-1] / step[outer] * .5, .5 + (step[:-1] - step[outer]) / (step[-1] - step[outer]) * .5)
    pts, at, turn, out = chart(T, tri, lids, border, {'centre': P.mean(0), 'turn': turn})

    # Closer columns at the two corners, where the lids turn
    j = np.arange(COLS) / COLS; x = 2 * j % 1; x = x - .09 * np.sin(2 * np.pi * x)
    cols = np.where(j < .5, CORNERS[0] + x * (CORNERS[1] - CORNERS[0]), CORNERS[1] + x * (1 + CORNERS[0] - CORNERS[1]))
    # Rows closer at the lids: `out` grows like the logarithm of the distance, so it is measured again in millimetres
    fine = np.linspace(0, .985, 40)
    idx, share = places(tri, at, turn, out, [(c, o) for c in cols for o in fine])
    X = (T[idx] * share[..., None]).sum(1).reshape(COLS, len(fine), 3)
    far = np.c_[np.zeros(COLS), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)]
    rows = np.linspace(0, 1, BASE)
    want = [(cols[k], np.interp(r * far[k, -1], far[k], fine)) for k in range(COLS) for r in rows]
    idx, share = places(tri, at, turn, out, want)
    M = sp.csr_matrix((share.ravel(), (np.repeat(np.arange(len(idx)), 3), idx.ravel())), (len(idx), len(T)))
    # Smooth over the grid, but not across the edge of the lids and the border
    n = COLS * BASE; g = np.arange(n).reshape(COLS, BASE)
    A = sp.lil_matrix((n, n))
    for c in range(COLS):
        for r in range(BASE):
            near = [g[c - 1, r], g[(c + 1) % COLS, r]] + ([g[c, r - 1], g[c, r + 1]] if 0 < r < BASE - 1 else [])
            A[g[c, r], g[c, r]] = .5
            for q in near:
                A[g[c, r], q] += .5 / len(near)
    A = A.tocsr(); S = M.copy()
    for _ in range(SMOOTH):
        S = A @ S
    S = S.tocsr()
    count, flat_i, flat_w = [], [], []
    for r in range(n):
        i, w = S.indices[S.indptr[r]:S.indptr[r + 1]], S.data[S.indptr[r]:S.indptr[r + 1]]
        k = np.argsort(-w)[:KEEP]; i, w = i[k], w[k] / w[k].sum()
        count.append(len(i)); flat_i += list(i); flat_w += list(w)

    # Triangles of the skin that the ring replaces: its own, and the socket behind the eyeball
    key = {tuple(sorted(t)): k for k, t in enumerate(map(tuple, drawn))}
    sockets = G('eye_sockets') & ~ext
    gone = [np.array(sorted([key[tuple(sorted(t))] for t in tri] + [k for k, t in enumerate(drawn) if (sockets[t] & left[t]).any()]))]
    gone.append(np.array(sorted(key[tuple(sorted(mirror[t]))] for t in drawn[gone[0]])))
    # The border in the order of the columns, each point with the place it has round the eye
    b = np.array(border); bt = (turn[at[b]] - cols[0]) % 1; k = int(np.argmin(bt)); b, bt = np.r_[b[k:], b[:k]], np.r_[bt[k:], bt[:k]]
    if np.sum(np.diff(bt) > 0) < len(bt) / 2:
        b, bt = np.r_[b[:1], b[:0:-1]], np.r_[bt[:1], bt[:0:-1]]
    assert (np.diff(bt) > 0).mean() > .95, 'the border runs back and forth round the eye'
    bt = np.maximum.accumulate(bt)

    head = {'cols': COLS, 'base': BASE, 'turns': [round(float(c), 6) for c in cols - cols[0]], 'borderTurns': [round(float(c), 6) for c in bt],
            'distance': [round(float(f) * 1000, 3) for f in far[:, -1]], 'counts': {}}
    body = b''
    for name, data, kind in (
            ('mixCount', count, '<u2'), ('mixLeft', flat_i, '<u2'), ('mixRight', mirror[flat_i], '<u2'), ('share', np.round(np.array(flat_w) * 65535), '<u2'),
            ('borderLeft', b, '<u2'), ('borderRight', mirror[b], '<u2'), ('goneLeft', gone[0], '<u2'), ('goneRight', gone[1], '<u2')):
        data = np.asarray(data).astype(kind); head['counts'][name] = len(data); body += data.tobytes()
    text = json.dumps(head).encode(); text += b' ' * (-(len(text) + 4) % 4)
    (ROOT / 'public/assets/lids.bin').write_bytes(struct.pack('<I', len(text)) + text + body)
    print(len(tri), 'triangles of the skin and', len(gone[0]) - len(tri), 'of the socket replaced per eye;', len(b), 'points on the border;',
          f'{far[:, -1].min() * 1000:.1f} to {far[:, -1].max() * 1000:.1f} mm wide;', len(flat_i) / n, 'points per place;', (4 + len(text) + len(body)) // 1024, 'kB')
    if '--plot' in sys.argv:
        np.savez(ROOT / 'tmp/lids_debug.npz', S=np.asarray((S @ T)).reshape(COLS, BASE, 3), b=T[b], lids=T[lids], tri=tri, T=T)


if __name__ == '__main__':
    main()
