#!/usr/bin/env python3
"""Turns the learned head shapes into the identity asset and derives the named sliders from them.

  .venv/bin/python scripts/scans/export_shape.py     after learn_shape.py

The rig, masks and anchors stay on GNM's template; the file carries the way from it to the average person.
"""
import json
import struct
import sys

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import factorized

import ava
import ears
import learn_age
import shape
from learn_shape import HELD_OUT, lip_gap, people

sys.path.insert(0, str(ava.ROOT / 'scripts'))
from build_gnm_assets import NUM_ID_MODES, build_semantic_sliders, compute_vertex_normals  # noqa: E402

OUT = ava.ROOT / 'public' / 'assets'


def group(m, name):
    return m['vertex_groups'][[str(g) for g in m['vertex_group_names']].index(name)] > .5


def seat_teeth(m, T, fields):
    """No camera sees the teeth either, and the registration sets them against the lips, so they came through the chin
    in a smile. Teeth and tongue follow the skin around the mouth as one piece, which also keeps the bite of the template."""
    skin = group(m, 'skin') & group(m, 'skin_exterior') & (np.abs(T[:, 0]) < .030) & (T[:, 1] > .212) & (T[:, 1] < .258) & (T[:, 2] > .09)
    mouth = np.unique(m['triangles'][~group(m, 'skin')[m['triangles']].any(1)])
    mouth = mouth[T[mouth, 1] < .275]  # above are the eyes
    c = T[skin].mean(0)
    X = lambda p: np.c_[np.ones(len(p)), (p - c)[:, :2] / .015]
    A = X(T[skin])
    fit = np.linalg.solve(A.T @ A + np.diag([0, .3, .3]) * len(A), A.T)
    print('teeth and tongue:', len(mouth), 'vertices')
    for f in fields:
        f[mouth] = X(T[mouth]) @ (fit @ f[skin])
    fields[0][mouth, 2] -= .0032  # thinner lips than the template's leave less room when they are drawn over the teeth
    return mouth


def fill_inside(m, T, fields, inside, rings, what):
    """The inside, and the `rings` of skin nearest to it, follow the way the skin around them moves.
    Linear, so it holds for the mean and each mode."""
    tri = m['triangles'].astype(int); tri = tri[group(m, 'skin')[tri].all(1)]
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    for _ in range(rings):
        hit = inside[e].any(1); inside = inside.copy(); inside[e[hit].ravel()] = True
    w = 1 / np.maximum(np.linalg.norm(T[e[:, 0]] - T[e[:, 1]], axis=1), 1e-5)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(T),) * 2).tocsr()
    A = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    solve = factorized(A[inside][:, inside].tocsc())
    print(what, int(inside.sum()), 'vertices filled')
    for f in fields:
        rhs = -(A[inside][:, ~inside] @ f[~inside])
        f[inside] = np.stack([solve(rhs[:, q]) for q in range(3)], 1)


# Down the middle of the lips on the outside: from the edge of the upper lip to where they meet, and on to the lower edge
UPPER, LOWER = [12279, 12276, 12272, 12285, 12282], [12280, 12271, 12284, 12270]
ALONG = .6      # how far the teeth follow the lips: 0 lets them through thin lips, 1 through the chin below full ones
STEP = 7.0      # mm of lip height for one step of the slider on ordinary lips
LIPS_AGING = -3.0     # mm of lip height a step of age. People of one tone: -4.0 (± 0.5), but that much makes full young lips pout
REACH = 2.5, 6.5  # mm: so fast the steps shrink towards thin and towards full, or people pass what anybody has
# Thin lips are not sucked-in lips. Among the scanned, thin-lipped people are older and their whole mouth lies further
# back, the lower lip flat against the teeth, and a slider that follows them looks toothless. So the slider says how
# a mouth looks from the side at each lip height: mm more or less than on the average head, at its two ends (-2, +2).
# The full end is what people with lips that tall have. The thin end is the third of the thinnest fifth whose lower lip
# stands out most (16 people): their upper lip stands as far out as an ordinary one, their lower lip half a millimetre
# further (it is 0.5 mm behind the upper one, on ordinary mouths 1.1), and it is as round. With the lower lip only as
# far out as on ordinary mouths, the thin upper lip stood over it like a beak, and that too looked sucked in.
ENDS = tuple(sign * r * np.arcsinh(2 * STEP / r) for sign, r in zip((-1, 1), REACH))   # mm of lip height from ordinary
SIDE = {'upper': (-.13, 3.7),       # how far the upper lip stands in front of the line from under the nose to the chin
        'lower': (.68, 4.8),        # and the lower lip
        'round': (0., 2.15)}        # how far the lower lip bulges over the chord from where the lips meet to the fold above the chin
# The lips' own modes: one mm of lip height, and one mm of each measure of SIDE, each alone
OWN = ('height', *SIDE)


def from_the_side(m, T):
    """Measures a mouth from the side, down the middle of the face: `upper`, `lower` and `round` as in SIDE, in mm.
    Only what shows from the side counts: the skin from under the nose to the lip, the red of both lips to where they
    meet, and on to the chin. The points where the lips lie against each other are 2 mm further in, and with them in
    the line, the deepest point below the lip was between the lips on three people of four."""
    mid = group(m, 'skin_exterior') & (np.abs(T[:, 0]) < .0005) & (T[:, 2] > .09)
    c = np.flatnonzero(mid & group(m, 'chin_region')); chin = c[np.argmax(T[c, 2])]
    c = np.flatnonzero(mid & (T[:, 1] > .25) & (T[:, 1] < .262) & (T[:, 2] > .11)); nose = c[np.argmin(T[c, 2])]

    def down(sel):
        i = np.flatnonzero(mid & sel)
        return i[np.argsort(-T[i, 1])]
    above = np.r_[down((T[:, 1] <= T[nose, 1] + 1e-4) & (T[:, 1] > T[UPPER[0], 1] + 1e-4)), UPPER]
    below = np.r_[UPPER[-1:], LOWER, down((T[:, 1] < T[LOWER[-1], 1] - 1e-4) & (T[:, 1] >= T[chin, 1] - 1e-4))]

    def before(P, a, b):
        """mm that the points P lie in front of the straight line from a to b"""
        d = b - a; n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        return (P - a) @ (n if n[1] > 0 else -n) * 1000

    def seen(V):
        P = V[:, 1:]
        up, low = before(P[above], P[nose], P[chin]), before(P[below], P[nose], P[chin])
        front = np.argmax(low[:len(LOWER) + 4]); fold = front + np.argmin(low[front:])
        return {'upper': up.max(), 'lower': low[front], 'round': before(P[below[:fold + 1]], P[below[0]], P[below[fold]]).max()}
    return seen


def unpress(m, mean):
    """The way from the average head to one whose lips only touch.
    Every scan's lips were closed with GNM's `lips_toward` until they cut as far into each other as the template's
    (`relax` in learn_shape.py), the same for everybody, so the average head carries all of it and the modes none.
    The rig then lifted the inner rows apart again (`seatLips`), but the whole lip had moved: each lip's bead was
    squashed, and the notch between the lips, seen from the side, lost a fifth of its depth behind the upper lip and
    a third behind the lower one. Lips with a shallow notch between flat beads look drawn in."""
    names = [str(s) for s in m['expression_names']]; toward = m['expression_basis'][names.index('lips_toward')]
    G = lambda n: group(m, n)
    a = 0.
    for _ in range(4):
        a += lip_gap(mean + a * toward, G) / 30e-3
    print(f'lips: pressed {-lip_gap(mean, G) * 1000:.2f} mm into each other; taken back with {-a:.3f} of lips_toward')
    return np.float32(a * toward)


# The registered heads fill the notch between the lips: the red of a lip is a bead that turns in to where the lips meet,
# and the mesh draws it flatter. Measured on the side photos of 253 people against the outline of their own heads as
# the rig makes them: so many mm too far out, by row of each lip from the inside out, and in the fold above the chin.
# The modes are differences between people and carry none of it, so the average head takes it all.
FILLED = {'upper': (.3, .6, .9, .6, .15), 'lower': (.3, .6, 1.25, .55, .05)}
FOLD = .4


def notch(m, mean, rows):
    """The way from the average head to one with the notch between the lips and the fold above the chin that people
    have (FILLED, FOLD), fading out towards the corners of the mouth."""
    d = np.zeros_like(mean); n = len(rows['upper'][0])
    smooth = lambda t: t * t * (3 - 2 * t)
    side = smooth(np.clip((1 - np.abs(np.linspace(-1, 1, n))) / .4, 0, 1))
    for lip, mm in FILLED.items():
        for r, row in enumerate(rows[lip]):
            d[row, 2] = -mm[r] / 1000 * side
    red = np.unique(np.concatenate([np.ravel(rows[lip]) for lip in FILLED]))
    v = np.setdiff1d(np.flatnonzero(group(m, 'skin_exterior') & (mean[:, 2] > .09)), red)
    below = (mean[rows['upper'][2][n // 2], 1] - mean[v, 1]) * 1000          # mm under the line between the lips
    d[v, 2] = -FOLD / 1000 * smooth(np.clip(1 - np.abs(below - 15.7) / 5.5, 0, 1)) * smooth(np.clip((22 - np.abs(mean[v, 0]) * 1000) / 10, 0, 1))
    return np.float32(d)


def under_hair():
    """The way from the average head to the skull under its hair. No camera sees a scalp through hair, and the
    registration lays the mesh a little way into it: 3 mm at the temples and on the sides of the head above the ears,
    1 mm on top, measured on the few bald men (hair_lift.py). Nearly everybody has hair, so the average head carries
    it and the modes hardly any: every head was 6 mm too wide above the ears, most of all under long hair."""
    move = np.load(ava.CACHE / 'hair_lift.npz')['move']
    print(f'under the hair: the average head goes in by up to {np.linalg.norm(move, axis=1).max() * 1000:.1f} mm')
    return move


def lip_height(V):
    return (V[UPPER[0], 1] - V[LOWER[-1], 1]) * 1000


def round_the_mouth(m, T):
    """1 near the mouth and 0 from 42 mm away, and the ring of skin where that begins to fall."""
    far = np.hypot(T[:, 0] / 1.3, T[:, 1] - .233) + 9 * (T[:, 2] < .07)
    near = 1 - np.clip((far - .026) / .016, 0, 1)
    return (near * near * (3 - 2 * near))[:, None], group(m, 'skin_exterior') & (far > .024) & (far < .030)


def lip_measures(m, T):
    """A head's lip height and its three measures from the side, in mm, in the order of OWN."""
    seen = from_the_side(m, T)

    def measure(V):
        side = seen(V)
        return np.array([lip_height(V)] + [side[k] for k in SIDE])
    return measure


def lip_curve(m, T, X):
    """How a mouth changes with its lips. The scanned people `X` show how heads differ with one mm of lip height and
    with one mm of each measure of SIDE, the others held still: four fields, only round the mouth. And the slider's
    curve: each measure of SIDE as a parabola through ordinary lips and the two ends, `line` per mm of lip height
    and `curve` per mm squared."""
    measure = lip_measures(m, T)
    F = np.array([measure(x) for x in X])
    A = np.concatenate([np.ones((len(X), 1)), F - F.mean(0)], 1)
    per = np.linalg.lstsq(A, X.reshape(len(X), -1), rcond=None)[0][1:].reshape(A.shape[1] - 1, -1, 3)
    ends = np.array([[d, d * d] for d in ENDS])
    line, curve = np.linalg.solve(ends, np.array([SIDE[k] for k in SIDE]).T)
    # What the whole lower face does along with it belongs to other sliders
    near, ring = round_the_mouth(m, T)
    print(f'lips: 2 to 98 % of heights {np.percentile(F[:, 0], [2, 98]).round(1)}; people', {k: round(float(v), 2) for k, v in zip(OWN, F.mean(0))})
    return [np.float32(near * (p - p[ring].mean(0))) for p in per], line, curve


def lip_rows(m, T):
    """The red of each lip as rows of points from the inside out, each from one corner of the mouth to the other.
    The rig lays the lips against each other with them (`seatLips` in gnmModel.js)."""
    tri = m['triangles'].astype(int); tri = tri[group(m, 'skin')[tri].all(1)]
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    inside = group(m, 'mouth_sock') & ~group(m, 'skin_exterior')
    rows = {}
    for lip in ('upper', 'lower'):
        red = group(m, lip + '_lip'); done = inside.copy(); rows[lip] = []
        while (red & ~done).any():
            hit = done[e]
            row = np.unique(np.r_[e[hit[:, 0], 1], e[hit[:, 1], 0]]); row = row[red[row] & ~done[row]]
            assert len(row), f'the red of the {lip} lip is not in one piece'
            rows[lip].append([int(v) for v in row[np.argsort(T[row, 0])]]); done[row] = True
    assert {len(r) for r in rows['upper'] + rows['lower']} == {29} and len(rows['upper']) == len(rows['lower']) == 5
    return rows


# The bow of the upper lip (Cupid's bow) and the groove above it (the philtrum). The registered heads' points lie three
# millimetres apart there and round both away: the red of their upper lip dips 0.6 mm in the middle (0.4 to 0.9) and the
# groove is 0.0 mm deep on all of them. Measured on the same people's skin, the edge of the red dips 1.1 mm (0.1 to 2.6)
# between two tops 6 mm out, and the groove is a fifth darker than its two sides, in the scanner's even light as much as 2
# to 3 mm of depth gives. The learned modes are differences between registered heads and carry neither, so the average head
# takes both, and a mode of its own says how much more or less of each one head has.
AT = (0, 2, 4, 6, 8, 10, 12, 14, 18)                                  # mm from the middle of the lip
EDGE = (.12, -.11, -.16, .15, .50, .78, .71, .60, 0)                 # so much higher (mm) the red ends than the mesh has it
BOW = (-.65, -.33, .01, .28, .36, .26, .12, .04, 0)                   # what a mm of deeper bow does to the edge
ABOVE, RED = (1, .62, .30, .10), (.55, .20)                           # how the rows of points above and below the edge go along
WIDE = 6.0, 4.2      # mm from the middle of the groove to the top of a column, at the lip and under the nose
# In mm: the average head, one step of the slider, what a man (+1) or a woman (-1) and a step of age add, how much people
# differ (SD) and between which limits they lie; `unit` is what one of the mode gives. The bow is measured on 176 people,
# the groove by its shade on 189, where it fades by a seventh a step of age. Age does nothing to the bow there (0.06 +-
# 0.10), but it flattens from fifty on among 161 measured women (Zhao et al. 2021, PMC7984336), so it gets a little.
# The mean bow lies above people's, since the drawn one comes out 0.3 mm shallower than the points: the learned colour is
# blurred over the edge. The groove is shallower than its shade asks for: at 2 mm it looked like the print of a thumb.
MOUTH = {'lipBow': dict(mean=1.5, step=1.4, man=.14, age=-.15, spread=.5, least=0, most=3.5, unit=.55),
         'philtrum': dict(mean=1.2, step=1.1, man=.15, age=-.2, spread=.35, least=0, most=2.8, unit=.4)}


def rows_above(m, rows, count):
    """Rows of skin above the red of the upper lip, each point right above the one before it, from the edge upwards."""
    at = {}
    for q in m['quads'].astype(int):
        for k in range(4):
            at.setdefault(int(q[k]), []).extend([int(q[(k + 1) % 4]), int(q[(k + 3) % 4])])
    done = {v for row in rows['upper'] for v in row}; out = [list(rows['upper'][-1])]
    for _ in range(count):
        row = out[-1]; up = []
        for v in row:
            near = [n for n in at.get(v, []) if n not in done and n not in row]
            up.append(max(set(near), key=near.count) if near else -1)
        done |= set(row); out.append(up)
    return out


def groove(x, t):
    """Height of the skin for a groove one mm deep: x mm from the middle, t from the edge of the lip (0) to under the nose (1).
    `groove` in skinShader.js draws the same one."""
    x = np.abs(x) / (WIDE[0] + (WIDE[1] - WIDE[0]) * t); step = lambda a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((t - a) / (b - a), 0, 1))
    across = np.where(x < 1, -(1 + np.cos(np.pi * x)) / 2, 0) + .12 * np.exp(-((x - 1) / .4) ** 2)
    return across * step(-.45, .35) * (1 - step(.6, 1.35))


def bow_and_groove(m, mean, rows):
    """Three fields on the average head: the way to one whose upper lip ends where people's does, what one mm of deeper bow
    does, and what one mm of deeper groove does. With them the points by which the rig finds the groove: in the middle at the
    lip and under the nose, and one on each column."""
    up = rows_above(m, rows, 6); red = rows['upper'][::-1]; mid = len(up[0]) // 2
    edge, bow, deep = (np.zeros_like(mean) for _ in range(3))
    # Each point goes along the skin, up or down the column of points it stands in
    for share, above, here, below in [(ABOVE[0], up[1], up[0], red[1])] + [(ABOVE[r], up[r + 1], up[r], up[r - 1]) for r in (1, 2, 3)] + [(RED[r - 1], red[r - 1], red[r], red[r + 1]) for r in (1, 2)]:
        for c in range(mid - 10, mid + 11):
            x = abs(mean[up[0][c], 0]) * 1000
            for field, how in ((edge, EDGE), (bow, BOW)):
                mm = share * np.interp(x, AT, how); v = here[c]
                way = mean[above[c]] - mean[v] if mm > 0 else mean[v] - mean[below[c]]
                field[v] = mm / 1000 * way / max(way[1], .5 * np.linalg.norm(way))
    lip, nose = up[0][mid], up[5][mid]; low, high = mean[lip, 1], mean[nose, 1]
    v = np.flatnonzero(group(m, 'skin_exterior') & (np.abs(mean[:, 0]) < .012) & (mean[:, 1] > low - .007) & (mean[:, 1] < high + .004) & (mean[:, 2] > .12))
    face = compute_vertex_normals(mean, m['triangles'].astype(np.int32))[v].mean(0) * [0, 1, 1]; face /= np.linalg.norm(face)
    deep[v] = (groove(mean[v, 0] * 1000, (mean[v, 1] - low) / (high - low)) / 1000)[:, None] * face
    return edge, bow, deep, [int(i) for i in (lip, nose, up[0][mid - 3], up[0][mid + 3])]


def bow_of(V, rows):
    """mm from the middle of the upper lip's edge up to its two tops, on the round line through its points."""
    V = V[rows['upper'][-1]] * 1000; x = np.linspace(0, 11, 111); line = CubicSpline(V[:, 0], V[:, 1])
    y = (line(x) + line(-x)) / 2
    return float(y.max() - y[0]), float(x[y.argmax()])


def sexes(coef, ids):
    """One step of the gender slider in the modes: from the middle between the average woman and the average man to
    the average man. And how much people of one sex differ along it, against how much everybody does: a random face
    must not change sex. Who is a woman and who a man is sorted by eye from the front photos, in tmp/ava/looks.json;
    that list says something about each person, so it stays out of the repo."""
    looks = json.loads((ava.CACHE / 'looks.json').read_text())
    women, men = (coef[[i in looks[k] for i in ids]] for k in ('women', 'men'))
    way = (men.mean(0) - women.mean(0)) / 2
    along = lambda c: c @ way / (way @ way)
    same = float(np.sqrt((along(women).var() + along(men).var()) / 2) * np.linalg.norm(way))
    print(f'gender: {len(women)} women at {along(women).mean():+.2f} ± {along(women).std():.2f}, {len(men)} men at {along(men).mean():+.2f} ± {along(men).std():.2f}'
          f' steps; a step is {np.linalg.norm(way):.2f} sd; on the wrong side {(along(women) > 0).sum() + (along(men) < 0).sum()}; one sex spreads {same:.2f}')
    return way, same


def mend_midline(rows, fields):
    """The registrations set the points down the middle of the lips up to a millimetre off, the same way in everybody:
    a notch in the line between the lips. They follow the points beside them instead, as on the template."""
    for row in rows['upper'] + rows['lower']:
        k = len(row) // 2
        for f in fields:
            f[row[k]] = (f[row[k - 1]] + f[row[k + 1]]) / 2


CORNER = .0025, .006   # metres from a corner of the mouth: wholly evened out within the first, untouched beyond the second
ROUNDS = 16           # fewer leave folds, more make smiles millimetres narrower


def calm_corners(m, T, fields):
    """In the corners of the mouth the points lie tenths of a millimetre apart, and the registrations place each a little
    off. Fuller lips then laid the edge of the lip on the row beside it, and in a smile those flat triangles turned
    over: a thin dotted line below the corner. Near a corner every point now differs from the template more like its
    neighbours do, the nearest counting most."""
    tri = m['triangles'].astype(int); tri = tri[group(m, 'skin')[tri].all(1)]
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    red = np.flatnonzero((group(m, 'upper_lip') | group(m, 'lower_lip')) & group(m, 'skin_exterior'))
    for side in (-1, 1):
        far = np.linalg.norm(T - T[red[np.argmax(side * T[red, 0])]], axis=1)
        w = np.clip((CORNER[1] - far) / (CORNER[1] - CORNER[0]), 0, 1); w = (w * w * (3 - 2 * w))[:, None]
        a, b = e[(w[e, 0] > 0).any(1)].T
        near = 1 / np.maximum(np.linalg.norm(T[a] - T[b], axis=1), 2e-4)[:, None]
        total = np.zeros((len(T), 1)); np.add.at(total, a, near); np.add.at(total, b, near)
        for f in fields:
            for _ in range(ROUNDS):
                s = np.zeros_like(f); np.add.at(s, a, near * f[b]); np.add.at(s, b, near * f[a])
                f += w * (total > 0) * (s / np.maximum(total, 1e-9) - f)


def main():
    m = shape.load_model(); z = np.load(ava.CACHE / 'shape_model.npz')
    T = m['template_vertex_positions'].astype(np.float32); K = min(NUM_ID_MODES, len(z['basis']))
    basis, jbasis = z['basis'][:K], z['jbasis'][:K]
    offset, basis = z['mean'] - T, basis.copy()
    offset = offset + unpress(m, T + offset)
    rows = lip_rows(m, T)
    offset = offset + notch(m, T + offset, rows)
    offset = offset + under_hair()
    X, _, ids = people(m)
    X = np.array([x for x, i in zip(X, ids) if i not in HELD_OUT]); ids = [i for i in ids if i not in HELD_OUT]
    X = (X + X[:, m['mirror_indices']] * [-1, 1, 1]) / 2
    own, line, curve = lip_curve(m, T, X)
    # Everybody in the learned modes
    outside = group(m, 'skin_exterior'); b = basis[:, outside].reshape(K, -1).T
    coef = np.linalg.solve(b.T @ b + 1e-6 * np.eye(K), b.T @ (X - z['mean'])[:, outside].reshape(len(X), -1).T).T
    gender, same_sex = sexes(coef, ids)
    way, bend, reads = learn_age.shape(coef, ids)
    fields = [offset, *basis, *own]
    mend_midline(rows, fields)
    hidden = group(m, 'skin') & ~group(m, 'skin_exterior') & (T[:, 2] > .03)
    # No camera sees into a nostril, and the registration pinches it shut
    nostril = hidden & (T[:, 1] > .2512) & (T[:, 1] < .29) & (np.abs(T[:, 0]) < .02) & (T[:, 2] > .09) & ~group(m, 'mouth_sock')
    fill_inside(m, T, fields, nostril, 2, 'nostrils:')
    fill_inside(m, T, fields, group(m, 'mouth_sock') & hidden, 0, 'inside of the mouth:')
    calm_corners(m, T, fields)
    mouth = seat_teeth(m, T, fields)
    groups = {str(n): g > .5 for n, g in zip(m['vertex_group_names'], m['vertex_groups'])}
    normals = compute_vertex_normals(T, m['triangles'].astype(np.int32))
    meta, vectors = build_semantic_sliders(T, normals, basis, m['mirror_indices'].astype(np.int32), groups)
    vectors['gender'] = [round(float(c), 6) for c in gender]
    # Age bends (learn_age.py), and `reads` tells how old a head looks: a random face keeps the age it is given. Lips grow
    # thinner with age: so many steps of their own slider, whose curve does not draw the mouth in
    vectors['age'] = [round(float(c), 6) for c in way]
    age = {'lips': round(LIPS_AGING / STEP, 3), 'bend': [round(float(c), 6) for c in bend], 'reads': [round(float(c), 6) for c in reads]}
    # The lips get modes of their own after the learned ones: the learned ones cannot thin the lips without drawing the
    # mouth back, since that is what thin-lipped people have. Each of the four changes one measure of OWN by one mm on
    # the average head and leaves the other three alone.
    mean = T + offset
    measure = lip_measures(m, T)
    for f in own: f[mouth] *= ALONG
    each = np.array([measure(mean + f) - measure(mean) for f in own]).T          # mm of every measure, per field
    pure = np.tensordot(np.linalg.inv(each).T, np.array(own), 1).astype(np.float32)
    print('lips: the four modes, mm of', OWN, [np.round(measure(mean + f) - measure(mean), 2).tolist() for f in pure])
    # A head keeps its mouth: what the learned modes do to the four measures is taken back in the lips' own modes, for
    # a random face and for every slider but the lips and the sex (`keepLips` in sliders.js). Without it three of the
    # six start avatars got a mouth further in than most people's by chance and by age: thin lips that look sucked in.
    keep = -np.array([(measure(mean + b) - measure(mean - b)) / 2 for b in basis]).T
    print('lips: a learned mode moves them by up to', np.abs(keep).max(1).round(2), 'mm a standard deviation; all 64 together', np.linalg.norm(keep, axis=1).round(2))
    # One unit of a lip mode is as much as heads made by the learned modes differ in that measure, like the others'
    unit = np.linalg.norm(keep, axis=1)
    basis = np.concatenate([basis, pure * unit[:, None, None]]); jbasis = np.concatenate([jbasis, np.zeros_like(jbasis[:len(pure)])])
    mir = m['mirror_indices']
    height = [lip_height((b + b[mir] * [-1, 1, 1]) / 2) for b in basis]
    vectors['lipFullness'] = [0.] * K + [round(float(STEP * v / u), 6) for v, u in zip([1, *line], unit)]
    lips = {'mean': round(float(lip_height(mean)), 3), 'step': STEP, 'reach': REACH, 'modes': list(range(K, K + len(pure))),
            'height': [round(float(c), 6) for c in height], 'bend': [0.] * (K + 1) + [round(float(v / u), 7) for v, u in zip(curve, unit[1:])],
            'keep': [[round(float(c), 5) for c in row] for row in keep / unit[:, None]], **rows}
    # The bow and the groove come last, so that everything above is measured without them. `before` takes the average
    # head back to the mouth it had without them: a head fitted to photos before they were there stays as it was fitted.
    edge, bow, deep, at = bow_and_groove(m, mean, rows)
    was = bow_of(mean, rows)
    bow /= bow_of(mean + edge + bow, rows)[0] - bow_of(mean + edge, rows)[0]
    edge += bow * (MOUTH['lipBow']['mean'] - bow_of(mean + edge, rows)[0])
    print('bow: %.2f mm with its tops at %.1f mm before, now' % was, np.round(bow_of(mean + edge, rows), 2))
    change = edge + MOUTH['philtrum']['mean'] * deep; offset = offset + change
    lips['own'] = {k: {**MOUTH[k], 'mode': len(basis) + i} for i, k in enumerate(MOUTH)}
    lips['own']['lipBow']['before'], lips['own']['philtrum']['before'] = round(was[0], 2), 0
    lips['before'] = len(basis) + 2
    lips['groove'] = {'points': at, 'wide': [round(w / float(np.ptp((mean + change)[at[2:], 0]) * 1000), 3) for w in WIDE]}   # of the way between the two points at the lip
    basis = np.concatenate([basis, [bow * MOUTH['lipBow']['unit'], deep * MOUTH['philtrum']['unit'], -change]])
    jbasis = np.concatenate([jbasis, np.zeros_like(jbasis[:3])])
    lips['height'] += [0.] * 3     # the height of the lips is counted without the bow
    after = [s['id'] for s in meta].index('lipFullness') + 1
    meta[after:after] = [{'id': k, 'label': label, 'category': 'Mouth', 'min': -1, 'max': 1, 'default': 0, 'minLabel': low, 'maxLabel': high}
                         for k, label, low, high in (('lipBow', "Cupid's Bow", 'Flat', 'Clear'), ('philtrum', 'Philtrum', 'Smooth', 'Deep'))]
    # Last, so that no slider and no measure above changes with the ears
    whole = ears.Ears(m)
    offset, basis = offset.astype(float), basis.astype(float)
    whole.smooth(basis); offset = whole.of(T + offset) - T
    K = len(basis)
    q = lambda x, s: np.clip(np.round(x / s * 32767), -32767, 32767).astype(np.int16)
    scales = np.abs(basis).max((1, 2)).astype(np.float32); ms = np.float32(np.abs(offset).max())
    pad = b'\0' * (2 * (offset.size % 2))
    (OUT / 'gnm_identity.bin').write_bytes(b''.join([
        struct.pack('<II', K, len(T)), scales.tobytes(), jbasis.astype(np.float32).tobytes(),
        z['joints'].astype(np.float32).tobytes(), ms.tobytes(), q(offset, ms).tobytes(), pad, q(basis, scales[:, None, None]).tobytes()]))
    (OUT / 'semantic_sliders.json').write_text(json.dumps({'sliders': meta, 'vectors': vectors, 'lips': lips, 'age': age, 'ears': whole.skin(T + offset), 'sameSex': round(same_sex, 3)}, indent=2))
    print(K, 'modes;', (OUT / 'gnm_identity.bin').stat().st_size // 1024, 'kB')
    for s in meta:
        print(f"{s['id']:16s}", {k: v for k, v in s.items() if k in ('stats', 'target_p90_mm', 'other_med_mm', 'l2_sigma')})


if __name__ == '__main__':
    main()
