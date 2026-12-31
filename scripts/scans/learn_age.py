#!/usr/bin/env python3
"""Learns what age does to a face from the scanned people: to the shape (export_shape.py asks for it) and to the skin.

  .venv/bin/python scripts/scans/learn_age.py      after learn_skin.py: writes public/assets/skin/age.webp, half a minute

Nobody's age is known. age_panel.py asked two families of models how old everybody looks in their front photo
(they agree: r = .98), in tmp/ava/ages.json. That says something about each person, so it stays out of the repo.

Age is counted in steps: years = 35 * 2.05 ** step, so -1 is 17 years, 0 is 35 and 1 is 72. The average head of all scans
is 35 too: half of them are in their twenties, some in their sixties. Without this every avatar was 35.
"""
import concurrent.futures as cf
import json

import cv2
import numpy as np

import ava

MIDDLE, STEP = 35, 2.05
SKIN = .35            # log colour at the ends of age.webp (AGE_SKIN in skinComposer.js)
steps = lambda years: np.log(np.asarray(years, float) / MIDDLE) / np.log(STEP)


def known():
    """{person: (age in steps, -1 for a woman and 1 for a man)} of everybody whose age and sex are guessed."""
    looks = json.loads((ava.CACHE / 'looks.json').read_text()); sex = {i: s for k, s in (('women', -1), ('men', 1)) for i in looks[k]}
    ages = json.loads((ava.CACHE / 'ages.json').read_text())
    return {i: (float(steps(np.mean([np.mean(v) for v in a.values()]))), sex[i]) for i, a in ages.items() if i in sex}


def shape(coef, ids):
    """How a head changes with age, in the learned modes: `way` a step and `bend` a step squared (people grow heavier until
    fifty and thinner after it, so the way there is not the way on). And `reads`: how old a head looks, in steps."""
    who = known(); use = [k for k, i in enumerate(ids) if i in who]
    t, sex = np.array([who[ids[k]] for k in use]).T; Y = coef[use]
    X = np.c_[t, t * t, sex, np.ones(len(t))]; G = np.linalg.inv(X.T @ X); B = G @ X.T @ Y
    noise = ((Y - X @ B) ** 2).sum(0) / (len(t) - 4); out = []
    for j in (0, 1):              # as much of every slope as is not chance
        chance = G[j, j] * noise; real = max(float((B[j] ** 2 - chance).mean()), 0); out.append(B[j] * real / (real + chance))
    # How old a head looks, from everything at once
    Q = np.c_[Y - Y.mean(0), sex]; reads = np.linalg.solve(Q.T @ Q + 100 * np.eye(Q.shape[1]), Q.T @ (t - t.mean()))[:-1]
    # Much of ageing is a little of every mode, which looks like chance in each of them. All of them together do not: as much
    # older as people of an age look, the head has to look too
    way, bend = (v + reads * ((slope - v) @ reads) / (reads @ reads) for v, slope in zip(out, B))
    print(f'age: {len(use)} people, {np.exp(t * np.log(STEP)).mean() * MIDDLE:.0f} years on average; the ends are {np.linalg.norm(bend - way):.2f} and {np.linalg.norm(way + bend):.2f} sd away;'
          f' a head reads {way @ reads:.2f} steps older for each step ({out[0] @ reads:.2f} without the last correction)')
    return way, bend, reads / (way @ reads)


def skin():
    """What a step of age does to the colour of the skin at every place, the tone held still."""
    import back
    import learn_skin as L
    Z, P, _ = L.zones(); m = np.load(ava.CACHE / 'skin_model.npz'); px = m['px']; who = known()
    z = np.load(ava.CACHE / 'uneven.npz'); ids = [str(i) for i in z['ids']]; use = [k for k, i in enumerate(ids) if i in who]
    left, hold = z['left'][use].astype(np.float32), z['known'][use]; maps = m['maps'].reshape(len(m['maps']), -1)
    data = L.load([ids[k] for k in use], shaded=False); mean = m['mean']

    def own(n):               # their own colours as the maps see them, and what the maps cannot hold
        ok = np.repeat(hold[n][px], 3); y = (np.log(np.clip(data[ids[use[n]]]['low'], 2e-3, 1.5))[px] - mean).ravel()[ok]; A = maps[:, ok]
        c = np.linalg.solve(A @ A.T + 30 * np.eye(len(maps)), A @ y); c[0] = 0            # the first is the tone: who one is, not how old
        return L.unmask((c.astype(np.float32) @ maps).reshape(-1, 3), px) + left[n]
    with cf.ThreadPoolExecutor(8) as ex:
        Y = np.stack(list(ex.map(own, range(len(use)))))
    t, sex = np.array([who[ids[k]] for k in use]).T; Y = coef[use]
    X = np.c_[t, t * t, sex, np.ones(len(t))]; G = np.linalg.inv(X.T @ X); B = G @ X.T @ Y
    noise = ((Y - X @ B) ** 2).sum(0) / (len(t) - 4); out = []
    for j in (0, 1):              # as much of every slope as is not chance
        chance = G[j, j] * noise; real = max(float((B[j] ** 2 - chance).mean()), 0); out.append(B[j] * real / (real + chance))
    way, bend = out
    Q = np.c_[Y - Y.mean(0), sex]; reads = np.linalg.solve(Q.T @ Q + 100 * np.eye(Q.shape[1]), Q.T @ (t - t.mean()))[:-1]
    print(f'age: {len(use)} people, {np.exp(t * np.log(STEP)).mean() * MIDDLE:.0f} years on average; the ends are {np.linalg.norm(bend - way):.2f} and {np.linalg.norm(way + bend):.2f} sd away;'
          f' a head reads {way @ reads:+.2f} steps older for each step')
    return way, bend, reads / (way @ reads)


def skin():
    """What a step of age does to the colour of the skin at every place, the tone held still."""
    import back
    import learn_skin as L
    Z, P, _ = L.zones(); m = np.load(ava.CACHE / 'skin_model.npz'); px = m['px']; who = known()
    z = np.load(ava.CACHE / 'uneven.npz'); ids = [str(i) for i in z['ids']]; use = [k for k, i in enumerate(ids) if i in who]
    left, hold = z['left'][use].astype(np.float32), z['known'][use]; maps = m['maps'].reshape(len(m['maps']), -1)
    data = L.load([ids[k] for k in use], shaded=False); mean = m['mean']
    Y = np.zeros_like(left)
    for n, k in enumerate(use):   # their own colours as the maps see them, and what the maps cannot hold
        ok = hold[n][px]; at = np.repeat(ok, 3)
        y = (np.log(np.clip(data[ids[k]]['low'], 2e-3, 1.5))[px] - mean).ravel()[at]; A = maps[:, at].T
        c = np.linalg.solve(A.T @ A + 30 * np.eye(len(maps)), A.T @ y); c[0] = 0          # the first is the tone: who one is, not how old
        Y[n] = L.unmask((c.astype(np.float32) @ maps).reshape(-1, 3), px) + left[n]
    t, sex = np.array([who[ids[k]] for k in use], np.float32).T
    # Both halves of every face tell the same thing
    W = hold.astype(np.float32); n = len(W); X = np.stack([t, sex, np.ones(n, np.float32)], 1); half = lambda v: v + v[:, :, ::-1]
    over = lambda q, v: (q.T @ v.reshape(n, -1)).reshape(-1, *v.shape[1:])                # sums over the people
    XX = half(over(np.stack([X[:, i] * X[:, j] for i in range(3) for j in range(3)], 1), W)); XY = half(over(X, W[..., None] * Y)); YY = half(over(np.ones((n, 1), np.float32), W[..., None] * Y ** 2))[0]
    G = np.linalg.inv(np.moveaxis(XX, 0, -1).reshape(*px.shape, 3, 3) + np.diag([4., 4., .01])); S = G @ np.moveaxis(XY, 0, 2)
    d = S[:, :, 0].astype(np.float32); count = half(W).sum(0); var = (YY - (S * np.moveaxis(XY, 0, 2)).sum(2)) / np.maximum(count - 6, 1)[..., None]
    sure = np.abs(d) / np.sqrt(np.maximum(2 * var * G[..., 0, 0][..., None], 1e-9)); seen = (count > .25 * 2 * n) & px & px[:, ::-1]
    print('skin: surely changed with age', f'{(sure[seen].max(-1) > 2).mean():.0%} of what is seen;', {k: np.round(d[Z[k] & seen].mean(0), 2).tolist() for k in ('cheek', 'forehead', 'under', 'chin', 'jaw', 'neck')})
    # The rims of the lids and the inside of the nose are drawn by others, and a beard is no age
    eye = np.hypot((np.abs(P[..., 0]) - .0315) / .0195, (P[..., 1] - .302) / .0105) < 1; inside = seen & ~eye & ~cv2.erode(Z['brow'].astype(np.uint8), np.ones((5, 5))).astype(bool)
    d = L.without_edges(L.spread(d, inside), Z, P, inside); d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.2)
    # Hair throws shade on a forehead, and the young have more of it: that is not their skin
    d *= 1 - .6 * back.smooth(.318, .345, P[..., 1:2])
    # Not lighter or darker as a whole: that is the tone
    d -= np.median(d[Z['cheek'] | Z['forehead']], 0) @ np.float32([.3, .5, .2])
    d = back.gutter(back.carry(d, np.median(d[Z['forehead']], 0))); d = np.clip(d, -SKIN, SKIN)
    return d


if __name__ == '__main__':
    from PIL import Image
    d = skin(); file = ava.ROOT / 'public' / 'assets' / 'skin' / 'age.webp'
    Image.fromarray(((.5 + .5 * d / SKIN) * 255 + .5).astype(np.uint8)).save(file, quality=92, method=6); print(file.name, file.stat().st_size // 1024, 'kB')
