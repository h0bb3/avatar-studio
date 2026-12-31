#!/usr/bin/env python3
"""Mixes the fine layers of the skin (pores, wrinkles, freckles, sun spots, blotches, stubble) from many scans.

  .venv/bin/python scripts/scans/learn_fine.py     writes public/assets/skin/*.webp and a contact sheet; --uneven only that map,
                                                   --grain only the repeating square of pores,
                                                   --back only what back.py does, from the last run

A layer is sewn from small patches of the people who show the trait most (or least), half of them mirrored,
so no patch of skin stays next to its own neighbours and no person can be recognised.
"""
import concurrent.futures as cf
import sys

import cv2
import numpy as np
from PIL import Image

import ava
import back
import learn_skin as L
from learn_shape import HELD_OUT
from spots import freckles, sun_spots

S = 2048
GRAIN_WIDE = .072      # metres the square of grain is wide (GRAIN_WIDE in skinShader.js)
MOTTLED = 1.5   # uneven.webp holds twice the change, and skinComposer.js takes .75 of it: together this
WIDE = 24      # texels of 512: what is wider belongs to the colour model
DST = ava.ROOT / 'public' / 'assets' / 'skin'
TMP = ava.CACHE / 'fine'
up = lambda x, i=cv2.INTER_LINEAR: cv2.resize(x.astype(np.float32), (S, S), interpolation=i)
blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)


def layers(pid, Z, big):
    """Per person: relief, spots and stubble maps with the texels they hold for, and how strong each trait is."""
    out = TMP / f'{pid}.npz'
    if out.exists():
        return dict(np.load(out))
    d = L.load([pid], hi=True)[pid]
    ok, ref, bearded = L.bare(d, Z)
    if not np.isfinite(ref):
        return None
    low = up(np.clip(d['low'], 2e-3, 2), cv2.INTER_CUBIC)
    r = np.clip(d['hi'] / np.maximum(low, .01), -.6, .6)                      # change relative to the skin around it
    lum = r @ L.LUM
    known = blur(up(ok), 5) > .97
    # Wider creases lie in the low map
    lg = np.log(np.clip(d['low'], 2e-3, 2)); w = ok.astype(np.float32)
    local = blur(lg * w[..., None], 5) / np.maximum(blur(w, 5), 1e-3)[..., None]
    mid = np.where(ok[..., None], lg - local, 0)
    midl = mid @ L.LUM
    brown = np.clip(-(mid[..., 2] - .75 * mid[..., 0]), 0, None); red = np.clip(-(mid[..., 1] - mid[..., 0]) - .4 * brown, 0, None)
    # Freckles and moles: small brown dots. They belong to the spot layer, not to the relief
    dots = blur(np.clip(-(r[..., 2] - .45 * r[..., 0]), 0, None), 2.0)
    mole = cv2.dilate((blur(-lum, 3) > .13).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    mole = blur(mole.astype(np.float32), 3)
    relief = lum * (1 - np.clip((dots - .05) / .08, 0, 1) * .8)
    relief = relief * (1 - mole)
    e = lambda x, z: float(np.sqrt(np.mean(np.square(x[big[z] & known & (mole < .1)])))) if (big[z] & known & (mole < .1)).sum() > 500 else np.nan
    fine = relief - blur(relief, 3)
    crease = relief + up(midl)
    stats = dict(pores=np.nanmean([e(fine, 'cheek'), e(fine, 'nose')]), fore=e(blur(crease, 1.5), 'forehead'), under=e(blur(crease, 1.5), 'under'),
                 freckle=float(np.mean(np.clip(dots[big['cheek'] & known] - .03, 0, None))) if (big['cheek'] & known).any() else 0,
                 sun=float(np.mean(np.clip(up(brown)[(big['cheek'] | big['forehead']) & known] - .02, 0, None))),
                 blotch=float(np.mean(up(red)[big['cheek'] & known])),
                 stubble=e(fine, 'chin') if not bearded else 0, tone=ref, bearded=bearded)
    chin = blur(up(Z['beard'] & (d['seen'] > .95 * d['cover']) & (d['cover'] > .5)), 5) > .97
    f16 = lambda x: x.astype(np.float16)
    np.savez(out, relief=f16(relief), crease=f16(crease * (1 - mole)), dots=f16(dots * (1 - mole)), brown=f16(brown), red=f16(red),
             hairs=f16(np.clip(-(lum - blur(lum, 4)), 0, None)), known=known, chin=chin, **stats)
    return dict(np.load(out))


def patchwork(people, field, valid, cell, seed, size=S, energy=True, tame=0):
    """Sews patches of about `cell` texels from the people, each blended into the next.
    `tame` leaves out what stands out that many times from the others there: a tattoo, a strand of hair, a seam."""
    rng = np.random.default_rng(seed)
    if tame:
        fit = lambda x: x.astype(np.float32) if x.shape[0] == 512 else cv2.resize(x.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)
        loud = [np.sqrt(blur(fit(np.square(p[field].astype(np.float32))), 5)) for p in people]
        usual = np.nanmedian(np.stack([np.where(fit(p[valid]) > .5, e, np.nan) for p, e in zip(people, loud)]), 0)
        usual = np.fmax(np.nan_to_num(usual, nan=0), np.nanmedian(usual) * .6)
        people = [{field: p[field], valid: np.where(cv2.resize(cv2.dilate((e > tame * usual).astype(np.uint8), np.ones((9, 9))), p[valid].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0, 0, p[valid])} for p, e in zip(people, loud)]
    acc = np.zeros((size, size), np.float32); e = np.zeros_like(acc); tot = np.zeros_like(acc)
    fields = []
    for i, p in enumerate(people * 2):
        n = rng.normal(size=(int(size / cell) + 3,) * 2).astype(np.float32)
        f = cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)
        x, v = p[field].astype(np.float32), p[valid].astype(np.float32)
        if x.shape[0] != size:
            x = cv2.resize(x, (size, size))
        if v.shape[0] != size:
            v = cv2.resize(v, (size, size))
        if i >= len(people):
            x, v = x[:, ::-1], v[:, ::-1]
        v = np.clip(blur(np.pad((v > .5).astype(np.float32), 1)[1:-1, 1:-1], 9 * size / S) * 2 - 1, 0, 1)      # no hard edge at a hole
        fields.append((f - 4 * (1 - v), x, v))
    best = np.max([np.where(v > 0, f, -99) for f, _, v in fields], 0)
    for f, x, v in fields:
        w = np.where(v > 0, np.clip(1 - (best - f) / .35, 0, 1), 0) ** 2
        acc += w * x; e += w * w; tot += w
    out = acc / np.maximum(np.sqrt(e) if energy else tot, 1e-6)
    return np.where(tot > 0, out, 0), tot > 0


def fill_far(x, known, src):
    """Where nobody shows bare skin (round the brows, most of the scalp), repeat grain from the forehead."""
    ys, xs = np.where(src); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, b = (y1 - y0) // 6, (x1 - x0) // 6; t = x[y0 + h:y1 - h, x0 + b:x1 - b]; t = np.concatenate([t, t[::-1]]); t = np.concatenate([t, t[:, ::-1]], 1)
    tile = np.tile(t, (S // t.shape[0] + 1, S // t.shape[1] + 1))[:S, :S]
    w = np.clip(blur(known.astype(np.float32), 8) * 2 - 1, 0, 1)
    return x * w + tile * np.sqrt(np.clip(1 - w * w, 0, 1))


def uneven(Z, P, skin):
    """Uneven tone wider than a pore, up to some two centimetres. Patches of the cheeks and foreheads of ordinary people lie
    all over the face, as strong at every place as on people under thirty. Patches taken from the place itself were
    folds: somebody's line from the nose to the corner of the mouth and the shade of their chin, on every avatar, twice
    as strong as young people have it. That made them ten years older (t1570). What age does there is in age.webp."""
    z = np.load(ava.CACHE / 'uneven.npz'); left = z['left'].astype(np.float32); hold = z['known']; from learn_age import known
    amount = np.array([np.sqrt((v[k & (Z['cheek'] | Z['forehead'])] ** 2).mean()) if (k & Z['cheek']).any() else np.nan for v, k in zip(left, hold)])
    pick = [i for i in np.argsort(np.where(np.isfinite(amount), amount, 9)) if hold[i].sum() > .75 * hold.sum((1, 2)).max()]
    pick = pick[int(.45 * len(pick)):int(.45 * len(pick)) + 18]
    def even(i):
        w = hold[i].astype(np.float32); return left[i] - blur(left[i] * w[..., None], WIDE) / np.maximum(blur(w, WIDE), .05)[..., None]
    some = [dict(x=even(i), v=hold[i]) for i in pick]
    for p in some:
        p['v'] = cv2.erode(p['v'].astype(np.uint8), np.ones((7, 7)))
    sewn = [patchwork([dict(x=np.clip(p['x'][..., q], -.2, .2), v=p['v']) for p in some], 'x', 'v', 100, 8, size=512, tame=2.0) for q in range(3)]
    un = np.stack([x for x, _ in sewn], -1)
    # Only the broad cheek and the forehead are left as they are: no fold runs there
    x, y, deep = np.abs(P[..., 0]), P[..., 1], P[..., 2]; T = back.smooth
    open_ = np.maximum(T(1.25, .85, np.hypot((x - .050) / .020, (y - .268) / .019)), T(.331, .338, y) * T(.360, .350, y) * T(.055, .045, x)) * (deep > .03)
    un = back.sew(dict(un=(un, False)), .017, seed=8, trust=open_.astype(np.float32))['un']
    # How uneven young people are at every place, and the map made so
    who = known(); ids = [str(i) for i in z['ids']]; young = [k for k, i in enumerate(ids) if i in who and who[i][0] < -.2]; lum = np.float32([.3, .5, .2])
    def strength(v, w): return np.sqrt(blur(np.square(v @ lum) * w, 9) / np.maximum(blur(w, 9), .05))
    each = np.stack([np.where(blur(hold[k].astype(np.float32), 9) > .6, strength(even(k), hold[k].astype(np.float32)), np.nan) for k in young])
    each = np.concatenate([each, each[:, :, ::-1]]); many = np.isfinite(each).mean(0) > .3; usual = np.nanmedian(np.where(many, each, 0), 0)
    calm = float(np.median(usual[Z['cheek'] | Z['forehead']])); usual = np.where(many, np.minimum(usual, 1.5 * calm), calm)
    ok = P.any(-1).astype(np.float32); un *= np.clip(blur(usual.astype(np.float32), 5) / np.maximum(strength(un, ok), .3 * calm), .3, 2.)[..., None] / MOTTLED
    # It dies out round the eye, where what is left is lashes and the end of the fold, on the lips and into the hair
    eye = np.hypot((x - .034) / 1.3, y - .299); un *= np.where(deep > .02, T(.013, .026, eye), 1)[..., None]
    un *= (1 - np.clip(blur(cv2.dilate(Z['lips'].astype(np.float32), np.ones((9, 9))), 3), 0, 1))[..., None]
    # Calmer than the face where nobody shows skin, or it reads as dirt
    un = np.clip(un, -.25, .25) * (1 - .4 * (1 - back.trust()[..., None])); un = back.gutter(un.astype(np.float32))
    print(len(young), 'young people; uneven tone, sd in log colour', {k: un[Z[k]].std(0).round(3).tolist() for k in ('cheek', 'forehead', 'chin', 'jaw')})
    save(.5 + un * 2, 'uneven.webp', 92, 512)


def grain():
    """Fine and coarse pores (pores.py) and the finest lines as a square of skin that repeats (skinShader.js lays it on the surface)."""
    z = np.load(ava.CACHE / 'pores.npz')
    x = np.stack([z['even'], z['pores'], .16 * back.lines(GRAIN_WIDE, 1024)], -1)
    print('grain, sd', x.std((0, 1)).round(4))
    # Under each other: as the colours of one picture they would be blurred into each other
    x = np.concatenate(list(np.moveaxis(x, -1, 0)))
    Image.fromarray(((.5 + np.clip(x, -.45, .45)) * 255 + .5).astype(np.uint8)).save(DST / 'grain.webp', quality=88, method=6)


def finish(z):
    """The pores, wrinkles and blotches of the face over the whole head, and all fine layers as pictures."""
    grain()
    # Creases without the pores between them, and without the lashes and the edges of the lids by the corner of the eye:
    # they run together there in the scans, and every head draws the map out most there
    P = back.head(S)['P']; corner = np.hypot((np.abs(P[..., 0]) - .0475) / 1.25, P[..., 1] - .300)
    # Round the eye only lines: what is wider than two millimetres was a dark blot on every face
    eye = np.where(P[..., 2] > .03, 1 - back.smooth(.020, .034, np.hypot((np.abs(P[..., 0]) - .036) / 1.3, P[..., 1] - .297)), 0)
    creases = (blur(z['creases'], 1.2) - .85 * eye * blur(z['creases'], 14)) * np.where(P[..., 2] > .05, back.smooth(.0055, .0125, corner), 1)
    x = back.sew(dict(creases=(np.float32(creases), True), blotches=(z['blotches'], False)))
    # Hardly any creases run over a scalp, some over a nape
    T = up(back.trust())
    x['creases'] *= T + (1 - T) * .7 * back.smooth(.250, .215, back.head(S)['P'][..., 1])
    x = {k: back.gutter(v) for k, v in x.items()}
    save(.5 + np.clip(x['creases'], -.45, .45), 'wrinkles.webp', 84)
    spots = [freckles(), sun_spots(), cv2.resize(np.clip(x['blotches'], 0, None) * 3, (1024, 1024), interpolation=cv2.INTER_AREA)]
    save(back.gutter(np.float32(np.stack(spots, -1))), 'spots.webp', 90, 1024)


def save(x, name, q, s=S):
    Image.fromarray((np.clip(cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA) if s != S else x, 0, 1) * 255 + .5).astype(np.uint8)).save(DST / name, quality=q, method=6)


def not_hair():
    bald = np.asarray(Image.open(ava.ROOT / 'public/assets/textures/hairline_mask.png').convert('RGB').resize((512, 512)), np.float32)[..., 0] / 255
    return up(np.clip(1 - blur(cv2.dilate(bald, np.ones((15, 15))), 5) * 1.3, 0, 1))      # hair at the hairline is no crease


def main():
    DST.mkdir(parents=True, exist_ok=True); TMP.mkdir(exist_ok=True)
    Z, P, cover = L.zones()
    if '--uneven' in sys.argv:
        return uneven(Z, P, not_hair())
    if '--grain' in sys.argv:
        return grain()
    if '--back' in sys.argv:
        return finish(np.load(ava.CACHE / 'layers.npz'))
    big = {k: up(v) > .5 for k, v in Z.items()}
    ids = [f.stem for f in sorted((ava.CACHE / 'people').glob('??????.npz')) if f.stem not in HELD_OUT]
    with cf.ThreadPoolExecutor(6) as ex:
        ppl = {i: p for i, p in zip(ids, ex.map(lambda i: layers(i, Z, big), ids)) if p is not None}
    if '--stats' in sys.argv:
        return
    # What everybody has (the fold beside the nose, the shade of the nostrils) belongs to the colour model
    for q in ('crease', 'brown', 'red', 'dots'):
        num = den = 0
        for p in ppl.values():
            v = p['known'].astype(np.float32); v = v if v.shape == p[q].shape else cv2.resize(v, p[q].shape[::-1])
            num = num + p[q] * v; den = den + v
        common = (num / np.maximum(den, 1)).astype(np.float32); common = blur((common + common[:, ::-1]) / 2, 2)
        for p in ppl.values():
            p[q] = p[q].astype(np.float32) - common
    val = lambda k: {i: float(p[k]) for i, p in ppl.items() if np.isfinite(float(p[k]))}
    rank = lambda k, n, lo=False, where=lambda p: True: [ppl[i] for i, _ in sorted(((i, v) for i, v in val(k).items() if where(ppl[i])), key=lambda t: t[1] * (1 if lo else -1))[:n]]
    n = len(ppl); few = max(6, n // 14)
    old = {i: float(p['fore']) + float(p['under']) for i, p in ppl.items() if np.isfinite(float(p['fore']) + float(p['under']))}
    wr = sorted(old, key=old.get)
    calm = set(wr[:n // 2])
    even = rank('pores', few, lo=True); coarse = [p for p in rank('pores', few * 3) if any(p is ppl[i] for i in calm)][:few] or rank('pores', few)
    print(n, 'people; pores', {k: round(float(np.median([float(p['pores']) for p in v])), 4) for k, v in (('even', even), ('coarse', coarse))})

    a, ka = patchwork(even, 'relief', 'known', 70, 1, tame=1.8); a = fill_far(a, ka, big['forehead'])
    b, kb = patchwork(coarse, 'relief', 'known', 70, 2, tame=1.8); b = fill_far(b, kb, big['forehead'])
    # Creases run on: larger patches, and what lies wider than a pore
    c, kc = patchwork([ppl[i] for i in wr[-few:]], 'crease', 'known', 330, 3, tame=2.2)
    skin = not_hair()
    # One deep furrow between the brows would show on every face
    glabella = up(np.exp(-(P[..., 0] / .012) ** 2 - ((P[..., 1] - .332) / .016) ** 2) * (P[..., 2] > .05))
    c = .15 * np.tanh(c / .15) * (1 - .75 * glabella)
    c = np.where(kc, c, 0) * skin * np.clip(blur(kc.astype(np.float32), 8) * 2 - 1, 0, 1)
    bl, _ = patchwork(rank('blotch', few), 'red', 'known', 120, 6, energy=False)
    edge = up(1 - blur(cv2.dilate((Z['lips'] | ~Z['skin']).astype(np.float32), np.ones((9, 9))), 2))
    sewn = {k: np.float32(v) for k, v in dict(even=a, pores=b, creases=c, blotches=bl * edge).items()}; np.savez(ava.CACHE / 'layers.npz', **sewn)
    finish(sewn)
    uneven(Z, P, skin)
    st, ks = patchwork(rank('stubble', few), 'hairs', 'chin', 80, 7)
    save(np.clip(st * 4.5, 0, 1), 'stubble.webp', 84)
    # Zones for the shader: beard, lips, hair-bearing scalp
    hair = np.asarray(Image.open(ava.ROOT / 'public/assets/textures/hairline_mask.png').convert('RGB').resize((512, 512)), np.float32)[..., 0] / 255
    lip = np.asarray(Image.open(ava.ROOT / 'public/assets/textures/skin_masks.png').resize((512, 512)), np.float32)[..., 0] / 255
    # The beard zone is where men's skin is darker than their cheeks: learned, not drawn
    zone = np.mean([cv2.resize(np.where(p['chin'], blur(p['hairs'].astype(np.float32), 12), 0).astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) for p in rank('stubble', few * 2)], 0)
    zone = (zone + zone[:, ::-1]) / 2; zone = blur(np.clip((zone / np.percentile(zone[Z['chin']], 50) - .35) / .4, 0, 1).astype(np.float32), 3) * (lip < .15)
    # and ends softly where a beard ends
    ends = np.asarray(Image.open(ava.ROOT / 'public/assets/textures/beard_masks.png').convert('RGB').resize((512, 512)), np.float32).max(-1) / 255
    zone = np.minimum(zone, np.clip(blur(cv2.morphologyEx(ends, cv2.MORPH_CLOSE, np.ones((25, 25))), 9) * 1.25, 0, 1)) * (lip < .15)
    save(np.stack([zone, lip, hair], -1), 'zones.webp', 92, 512)
    for f in sorted(DST.iterdir()):
        print(f.name, f.stat().st_size // 1024, 'kB')
    crop = lambda x: np.clip(x, 0, 1)[620:1220, 640:1408]
    s1 = np.stack([up(freckles()) * 3, up(sun_spots()) * 3], -1)
    Image.fromarray((np.concatenate([np.concatenate([crop(.5 + a * 1.5), crop(.5 + b * 1.5), crop(.5 + c * 1.5)], 1), np.concatenate([crop(s1[..., 0]), crop(s1[..., 1]), crop(st * 4.5)], 1)]) * 255).astype(np.uint8)).save(ava.CACHE / 'learn' / 'fine.png')


if __name__ == '__main__':
    main()
