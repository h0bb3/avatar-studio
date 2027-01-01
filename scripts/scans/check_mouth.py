#!/usr/bin/env python3
"""Do teeth or tongue come through the skin? Counts it over random heads in every expression preset (about 20 s).

  .venv/bin/python scripts/scans/check_mouth.py     after export_shape.py; exits 1 when a smile or a resting face fails
"""
import json
import re
import struct
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'public' / 'assets'
HEADS = 40
SHOWS = .0002  # metres


def load():
    meta = json.loads((ASSETS / 'gnm_meta.json').read_text())
    mesh, ident = (ASSETS / 'gnm_mesh.bin').read_bytes(), (ASSETS / 'gnm_identity.bin').read_bytes()
    kinds = dict(uint16=np.uint16, uint32=np.uint32, float32=np.float32)

    def cut(d):
        t = kinds[d['dtype']]
        return np.frombuffer(mesh, t, d['length'] // t().itemsize, d['offset'])

    T = cut(meta['canonical']['positions']).reshape(-1, 3).astype(float)
    K, N = struct.unpack('<II', ident[:8])
    scales = np.frombuffer(ident, np.float32, K, 8)
    at = 8 + K * 4 + K * 48 + 48
    mean = T + np.frombuffer(ident, np.int16, N * 3, at + 4).reshape(-1, 3) * struct.unpack('<f', ident[at:at + 4])[0] / 32767
    modes = np.frombuffer(ident, np.int16, K * N * 3, at + 4 + 2 * (N * 3 + N * 3 % 2)).reshape(K, -1) * (scales[:, None] / 32767)
    return meta, cut, mean, modes


def move_lips(raw, steps):
    """As `moveLips` in src/rig/sliders.js."""
    d = json.loads((ASSETS / 'semantic_sliders.json').read_text()); lips = d['lips']
    a = np.dot(lips['height'], raw)
    reach = lambda v: lips['reach'][int(v >= 0)]
    s = reach(a) * np.sinh(a / reach(a)) + steps * lips['step']
    b = reach(s) * np.arcsinh(s / reach(s))
    out = raw.copy(); n = len(lips['bend'])
    out[:n] += np.array(d['vectors']['lipFullness']) / lips['step'] * (b - a) + np.array(lips['bend']) * (b * b - a * a)
    return out


def own_mouth(raw, steps):
    """As `addMouth` there: the sliders for the bow of the upper lip and the groove above it, both at `steps`."""
    out = raw.copy()
    for o in json.loads((ASSETS / 'semantic_sliders.json').read_text())['lips']['own'].values():
        now = o['mean'] + o['unit'] * raw[o['mode']]
        out[o['mode']] += (np.clip(now + steps * o['step'], o['least'], o['most']) - now) / o['unit']
    return out


def at_age(raw, steps, lips=0):
    """As `addSliders` in src/rig/sliders.js does the age and the lip slider."""
    d = json.loads((ASSETS / 'semantic_sliders.json').read_text()); change = steps * np.array(d['vectors']['age']) + steps ** 2 * np.array(d['age']['bend'])
    change = np.r_[change, np.array(d['lips']['keep']) @ change]
    return move_lips(raw + np.r_[change, np.zeros(len(raw) - len(change))], steps * d['age']['lips'] + lips)


def in_front(p, skin, verts):
    """How far each point lies in front of the skin, seen from straight ahead; -1 beside it."""
    a, b, c = (p[skin[:, k]] for k in range(3))
    q = p[verts][:, None]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    a, b, c, d = (x[d > 1e-9] for x in (a, b, c, d))
    u = ((q[..., 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (q[..., 1] - a[:, 1])) / d
    v = ((b[:, 0] - a[:, 0]) * (q[..., 1] - a[:, 1]) - (q[..., 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    z = np.where((u >= 0) & (v >= 0) & (u + v <= 1), a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2]), -9).max(1)
    return np.where(z > -8, q[:, 0, 2] - z, -1)


def main():
    meta, cut, mean, modes = load()
    ids = lambda n: cut(meta['parts'][n]['renderToOrig']).astype(int)
    r2o = ids('skin')
    lining = np.zeros(len(mean))
    np.maximum.at(lining, r2o, cut(meta['parts']['skin']['attrs']['mouthSock']))
    tri = r2o[cut(meta['parts']['skin']['indices']).reshape(-1, 3)]
    c = mean[tri].mean(1)
    tri = tri[(lining[tri].max(1) < .02) & (c[:, 1] > .19) & (c[:, 1] < .262) & (c[:, 2] > .07) & (np.abs(c[:, 0]) < .045)]
    raw = np.frombuffer((ASSETS / 'gnm_expressions.bin').read_bytes(), np.int16).reshape(-1, 4)
    names = {e['name']: e for e in meta['expressions']}
    source = (ROOT / 'src' / 'anim' / 'blendshapeMap.js').read_text()
    faces = {m[1]: {k: float(v) for k, v in re.findall(r'(\w+): ([\d.]+)', m[2])}
             for m in re.finditer(r"id: '(\w+)',\s*label: '[^']*',\s*expressions: \{([^}]*)\}", source)}
    rng = np.random.default_rng(3)
    # Random heads differ in the learned modes and keep their mouth, as in the rig (`gnmModel.js`); the last modes are the lips' own
    learned = json.loads((ASSETS / 'semantic_sliders.json').read_text())['lips'].get('modes', [len(modes)])[0]
    keep = np.array(json.loads((ASSETS / 'semantic_sliders.json').read_text())['lips']['keep'])
    d = json.loads((ASSETS / 'semantic_sliders.json').read_text()); draws = rng.normal(0, .9, (HEADS, learned))
    sex = np.array(d['vectors']['gender'])
    draws -= np.outer((1 - d['sameSex']) * (draws @ sex[:learned]) / (sex @ sex), sex[:learned])     # and their sex
    draws -= np.outer(draws @ d['age']['reads'], d['vectors']['age'])                                # and their age
    raws = [np.zeros(len(modes))] + [np.r_[r, keep @ r, np.zeros(len(modes) - len(r) - len(keep))] for r in draws]
    heads = [mean + (r @ modes).reshape(-1, 3) for r in raws]
    heads += [mean + (move_lips(r, v) @ modes).reshape(-1, 3) for r in raws[:HEADS // 2] for v in (-2, 2)]     # the slider's ends
    heads += [mean + (at_age(r, v, w) @ modes).reshape(-1, 3) for r in raws[:HEADS // 2] for v in (-1, 1) for w in (-2, 0, 2)]  # and both ends of the age
    heads += [mean + (own_mouth(move_lips(r, w), v) @ modes).reshape(-1, 3) for r in raws[:HEADS // 4] for v in (-1, 1) for w in (-2, 2)]  # and of the bow and the groove
    settings = [(0, 0)] * len(raws) + [(0, v) for _ in raws[:HEADS // 2] for v in (-2, 2)] + [(v, w) for _ in raws[:HEADS // 2] for v in (-1, 1) for w in (-2, 0, 2)] + [(f'0, bow and groove {v}', w) for _ in raws[:HEADS // 4] for v in (-1, 1) for w in (-2, 2)]
    parts = {n: np.unique(ids(n)) for n in ('upper_teeth', 'lower_teeth', 'tongue')}
    global one

    def one(job):
        weights, some = job
        worst = []
        for h in some:
            p = heads[h].copy()
            for n, w in weights.items():
                e = names[n]
                q = raw[e['offset']:e['offset'] + e['count']]
                p[q[:, 0].view(np.uint16)] += w * q[:, 1:] * (e['scale'] / 32767)
            worst.append([in_front(p, tri, v).max() for v in parts.values()])
        return np.array(worst)

    bad, halves = 0, np.array_split(np.arange(len(heads)), 2)
    with get_context('fork').Pool(12) as pool:      # threads spent their time waiting for each other
        results = pool.map(one, [(w, some) for w in faces.values() for some in halves], 1)
    results = [np.concatenate(results[k:k + 2]) for k in range(0, len(results), 2)]
    for face, worst in zip(faces, results):
        shows = (worst > SHOWS).sum(0)
        bad += shows.sum() if face in ('neutral', 'warmSmile') else max(0, shows.sum() - 2)
        print(f'{face:10s}', ', '.join(f'{n} {w * 1000:+.1f} mm, {k} of {len(heads)}' for n, w, k in zip(parts, worst.max(0), shows)),
              *(f'| age {settings[h][0]}, lips {settings[h][1]}: {worst[h].max() * 1000:+.1f}' for h in np.flatnonzero((worst > SHOWS).any(1))))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
