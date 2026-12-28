#!/usr/bin/env python3
"""Writes the learned expressions into the rig's asset.

  .venv/bin/python scripts/scans/export_moves.py     after learn_moves.py

The eyelids and the tongue keep GNM's movement: the lids must meet exactly, and no camera sees the tongue.
"""
import json

import numpy as np
from scipy.spatial import cKDTree

import ava
import shape
from export_shape import OUT, fill_inside, group  # noqa: E402, also finds the module below
from build_gnm_assets import pack_expressions  # noqa: E402


def main():
    m = shape.load_model(); z = np.load(ava.CACHE / 'moves_model.npz')
    T, names = m['template_vertex_positions'].astype(np.float64), [str(n) for n in m['expression_names']]
    known = z['vertices']
    D = np.zeros((len(names), len(T), 3)); D[:, known] = z['mean'].reshape(len(names), -1, 3)
    # Fades out towards the edge of the learned face and towards the eyelids
    skin = group(m, 'skin') & group(m, 'skin_exterior')
    beyond = np.flatnonzero(skin & ~np.isin(np.arange(len(T)), known))
    fade = np.clip(cKDTree(T[beyond]).query(T)[0] / .018, 0, 1)
    near = cKDTree(T[group(m, 'eyes')]).query(T)[0]
    fade *= np.clip((near - .002) / .008, 0, 1)
    D *= (fade * fade * (3 - 2 * fade))[:, None]
    for j, n in enumerate(names):
        if n.startswith(('eyes_', 'tongue_', 'upper_lid')):
            D[j] = 0
    hidden = group(m, 'skin') & ~group(m, 'skin_exterior') & (T[:, 2] > .03)
    fill_inside(m, T, D, group(m, 'mouth_sock') & hidden, 0, 'inside of the mouth:')
    nostril = hidden & (T[:, 1] > .2512) & (T[:, 1] < .29) & (np.abs(T[:, 0]) < .02) & (T[:, 2] > .09) & ~group(m, 'mouth_sock')
    fill_inside(m, T, D, nostril, 1, 'nostrils:')
    # The lower teeth go with the chin: people drop the jaw a little in many faces
    chin = skin & (np.abs(T[:, 0]) < .012) & (T[:, 1] > .196) & (T[:, 1] < .212) & (T[:, 2] > .10)
    low = group(m, 'lower_teeth_and_gums') | group(m, 'tongue')
    drop = D[:, chin].mean(1)
    drop[np.linalg.norm(drop, axis=1) < 2e-4] = 0
    D[:, low] = drop[:, None]
    header, data = pack_expressions(names, m['expression_basis'] + D, 8e-5)
    (OUT / 'gnm_expressions.bin').write_bytes(data)
    meta = json.loads((OUT / 'gnm_meta.json').read_text()); meta['expressions'] = header
    (OUT / 'gnm_meta.json').write_text(json.dumps(meta, indent=2))
    print(len(data) // 1024, 'kB,', sum(h['count'] for h in header), 'movements')


if __name__ == '__main__':
    main()
