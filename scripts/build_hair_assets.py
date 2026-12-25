#!/usr/bin/env python3
"""
Build-time retargeting pipeline: MakeHuman Community CC0 / CC-BY 4.0 sculpted
hair & beard meshes -> compact GNM Head v4 binary assets under public/assets/hair/.

Uses HTTP Range requests to extract ONLY the curated .obj/.png files from the
official MakeHuman Community asset packs into tmp/mh_cache/ (gitignored).
Computes:
  - Exact MakeHuman base.obj -> GNM Head v4 alignment + Thin-Plate Spline warp
  - Exact 3D GNM skull + ear SDF clearance (ZERO ear penetration!)
  - UV seam splitting, smooth normals, flow-aligned tangent vectors (aTangent)
  - Sparse k=3 canonical GNM skin binding (bindIdx, bindW) for identity sliders
  - Normalized recolorable 512x512 RGBA luminance+alpha & tangent-space normal maps

Run with:
  .venv/bin/python scripts/build_hair_assets.py
"""

import io
import json
import math
import os
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "tmp" / "mh_cache"
OUT_DIR = ROOT / "public" / "assets" / "hair"
TEX_DIR = OUT_DIR / "textures"
META_PATH = ROOT / "public" / "assets" / "gnm_meta.json"
MESH_PATH = ROOT / "public" / "assets" / "gnm_mesh.bin"

MH_BASE_URL = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj"

PACK_URLS = {
    "system_cc0": "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
    "hair01_cc0": "https://files.makehumancommunity.org/asset_packs/hair01/hair01_cc0.zip",
    "hair02_ccby": "https://files.makehumancommunity.org/asset_packs/hair02/hair02_ccby.zip",
    "beards05_cc0": "https://files.makehumancommunity.org/asset_packs/bodyparts05/bodyparts05_cc0.zip",
    "beards06_ccby": "https://files.makehumancommunity.org/asset_packs/bodyparts06/bodyparts06_cc-by.zip",
}

# Curated hair & beard catalog (every entry verified for license + visual quality)
HAIR_ASSETS = [
    {
        "id": "shortTextured",
        "kind": "hair",
        "label": "Short Textured",
        "pack": "system_cc0",
        "obj": "hair/short02/short02.obj",
        "mhclo": "hair/short02/short02.mhclo",
        "diffuse": "hair/short02/short02_diffuse.png",
        "normal": "hair/short02/short02_normal.png",
        "earMode": "short",
        "author": "MakeHuman System",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html",
        "maxDim": 512,
    },
    {
        "id": "sweptBack",
        "kind": "hair",
        "label": "Swept Back",
        "pack": "system_cc0",
        "obj": "hair/short04/short04.obj",
        "mhclo": "hair/short04/short04.mhclo",
        "diffuse": "hair/short04/short04_diffuse.png",
        "normal": None,
        "earMode": "short",
        "author": "MakeHuman System",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html",
        "maxDim": 512,
    },
    {
        "id": "sidePart",
        "kind": "hair",
        "label": "Side Part",
        "pack": "system_cc0",
        "obj": "hair/short01/short01.obj",
        "mhclo": "hair/short01/short01.mhclo",
        "diffuse": "hair/short01/short01_diffuse.png",
        "normal": None,
        "earMode": "short",
        "author": "MakeHuman System",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html",
        "maxDim": 512,
    },
    {
        "id": "classicBob",
        "kind": "hair",
        "label": "Classic Bob",
        "pack": "hair01_cc0",
        "obj": "hair/toigo_curled_under_bob/bob_curled_under.obj",
        "mhclo": "hair/toigo_curled_under_bob/toigo_curled_under_bob.mhclo",
        "diffuse": "hair/toigo_curled_under_bob/GingerHair.png",
        "normal": "hair/toigo_curled_under_bob/BakedHairNORMAL.png",
        "earMode": "drape",
        "author": "MargaretToigo",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/hair01.html",
        "maxDim": 512,
    },
    {
        "id": "mediumWavy",
        "kind": "hair",
        "label": "Medium Wavy",
        "pack": "hair02_ccby",
        "obj": "hair/elvs_short_daisy_hair/elvs_short_daisyh1.obj",
        "mhclo": "hair/elvs_short_daisy_hair/elvs_short_daisy_hair.mhclo",
        "diffuse": "hair/elvs_short_daisy_hair/daisyhair1.png",
        "normal": "hair/elvs_short_daisy_hair/daisyhair1_normals.png",
        "earMode": "drape",
        "author": "Elvaerwyn",
        "license": "CC-BY-4.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/hair02.html",
        "maxDim": 512,
    },
    {
        "id": "longLayered",
        "kind": "hair",
        "label": "Long Layered",
        "pack": "hair02_ccby",
        "obj": "hair/elvs_hazel_hair/elvs_hazel_hair.obj",
        "mhclo": "hair/elvs_hazel_hair/elvs_hazel_hair.mhclo",
        "diffuse": "hair/elvs_hazel_hair/elvs_hazel_hair_diffuse.png",
        "normal": "hair/elvs_hazel_hair/elvs_hazel_hair_normal.png",
        "earMode": "drape",
        "author": "Elvaerwyn",
        "license": "CC-BY-4.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/hair02.html",
        "maxDim": 512,
    },
    {
        "id": "highBun",
        "kind": "hair",
        "label": "High Bun",
        "pack": "hair01_cc0",
        "obj": "hair/rehmanpolanski_hair_bun_brown/hair_bun_brown.obj",
        "mhclo": "hair/rehmanpolanski_hair_bun_brown/rehmanpolanski_hair_bun_brown.mhclo",
        "diffuse": "hair/rehmanpolanski_hair_bun_brown/Hair_bun_brown.png",
        "normal": None,
        "earMode": "short",
        "author": "RehmanPolanski",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/hair01.html",
        "maxDim": 512,
    },
    {
        "id": "shortBoxed",
        "kind": "beard",
        "label": "Short Boxed",
        "pack": "beards05_cc0",
        "obj": "clothes/grinsegold_beard_sigmund_wip/beard_sigmund.obj",
        "mhclo": "clothes/grinsegold_beard_sigmund_wip/grinsegold_beard_sigmund_wip.mhclo",
        "diffuse": "clothes/grinsegold_beard_sigmund_wip/Material_Diffuse_Color1_d.png",
        "normal": "clothes/grinsegold_beard_sigmund_wip/Material_Diffuse_Color1_hn.png",
        "earMode": "beard",
        "author": "grinsegold",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html",
        "maxDim": 512,
    },
    {
        "id": "fullBeard",
        "kind": "beard",
        "label": "Full Beard",
        "pack": "beards06_ccby",
        "obj": "clothes/grinsegold_full_beard/full_beard.obj",
        "mhclo": "clothes/grinsegold_full_beard/grinsegold_full_beard.mhclo",
        "diffuse": "clothes/grinsegold_full_beard/Full_beard_black_diff.png",
        "normal": "clothes/grinsegold_full_beard/Full_beard_black_diff_hn.png",
        "earMode": "beard",
        "author": "grinsegold",
        "license": "CC-BY-4.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/bodyparts06.html",
        "maxDim": 512,
    },
    {
        "id": "goatee",
        "kind": "beard",
        "label": "Goatee",
        "pack": "beards05_cc0",
        "obj": "clothes/culturalibre_faun_beard/faun_beard.obj",
        "mhclo": "clothes/culturalibre_faun_beard/culturalibre_faun_beard.mhclo",
        "diffuse": "clothes/culturalibre_faun_beard/brown.png",
        "normal": None,
        "earMode": "beard",
        "author": "culturalibre",
        "license": "CC0-1.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html",
        "maxDim": 512,
    },
    {
        "id": "mustache",
        "kind": "beard",
        "label": "Mustache",
        "pack": "beards06_ccby",
        "obj": "clothes/grinsegold_moustache/moustache.obj",
        "mhclo": "clothes/grinsegold_moustache/grinsegold_moustache.mhclo",
        "diffuse": "clothes/grinsegold_moustache/Moustache_black_diff.png",
        "normal": "clothes/grinsegold_moustache/Moustache_black_diff_hn.png",
        "earMode": "beard",
        "author": "grinsegold",
        "license": "CC-BY-4.0",
        "source": "https://static.makehumancommunity.org/assets/assetpacks/bodyparts06.html",
        "maxDim": 512,
    },
]


class RemoteFile:
    """Seekable HTTP Range reader for zipfile random access without downloading huge packs."""
    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "AvatarStudioBuilder/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n: int = -1):
        if n == -1 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}", "User-Agent": "AvatarStudioBuilder/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        self.pos += len(data)
        return data


def ensure_cached_files():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    base_path = CACHE_DIR / "base.obj"
    if not base_path.exists():
        print("Downloading MakeHuman CC0 base.obj...")
        urllib.request.urlretrieve(MH_BASE_URL, base_path)

    needed_by_pack = {}
    for item in HAIR_ASSETS:
        pack = item["pack"]
        needed_by_pack.setdefault(pack, set())
        for key in ("obj", "mhclo", "diffuse", "normal"):
            rel = item.get(key)
            if not rel:
                continue
            dst = CACHE_DIR / pack / rel
            if not dst.exists() or dst.stat().st_size == 0:
                needed_by_pack[pack].add(rel)

    for pack, rels in needed_by_pack.items():
        if not rels:
            continue
        url = PACK_URLS[pack]
        print(f"Extracting {len(rels)} file(s) from {pack} via HTTP Range...")
        zf = zipfile.ZipFile(RemoteFile(url))
        for rel in sorted(rels):
            dst = CACHE_DIR / pack / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(rel)
            dst.write_bytes(data)
            print(f"  cached {pack}/{rel} ({len(data)//1024} KB)")


def load_obj_full(path: Path):
    """Load OBJ positions, UVs, and triangulated faces preserving UV seam corner indices."""
    verts = []
    uvs = []
    faces = []  # list of ((v0,vt0), (v1,vt1), (v2,vt2))
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                uvs.append((float(p[1]), float(p[2])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                corners = []
                for tok in parts:
                    sp = tok.split("/")
                    vi = int(sp[0])
                    if vi < 0:
                        vi = len(verts) + vi
                    else:
                        vi -= 1
                    vti = -1
                    if len(sp) > 1 and sp[1]:
                        vti = int(sp[1])
                        if vti < 0:
                            vti = len(uvs) + vti
                        else:
                            vti -= 1
                    corners.append((vi, vti))
                # Fan-triangulate quads / ngons
                for k in range(1, len(corners) - 1):
                    faces.append((corners[0], corners[k], corners[k + 1]))
    verts_arr = np.asarray(verts, dtype=np.float64)
    uvs_arr = np.asarray(uvs, dtype=np.float64) if uvs else np.zeros((1, 2), dtype=np.float64)
    return verts_arr, uvs_arr, faces


def load_gnm_skin():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    raw = MESH_PATH.read_bytes()
    ps = meta["canonical"]["positions"]
    gnm_pos = np.frombuffer(raw[ps["offset"]:ps["offset"] + ps["length"]], dtype=np.float32).reshape(-1, 3).astype(np.float64)

    skin_part = meta["parts"]["skin"]
    r2o_info = skin_part["renderToOrig"]
    idx_info = skin_part["indices"]
    ms_info = skin_part["attrs"]["mouthSock"]
    r2o = np.frombuffer(raw[r2o_info["offset"]:r2o_info["offset"] + r2o_info["length"]], dtype=np.uint16)
    tris_r = np.frombuffer(raw[idx_info["offset"]:idx_info["offset"] + idx_info["length"]], dtype=np.uint32).reshape(-1, 3)
    mouth_sock_r = np.frombuffer(raw[ms_info["offset"]:ms_info["offset"] + ms_info["length"]], dtype=np.float32)

    # Compute smooth per-orig-vertex outward normals on outer skin (excluding mouthSock interior)
    skin_normals = np.zeros_like(gnm_pos)
    ext_mask = np.zeros(len(gnm_pos), dtype=bool)
    for t in tris_r:
        oa, ob, oc = int(r2o[t[0]]), int(r2o[t[1]]), int(r2o[t[2]])
        if mouth_sock_r[t[0]] > 0.3 or mouth_sock_r[t[1]] > 0.3 or mouth_sock_r[t[2]] > 0.3:
            continue
        ext_mask[oa] = ext_mask[ob] = ext_mask[oc] = True
        e1 = gnm_pos[ob] - gnm_pos[oa]
        e2 = gnm_pos[oc] - gnm_pos[oa]
        fn = np.cross(e1, e2)
        skin_normals[oa] += fn
        skin_normals[ob] += fn
        skin_normals[oc] += fn

    lens = np.linalg.norm(skin_normals, axis=1, keepdims=True)
    skin_normals = np.where(lens > 1e-10, skin_normals / np.maximum(lens, 1e-10), np.array([0.0, 0.0, 1.0]))

    # Canonical head external skin vertices (exclude lower shoulders/collar)
    head_idx = np.where(ext_mask & (gnm_pos[:, 1] > 0.145))[0]
    head_pos = gnm_pos[head_idx]
    head_norm = skin_normals[head_idx]

    # Exact protruding GNM ear vertices (outer helix, antihelix, lobe)
    ear_mask_local = (
        (np.abs(head_pos[:, 0]) > 0.0775)
        & (head_pos[:, 1] > 0.245)
        & (head_pos[:, 1] < 0.308)
        & (head_pos[:, 2] > -0.004)
        & (head_pos[:, 2] < 0.036)
    )
    ear_pos = head_pos[ear_mask_local]
    ear_norm = head_norm[ear_mask_local]

    return gnm_pos, skin_normals, head_idx, head_pos, head_norm, ear_pos, ear_norm


def farthest_point_sample(pts: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    n = len(pts)
    if n <= k:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(n))]
    dists = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(dists))
        chosen.append(nxt)
        d = np.linalg.norm(pts - pts[nxt], axis=1)
        dists = np.minimum(dists, d)
    return np.asarray(chosen, dtype=np.int32)


def build_mh_to_gnm_warp(mh_raw_verts: np.ndarray, gnm_head_pos: np.ndarray, gnm_head_norm: np.ndarray):
    """Build exact Thin-Plate Spline warp from MakeHuman base.obj (decimeters) -> GNM Head v4 (meters)."""
    # Convert MH decimeters -> meters and isolate head/neck region
    mh_m = mh_raw_verts * 0.1
    top_y = mh_m[:, 1].max()
    mh_head = mh_m[mh_m[:, 1] > top_y - 0.30]

    # Measure key anatomical bounds for rigid + anisotropic initial alignment
    mh_crown = mh_head[np.argmax(mh_head[:, 1])]
    mh_nose = mh_head[np.argmax(mh_head[:, 2])]
    mh_upper = mh_head[mh_head[:, 1] > top_y - 0.16]
    mh_back = mh_upper[np.argmin(mh_upper[:, 2])]
    mh_ear_band = mh_head[(mh_head[:, 1] > top_y - 0.21) & (mh_head[:, 1] < top_y - 0.08)]
    mh_ear_r = mh_ear_band[np.argmax(mh_ear_band[:, 0])]
    mh_ear_l = mh_ear_band[np.argmin(mh_ear_band[:, 0])]

    g_crown = gnm_head_pos[np.argmax(gnm_head_pos[:, 1])]
    g_nose = gnm_head_pos[np.argmax(gnm_head_pos[:, 2])]
    g_upper = gnm_head_pos[gnm_head_pos[:, 1] > g_crown[1] - 0.16]
    g_back = g_upper[np.argmin(g_upper[:, 2])]
    g_ear_band = gnm_head_pos[(gnm_head_pos[:, 1] > g_crown[1] - 0.18) & (gnm_head_pos[:, 1] < g_crown[1] - 0.06) & (gnm_head_pos[:, 2] < 0.06)]
    g_ear_r = g_ear_band[np.argmax(g_ear_band[:, 0])]
    g_ear_l = g_ear_band[np.argmin(g_ear_band[:, 0])]

    # Per-axis scale from ears (X), nose->back (Z), crown->nose (Y)
    mh_w = max(0.10, mh_ear_r[0] - mh_ear_l[0])
    g_w = max(0.10, g_ear_r[0] - g_ear_l[0])
    sx = g_w / mh_w

    mh_d = max(0.12, mh_nose[2] - mh_back[2])
    g_d = max(0.12, g_nose[2] - g_back[2])
    sz = g_d / mh_d

    # Y scale matched to crown-to-nose height
    mh_h = max(0.08, mh_crown[1] - mh_nose[1])
    g_h = max(0.08, g_crown[1] - g_nose[1])
    sy = np.clip(g_h / mh_h, 0.85, 1.15)
    # Use clean isotropic scale blend to preserve natural head proportions before TPS
    s_iso = (sx + sy + sz) / 3.0
    scale = np.array([s_iso * 0.65 + sx * 0.35, s_iso * 0.65 + sy * 0.35, s_iso * 0.65 + sz * 0.35])

    # Translate so nose/ear midpoint aligns exactly with GNM
    mh_anchor = np.array([0.0, mh_crown[1], 0.5 * (mh_nose[2] + mh_back[2])]) * scale
    g_anchor = np.array([0.0, g_crown[1], 0.5 * (g_nose[2] + g_back[2])])
    offset = g_anchor - mh_anchor

    # Keep only outer MH skull/face/ear vertices (filter out eyes/inner mouth/back neck clutter)
    # Filter to vertices above neck base that have clean spacing
    mh_aligned = mh_head * scale + offset
    # Compute rough centroid for outward filtering
    mh_center = np.array([0.0, 0.295, 0.032])

    # Run 4 nearest-surface ICP iterations using GNM head KD-tree
    tree = cKDTree(gnm_head_pos)
    cur = mh_aligned.copy()
    for it in range(4):
        dists, nn = tree.query(cur)
        inliers = dists < (0.032 if it < 2 else 0.018)
        src_c = cur[inliers]
        dst_c = gnm_head_pos[nn[inliers]]
        # Rigid translation + slight uniform scale step (keeps symmetry)
        t_step = np.median(dst_c - src_c, axis=0)
        t_step[0] = 0.0  # preserve midline symmetry
        cur += t_step * 0.7
        offset += t_step * 0.7

    # Restrict anchor region to actual GNM head/face/ear/upper-neck surface
    dists, nn = tree.query(cur)
    inliers = (dists < 0.016) & (cur[:, 1] > 0.175)
    # Exclude deep interior points that map to mouth/nostrils
    in_pts = cur[inliers]
    out_pts = gnm_head_pos[nn[inliers]]

    # Farthest-point sample ~360 well-distributed anchor pairs across skull, face, jaw, ears
    fps = farthest_point_sample(in_pts, 360, seed=1337)
    src_anchors = in_pts[fps]
    dst_anchors = out_pts[fps]

    # Add exact key anatomical pin anchors for crown, nose, ears, back skull
    pin_src = np.array([
        mh_crown * scale + offset,
        mh_nose * scale + offset,
        mh_back * scale + offset,
        mh_ear_r * scale + offset,
        mh_ear_l * scale + offset,
    ])
    pin_dst = np.array([g_crown, g_nose, g_back, g_ear_r, g_ear_l])
    src_anchors = np.vstack([src_anchors, pin_src])
    dst_anchors = np.vstack([dst_anchors, pin_dst])

    # Tight 3D Thin-Plate Spline residual warp (sub-mm skull fit prevents skin poking through close hair!)
    delta = dst_anchors - src_anchors
    tps = RBFInterpolator(src_anchors, delta, kernel="thin_plate_spline", smoothing=1e-5)

    warped = cur[inliers] + tps(cur[inliers])
    w_dists, _ = tree.query(warped)
    rms_mm = float(np.sqrt(np.mean(w_dists ** 2)) * 1000.0)
    p95_mm = float(np.percentile(w_dists, 95) * 1000.0)
    print(f"TPS Retarget MakeHuman -> GNM: scale={scale.round(3)}, anchors={len(src_anchors)}, head RMS={rms_mm:.2f} mm, p95={p95_mm:.2f} mm")

    def warp_fn(pts_mh_dm: np.ndarray) -> np.ndarray:
        pts_m = pts_mh_dm * 0.1
        aligned = pts_m * scale + offset
        # Dampen TPS warp gracefully far down on shoulders/long hair tips (>12cm below chin)
        y_fade = np.clip((aligned[:, 1] - 0.08) / 0.10, 0.25, 1.0)[:, None]
        disp = tps(aligned)
        # Clamp wild TPS extrapolation for far-hanging hair locks
        disp_len = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(disp_len > 0.025, disp * (0.025 / np.maximum(disp_len, 1e-8)), disp)
        return aligned + disp * y_fade

    return warp_fn, rms_mm


def build_vertex_adjacency(num_verts: int, faces_idx: np.ndarray):
    adj = [set() for _ in range(num_verts)]
    for t in faces_idx:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
    return [list(s) for s in adj]


def eval_mhclo_positions(mhclo_path: Path, mh_base_verts: np.ndarray) -> np.ndarray:
    """Evaluate exact MakeHuman asset vertex positions in base.obj coordinate space using .mhclo."""
    sx = sy = sz = 1.0
    in_verts = False
    out = []
    with open(mhclo_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if not in_verts:
                if parts[0] == "x_scale" and len(parts) >= 4:
                    v1, v2, ref = int(parts[1]), int(parts[2]), float(parts[3])
                    if ref > 1e-6:
                        sx = abs(mh_base_verts[v1, 0] - mh_base_verts[v2, 0]) / ref
                elif parts[0] == "y_scale" and len(parts) >= 4:
                    v1, v2, ref = int(parts[1]), int(parts[2]), float(parts[3])
                    if ref > 1e-6:
                        sy = abs(mh_base_verts[v1, 1] - mh_base_verts[v2, 1]) / ref
                elif parts[0] == "z_scale" and len(parts) >= 4:
                    v1, v2, ref = int(parts[1]), int(parts[2]), float(parts[3])
                    if ref > 1e-6:
                        sz = abs(mh_base_verts[v1, 2] - mh_base_verts[v2, 2]) / ref
                elif parts[0] == "verts":
                    in_verts = True
                continue
            # Stop at delete_verts; skip inline metadata lines like material/z_depth
            if parts[0] == "delete_verts":
                break
            if parts[0] in ("z_depth", "max_pole", "material", "obj_file"):
                continue
            if len(parts) == 1:
                i0 = int(parts[0])
                out.append(mh_base_verts[i0])
            elif len(parts) >= 9:
                i0, i1, i2 = int(parts[0]), int(parts[1]), int(parts[2])
                w0, w1, w2 = float(parts[3]), float(parts[4]), float(parts[5])
                ox, oy, oz = float(parts[6]), float(parts[7]), float(parts[8])
                p = w0 * mh_base_verts[i0] + w1 * mh_base_verts[i1] + w2 * mh_base_verts[i2]
                out.append(p + np.array([ox * sx, oy * sy, oz * sz], dtype=np.float64))
    return np.asarray(out, dtype=np.float64)


def resolve_skull_and_ear_clearance(
    pos: np.ndarray,
    raw_faces,
    ear_mode: str,
    head_tree: cKDTree,
    head_pos: np.ndarray,
    head_norm: np.ndarray,
    ear_tree: cKDTree,
    ear_pos: np.ndarray,
    ear_norm: np.ndarray,
):
    """
    Continuous 3D GNM skull + ear SDF clearance field (C1-smooth across UV seams & card strips!).
    Because displacement is a pure continuous function of position, NO UV seam or adjacent
    card strip can ever split apart or tear into a vertical midline gap or checkerboard holes.
    - Short hair: YZ-only monotonic pinna perimeter tuck (NEVER pushes +X past the ear helix!)
    - Drape hair: smooth lateral drape + vertex clamp + 2-pass triangle-midpoint ear clearance
    """
    out = pos.copy()
    skull_center = np.array([0.0, 0.305, 0.025])

    if ear_mode == "beard":
        # Push beard vertices smoothly outside skin surface (+1.4 mm) & clear lip seam
        d, nn = head_tree.query(out)
        to_v = out - head_pos[nn]
        signed = np.sum(to_v * head_norm[nn], axis=1)
        need = (signed < 0.0014) & (d < 0.018)
        if np.any(need):
            out[need] += head_norm[nn[need]] * (0.0016 - signed[need])[:, None]
        # Clear mouth lip opening smoothly
        lip = (np.abs(out[:, 0]) < 0.025) & (out[:, 1] > 0.223) & (out[:, 1] < 0.239) & (out[:, 2] > 0.115)
        if np.any(lip):
            push_down = out[lip, 1] < 0.231
            out[lip, 1] = np.where(push_down, 0.2225, 0.2395)
        return out, 0, 0

    # Exact protruding GNM ear mask for skull_no_ear (excludes temple above y=0.308)
    ear_mask_local = (
        (np.abs(head_pos[:, 0]) > 0.0775)
        & (head_pos[:, 1] > 0.245)
        & (head_pos[:, 1] < 0.308)
        & (head_pos[:, 2] > -0.004)
        & (head_pos[:, 2] < 0.036)
    )
    skull_no_ear = head_pos[~ear_mask_local]
    skull_tree = cKDTree(skull_no_ear)

    # Purely radial outward unit vector from cranial center (continuous everywhere, even at x=0!)
    rad = out - skull_center
    rad_len = np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-8)
    rad_dir = rad / rad_len

    # Smooth continuous scalp inflation using ear-excluded k=8 GNM head patch
    d_k, nn_k = skull_tree.query(out, k=8)
    w_k = 1.0 / np.maximum(d_k, 0.004)
    w_k /= np.sum(w_k, axis=1, keepdims=True)
    patch_pos = np.sum(skull_no_ear[nn_k] * w_k[:, :, None], axis=1)
    signed_r = np.sum((out - patch_pos) * rad_dir, axis=1)
    # Smoothly restrict skull clearance to actual head height (y > 0.175) so long shoulder hair hangs freely
    head_fade = np.clip((out[:, 1] - 0.175) / 0.055, 0.0, 1.0)
    min_clear = 0.0052
    deficit = (min_clear - signed_r) * head_fade
    near_head = d_k[:, 0] < 0.028
    smooth_push = np.where(near_head & (deficit > -0.003), np.maximum(0.0, deficit + 0.0008), 0.0)
    t_ramp = np.clip((deficit + 0.003) / 0.006, 0.0, 1.0)
    smooth_push = smooth_push * (t_ramp * t_ramp * (3.0 - 2.0 * t_ramp))
    out += rad_dir * smooth_push[:, None]

    tri_mid_under3 = 0

    if ear_mode == "short":
        # Tight protruding ear ellipse in the (Y, Z) plane — NEVER pushes +X past the ear helix!
        ey_min, ey_max = float(np.min(ear_pos[:, 1])), float(np.max(ear_pos[:, 1]))
        ez_min, ez_max = float(np.min(ear_pos[:, 2])), float(np.max(ear_pos[:, 2]))
        ey_c = 0.5 * (ey_min + ey_max)
        ez_c = 0.5 * (ez_min + ez_max)
        ey_r = 0.5 * (ey_max - ey_min) + 0.0025
        ez_r = 0.5 * (ez_max - ez_min) + 0.0025

        dy = (out[:, 1] - ey_c) / ey_r
        dz = (out[:, 2] - ez_c) / ez_r
        rho = np.hypot(dy, dz)
        near_yz = (np.abs(out[:, 0]) > 0.064) & (rho < 1.25)
        if np.any(near_yz):
            r_safe = np.maximum(rho[near_yz], 1e-4)
            # C1-smooth monotonic map: at rho=1.25, 1.03 + 0.22 = 1.25
            scale_yz = (1.03 + 0.22 * (rho[near_yz] / 1.25) ** 2) / r_safe
            tx = np.clip((np.abs(out[near_yz, 0]) - 0.064) / 0.010, 0.0, 1.0)
            x_w = tx * tx * (3.0 - 2.0 * tx)
            new_y = ey_c + dy[near_yz] * scale_yz * ey_r
            new_z = ez_c + dz[near_yz] * scale_yz * ez_r
            out[near_yz, 1] += (new_y - out[near_yz, 1]) * x_w
            out[near_yz, 2] += (new_z - out[near_yz, 2]) * x_w

            # Re-hug moved vertices radially to skull_no_ear (min_clear = 0.0042)
            d2, nn2 = skull_tree.query(out[near_yz], k=6)
            w2 = 1.0 / np.maximum(d2, 0.004)
            w2 /= np.sum(w2, axis=1, keepdims=True)
            p2 = np.sum(skull_no_ear[nn2] * w2[:, :, None], axis=1)
            r2 = out[near_yz] - skull_center
            r2 /= np.maximum(np.linalg.norm(r2, axis=1, keepdims=True), 1e-8)
            sr2 = np.sum((out[near_yz] - p2) * r2, axis=1)
            need2 = np.maximum(0.0, 0.0042 - sr2)
            out[near_yz] += r2 * need2[:, None]

        # Final YZ-only safety pass if any vertex still has d_e < 0.0032 against ear_tree
        for _ in range(4):
            d_e, _ = ear_tree.query(out)
            still_in = d_e < 0.0032
            if not np.any(still_in):
                break
            idxs = np.where(still_in)[0]
            vy = (out[idxs, 1] - ey_c) / max(ey_r, 1e-6)
            vz = (out[idxs, 2] - ez_c) / max(ez_r, 1e-6)
            vl = np.maximum(np.hypot(vy, vz), 1e-6)
            push = (0.0040 - d_e[idxs]) + 0.0005
            out[idxs, 1] += (vy / vl) * push
            out[idxs, 2] += (vz / vl) * push
            # Re-hug to skull_no_ear
            d2, nn2 = skull_tree.query(out[idxs], k=6)
            w2 = 1.0 / np.maximum(d2, 0.004)
            w2 /= np.sum(w2, axis=1, keepdims=True)
            p2 = np.sum(skull_no_ear[nn2] * w2[:, :, None], axis=1)
            r2 = out[idxs] - skull_center
            r2 /= np.maximum(np.linalg.norm(r2, axis=1, keepdims=True), 1e-8)
            sr2 = np.sum((out[idxs] - p2) * r2, axis=1)
            need2 = np.maximum(0.0, 0.0042 - sr2)
            out[idxs] += r2 * need2[:, None]
    else:
        # Drape hair: smooth lateral clearance around protruding ear pinna
        d_e, nn_e = ear_tree.query(out)
        R = 0.026
        mask = d_e < R
        if np.any(mask):
            ep = ear_pos[nn_e[mask]]
            t = np.clip((R - d_e[mask]) / R, 0.0, 1.0)
            s = t * t * (3.0 - 2.0 * t)
            sign_x = np.where(ep[:, 0] >= 0.0, 1.0, -1.0)
            out[mask, 0] += sign_x * (s * 0.0115)

        # Hard 3-pass vertex safety clamp for any remaining vertex within 6.8 mm of ear geometry
        for _ in range(3):
            d_e, nn_e = ear_tree.query(out)
            still_in = d_e < 0.0068
            if not np.any(still_in):
                break
            idxs = np.where(still_in)[0]
            ep = ear_pos[nn_e[idxs]]
            sign_x = np.where(ep[:, 0] >= 0.0, 1.0, -1.0)
            dv = np.column_stack([
                sign_x * 0.94,
                np.where(out[idxs, 1] >= ep[:, 1], 0.22, -0.08),
                np.where(out[idxs, 2] <= ep[:, 2], -0.12, 0.12),
            ])
            dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-8)
            out[idxs] = ep + dv * 0.0078

        # 2-pass triangle-midpoint ear clearance so curved ear pinna cannot poke through large cards
        if raw_faces:
            tri_idx = np.array([[f[0][0], f[1][0], f[2][0]] for f in raw_faces], dtype=np.int32)
            for _ in range(2):
                p0 = out[tri_idx[:, 0]]
                p1 = out[tri_idx[:, 1]]
                p2 = out[tri_idx[:, 2]]
                samples = np.concatenate([
                    (p0 + p1 + p2) / 3.0,
                    0.5 * (p0 + p1),
                    0.5 * (p1 + p2),
                    0.5 * (p2 + p0),
                ], axis=0)
                d_s, nn_s = ear_tree.query(samples)
                d_mat = d_s.reshape(4, len(tri_idx))
                nn_mat = nn_s.reshape(4, len(tri_idx))
                min_s_idx = np.argmin(d_mat, axis=0)
                min_d = d_mat[min_s_idx, np.arange(len(tri_idx))]
                bad = min_d < 0.0038
                if not np.any(bad):
                    break
                bad_tris = np.where(bad)[0]
                v_push = np.zeros(len(out), dtype=np.float64)
                for ti in bad_tris:
                    d_val = min_d[ti]
                    ep = ear_pos[nn_mat[min_s_idx[ti], ti]]
                    sx = 1.0 if ep[0] >= 0.0 else -1.0
                    delta = sx * (0.0048 - d_val) * 0.75
                    for vi in tri_idx[ti]:
                        if abs(delta) > abs(v_push[vi]):
                            v_push[vi] = delta
                out[:, 0] += v_push

            p0 = out[tri_idx[:, 0]]
            p1 = out[tri_idx[:, 1]]
            p2 = out[tri_idx[:, 2]]
            samples = np.concatenate([
                (p0 + p1 + p2) / 3.0,
                0.5 * (p0 + p1),
                0.5 * (p1 + p2),
                0.5 * (p2 + p0),
            ], axis=0)
            d_tri_final, _ = ear_tree.query(samples)
            tri_mid_under3 = int(np.sum(d_tri_final < 0.0030))

    # Final ear-penetration check (strictly distance < 3.0 mm to any GNM ear vertex)
    d_final, _ = ear_tree.query(out)
    pen_count = int(np.sum(d_final < 0.0030))
    return out, pen_count, tri_mid_under3


def split_mesh_seams(orig_verts, uvs, faces):
    """Split vertices at UV seam boundaries and triangulate cleanly."""
    key_to_new = {}
    out_pos = []
    out_uv = []
    out_idx = []
    has_uv = len(uvs) > 1
    for tri in faces:
        tri_idx = []
        for vi, vti in tri:
            key = (vi, vti if has_uv else 0)
            ni = key_to_new.get(key)
            if ni is None:
                ni = len(out_pos)
                key_to_new[key] = ni
                out_pos.append(orig_verts[vi])
                if has_uv and 0 <= vti < len(uvs):
                    out_uv.append(uvs[vti])
                else:
                    out_uv.append((0.0, 0.0))
            tri_idx.append(ni)
        out_idx.append(tri_idx)
    return (
        np.asarray(out_pos, dtype=np.float64),
        np.asarray(out_uv, dtype=np.float64),
        np.asarray(out_idx, dtype=np.uint32),
    )


def compute_normals_and_tangents(pos: np.ndarray, uv: np.ndarray, idx: np.ndarray):
    """Compute smooth vertex normals and V-aligned hair-flow tangent vectors (for Marschner sheen!)."""
    n_verts = len(pos)
    normals = np.zeros((n_verts, 3), dtype=np.float64)
    tan_v = np.zeros((n_verts, 3), dtype=np.float64)

    for a, b, c in idx:
        p0, p1, p2 = pos[a], pos[b], pos[c]
        uv0, uv1, uv2 = uv[a], uv[b], uv[c]
        e1 = p1 - p0
        e2 = p2 - p0
        fn = np.cross(e1, e2)
        normals[a] += fn
        normals[b] += fn
        normals[c] += fn

        du1, dv1 = uv1[0] - uv0[0], uv1[1] - uv0[1]
        du2, dv2 = uv2[0] - uv0[0], uv2[1] - uv0[1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) > 1e-10:
            # Bitangent (along UV V — hair strands run vertically along V on MakeHuman cards!)
            bt = (-du2 * e1 + du1 * e2) / det
            bt_len = np.linalg.norm(bt)
            if bt_len > 1e-8:
                bt /= bt_len
                tan_v[a] += bt
                tan_v[b] += bt
                tan_v[c] += bt

    n_lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(n_lens > 1e-10, normals / np.maximum(n_lens, 1e-10), np.array([0.0, 1.0, 0.0]))

    # Gram-Schmidt orthogonalize flow tangent against vertex normal
    proj = np.sum(tan_v * normals, axis=1, keepdims=True)
    tan_v = tan_v - normals * proj
    t_lens = np.linalg.norm(tan_v, axis=1, keepdims=True)
    fallback = np.array([0.0, -1.0, 0.0])
    tan_v = np.where(t_lens > 1e-8, tan_v / np.maximum(t_lens, 1e-8), fallback)
    return normals.astype(np.float32), tan_v.astype(np.float32)


def process_textures(diff_path: Path, norm_path: Path | None, out_id: str, max_dim: int = 512):
    """Normalize diffuse to recolorable luminance+alpha RGBA PNG & prepare tangent-space normal map."""
    im = Image.open(diff_path).convert("RGBA")
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    alpha = arr[:, :, 3]
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]

    # Measure opaque pixel luminance so dark black/brown/ginger source textures all normalize
    # cleanly around ~0.76 (allowing uniform Marschner tinting to ANY chosen hair/beard color!)
    opaque = alpha > 0.45
    if np.any(opaque):
        p50 = float(np.percentile(lum[opaque], 50))
        p95 = float(np.percentile(lum[opaque], 95))
        scale = 0.78 / max(0.08, p50)
        norm_lum = np.clip(lum * scale, 0.28, 1.0)
        # Preserve extra crisp dynamic range if source texture had low contrast (e.g. black hair)
        if p95 - float(np.percentile(lum[opaque], 10)) < 0.14:
            mean_v = float(np.mean(norm_lum[opaque]))
            norm_lum = np.clip((norm_lum - mean_v) * 1.85 + 0.78, 0.28, 1.0)
    else:
        norm_lum = np.full_like(lum, 0.78)

    # High-pass strand variation in G channel (centered at 0.5)
    blur = gaussian_filter(norm_lum, sigma=3.5)
    strand_var = np.clip(0.5 + (norm_lum - blur) * 2.2, 0.0, 1.0)
    # Soft luminance-derived AO hint in B channel
    ao_hint = np.clip(0.45 + 0.55 * norm_lum, 0.0, 1.0)

    out_rgba = np.stack([norm_lum, strand_var, ao_hint, alpha], axis=-1)
    color_out = TEX_DIR / f"{out_id}_color.png"
    Image.fromarray((np.clip(out_rgba, 0, 1) * 255).astype(np.uint8), mode="RGBA").save(color_out, optimize=True)

    # Normal map (use artist-baked map if present and valid, else Sobel-synthesize from strand luminance!)
    norm_out = TEX_DIR / f"{out_id}_normal.png"
    loaded_norm = False
    if norm_path and norm_path.exists():
        try:
            nim = Image.open(norm_path).convert("RGB")
            if nim.size != im.size:
                nim = nim.resize(im.size, Image.Resampling.LANCZOS)
            nim.save(norm_out, optimize=True)
            loaded_norm = True
        except Exception as exc:
            print(f"    WARN  normal map {norm_path.name} unreadable ({exc}); synthesizing from luminance.")
    if not loaded_norm:
        gx = sobel(norm_lum, axis=1) * 2.4
        gy = sobel(norm_lum, axis=0) * 2.4
        nx = -gx
        ny = gy
        nz = np.ones_like(norm_lum)
        nl = np.sqrt(nx * nx + ny * ny + nz * nz)
        n_rgb = np.stack([(nx / nl) * 0.5 + 0.5, (ny / nl) * 0.5 + 0.5, (nz / nl) * 0.5 + 0.5], axis=-1)
        Image.fromarray((np.clip(n_rgb, 0, 1) * 255).astype(np.uint8), mode="RGB").save(norm_out, optimize=True)

    return color_out.name, norm_out.name, im.size[0], im.size[1]


def write_hair_bin(out_path: Path, pos, norm, tan, uv, idx, bind_idx, bind_w, root_tip):
    """
    Binary layout (all little-endian, 4-byte aligned):
      Header (16 bytes): magic "AHR1" (4B), numVerts (u32), numIndices (u32), flags (u32)
      positions  : float32[numVerts * 3]
      normals    : float32[numVerts * 3]
      tangents   : float32[numVerts * 3]
      uvs        : float32[numVerts * 2]
      bindIdx    : uint16[numVerts * 3]  (padded to 4-byte boundary)
      bindW      : uint8[numVerts * 3]   (padded to 4-byte boundary)
      rootTip    : uint8[numVerts]       (padded to 4-byte boundary)
      indices    : uint32[numIndices]
    """
    nv = len(pos)
    ni = len(idx) * 3
    buf = bytearray()
    buf.extend(struct.pack("<4sIII", b"AHR1", nv, ni, 0))

    def append_aligned(arr_bytes: bytes):
        buf.extend(arr_bytes)
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    append_aligned(pos.astype(np.float32).tobytes())
    append_aligned(norm.astype(np.float32).tobytes())
    append_aligned(tan.astype(np.float32).tobytes())
    append_aligned(uv.astype(np.float32).tobytes())
    append_aligned(bind_idx.astype(np.uint16).tobytes())
    append_aligned(bind_w.astype(np.uint8).tobytes())
    append_aligned(root_tip.astype(np.uint8).tobytes())
    append_aligned(idx.astype(np.uint32).tobytes())

    out_path.write_bytes(bytes(buf))
    return len(buf)


def main():
    ensure_cached_files()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    gnm_pos, skin_norm, head_idx, head_pos, head_norm, ear_pos, ear_norm = load_gnm_skin()
    head_tree = cKDTree(head_pos)
    ear_tree = cKDTree(ear_pos)

    mh_base_verts, _, _ = load_obj_full(CACHE_DIR / "base.obj")
    warp_fn, tps_rms = build_mh_to_gnm_warp(mh_base_verts, head_pos, head_norm)
    if tps_rms > 4.0:
        print(f"ERROR: TPS RMS {tps_rms:.2f} mm exceeds 4.0 mm threshold!", file=sys.stderr)
        sys.exit(1)

    manifest = {
        "version": 1,
        "tpsRmsMm": round(tps_rms, 3),
        "hair": [],
        "beards": [],
    }
    total_bytes = 0

    for item in HAIR_ASSETS:
        aid = item["id"]
        pack = item["pack"]
        obj_path = CACHE_DIR / pack / item["obj"]
        mhclo_path = CACHE_DIR / pack / item["mhclo"]
        diff_path = CACHE_DIR / pack / item["diffuse"]
        norm_path = (CACHE_DIR / pack / item["normal"]) if item.get("normal") else None

        raw_v, raw_uv, faces = load_obj_full(obj_path)
        mhclo_v = eval_mhclo_positions(mhclo_path, mh_base_verts)
        if len(mhclo_v) != len(raw_v):
            raise RuntimeError(f"{aid}: .mhclo vertex count {len(mhclo_v)} != .obj vertex count {len(raw_v)}")
        warped_v = warp_fn(mhclo_v)

        # Apply continuous skull + ear SDF clearance BEFORE UV seam splitting so welded verts move identically!
        clean_raw, ear_pen, tri_mid_under3 = resolve_skull_and_ear_clearance(
            warped_v, faces, item["earMode"], head_tree, head_pos, head_norm, ear_tree, ear_pos, ear_norm
        )
        # Prune goatee's thin dark jawline/cheek straps running back to the ears
        if aid == "goatee":
            kept_faces = []
            for f in faces:
                c = (clean_raw[f[0][0]] + clean_raw[f[1][0]] + clean_raw[f[2][0]]) / 3.0
                if abs(c[0]) <= 0.040 and not (c[1] > 0.230 and abs(c[0]) > 0.030):
                    kept_faces.append(f)
            print(f"    trimmed goatee jaw-strap faces: {len(faces)} -> {len(kept_faces)}")
            faces = kept_faces
        # Split UV seams & triangulate
        clean_pos, s_uv, s_idx = split_mesh_seams(clean_raw, raw_uv, faces)

        # Compute smooth normals & flow-aligned tangent vectors
        normals, tangents = compute_normals_and_tangents(clean_pos, s_uv, s_idx)

        # Sparse k=3 canonical GNM skin binding (for real-time identity slider deformation!)
        dists, nn = head_tree.query(clean_pos, k=3)
        inv_d = 1.0 / np.maximum(dists, 0.002)
        w_f = inv_d / np.sum(inv_d, axis=1, keepdims=True)
        w_u8 = np.clip(np.round(w_f * 255.0), 0, 255).astype(np.uint8)
        # Ensure weights sum to exactly 255
        diff_sum = 255 - np.sum(w_u8.astype(np.int32), axis=1)
        w_u8[:, 0] = np.clip(w_u8[:, 0].astype(np.int32) + diff_sum, 0, 255).astype(np.uint8)
        bind_idx = head_idx[nn].astype(np.uint16)

        # Root-to-tip proximity factor (0 = touching scalp/chin skin, 255 = free tips >= 5 cm out)
        d0 = dists[:, 0]
        root_tip = np.clip(np.round(((d0 - 0.002) / 0.048) * 255.0), 0, 255).astype(np.uint8)

        # Textures
        color_file, norm_file, tw, th = process_textures(diff_path, norm_path, aid, max_dim=item["maxDim"])

        # Binary asset
        bin_name = f"{aid}.bin"
        bin_bytes = write_hair_bin(OUT_DIR / bin_name, clean_pos, normals, tangents, s_uv, s_idx, bind_idx, w_u8, root_tip)
        tex_bytes = (TEX_DIR / color_file).stat().st_size + (TEX_DIR / norm_file).stat().st_size
        total_bytes += bin_bytes + tex_bytes

        entry = {
            "id": aid,
            "kind": item["kind"],
            "label": item["label"],
            "bin": bin_name,
            "colorMap": f"textures/{color_file}",
            "normalMap": f"textures/{norm_file}",
            "texSize": [tw, th],
            "numVerts": int(len(clean_pos)),
            "numTris": int(len(s_idx)),
            "earPenetrationCount": ear_pen,
            "triMidUnder3mm": tri_mid_under3,
            "maxAbsX": round(float(np.max(np.abs(clean_pos[:, 0]))), 4),
            "binBytes": bin_bytes,
            "texBytes": tex_bytes,
            "author": item["author"],
            "license": item["license"],
            "source": item["source"],
            "origObj": item["obj"],
        }
        (manifest["hair"] if item["kind"] == "hair" else manifest["beards"]).append(entry)
        print(
            f"  OK  {item['kind']:5s} {aid:14s}: verts={len(clean_pos):5d} tris={len(s_idx):5d} "
            f"earPen={ear_pen} triMid<3={tri_mid_under3} maxX={entry['maxAbsX']:.4f} "
            f"bin={bin_bytes//1024:4d}KB tex={tex_bytes//1024:4d}KB"
        )
        if ear_pen != 0:
            print(f"ERROR: {aid} has {ear_pen} ear penetrations!", file=sys.stderr)
            sys.exit(1)
        if item["earMode"] == "drape" and tri_mid_under3 != 0:
            print(f"ERROR: {aid} has {tri_mid_under3} drape triangle midpoints < 3 mm from ear!", file=sys.stderr)
            sys.exit(1)

    manifest["totalBytes"] = total_bytes
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE: built {len(HAIR_ASSETS)} sculpted assets, total size = {total_bytes / (1024*1024):.2f} MB")
    if total_bytes > 12 * 1024 * 1024:
        print("WARNING: total hair asset size exceeds 12 MB target!", file=sys.stderr)


if __name__ == "__main__":
    main()
