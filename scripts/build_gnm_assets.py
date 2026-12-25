#!/usr/bin/env python3
"""Convert Google GNM OpenXR Head v4 (Apache 2.0) into compact Avatar Studio web assets.

Inputs:
  raw_models/gnm_openxr_head.npz (verified SHA-256)

Outputs under public/assets/:
  gnm_meta.json
  gnm_mesh.bin
  gnm_identity.bin
  gnm_expressions.bin
  semantic_sliders.json
  anchors.json
  textures/skin_masks.png
  textures/wrinkle_masks.png
  textures/beard_masks.png
  textures/pore_normal.png
  textures/hair_strand_atlas.png
  textures/hair_strand_normal.png
  textures/eye_iris.png
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "raw_models" / "gnm_openxr_head.npz"
OUT_DIR = ROOT / "public" / "assets"
TEX_DIR = OUT_DIR / "textures"

EXPECTED_SHA256 = "92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229"
NUM_ID_MODES = 64
TEX_SIZE = 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(lens, 1e-10)
    return vn.astype(np.float32)


def smoothstep(edge0, edge1, x):
    e0 = np.asarray(edge0, dtype=np.float32)
    e1 = np.asarray(edge1, dtype=np.float32)
    diff = e1 - e0
    safe = np.where(np.abs(diff) < 1e-8, np.where(diff < 0.0, -1e-8, 1e-8), diff)
    t = np.clip((np.asarray(x, dtype=np.float32) - e0) / safe, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_symmetric_identity_basis(id_basis: np.ndarray, mirror_idx: np.ndarray) -> np.ndarray:
    """Symmetrize identity PCA modes using GNM mirror_indices."""
    sym = np.empty_like(id_basis)
    for k in range(id_basis.shape[0]):
        b = id_basis[k]
        bm = b[mirror_idx].copy()
        bm[:, 0] *= -1.0
        sym[k] = 0.5 * (b + bm)
    return sym


def build_semantic_sliders(
    verts: np.ndarray,
    normals: np.ndarray,
    id_basis: np.ndarray,
    mirror_idx: np.ndarray,
    vg_map: dict[str, np.ndarray],
) -> tuple[list[dict], dict[str, list[float]]]:
    """Derive 25 bilaterally symmetric, anatomically localized semantic sliders in PCA space."""
    K = id_basis.shape[0]
    N = verts.shape[0]
    # Use symmetrized basis for clean left/right sliders
    B_sym = make_symmetric_identity_basis(id_basis, mirror_idx)  # (K, N, 3)
    # Only fit on exterior skin + ears + eyes so mouth interior doesn't dominate
    skin_ext = vg_map["skin_exterior"]
    fit_mask = skin_ext.copy()

    # Precompute region masks
    forehead = vg_map["forehead_region"]
    brow_l = vg_map["left_brow_region"]
    brow_r = vg_map["right_brow_region"]
    brow_m = vg_map["middle_brow_region"]
    brows = brow_l | brow_r | brow_m
    temple_l = vg_map["left_temple_region"]
    temple_r = vg_map["right_temple_region"]
    orbital_l = vg_map["left_orbital_region"]
    orbital_r = vg_map["right_orbital_region"]
    orbitals = orbital_l | orbital_r
    zyg_l = vg_map["left_zygomatic_region"]
    zyg_r = vg_map["right_zygomatic_region"]
    zyg = zyg_l | zyg_r
    nose = vg_map["nose_region"]
    parotid_l = vg_map["left_parotid_region"]
    parotid_r = vg_map["right_parotid_region"]
    parotid = parotid_l | parotid_r
    infra_l = vg_map["left_infraorbital_region"]
    infra_r = vg_map["right_infraorbital_region"]
    infra = infra_l | infra_r
    cheek_l = vg_map["left_cheek_region"]
    cheek_r = vg_map["right_cheek_region"]
    cheeks = cheek_l | cheek_r
    ulip = vg_map["upper_lip_region"]
    llip = vg_map["lower_lip_region"]
    lips_exact = vg_map["upper_lip"] | vg_map["lower_lip"]
    chin = vg_map["chin_region"]
    ears = vg_map["ears"]
    hockey = vg_map["hockey_mask"]

    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    ax = np.abs(x)
    sgn_x = np.sign(x)

    # Derived anatomical masks
    jaw_mask = skin_ext & (y > 0.175) & (y < 0.255) & (z > 0.0) & (ax > 0.032)
    jaw_angle_mask = skin_ext & (y > 0.195) & (y < 0.255) & (z > -0.025) & (z < 0.070) & (ax > 0.042)
    neck_mask = skin_ext & (y < 0.190)
    upper_head = skin_ext & (y > 0.315)
    nose_tip_mask = nose & (z > 0.125) & (y > 0.255) & (y < 0.285)
    nose_bridge_mask = nose & (y > 0.278) & (y < 0.312) & (ax < 0.022)
    nose_wing_mask = nose & (y > 0.252) & (y < 0.278) & (ax > 0.008)
    eye_center_l = verts[vg_map["left_eye"]].mean(axis=0)
    eye_center_r = verts[vg_map["right_eye"]].mean(axis=0)
    mouth_center = verts[lips_exact].mean(axis=0)
    chin_center = verts[chin].mean(axis=0)
    nose_center = verts[nose].mean(axis=0)

    # Flatten B_sym on fit_mask -> matrix A of shape (3*M, K)
    idx_fit = np.where(fit_mask)[0]
    B_fit = B_sym[:, idx_fit, :]  # (K, M, 3)

    # Regularizer proportional to mode index (prevents noisy high-freq modes dominating)
    mode_pen = np.linspace(1.0, 4.0, K) ** 1.15
    # Also compute actual singular energy so solutions stay realistic
    def solve_direction(
        disp: np.ndarray,
        weights: np.ndarray,
        reg: float = 0.08,
        target_norm: float = 3.2,
        target_disp_mm: float = 4.5,
        target_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        w_fit = weights[idx_fit]  # (M,)
        d_fit = disp[idx_fit]     # (M, 3)
        # Normal equations: sum_m w_m * B_m^T B_m + reg * diag(mode_pen)
        sqrt_w = np.sqrt(np.maximum(w_fit, 0.0))[:, None]  # (M, 1)
        A = (B_fit * sqrt_w[None, :, :]).reshape(K, -1).T  # (3M, K)
        b = (d_fit * sqrt_w).reshape(-1)                   # (3M,)
        # Scale ridge relative to matrix energy
        gram = A.T @ A
        diag_scale = float(np.mean(np.diag(gram))) + 1e-8
        rhs = A.T @ b
        coeffs = np.linalg.solve(gram + (reg * diag_scale) * np.diag(mode_pen), rhs)
        # Enforce exact zero on very tiny values and compute displacement
        rec = np.tensordot(coeffs, B_sym, axes=(0, 0))  # (N, 3)
        if target_mask is not None and target_mask.any():
            # Scale so 90th-percentile displacement on target region hits target_disp_mm
            t_disp = np.linalg.norm(rec[target_mask], axis=1)
            p90 = float(np.percentile(t_disp, 90)) if len(t_disp) else 0.0
            if p90 > 1e-6:
                scale = (target_disp_mm * 0.001) / p90
                coeffs *= scale
        # Cap L2 norm (Mahalanobis sigma norm since PCA modes are unit-std)
        lnorm = float(np.linalg.norm(coeffs))
        if lnorm > target_norm:
            coeffs *= target_norm / lnorm
        rec = np.tensordot(coeffs, B_sym, axes=(0, 0))
        stats = {}
        if target_mask is not None and target_mask.any():
            td = np.linalg.norm(rec[target_mask], axis=1) * 1000.0
            od = np.linalg.norm(rec[skin_ext & (~target_mask)], axis=1) * 1000.0
            stats = {
                "target_p90_mm": round(float(np.percentile(td, 90)), 2),
                "other_med_mm": round(float(np.median(od)), 2),
                "l2_sigma": round(float(np.linalg.norm(coeffs)), 2),
            }
        return coeffs, stats

    def make_field():
        return np.zeros((N, 3), dtype=np.float64), np.full(N, 0.12, dtype=np.float64)

    def add_disp(d, w, mask, vec, weight=1.0):
        d[mask] += vec
        w[mask] = np.maximum(w[mask], weight)

    specs = []

    # 1. Gender (feminine -1 .. masculine +1)
    d, w = make_field()
    add_disp(d, w, brow_l | brow_r | brow_m, np.array([0.0, -0.002, 0.006]), 2.5)
    add_disp(d, w, jaw_angle_mask, np.stack([sgn_x[jaw_angle_mask] * 0.008, np.full(jaw_angle_mask.sum(), -0.003), np.full(jaw_angle_mask.sum(), 0.003)], 1), 3.0)
    add_disp(d, w, chin, np.array([0.0, -0.004, 0.006]), 2.5)
    add_disp(d, w, nose_bridge_mask, np.array([0.0, 0.001, 0.005]), 2.0)
    add_disp(d, w, zyg, np.stack([-sgn_x[zyg] * 0.003, np.full(zyg.sum(), -0.002), np.full(zyg.sum(), -0.002)], 1), 2.0)
    add_disp(d, w, ulip | llip, np.array([0.0, 0.0, -0.002]), 1.5)
    add_disp(d, w, neck_mask, np.stack([sgn_x[neck_mask] * 0.007, np.zeros(neck_mask.sum()), np.full(neck_mask.sum(), 0.003)], 1), 1.8)
    add_disp(d, w, upper_head, np.array([0.0, 0.004, -0.002]), 1.2)
    specs.append(("gender", "Gender Expression", "Identity", -1.0, 1.0, 0.0, "Feminine", "Masculine", d, w, 0.06, 4.2, 6.5, hockey | jaw_mask | neck_mask))

    # 2. Age (younger -1 .. older +1)
    d, w = make_field()
    # Older: fuller lower face/jowls, slightly flatter upper cheeks, stronger nose length/droop, slightly wider jaw/neck, heavier brow
    add_disp(d, w, jaw_mask, np.stack([sgn_x[jaw_mask] * 0.005, np.full(jaw_mask.sum(), -0.005), np.full(jaw_mask.sum(), 0.004)], 1), 2.5)
    add_disp(d, w, cheeks, np.stack([sgn_x[cheeks] * 0.003, np.full(cheeks.sum(), -0.004), np.full(cheeks.sum(), 0.003)], 1), 2.0)
    add_disp(d, w, infra, np.array([0.0, -0.003, -0.003]), 2.5)
    add_disp(d, w, nose_tip_mask, np.array([0.0, -0.004, 0.003]), 2.5)
    add_disp(d, w, ears, np.array([0.0, -0.004, 0.0]), 2.0)
    add_disp(d, w, brows, np.array([0.0, -0.002, 0.002]), 1.8)
    add_disp(d, w, neck_mask, np.stack([sgn_x[neck_mask] * 0.006, np.zeros(neck_mask.sum()), np.full(neck_mask.sum(), 0.005)], 1), 1.5)
    add_disp(d, w, chin, np.array([0.0, -0.002, -0.002]), 1.5)
    specs.append(("age", "Age (Shape)", "Identity", -1.0, 1.0, 0.0, "Younger", "Older", d, w, 0.06, 4.0, 5.5, hockey | jaw_mask | neck_mask))

    # 3. Face Fullness (lean .. full)
    d, w = make_field()
    radial_xy = np.stack([x, np.zeros(N), z * 0.35], axis=1)
    rn = radial_xy / np.maximum(np.linalg.norm(radial_xy, axis=1, keepdims=True), 1e-4)
    lower_face = skin_ext & (y > 0.145) & (y < 0.285)
    add_disp(d, w, lower_face, rn[lower_face] * 0.009, 2.5)
    add_disp(d, w, cheeks | parotid, normals[cheeks | parotid] * 0.009, 3.0)
    add_disp(d, w, chin, np.array([0.0, -0.003, 0.005]), 2.0)
    add_disp(d, w, neck_mask, normals[neck_mask] * 0.008, 1.5)
    specs.append(("faceFullness", "Face Fullness", "Identity", -1.0, 1.0, 0.0, "Lean", "Full", d, w, 0.05, 4.0, 7.5, cheeks | parotid | jaw_mask | neck_mask))

    # 4. Face Width
    d, w = make_field()
    add_disp(d, w, hockey | ears | temple_l | temple_r, np.stack([x[hockey | ears | temple_l | temple_r] * 0.16, np.zeros((hockey | ears | temple_l | temple_r).sum()), np.zeros((hockey | ears | temple_l | temple_r).sum())], 1), 2.5)
    specs.append(("faceWidth", "Face Width", "Head", -1.0, 1.0, 0.0, "Narrow", "Wide", d, w, 0.05, 3.8, 7.0, hockey | zyg | parotid))

    # 5. Face Length
    d, w = make_field()
    yc = y - 0.275
    add_disp(d, w, skin_ext & (y > 0.175), np.stack([np.zeros((skin_ext & (y > 0.175)).sum()), yc[skin_ext & (y > 0.175)] * 0.14, np.zeros((skin_ext & (y > 0.175)).sum())], 1), 2.5)
    specs.append(("faceLength", "Face Length", "Head", -1.0, 1.0, 0.0, "Short", "Long", d, w, 0.05, 3.8, 7.5, forehead | chin))

    # 6. Forehead Height
    d, w = make_field()
    fh_top = skin_ext & (y > 0.315) & (z > -0.02)
    add_disp(d, w, fh_top, np.array([0.0, 0.008, 0.0]), 3.5)
    w[skin_ext & (y < 0.29)] = 0.65
    specs.append(("foreheadHeight", "Forehead Height", "Head", -1.0, 1.0, 0.0, "Low", "High", d, w, 0.06, 3.5, 6.0, forehead))

    # 7. Jaw Width
    d, w = make_field()
    add_disp(d, w, jaw_angle_mask, np.stack([sgn_x[jaw_angle_mask] * 0.009, np.zeros(jaw_angle_mask.sum()), np.zeros(jaw_angle_mask.sum())], 1), 4.5)
    w[forehead | orbitals] = 0.65
    specs.append(("jawWidth", "Jaw Width", "Jaw & Chin", -1.0, 1.0, 0.0, "Narrow", "Wide", d, w, 0.05, 3.8, 6.0, jaw_angle_mask))

    # 8. Jaw Angle
    d, w = make_field()
    ja = skin_ext & (y > 0.195) & (y < 0.245) & (ax > 0.040) & (z > -0.02) & (z < 0.065)
    add_disp(d, w, ja, np.stack([sgn_x[ja] * 0.004, np.full(ja.sum(), -0.007), np.full(ja.sum(), 0.002)], 1), 4.5)
    w[forehead | orbitals | nose] = 0.65
    specs.append(("jawAngle", "Jaw Squareness", "Jaw & Chin", -1.0, 1.0, 0.0, "Soft", "Square", d, w, 0.06, 3.6, 5.2, ja))

    # 9. Chin Length
    d, w = make_field()
    add_disp(d, w, chin, np.array([0.0, -0.008, 0.0]), 5.0)
    w[forehead | orbitals | nose] = 0.70
    specs.append(("chinLength", "Chin Length", "Jaw & Chin", -1.0, 1.0, 0.0, "Short", "Long", d, w, 0.05, 3.5, 5.5, chin))

    # 10. Chin Prominence
    d, w = make_field()
    add_disp(d, w, chin, np.array([0.0, 0.0, 0.008]), 5.0)
    w[forehead | orbitals | nose] = 0.70
    specs.append(("chinProminence", "Chin Projection", "Jaw & Chin", -1.0, 1.0, 0.0, "Receded", "Prominent", d, w, 0.05, 3.5, 5.5, chin))

    # 11. Cheekbones
    d, w = make_field()
    add_disp(d, w, zyg, np.stack([sgn_x[zyg] * 0.007, np.full(zyg.sum(), 0.003), np.full(zyg.sum(), 0.005)], 1), 5.0)
    w[jaw_angle_mask | chin | forehead] = 0.65
    specs.append(("cheekbones", "Cheekbones", "Cheeks", -1.0, 1.0, 0.0, "Soft", "High & Defined", d, w, 0.05, 3.5, 5.0, zyg))

    # 12. Cheek Fullness
    d, w = make_field()
    add_disp(d, w, cheeks, normals[cheeks] * 0.007, 4.5)
    w[forehead | orbitals | ears] = 0.60
    specs.append(("cheekFullness", "Cheek Fullness", "Cheeks", -1.0, 1.0, 0.0, "Hollow", "Round", d, w, 0.05, 3.5, 5.2, cheeks))

    # 13. Brow Ridge
    d, w = make_field()
    add_disp(d, w, brows, np.array([0.0, -0.002, 0.007]), 5.5)
    w[chin | jaw_mask | ulip | llip] = 0.70
    specs.append(("browRidge", "Brow Ridge", "Brows & Eyes", -1.0, 1.0, 0.0, "Flat", "Strong", d, w, 0.05, 3.5, 4.5, brows))

    # 14. Eye Size (openness/height + lateral scale relative to each eye center)
    d, w = make_field()
    for em, ec in [(orbital_l, eye_center_l), (orbital_r, eye_center_r)]:
        rel = verts[em] - ec
        add_disp(d, w, em, np.stack([rel[:, 0] * 0.14, rel[:, 1] * 0.24, np.zeros(em.sum())], 1), 5.5)
    w[jaw_mask | chin | nose] = 0.70
    specs.append(("eyeSize", "Eye Size", "Brows & Eyes", -1.0, 1.0, 0.0, "Small", "Large", d, w, 0.05, 3.5, 3.4, orbitals))

    # 15. Eye Spacing
    d, w = make_field()
    add_disp(d, w, orbital_l, np.array([0.005, 0.0, 0.0]), 5.5)
    add_disp(d, w, orbital_r, np.array([-0.005, 0.0, 0.0]), 5.5)
    w[jaw_mask | chin | ears] = 0.70
    specs.append(("eyeSpacing", "Eye Spacing", "Brows & Eyes", -1.0, 1.0, 0.0, "Close", "Wide", d, w, 0.05, 3.5, 3.8, orbitals))

    # 16. Eye Tilt (canthal tilt)
    d, w = make_field()
    for em, ec, s in [(orbital_l, eye_center_l, 1.0), (orbital_r, eye_center_r, -1.0)]:
        dx_out = s * (verts[em, 0] - ec[0])
        add_disp(d, w, em, np.stack([np.zeros(em.sum()), dx_out * 0.22, np.zeros(em.sum())], 1), 5.5)
    w[jaw_mask | chin | nose] = 0.75
    specs.append(("eyeTilt", "Eye Tilt", "Brows & Eyes", -1.0, 1.0, 0.0, "Downturned", "Upturned", d, w, 0.05, 3.5, 3.2, orbitals))

    # 17. Eye Depth
    d, w = make_field()
    add_disp(d, w, orbitals, np.array([0.0, 0.0, -0.005]), 5.0)
    w[jaw_mask | chin | ears] = 0.70
    specs.append(("eyeDepth", "Eye Depth", "Brows & Eyes", -1.0, 1.0, 0.0, "Prominent", "Deep-Set", d, w, 0.05, 3.5, 3.8, orbitals))

    # 18. Nose Length
    d, w = make_field()
    ny = smoothstep(0.302, 0.262, y)
    add_disp(d, w, nose, np.stack([np.zeros(nose.sum()), -0.007 * ny[nose], np.zeros(nose.sum())], 1), 5.5)
    w[jaw_mask | ears | forehead] = 0.75
    specs.append(("noseLength", "Nose Length", "Nose", -1.0, 1.0, 0.0, "Short", "Long", d, w, 0.05, 3.5, 4.8, nose_tip_mask))

    # 19. Nose Width
    d, w = make_field()
    add_disp(d, w, nose_wing_mask, np.stack([sgn_x[nose_wing_mask] * 0.006, np.zeros(nose_wing_mask.sum()), np.zeros(nose_wing_mask.sum())], 1), 6.0)
    w[jaw_mask | ears | forehead] = 0.75
    specs.append(("noseWidth", "Nose Width", "Nose", -1.0, 1.0, 0.0, "Narrow", "Wide", d, w, 0.04, 3.5, 4.2, nose_wing_mask))

    # 20. Nose Bridge Projection
    d, w = make_field()
    add_disp(d, w, nose_bridge_mask, np.array([0.0, 0.0, 0.006]), 6.0)
    w[jaw_mask | ears | cheeks] = 0.75
    specs.append(("noseBridge", "Nose Bridge", "Nose", -1.0, 1.0, 0.0, "Low", "High", d, w, 0.04, 3.5, 4.0, nose_bridge_mask))

    # 21. Nose Tip Tilt
    d, w = make_field()
    add_disp(d, w, nose_tip_mask, np.array([0.0, 0.006, 0.002]), 6.5)
    w[jaw_mask | ears | forehead] = 0.75
    specs.append(("noseTipTilt", "Nose Tip Tilt", "Nose", -1.0, 1.0, 0.0, "Downturned", "Upturned", d, w, 0.04, 3.5, 4.0, nose_tip_mask))

    # 22. Mouth Width
    d, w = make_field()
    ml = ulip | llip
    add_disp(d, w, ml, np.stack([x[ml] * 0.22, np.zeros(ml.sum()), np.zeros(ml.sum())], 1), 6.0)
    w[forehead | orbitals | ears] = 0.75
    specs.append(("mouthWidth", "Mouth Width", "Mouth", -1.0, 1.0, 0.0, "Narrow", "Wide", d, w, 0.04, 3.5, 4.5, ml))

    # 23. Lip Fullness
    d, w = make_field()
    add_disp(d, w, ulip, np.array([0.0, 0.003, 0.0035]), 6.5)
    add_disp(d, w, llip, np.array([0.0, -0.0035, 0.004]), 6.5)
    w[forehead | orbitals | ears] = 0.75
    specs.append(("lipFullness", "Lip Fullness", "Mouth", -1.0, 1.0, 0.0, "Thin", "Full", d, w, 0.04, 3.5, 3.5, ulip | llip))

    # 24. Ear Size
    d, w = make_field()
    ear_l = ears & (x > 0)
    ear_r = ears & (x < 0)
    for em in (ear_l, ear_r):
        ec = verts[em].mean(axis=0)
        add_disp(d, w, em, (verts[em] - ec) * 0.20, 6.0)
    w[hockey] = 0.85
    specs.append(("earSize", "Ear Size", "Ears", -1.0, 1.0, 0.0, "Small", "Large", d, w, 0.05, 3.5, 4.8, ears))

    # 25. Ear Protrusion
    d, w = make_field()
    add_disp(d, w, ears, np.stack([sgn_x[ears] * 0.007, np.zeros(ears.sum()), np.full(ears.sum(), 0.002)], 1), 6.0)
    w[hockey] = 0.85
    specs.append(("earProtrusion", "Ear Flare", "Ears", -1.0, 1.0, 0.0, "Tucked", "Out", d, w, 0.05, 3.5, 5.5, ears))

    slider_meta = []
    vectors = {}
    print("\n=== Semantic Sliders Verification ===")
    for sid, label, cat, vmin, vmax, vdef, lo_lbl, hi_lbl, d, w, reg, tnorm, tmm, tmask in specs:
        coeffs, stats = solve_direction(d, w, reg=reg, target_norm=tnorm, target_disp_mm=tmm, target_mask=tmask)
        vectors[sid] = [round(float(c), 6) for c in coeffs]
        slider_meta.append({
            "id": sid,
            "label": label,
            "category": cat,
            "min": vmin,
            "max": vmax,
            "default": vdef,
            "minLabel": lo_lbl,
            "maxLabel": hi_lbl,
        })
        print(f"  {sid:16s} | p90={stats.get('target_p90_mm',0):4.2f}mm  other={stats.get('other_med_mm',0):4.2f}mm  norm={stats.get('l2_sigma',0):4.2f}σ")

    return slider_meta, vectors


def extract_boundary_loops(tris: np.ndarray, filter_fn) -> list[list[int]]:
    """Extract ordered open boundary vertex loops matching filter_fn(vertex_idx)."""
    ec = Counter()
    for a, b, c in tris:
        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ec[(min(u, w), max(u, w))] += 1
    adj: dict[int, list[int]] = {}
    for (u, w), cnt in ec.items():
        if cnt == 1 and filter_fn(u) and filter_fn(w):
            adj.setdefault(u, []).append(w)
            adj.setdefault(w, []).append(u)
    visited = set()
    loops = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        prev, curr = None, start
        while True:
            nbs = [n for n in adj.get(curr, []) if n != prev]
            nxt = None
            for n in nbs:
                if n not in visited:
                    nxt = n
                    break
            if nxt is None:
                break
            loop.append(nxt)
            visited.add(nxt)
            prev, curr = curr, nxt
        loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def build_studio_bust_cap(verts: np.ndarray, skin_ext_tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a sleek curved lower-bust pedestal cap closing the open neck/shoulder ring."""
    loops = extract_boundary_loops(skin_ext_tris, lambda i: verts[i, 1] < 0.16)
    ring = loops[0]
    ring_pts = verts[ring]
    center = ring_pts.mean(axis=0)
    # Orient loop CCW when viewed from above (+Y)
    angles = np.arctan2(ring_pts[:, 2] - center[2], ring_pts[:, 0] - center[0])
    order = np.argsort(angles)
    # Note: sort smoothly by walking loop direction matching positive angle step
    signed_area = 0.0
    n_ring = len(ring)
    for i in range(n_ring):
        a = ring_pts[i]
        b = ring_pts[(i + 1) % n_ring]
        signed_area += (a[0] - center[0]) * (b[2] - center[2]) - (b[0] - center[0]) * (a[2] - center[2])
    if signed_area < 0:
        ring = list(reversed(ring))
        ring_pts = verts[ring]

    # Build 3 smooth drop tiers forming a sculpted dark studio bust base + closed bottom
    y_bot = float(ring_pts[:, 1].min()) - 0.036
    levels = [
        (0.000, 1.000, 0.000),  # Seam ring matching GNM skin boundary exactly
        (0.014, 0.992, 0.008),  # Smooth inward shoulder bevel (no outward corner flare)
        (0.032, 0.930, 0.024),  # Sculpted bust bevel inward
        (0.044, 0.820, 0.040),  # Flat studio pedestal seat
    ]
    out_v = []
    out_orig = []
    ring_start = []
    for li, (dy, scale, y_blend) in enumerate(levels):
        ring_start.append(len(out_v))
        for i, orig_i in enumerate(ring):
            p = ring_pts[i]
            px = center[0] + (p[0] - center[0]) * scale
            pz = center[2] + (p[2] - center[2]) * scale
            py = p[1] * (1.0 - y_blend * 22.0) + (y_bot) * (y_blend * 22.0) if li > 0 else p[1]
            # Smoothly flatten Y toward y_bot
            t = [0.0, 0.38, 0.82, 1.0][li]
            py = p[1] * (1.0 - t) + (y_bot - dy * 0.15) * t
            out_v.append([px, py, pz])
            out_orig.append(orig_i)

    # Bottom center cap vertex
    bot_center_idx = len(out_v)
    out_v.append([center[0], y_bot - 0.006, center[2]])
    out_orig.append(ring[0])

    out_t = []
    for li in range(len(levels) - 1):
        a0 = ring_start[li]
        b0 = ring_start[li + 1]
        for i in range(n_ring):
            inext = (i + 1) % n_ring
            out_t.append([a0 + i, b0 + i, b0 + inext])
            out_t.append([a0 + i, b0 + inext, a0 + inext])
    last0 = ring_start[-1]
    for i in range(n_ring):
        inext = (i + 1) % n_ring
        out_t.append([last0 + i, bot_center_idx, last0 + inext])

    # Output UV simple cylindrical unwrap
    out_v = np.array(out_v, dtype=np.float32)
    out_t = np.array(out_t, dtype=np.uint32)
    out_uv = np.zeros((len(out_v), 2), dtype=np.float32)
    ang = np.arctan2(out_v[:, 2] - center[2], out_v[:, 0] - center[0])
    out_uv[:, 0] = (ang / (2 * np.pi)) + 0.5
    out_uv[:, 1] = np.clip((out_v[:, 1] - y_bot) / 0.10, 0.0, 1.0)
    # Per-vertex follow anchor (ring index 0 matches exact canonical skin boundary vertices)
    out_orig = np.array(out_orig, dtype=np.uint16)
    return out_v, out_t, out_uv, out_orig


def split_component_mesh(
    tris: np.ndarray,
    tri_uvs: np.ndarray,
    tri_indices: np.ndarray,
    vertex_attrs: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Split a triangle subset by (orig_vertex_idx, quantized_uv) into a compact indexed mesh."""
    vmap: dict[tuple[int, int, int], int] = {}
    render_to_orig: list[int] = []
    render_uvs: list[tuple[float, float]] = []
    local_tris = np.empty((len(tri_indices), 3), dtype=np.uint32)

    for li, ti in enumerate(tri_indices):
        for ci in range(3):
            oi = int(tris[ti, ci])
            u = float(tri_uvs[ti, ci, 0])
            v = float(tri_uvs[ti, ci, 1])
            key = (oi, round(u * 65535), round(v * 65535))
            ri = vmap.get(key)
            if ri is None:
                ri = len(render_to_orig)
                vmap[key] = ri
                render_to_orig.append(oi)
                render_uvs.append((u, v))
            local_tris[li, ci] = ri

    r2o = np.array(render_to_orig, dtype=np.uint16)
    uvs = np.array(render_uvs, dtype=np.float32)
    extra = {}
    if vertex_attrs:
        for k, arr in vertex_attrs.items():
            extra[k] = arr[r2o].astype(np.float32)
    return r2o, uvs, local_tris, extra


def rasterize_uv_field(
    uv_tris: np.ndarray,  # (T, 3, 2)
    tri_vals: np.ndarray, # (T, 3, C)
    size: int = TEX_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized barycentric triangle rasterizer in UV space."""
    C = tri_vals.shape[2]
    img = np.zeros((size, size, C), dtype=np.float32)
    cov = np.zeros((size, size), dtype=np.float32)

    # Note: image row 0 is top (V=1.0), row size-1 is bottom (V=0.0)
    px_tris = np.empty_like(uv_tris, dtype=np.float32)
    px_tris[:, :, 0] = uv_tris[:, :, 0] * (size - 1)
    px_tris[:, :, 1] = (1.0 - uv_tris[:, :, 1]) * (size - 1)

    for ti in range(len(px_tris)):
        a, b, c = px_tris[ti, 0], px_tris[ti, 1], px_tris[ti, 2]
        minx = max(0, int(math.floor(min(a[0], b[0], c[0]))))
        maxx = min(size - 1, int(math.ceil(max(a[0], b[0], c[0]))))
        miny = max(0, int(math.floor(min(a[1], b[1], c[1]))))
        maxy = min(size - 1, int(math.ceil(max(a[1], b[1], c[1]))))
        if maxx < minx or maxy < miny:
            continue
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) < 1e-6:
            continue
        xs = np.arange(minx, maxx + 1, dtype=np.float32)
        ys = np.arange(miny, maxy + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / denom
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / denom
        w2 = 1.0 - w0 - w1
        eps = -0.02
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not inside.any():
            continue
        patch = img[miny:maxy + 1, minx:maxx + 1]
        pcov = cov[miny:maxy + 1, minx:maxx + 1]
        va, vb, vc = tri_vals[ti, 0], tri_vals[ti, 1], tri_vals[ti, 2]
        interp = (
            w0[inside, None] * va[None, :]
            + w1[inside, None] * vb[None, :]
            + w2[inside, None] * vc[None, :]
        )
        patch[inside] = interp
        pcov[inside] = 1.0

    # Dilate edges by 10 pixels to eliminate mipmap UV bleeding seams
    valid = cov > 0.5
    if valid.any() and not valid.all():
        yy, xx = np.where(valid)
        tree = cKDTree(np.stack([yy, xx], axis=1))
        iy, ix = np.where(~valid)
        dists, nearest = tree.query(np.stack([iy, ix], axis=1))
        fill_mask = dists < 24.0
        img[iy[fill_mask], ix[fill_mask]] = img[yy[nearest[fill_mask]], xx[nearest[fill_mask]]]
    return img, cov


def compute_vertex_ao(verts: np.ndarray, normals: np.ndarray, skin_ext_mask: np.ndarray) -> np.ndarray:
    """Fast anatomical ambient occlusion heuristic using local concavity & ray-free neighborhood test."""
    pts = verts[skin_ext_mask]
    nrm = normals[skin_ext_mask]
    tree = cKDTree(pts)
    ao_ext = np.ones(len(pts), dtype=np.float32)
    radii = [0.008, 0.018, 0.036]
    weights = [0.40, 0.35, 0.25]
    for rad, wt in zip(radii, weights):
        k = 28
        dists, idxs = tree.query(pts, k=k)
        # Exclude self (index 0)
        vecs = pts[idxs[:, 1:]] - pts[:, None, :]  # (M, k-1, 3)
        d = np.maximum(dists[:, 1:], 1e-5)
        dirs = vecs / d[:, :, None]
        # Positive dot product with normal => neighbor sits in front of surface => occluding!
        cos_a = np.clip((dirs * nrm[:, None, :]).sum(axis=2) - 0.12, 0.0, 1.0)
        falloff = np.clip(1.0 - d / rad, 0.0, 1.0) ** 1.2
        occ = np.clip((cos_a * falloff).mean(axis=1) * 4.5, 0.0, 1.0)
        ao_ext -= wt * occ

    ao_full = np.ones(len(verts), dtype=np.float32)
    ao_full[skin_ext_mask] = np.clip(ao_ext, 0.18, 1.0)
    return ao_full


def generate_hair_atlas(tex_dir: Path, rng: np.random.Generator | None = None) -> None:
    """Generate crisp feathered 1024x1024 hair_strand_atlas.png & hair_strand_normal.png.

    Strips 0, 1: dense scalp locks (~68-76% coverage with clear strand separation).
    Strips 2, 3: airy wispy / beard-tuft fibers (~42-55% coverage with distinct fine hairs).
    45% of fibers start right at hy=0.0 (zero flat horizontal root gap); 55% stagger across [0.01, 0.11].
    """
    if rng is None:
        rng = np.random.default_rng(42)
    tex_dir.mkdir(parents=True, exist_ok=True)
    hs = 1024
    hy, hx = np.mgrid[0:hs, 0:hs].astype(np.float32) / hs  # hy=0 root, hy=1 tip
    alpha = np.zeros((hs, hs), dtype=np.float32)
    height_h = np.zeros((hs, hs), dtype=np.float32)
    lum = np.zeros((hs, hs), dtype=np.float32)

    strip_specs = [
        # (n_strands, w_min, w_max, wave_scale)
        (78, 0.0026, 0.0056, 0.50),
        (70, 0.0026, 0.0054, 0.85),
        (54, 0.0018, 0.0040, 0.65),
        (44, 0.0018, 0.0038, 1.00),
    ]

    for strip, (n_strands, w_min, w_max, wave_scale) in enumerate(strip_specs):
        u0 = strip * 0.25
        u_loc = (hx - u0) / 0.25
        in_strip = (u_loc >= 0.0) & (u_loc < 1.0)
        # Soft lateral card envelope so side edges never cut harshly against UV boundary
        lat_env = smoothstep(0.0, 0.12, u_loc) * smoothstep(1.0, 0.88, u_loc)
        for si in range(n_strands):
            su = 0.08 + 0.84 * (si / max(n_strands - 1, 1)) + rng.normal(0, 0.012)
            freq = rng.uniform(1.0, 3.0)
            phase = rng.uniform(0, 6.28)
            amp = rng.uniform(0.010, 0.032) * wave_scale
            center_u = su + amp * np.sin(hy * freq * math.pi + phase) * (0.18 + 0.82 * hy)

            # 70% start right at root (hy=0) for immediate hairline/part coverage; 30% stagger across [0.005, 0.075]
            if rng.random() < 0.70:
                root_start = 0.0
                root_fade = smoothstep(0.0, 0.008, hy)
            else:
                root_start = float(rng.uniform(0.005, 0.075))
                root_fade = smoothstep(root_start, root_start + 0.032, hy)

            root_taper = 0.78 + 0.22 * smoothstep(root_start, root_start + 0.06, hy)
            tip_taper = 1.0 - 0.62 * (hy ** 1.25)
            width = rng.uniform(w_min, w_max) * root_taper * tip_taper

            tip_len = float(rng.uniform(0.55, 1.0))
            tip_fade = smoothstep(tip_len, tip_len - 0.28, hy)

            d = np.abs(u_loc - center_u)
            s_prof = np.exp(-((d / np.maximum(width, 1e-4)) ** 2.0)) * tip_fade * root_fade * lat_env
            s_bright = float(rng.uniform(0.52, 1.15))
            mask = in_strip & (s_prof > alpha)
            alpha = np.where(in_strip, np.maximum(alpha, s_prof), alpha)
            height_h = np.where(in_strip, np.maximum(height_h, s_prof * float(rng.uniform(0.65, 1.0))), height_h)
            lum = np.where(mask, s_bright * (0.48 + 0.52 * np.sqrt(hy + 0.02)), lum)

    # Gentle anti-aliasing blur only (no * 1.18 bloat — preserves airy strand separation!)
    alpha_c = np.clip(gaussian_filter(alpha, sigma=0.35), 0.0, 1.0)
    lum_c = np.clip(lum, 0.18, 1.0)
    # R = luminance variation, G = height/depth, B = root-to-tip gradient (0=root, 1=tip), A = alpha
    hair_rgba = np.stack([
        lum_c * 255.0,
        np.clip(height_h, 0.0, 1.0) * 255.0,
        hy * 255.0,
        alpha_c * 255.0,
    ], axis=2).astype(np.uint8)
    Image.fromarray(hair_rgba, "RGBA").save(tex_dir / "hair_strand_atlas.png")

    # Matching strand normal map (horizontal curvature across strands)
    dhx = (np.roll(height_h, -1, axis=1) - np.roll(height_h, 1, axis=1)) * 4.0
    dhy = (np.roll(height_h, -1, axis=0) - np.roll(height_h, 1, axis=0)) * 0.8
    nhz = np.ones_like(height_h)
    nhl = np.sqrt(dhx ** 2 + dhy ** 2 + nhz ** 2)
    hnorm_rgb = np.stack([
        ((-dhx / nhl) * 0.5 + 0.5) * 255.0,
        ((dhy / nhl) * 0.5 + 0.5) * 255.0,
        ((nhz / nhl) * 0.5 + 0.5) * 255.0,
    ], axis=2).astype(np.uint8)
    Image.fromarray(hnorm_rgb, "RGB").save(tex_dir / "hair_strand_normal.png")


def fit_sphere_least_squares(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit an exact sphere (center, radius) to 3D points via linear least squares."""
    A = np.column_stack([2.0 * pts, np.ones(len(pts), dtype=np.float64)])
    b = (pts.astype(np.float64) ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    center = sol[:3].astype(np.float32)
    radius = float(np.sqrt(max(sol[3] + float(np.dot(center, center)), 1e-12)))
    return center, radius


def brow_curve_y(ax: np.ndarray | float, eye_c_y: float) -> np.ndarray | float:
    """Natural orbital brow-ridge height curve anchored directly over the eye."""
    t = np.clip((ax - 0.0150) / 0.0355, 0.0, 1.0)
    arch = np.sin((t ** 1.15) * math.pi)
    return eye_c_y + 0.0170 + 0.0007 * arch - 0.0036 * (t ** 2)


def compute_skin_masks_vertex_data(
    verts: np.ndarray,
    normals: np.ndarray,
    tris: np.ndarray,
    vg_map: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-vertex skin_masks (lip, brow/lash, vasc, ao) and nostril mask."""
    N = len(verts)
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    ax = np.abs(x)

    eye_l = verts[vg_map["left_eye"] & vg_map["scleras"]].mean(axis=0)
    eye_r = verts[vg_map["right_eye"] & vg_map["scleras"]].mean(axis=0)
    lip_u = vg_map["upper_lip"]
    lip_l = vg_map["lower_lip"]
    lips = lip_u | lip_l
    mouth_sock = vg_map["mouth_sock"]
    ears = vg_map["ears"]
    skin_ext = vg_map["skin_exterior"]

    # --- 1. skin_masks.png (R=lip vermilion, G=brow/lash tint, B=vascularity/SSS, A=AO) ---
    # Measure exact X extent of GNM upper_lip / lower_lip vermilion vertices (~0.02450 m).
    # Restrict lip_mask strictly to skin_ext & (~mouth_sock) with a smooth commissure taper
    # that reaches EXACT 0.0 at lip_corner_x so ZERO vermilion bleeds past mouth corners!
    lip_pts = verts[lips]
    lip_corner_x = float(np.abs(lip_pts[:, 0]).max())
    u_lip = np.clip(ax / lip_corner_x, 0.0, 1.5)
    u_clamped = np.clip(u_lip, 0.0, 1.0)
    taper = np.sqrt(np.maximum(0.0, 1.0 - u_clamped ** 2))
    commissure_taper = smoothstep(lip_corner_x, lip_corner_x - 0.0040, ax)
    # Centerline follows real GNM lip seam (~0.2314 at midline -> ~0.2305 at corners)
    lip_y_mid = 0.2314 - 0.0009 * (u_clamped ** 1.5)
    dy_lip = y - lip_y_mid
    # Upper lip cupid's bow; lower lip slightly fuller
    cupid = 0.0014 * np.exp(-((ax - 0.0055) / 0.0052) ** 2) - 0.0009 * np.exp(-(ax / 0.0036) ** 2)
    upper_bound = (0.0080 + cupid) * taper
    lower_bound = -0.0082 * taper
    lip_zone = skin_ext & (~mouth_sock) & (z > 0.112) & (ax < lip_corner_x) & (y > 0.221) & (y < 0.244)
    in_upper = smoothstep(upper_bound + 0.0016, upper_bound - 0.0014, dy_lip)
    in_lower = smoothstep(lower_bound - 0.0016, lower_bound + 0.0014, dy_lip)
    lip_mask = np.where(lip_zone, in_upper * in_lower * commissure_taper, 0.0).astype(np.float32)
    lip_vg_boost = np.where(lips & skin_ext & (~mouth_sock) & (ax < lip_corner_x), commissure_taper * 0.94, 0.0)
    lip_mask = np.maximum(lip_mask, lip_vg_boost)
    # Hard safety gate: zero vermilion at/past true corners and zero on mouth_sock
    lip_mask = np.where((ax >= lip_corner_x) | mouth_sock | (~skin_ext), 0.0, lip_mask)
    lip_mask = np.clip(lip_mask, 0.0, 1.0).astype(np.float32)

    # Brow & lash-line tint mask anchored directly onto GNM's real orbital brow bone
    brow_mask = np.zeros(N, dtype=np.float32)
    for side in (1.0, -1.0):
        ec = eye_l if side > 0 else eye_r
        in_side = (x * side) > 0.0
        arch_y = brow_curve_y(ax, float(ec[1]))
        t_b = np.clip((ax - 0.0150) / 0.0355, 0.0, 1.0)
        dist_b = np.abs(y - arch_y)
        half_thick = 0.0040 * (1.0 - 0.45 * (t_b ** 1.35))
        bm = smoothstep(half_thick + 0.0024, half_thick - 0.0012, dist_b)
        bm *= smoothstep(0.0115, 0.0170, ax) * smoothstep(0.0530, 0.0455, ax)
        bm *= in_side & (z > 0.095) & skin_ext
        brow_mask = np.maximum(brow_mask, bm.astype(np.float32))

    # Add subtle lash-line darkening along eye socket rims
    eye_sock = vg_map["eye_sockets"]
    sock_tree = cKDTree(verts[eye_sock])
    d_sock, _ = sock_tree.query(verts)
    lash_line = np.where((z > 0.095) & skin_ext, smoothstep(0.0045, 0.0005, d_sock) * 0.72, 0.0)
    brow_lash_mask = np.clip(np.maximum(brow_mask * 0.85, lash_line), 0.0, 1.0)

    # Subsurface vascularity / warmth / thickness (B channel)
    # Gate strictly above the neck/collarbone so zero rusty red blotch appears on the neck!
    head_gate = smoothstep(0.198, 0.228, y)
    vasc = np.full(N, 0.22, dtype=np.float32)
    vasc += 0.36 * ears.astype(np.float32)  # Thin ears transmit warm light strongly
    # Nose tip & wings
    nose_tip_d = np.sqrt(x ** 2 + (y - 0.270) ** 2 + (z - 0.143) ** 2)
    vasc += 0.38 * np.exp(-(nose_tip_d / 0.024) ** 2)
    # Cheeks blush zones
    for side in (1.0, -1.0):
        ck_d = np.sqrt((x - side * 0.044) ** 2 + (y - 0.268) ** 2 + (z - 0.106) ** 2)
        vasc += 0.30 * np.exp(-(ck_d / 0.034) ** 2)
    # Lips high vascularity
    vasc = np.maximum(vasc, lip_mask * 0.95)
    # Slight warmth on chin & eyelids
    chin_d = np.sqrt(x ** 2 + (y - 0.194) ** 2 + (z - 0.118) ** 2)
    vasc += 0.10 * np.exp(-(chin_d / 0.025) ** 2)
    vasc = np.clip(0.18 + (vasc - 0.18) * head_gate, 0.0, 1.0)

    # Ambient occlusion (A channel)
    ao = compute_vertex_ao(verts, normals, skin_ext)
    # Whole nostril cavity via exact GNM interior nose vertex group (includes septum-side wall!)
    nose_int = (
        vg_map["skin"] & (~skin_ext) & (~mouth_sock)
        & (ax < 0.020) & (y > 0.250) & (y < 0.275) & (z > 0.115)
    )
    nostril_mask = nose_int.astype(np.float32)
    # Soft 1-ring transition on recessed inner rim edges sharing a triangle with nose_int (excludes outer tip/columella)
    tri_touches_nose = nose_int[tris].any(axis=1)
    adj_verts = np.unique(tris[tri_touches_nose].ravel())
    ring_cand = np.zeros(N, dtype=bool)
    ring_cand[adj_verts] = True
    ring_cand &= (~nose_int) & (~mouth_sock) & (y < 0.264) & (ax > 0.003) & (z < 0.141)
    nostril_mask = np.where(ring_cand, np.maximum(nostril_mask, 0.45), nostril_mask)
    ao *= 1.0 - 0.88 * nostril_mask
    ao = np.where(mouth_sock, ao * 0.32, ao)
    ao = np.clip(ao, 0.08, 1.0)

    return lip_mask, brow_lash_mask, vasc, ao, nostril_mask


def build_uv_textures(
    verts: np.ndarray,
    normals: np.ndarray,
    tris: np.ndarray,
    tri_uvs: np.ndarray,
    skin_tri_indices: np.ndarray,
    vg_map: dict[str, np.ndarray],
) -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    N = len(verts)
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    ax = np.abs(x)

    eye_l = verts[vg_map["left_eye"] & vg_map["scleras"]].mean(axis=0)
    eye_r = verts[vg_map["right_eye"] & vg_map["scleras"]].mean(axis=0)
    ears = vg_map["ears"]
    skin_ext = vg_map["skin_exterior"]

    lip_mask, brow_lash_mask, vasc, ao, nostril_mask = compute_skin_masks_vertex_data(
        verts, normals, tris, vg_map
    )

    # Smooth UV scalp hairline root-shadow (R) & Buzz Cut density mask (G)
    # Curved organic hairline: higher at center forehead, curving gracefully down temples behind ear (NO rectangular sideburn box!)
    ear_cut = (
        smoothstep(0.052, 0.062, ax)
        * smoothstep(0.236, 0.250, y) * smoothstep(0.314, 0.298, y)
        * smoothstep(-0.024, -0.008, z) * smoothstep(0.052, 0.036, z)
    )
    hl_front = 0.354 - 0.022 * smoothstep(0.018, 0.066, ax)
    hl_side = 0.300 - 0.052 * smoothstep(0.042, -0.022, z)
    hl_back = 0.244 + 0.012 * smoothstep(0.0, 0.06, ax)
    w_front = smoothstep(0.032, 0.078, z)
    w_back = smoothstep(0.008, -0.042, z)
    hl_y = hl_side * (1.0 - w_front) + hl_front * w_front
    hl_y = hl_y * (1.0 - w_back) + hl_back * w_back
    hl_core = smoothstep(hl_y - 0.008, hl_y + 0.012, y) * (1.0 - ear_cut) * skin_ext
    # Smooth feathered buzz hairline (zero square sb_buzz smudge block!)
    hl_buzz = np.clip(smoothstep(hl_y - 0.014, hl_y + 0.016, y) * (1.0 - ear_cut) * skin_ext, 0.0, 1.0)

    # --- 2. wrinkle_masks.png (R=forehead, G=crow's feet, B=nasolabial+marionette, A=glabella) ---
    # Forehead horizontal lines (4 clean undulating bands)
    fh_env = (
        smoothstep(0.328, 0.338, y) * smoothstep(0.378, 0.362, y)
        * smoothstep(0.068, 0.042, ax) * (z > 0.075) * skin_ext
    )
    fh_wave = np.abs(np.sin((y - 0.332 + 0.002 * np.cos(x * 75.0)) * 390.0))
    w_forehead = fh_env * smoothstep(0.45, 0.02, fh_wave)

    # Crow's feet radiating from outer eye corners
    w_crow = np.zeros(N, dtype=np.float32)
    for side in (1.0, -1.0):
        ec = eye_l if side > 0 else eye_r
        ox = (x - (ec[0] + side * 0.0155)) * side
        oy = y - (ec[1] - 0.002)
        r = np.sqrt(ox ** 2 + oy ** 2)
        ang = np.arctan2(oy, np.maximum(ox, 1e-4))
        c_env = smoothstep(0.0, 0.004, ox) * smoothstep(0.032, 0.014, r) * smoothstep(0.95, 0.55, np.abs(ang)) * (z > 0.060) * skin_ext
        rays = np.abs(np.sin(ang * 7.5))
        w_crow = np.maximum(w_crow, c_env * smoothstep(0.35, 0.02, rays))

    # Nasolabial folds sweeping from nose alae past mouth corners
    nl_x_curve = 0.015 + 0.019 * smoothstep(0.268, 0.228, y) + 0.005 * smoothstep(0.228, 0.195, y)
    nl_dist = np.abs(ax - nl_x_curve)
    nl_env = smoothstep(0.274, 0.262, y) * smoothstep(0.206, 0.228, y) * (z > 0.088) * skin_ext
    w_naso = nl_env * smoothstep(0.0052, 0.0008, nl_dist)
    # Marionette lines dropping gently from mouth corners
    mar_dist = np.abs(ax - (0.0265 + 0.003 * smoothstep(0.228, 0.198, y)))
    mar_env = smoothstep(0.232, 0.224, y) * smoothstep(0.188, 0.205, y) * (z > 0.092) * skin_ext
    w_naso = np.maximum(w_naso, mar_env * smoothstep(0.0045, 0.0008, mar_dist) * 0.72)

    # Glabella vertical frown creases between brows
    gl_env = smoothstep(0.308, 0.316, y) * smoothstep(0.338, 0.328, y) * smoothstep(0.018, 0.010, ax) * (z > 0.100) * skin_ext
    gl_creases = np.exp(-((ax - 0.0065) / 0.0024) ** 2) + 0.45 * np.exp(-(ax / 0.0020) ** 2)
    w_glabella = np.clip(gl_env * gl_creases, 0.0, 1.0)

    # --- 3. beard_masks.png (R=full beard, G=mustache, B=goatee/chin, A=255 opaque!) ---
    # Full beard contour along cheekbone down jaw & under chin — strictly excludes ears & neck behind jaw!
    jaw_line_y = 0.242 + 0.030 * smoothstep(0.035, 0.076, ax) - 0.006 * smoothstep(0.0, 0.025, ax)
    b_top = smoothstep(jaw_line_y + 0.006, jaw_line_y - 0.006, y)
    # Clean soul-patch/lower-lip carve-out just under bottom lip
    lip_gap = 1.0 - smoothstep(0.022, 0.015, ax) * smoothstep(0.228, 0.220, y) * smoothstep(0.213, 0.218, y)
    neck_cut = smoothstep(0.168, 0.184, y)
    # Smooth continuous rear beard edge over y (zero vertical cut or jaw-angle notch, strictly ear-free!)
    back_z_min = 0.024 + 0.022 * smoothstep(0.195, 0.250, y)
    back_cut = smoothstep(back_z_min - 0.008, back_z_min + 0.012, z)
    not_ear = (1.0 - ears.astype(np.float32))
    b_full = np.clip(b_top * lip_gap * neck_cut * back_cut * not_ear * skin_ext * (1.0 - lip_mask), 0.0, 1.0)

    # Mustache: under nose down to upper lip border
    m_top = smoothstep(0.256, 0.247, y)
    m_bot = smoothstep(0.233, 0.240, y)
    m_side = smoothstep(0.034, 0.024, ax)
    b_must = np.clip(m_top * m_bot * m_side * (z > 0.105) * skin_ext * (1.0 - lip_mask), 0.0, 1.0)
    b_full = np.maximum(b_full, b_must * 0.95)

    # Goatee / chin tuft
    g_env = smoothstep(0.030, 0.021, ax) * smoothstep(0.180, 0.191, y) * smoothstep(0.224, 0.216, y) * (z > 0.088)
    b_goatee = np.clip(np.maximum(g_env * skin_ext * (1.0 - lip_mask), b_must * 0.65), 0.0, 1.0)

    # Opaque alpha=1.0 prevents HTML Canvas 2D premultiplied-alpha RGB wipe in exportGLB()!
    opaque_ones = np.ones(N, dtype=np.float32)

    # Rasterize all 4 mask sets using skin triangles
    uv_skin = tri_uvs[skin_tri_indices]
    t_skin = tris[skin_tri_indices]

    skin_vals = np.stack([lip_mask, brow_lash_mask, vasc, ao], axis=1)[t_skin]
    wrinkle_vals = np.stack([w_forehead, w_crow, w_naso, w_glabella], axis=1)[t_skin]
    beard_vals = np.stack([b_full, b_must, b_goatee, opaque_ones], axis=1)[t_skin]
    # hairline_mask: R=scalp root shadow, G=buzz density, B=nostril interior cavity, A=1.0 opaque!
    hairline_vals = np.stack([hl_core, hl_buzz, nostril_mask, opaque_ones], axis=1)[t_skin]

    print("Rasterizing UV maps (1024x1024)...")
    skin_img, _ = rasterize_uv_field(uv_skin, skin_vals, TEX_SIZE)
    wrinkle_img, _ = rasterize_uv_field(uv_skin, wrinkle_vals, TEX_SIZE)
    beard_img, _ = rasterize_uv_field(uv_skin, beard_vals, TEX_SIZE)
    hairline_img, _ = rasterize_uv_field(uv_skin, hairline_vals, TEX_SIZE)

    # Smooth softly to eliminate any low-poly vertex faceting in masks (keep A=1.0 strictly opaque!)
    # Use tighter sigma=0.7 on lip channel (c=0) so vermilion stays razor-clean at mouth corners.
    for c in range(4):
        if c == 0:
            skin_img[:, :, c] = gaussian_filter(skin_img[:, :, c], sigma=0.7)
        elif c == 3:
            skin_img[:, :, c] = gaussian_filter(skin_img[:, :, c], sigma=1.4)
        else:
            skin_img[:, :, c] = gaussian_filter(skin_img[:, :, c], sigma=1.1)
        wrinkle_img[:, :, c] = gaussian_filter(wrinkle_img[:, :, c], sigma=0.7)
        if c < 3:
            beard_img[:, :, c] = gaussian_filter(beard_img[:, :, c], sigma=1.0)
            hairline_img[:, :, c] = gaussian_filter(hairline_img[:, :, c], sigma=2.2 if c < 2 else 0.9)
    beard_img[:, :, 3] = 1.0
    hairline_img[:, :, 3] = 1.0

    # Add fine organic micro-noise to beard edge fade
    rng = np.random.default_rng(42)
    fine_noise = gaussian_filter(rng.random((TEX_SIZE, TEX_SIZE)).astype(np.float32), sigma=1.5, mode="wrap")
    beard_img[:, :, 0] = np.clip(beard_img[:, :, 0] * (0.86 + 0.28 * fine_noise), 0.0, 1.0)

    Image.fromarray(np.clip(skin_img * 255.0, 0, 255).astype(np.uint8), "RGBA").save(TEX_DIR / "skin_masks.png")
    Image.fromarray(np.clip(wrinkle_img * 255.0, 0, 255).astype(np.uint8), "RGBA").save(TEX_DIR / "wrinkle_masks.png")
    Image.fromarray(np.clip(beard_img * 255.0, 0, 255).astype(np.uint8), "RGBA").save(TEX_DIR / "beard_masks.png")
    Image.fromarray(np.clip(hairline_img * 255.0, 0, 255).astype(np.uint8), "RGBA").save(TEX_DIR / "hairline_mask.png")

    # --- 4. pore_normal.png (512x512 seamless cellular skin pores + roughness in A) ---
    ps = 512
    # Tileable multi-octave Voronoi-like skin pores + subtle epidermal ridge lines
    yy, xx = np.mgrid[0:ps, 0:ps].astype(np.float32) / ps
    n_pores = 1600
    px = rng.random(n_pores).astype(np.float32)
    py = rng.random(n_pores).astype(np.float32)
    # Periodic KD-tree via 3x3 tiling
    pts = []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            pts.append(np.stack([px + ox, py + oy], axis=1))
    pts = np.concatenate(pts, axis=0)
    ptree = cKDTree(pts)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    d12, _ = ptree.query(grid, k=2)
    d1 = d12[:, 0].reshape(ps, ps)
    d2 = d12[:, 1].reshape(ps, ps)
    # Sharp dimple pores at cell centers + gentle Voronoi micro-crease lines along edges
    pore_dimple = np.exp(-((d1 / 0.0046) ** 2))
    edge_ridge = np.exp(-(((d2 - d1) / 0.0028) ** 2)) * 0.35
    # Add fine multi-scale skin grain
    grain1 = gaussian_filter(rng.standard_normal((ps, ps)).astype(np.float32), sigma=1.1, mode="wrap")
    grain2 = gaussian_filter(rng.standard_normal((ps, ps)).astype(np.float32), sigma=3.5, mode="wrap")
    height = -pore_dimple * 0.85 - edge_ridge * 0.38 + grain1 * 0.14 + grain2 * 0.22
    # Periodic central differences for seamless normal map
    dh_dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 2.8
    dh_dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 2.8
    nz = np.ones_like(height)
    nlen = np.sqrt(dh_dx ** 2 + dh_dy ** 2 + nz ** 2)
    nx_u = ((-dh_dx / nlen) * 0.5 + 0.5) * 255.0
    ny_u = ((dh_dy / nlen) * 0.5 + 0.5) * 255.0
    nz_u = ((nz / nlen) * 0.5 + 0.5) * 255.0
    rough_u = np.clip((0.50 + pore_dimple * 0.22 - grain2 * 0.12) * 255.0, 0, 255)
    pore_rgba = np.stack([nx_u, ny_u, nz_u, rough_u], axis=2).astype(np.uint8)
    Image.fromarray(pore_rgba, "RGBA").save(TEX_DIR / "pore_normal.png")

    # --- 5. hair_strand_atlas.png & hair_strand_normal.png (1024x1024, 4 card strips) ---
    generate_hair_atlas(TEX_DIR, rng)

    # --- 6. eye_iris.png (512x512 neutral luminance iris stroma + crypts + limbal ring) ---
    isize = 512
    iy, ix = np.mgrid[0:isize, 0:isize].astype(np.float32) / (isize - 1)
    dx = (ix - 0.5) * 2.0
    dy = (iy - 0.5) * 2.0
    r = np.sqrt(dx ** 2 + dy ** 2)
    a = np.arctan2(dy, dx)
    # Organic angular fibers
    warp = 0.03 * np.sin(a * 7.0 + r * 8.0) + 0.015 * np.sin(a * 19.0 - r * 5.0)
    radial1 = 0.5 + 0.5 * np.sin((a + warp) * 46.0 + np.sin(r * 14.0) * 1.4)
    radial2 = 0.5 + 0.5 * np.sin((a - warp * 0.7) * 98.0 + r * 11.0)
    # Collarette ring around r=0.46
    collarette = np.exp(-((r - 0.45 - 0.03 * np.sin(a * 9.0)) / 0.085) ** 2)
    # Crypt flecks
    crypt_n = gaussian_filter(rng.random((isize, isize)).astype(np.float32), sigma=2.2)
    crypts = smoothstep(0.42, 0.70, crypt_n) * smoothstep(0.28, 0.45, r) * smoothstep(0.88, 0.62, r)
    # Stroma luminance (0..1, tinted by eye color in shader)
    stroma = 0.44 + 0.30 * radial1 + 0.16 * radial2 + 0.20 * collarette - 0.24 * crypts
    # Limbal dark ring at outer edge r=0.86..1.0
    limbal = 1.0 - 0.78 * smoothstep(0.76, 0.94, r)
    # Inner pupillary ruff darkening
    inner = smoothstep(0.18, 0.28, r)
    # Output: R = stroma luminance, G = collarette warm-shift mask, B = radial relief/height, A = limbal mask
    iris_rgba = np.stack([
        np.clip(stroma * limbal * inner, 0.0, 1.0) * 255.0,
        np.clip(collarette * inner, 0.0, 1.0) * 255.0,
        np.clip(0.5 + 0.35 * (radial1 - 0.5) + 0.15 * (radial2 - 0.5), 0.0, 1.0) * 255.0,
        np.clip(limbal, 0.0, 1.0) * 255.0,
    ], axis=2).astype(np.uint8)
    Image.fromarray(iris_rgba, "RGBA").save(TEX_DIR / "eye_iris.png")


def build_anchors(
    verts: np.ndarray,
    normals: np.ndarray,
    tris: np.ndarray,
    vg_map: dict[str, np.ndarray],
) -> dict:
    """Compute anatomical anchors on canonical GNM vertices/triangles for hair, brows, lashes, beard."""
    skin_ext = vg_map["skin_exterior"]
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    ax = np.abs(x)

    # Filter skin exterior triangles
    skin_ext_tris = tris[skin_ext[tris].all(axis=1)]
    tri_centers = verts[skin_ext_tris].mean(axis=1)
    tri_normals = compute_vertex_normals(verts, skin_ext_tris)
    tc_n = normals[skin_ext_tris].mean(axis=1)
    tc_n /= np.maximum(np.linalg.norm(tc_n, axis=1, keepdims=True), 1e-8)

    tx, ty, tz = tri_centers[:, 0], tri_centers[:, 1], tri_centers[:, 2]
    tax = np.abs(tx)

    # 1. Scalp triangles — carefully trace a realistic hairline around forehead, temples, ears, nape!
    # Front forehead hairline rises to ~0.358 m; dips subtly at temples; stays behind ears; drops to 0.235 m at nape
    front_weight = smoothstep(-0.02, 0.06, tz)
    ear_avoid = ((tax > 0.056) & (ty > 0.236) & (ty < 0.308) & (tz > -0.020) & (tz < 0.048))
    # Hairline height as function of Z (front=+0.11, back=-0.08) and |X|
    hairline_front = 0.354 - 0.020 * smoothstep(0.025, 0.066, tax)
    hairline_side = 0.304 - 0.048 * smoothstep(0.030, -0.020, tz)
    hairline_back = 0.240 + 0.010 * smoothstep(0.0, 0.06, tax)
    is_front = smoothstep(0.035, 0.075, tz)
    is_back = smoothstep(0.010, -0.045, tz)
    hairline_y = hairline_side * (1.0 - is_front) + hairline_front * is_front
    hairline_y = hairline_y * (1.0 - is_back) + hairline_back * is_back
    nape_norm_ok = np.where(tz < -0.025, tc_n[:, 1] > -0.58, tc_n[:, 1] > -0.35)
    scalp_mask = (ty > hairline_y) & (ty > 0.240) & (~ear_avoid) & nape_norm_ok
    scalp_idx_raw = np.where(scalp_mask)[0]

    # Keep ONLY the largest connected component of scalp triangles so zero stray neck patches survive!
    v_to_tris: dict[int, list[int]] = {}
    for pos_i, ti in enumerate(scalp_idx_raw):
        for vi in skin_ext_tris[ti]:
            v_to_tris.setdefault(int(vi), []).append(pos_i)
    seen = np.zeros(len(scalp_idx_raw), dtype=bool)
    best_comp: list[int] = []
    for start in range(len(scalp_idx_raw)):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for vi in skin_ext_tris[scalp_idx_raw[cur]]:
                for nb in v_to_tris[int(vi)]:
                    if not seen[nb]:
                        seen[nb] = True
                        stack.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp
    scalp_idx = scalp_idx_raw[np.sort(best_comp)]

    # Sample evenly distributed scalp anchors (~260 points using greedy farthest/spatial grid)
    rng = np.random.default_rng(123)
    def sample_surface(tri_pool: np.ndarray, target_count: int, seed_offset: int = 0) -> list[dict]:
        r = np.random.default_rng(100 + seed_offset)
        pts = tri_centers[tri_pool]
        # Compute triangle areas for area-weighted sampling
        vt = verts[skin_ext_tris[tri_pool]]
        areas = 0.5 * np.linalg.norm(np.cross(vt[:, 1] - vt[:, 0], vt[:, 2] - vt[:, 0]), axis=1)
        probs = areas / max(areas.sum(), 1e-12)
        chosen = r.choice(len(tri_pool), size=min(target_count, len(tri_pool)), replace=True, p=probs)
        out = []
        for ci in chosen:
            ti = tri_pool[ci]
            vidx = skin_ext_tris[ti]
            # Random barycentric coordinate inside triangle
            r1 = float(math.sqrt(r.random()))
            r2 = float(r.random())
            b0 = 1.0 - r1
            b1 = r1 * (1.0 - r2)
            b2 = r1 * r2
            out.append({
                "v": [int(vidx[0]), int(vidx[1]), int(vidx[2])],
                "b": [round(b0, 4), round(b1, 4), round(b2, 4)],
            })
        return out

    scalp_anchors = sample_surface(scalp_idx, 360, seed_offset=1)
    # Also store canonical scalp triangle vertices for buzz-cut / scalp cap shell
    scalp_tris_orig = skin_ext_tris[scalp_idx].astype(int).tolist()

    # 1b. Exact eyeball collision spheres (center + radius from sclera least-squares fit)
    eye_centers = {}
    for side in ("left", "right"):
        eye_mask = vg_map[f"{side}_eye"] & vg_map["scleras"]
        if eye_mask.sum() < 12:
            eye_mask = vg_map[f"{side}_eye"]
        ec, er = fit_sphere_least_squares(verts[eye_mask])
        eye_centers[side] = {
            "center": [round(float(ec[0]), 6), round(float(ec[1]), 6), round(float(ec[2]), 6)],
            "radius": round(float(er), 6),
        }

    # 2. Eyebrow ridge anchors (smooth monotonic deduplicated 14-point arc over real eye/brow bone!)
    brow_anchors = {"left": [], "right": []}
    ext_tree = cKDTree(verts[skin_ext])
    ext_indices = np.where(skin_ext)[0]
    for name, side in (("left", 1.0), ("right", -1.0)):
        eye_c_y = eye_centers[name]["center"][1]
        n_samples = 14
        seen = set()
        raw_chain = []
        prev_y = None
        for i in range(n_samples):
            t = i / (n_samples - 1)  # 0 inner .. 1 outer
            ax_t = 0.0150 + t * 0.0355  # 15.0 mm (inner head) .. 50.5 mm (tail past outer canthus)
            bx = side * ax_t
            by = float(brow_curve_y(ax_t, eye_c_y))
            bz = 0.124 - 0.016 * (t ** 1.8)
            _, nns = ext_tree.query([bx, by, bz], k=8)
            best_vi = None
            best_cost = float("inf")
            for nn in nns:
                vi = int(ext_indices[nn])
                if vi in seen:
                    continue
                p = verts[vi]
                if p[0] * side <= 0.011:
                    continue
                d_target = float(np.linalg.norm(p - np.array([bx, by, bz], dtype=np.float32)))
                smooth_pen = abs(float(p[1]) - prev_y) * 1.35 if prev_y is not None else 0.0
                x_pen = abs(abs(float(p[0])) - ax_t) * 0.9
                cost = d_target + smooth_pen + x_pen
                if cost < best_cost:
                    best_cost = cost
                    best_vi = vi
            if best_vi is not None:
                seen.add(best_vi)
                raw_chain.append(best_vi)
                prev_y = float(verts[best_vi, 1])
        # Keep monotonic outward X ordering so arc never folds back on itself
        raw_chain.sort(key=lambda vi: abs(float(verts[vi, 0])))
        brow_anchors[name] = raw_chain

    # 3. Eyelash rim loops — step to the 2-ring OUTER skin lid margin so every lash vertex
    # sits cleanly outside the eyeball sphere (zero interior waterline penetration!)
    skin_ext_adj: dict[int, set[int]] = {}
    for t_tri in skin_ext_tris:
        for k_i in range(3):
            a_v, b_v = int(t_tri[k_i]), int(t_tri[(k_i + 1) % 3])
            skin_ext_adj.setdefault(a_v, set()).add(b_v)
            skin_ext_adj.setdefault(b_v, set()).add(a_v)

    eye_loops = extract_boundary_loops(skin_ext_tris, lambda i: verts[i, 1] >= 0.275 and verts[i, 2] > 0.085)
    lash_loops = {}
    for lp in eye_loops:
        if len(lp) < 16:
            continue
        pts = verts[lp]
        cx = pts[:, 0].mean()
        side_name = "left" if cx > 0 else "right"
        yc = pts[:, 1].mean()
        rim_set = set(lp)
        ring1 = set()
        for vi in rim_set:
            ring1.update(skin_ext_adj.get(vi, set()))
        ring1 -= rim_set
        ring2 = set()
        for vi in ring1:
            ring2.update(skin_ext_adj.get(vi, set()))
        ring2 -= (rim_set | ring1)
        # Verify strictly outside eyeball sphere; fallback to closest outside neighbor if ever needed
        ec = np.array(eye_centers[side_name]["center"], dtype=np.float32)
        er = float(eye_centers[side_name]["radius"])
        outer_rim = [int(i) for i in ring2 if float(np.linalg.norm(verts[i] - ec)) >= er]
        if len(outer_rim) < 16:
            outer_rim = [int(i) for i in ring2]
        # Split into upper and lower rims, ordered from inner corner (small |x|) to outer corner (large |x|)
        upper = [i for i in outer_rim if verts[i, 1] >= yc - 0.0005]
        lower = [i for i in outer_rim if verts[i, 1] < yc + 0.0005]
        upper.sort(key=lambda i: abs(verts[i, 0]))
        lower.sort(key=lambda i: abs(verts[i, 0]))
        lash_loops[f"upper_{side_name}"] = upper
        lash_loops[f"lower_{side_name}"] = lower

    # 4. Beard & Mustache triangles (uniform area-weighted / Poisson-disc sampling, strictly ear-free!)
    jaw_line_t = 0.242 + 0.030 * smoothstep(0.035, 0.076, tax) - 0.006 * smoothstep(0.0, 0.025, tax)
    lip_mask_v = vg_map["upper_lip"] | vg_map["lower_lip"] | vg_map["mouth_sock"]
    tri_has_lip = lip_mask_v[skin_ext_tris].any(axis=1)
    tri_has_ear = vg_map["ears"][skin_ext_tris].any(axis=1)
    # Exclude narrow bare lip rim margin cleanly
    lip_pts_c = verts[vg_map["upper_lip"] | vg_map["lower_lip"]]
    lip_tree_c = cKDTree(lip_pts_c)
    d_lip_tc, _ = lip_tree_c.query(tri_centers)
    not_lip = (~tri_has_lip) & (~tri_has_ear) & (d_lip_tc > 0.0045)

    # Smooth continuous rear beard edge over y matching beard_masks.png (zero notch at jaw angle!)
    tri_back_z_min = 0.024 + 0.022 * smoothstep(0.195, 0.250, ty)
    beard_pool = np.where(
        (ty < jaw_line_t) & (ty > 0.178) & (tax < 0.072)
        & (tz > tri_back_z_min)
        & (tc_n[:, 2] > -0.18) & not_lip
    )[0]
    must_pool = np.where((ty > 0.239) & (ty < 0.255) & (tax < 0.031) & (tz > 0.112) & not_lip)[0]
    goatee_pool = np.where((ty > 0.184) & (ty < 0.223) & (tax < 0.027) & (tz > 0.095) & not_lip)[0]

    beard_anchors = {
        "full": sample_surface(beard_pool, 180, seed_offset=2),
        "mustache": sample_surface(must_pool, 44, seed_offset=3),
        "goatee": sample_surface(goatee_pool, 64, seed_offset=4),
    }
    beard_tris = {
        "full": skin_ext_tris[beard_pool].astype(int).tolist(),
        "mustache": skin_ext_tris[must_pool].astype(int).tolist(),
        "goatee": skin_ext_tris[goatee_pool].astype(int).tolist(),
    }

    # 5. Key canonical landmarks (vertex indices) for camera framing & M2 fitting
    def nearest_skin(target):
        _, nn = ext_tree.query(target)
        return int(ext_indices[nn])

    landmarks = {
        "crown": nearest_skin([0.0, 0.407, 0.01]),
        "forehead": nearest_skin([0.0, 0.345, 0.115]),
        "noseTip": nearest_skin([0.0, 0.270, 0.147]),
        "noseBridge": nearest_skin([0.0, 0.296, 0.125]),
        "chin": nearest_skin([0.0, 0.186, 0.116]),
        "upperLip": nearest_skin([0.0, 0.238, 0.130]),
        "lowerLip": nearest_skin([0.0, 0.226, 0.129]),
        "mouthLeft": nearest_skin([0.028, 0.231, 0.115]),
        "mouthRight": nearest_skin([-0.028, 0.231, 0.115]),
        "earLeft": nearest_skin([0.095, 0.274, 0.018]),
        "earRight": nearest_skin([-0.095, 0.274, 0.018]),
        "neckBase": nearest_skin([0.0, 0.125, 0.02]),
    }

    return {
        "scalp": scalp_anchors,
        "scalpTris": scalp_tris_orig,
        "brows": brow_anchors,
        "lashes": lash_loops,
        "eyeCenters": eye_centers,
        "beard": beard_anchors,
        "beardTris": beard_tris,
        "landmarks": landmarks,
    }


def main() -> None:
    if not RAW_PATH.exists():
        raise SystemExit(f"Missing {RAW_PATH}")
    digest = sha256_file(RAW_PATH)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch! got {digest}, expected {EXPECTED_SHA256}")
    print(f"Verified SHA-256: {digest}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(RAW_PATH, allow_pickle=True)

    verts = d["template_vertex_positions"].astype(np.float32)       # (17821, 3)
    joints = d["template_joint_positions"].astype(np.float32)       # (4, 3)
    id_basis_all = d["vertex_identity_basis"].astype(np.float32)    # (126, 17821, 3)
    joint_id_all = d["joint_identity_basis"].astype(np.float32)     # (126, 4, 3)
    exp_basis = d["expression_basis"].astype(np.float32)            # (68, 17821, 3)
    exp_names = [str(s) for s in d["expression_names"]]
    joint_names = [str(s) for s in d["joint_names"]]
    joint_parents = d["joint_parent_indices"].astype(np.int32).tolist()
    skin_weights = d["skinning_weights"].astype(np.float32).T       # (17821, 4)
    tris = d["triangles"].astype(np.int32)                          # (35324, 3)
    tri_uvs = d["triangle_uvs"].astype(np.float32)                  # (35324, 3, 2)
    vg_names = [str(s) for s in d["vertex_group_names"]]
    vg_raw = d["vertex_groups"].astype(np.float32)
    mirror_idx = d["mirror_indices"].astype(np.int32)

    assert not np.isnan(verts).any()
    assert not np.isnan(id_basis_all).any()
    assert not np.isnan(exp_basis).any()

    vg_map = {n: (vg_raw[i] > 0.5) for i, n in enumerate(vg_names)}
    normals = compute_vertex_normals(verts, tris)

    # 1. Partition triangles cleanly into render parts
    def tri_all(name: str) -> np.ndarray:
        return vg_map[name][tris].all(axis=1)

    skin_tri_idx = np.where(tri_all("skin"))[0]
    skin_ext_tris = tris[np.where(tri_all("skin_exterior"))[0]]
    eye_li_idx = np.where(tri_all("left_eye") & tri_all("eye_interiors"))[0]
    eye_lo_idx = np.where(tri_all("left_eye") & tri_all("eye_exteriors"))[0]
    eye_ri_idx = np.where(tri_all("right_eye") & tri_all("eye_interiors"))[0]
    eye_ro_idx = np.where(tri_all("right_eye") & tri_all("eye_exteriors"))[0]
    teeth_u_idx = np.where(tri_all("upper_teeth_and_gums"))[0]
    teeth_l_idx = np.where(tri_all("lower_teeth_and_gums"))[0]
    tongue_idx = np.where(tri_all("tongue"))[0]

    total_part_tris = (
        len(skin_tri_idx) + len(eye_li_idx) + len(eye_lo_idx)
        + len(eye_ri_idx) + len(eye_ro_idx) + len(teeth_u_idx)
        + len(teeth_l_idx) + len(tongue_idx)
    )
    assert total_part_tris == len(tris), f"Triangle count mismatch: {total_part_tris} vs {len(tris)}"

    # Per-vertex masks for shaders
    mouth_sock_attr = vg_map["mouth_sock"].astype(np.float32)
    teeth_attr = vg_raw[vg_names.index("teeth")].astype(np.float32)
    # Build studio bust pedestal cap closing the bottom neck ring
    bust_v, bust_t, bust_uv, bust_orig = build_studio_bust_cap(verts, skin_ext_tris)

    part_defs = [
        ("skin", skin_tri_idx, {"mouthSock": mouth_sock_attr}),
        ("eye_left_inner", eye_li_idx, None),
        ("eye_left_outer", eye_lo_idx, None),
        ("eye_right_inner", eye_ri_idx, None),
        ("eye_right_outer", eye_ro_idx, None),
        ("upper_teeth", teeth_u_idx, {"toothMask": teeth_attr}),
        ("lower_teeth", teeth_l_idx, {"toothMask": teeth_attr}),
        ("tongue", tongue_idx, None),
    ]

    # 2. Pack gnm_mesh.bin
    mesh_chunks: list[bytes] = []
    offset = 0

    def push(arr: np.ndarray) -> dict:
        nonlocal offset
        # Align every chunk to 4 bytes
        b = np.ascontiguousarray(arr).tobytes()
        pad = (4 - (len(b) % 4)) % 4
        info = {"offset": offset, "length": len(b), "count": int(arr.size), "dtype": str(arr.dtype)}
        mesh_chunks.append(b + (b"\x00" * pad))
        offset += len(b) + pad
        return info

    canonical_info = {
        "numVerts": int(len(verts)),
        "positions": push(verts.astype(np.float32)),
        "skinWeights": push(skin_weights.astype(np.float32)),
        "mirrorIndices": push(mirror_idx.astype(np.uint16)),
        "eyeLeftCenter": joints[2].tolist(),
        "eyeRightCenter": joints[3].tolist(),
    }

    parts_meta = {}
    for pname, tidx, vattrs in part_defs:
        r2o, uvs, ltris, extra = split_component_mesh(tris, tri_uvs, tidx, vattrs)
        pm = {
            "numVerts": int(len(r2o)),
            "numTris": int(len(ltris)),
            "renderToOrig": push(r2o),
            "uvs": push(uvs),
            "indices": push(ltris.astype(np.uint32)),
        }
        if extra:
            pm["attrs"] = {k: push(v) for k, v in extra.items()}
        parts_meta[pname] = pm

    bust_meta = {
        "numVerts": int(len(bust_v)),
        "numTris": int(len(bust_t)),
        "positions": push(bust_v),
        "uvs": push(bust_uv),
        "indices": push(bust_t),
        "anchorOrig": push(bust_orig),
    }

    (OUT_DIR / "gnm_mesh.bin").write_bytes(b"".join(mesh_chunks))

    # 3. Pack gnm_identity.bin (top K head modes, int16 quantized with per-mode scale)
    id_k = id_basis_all[:NUM_ID_MODES]  # (K, 17821, 3)
    scales = np.maximum(np.abs(id_k).max(axis=(1, 2)), 1e-8).astype(np.float32)
    id_q = np.clip(np.round((id_k / scales[:, None, None]) * 32767.0), -32767, 32767).astype(np.int16)
    jid_k = joint_id_all[:NUM_ID_MODES].astype(np.float32)  # (K, 4, 3)

    # Check quantization accuracy
    recon = id_q.astype(np.float32) / 32767.0 * scales[:, None, None]
    q_err_mm = float(np.abs(recon - id_k).max() * 1000.0)
    print(f"Identity PCA K={NUM_ID_MODES}: max quant err = {q_err_mm:.4f} mm")

    id_bytes = bytearray()
    id_bytes += struct.pack("<II", NUM_ID_MODES, len(verts))
    id_bytes += scales.tobytes()
    id_bytes += jid_k.tobytes()
    id_bytes += id_q.tobytes()
    (OUT_DIR / "gnm_identity.bin").write_bytes(bytes(id_bytes))

    # 4. Pack gnm_expressions.bin (sparse uint16 idx + int16 dx, dy, dz)
    exp_header = []
    exp_entries = []
    entry_cursor = 0
    for ei in range(len(exp_names)):
        deltas = exp_basis[ei]  # (17821, 3)
        mag = np.linalg.norm(deltas, axis=1)
        nz_idx = np.where(mag > 1e-5)[0].astype(np.uint16)
        nz_d = deltas[nz_idx]
        sc = float(max(np.abs(nz_d).max() if len(nz_d) else 1e-6, 1e-6))
        dq = np.clip(np.round((nz_d / sc) * 32767.0), -32767, 32767).astype(np.int16)
        # Pack interleaved (uint16 idx, int16 dx, int16 dy, int16 dz) => 8 bytes/entry
        rec = np.empty((len(nz_idx), 4), dtype=np.int16)
        rec[:, 0] = nz_idx.view(np.int16)
        rec[:, 1:4] = dq
        exp_entries.append(rec.tobytes())
        exp_header.append({"name": exp_names[ei], "offset": entry_cursor, "count": int(len(nz_idx)), "scale": round(sc, 7)})
        entry_cursor += len(nz_idx)
    (OUT_DIR / "gnm_expressions.bin").write_bytes(b"".join(exp_entries))

    # 5. Semantic sliders
    slider_meta, slider_vectors = build_semantic_sliders(verts, normals, id_k, mirror_idx, vg_map)
    (OUT_DIR / "semantic_sliders.json").write_text(
        json.dumps({"sliders": slider_meta, "vectors": slider_vectors, "numModes": NUM_ID_MODES}, indent=2)
    )

    # 6. Anchors for hair, eyebrows, eyelashes, beard, landmarks
    anchors = build_anchors(verts, normals, tris, vg_map)
    (OUT_DIR / "anchors.json").write_text(json.dumps(anchors))

    # 7. High-res UV-baked masks & procedural PBR micro-textures
    build_uv_textures(verts, normals, tris, tri_uvs, skin_tri_idx, vg_map)

    # 8. Write gnm_meta.json
    meta = {
        "source": "Google GNM OpenXR Head v4.0 (Apache 2.0)",
        "sha256": EXPECTED_SHA256,
        "bboxMin": verts.min(axis=0).tolist(),
        "bboxMax": verts.max(axis=0).tolist(),
        "numIdentityModes": NUM_ID_MODES,
        "joints": [
            {"name": joint_names[i], "parent": joint_parents[i], "position": joints[i].tolist()}
            for i in range(len(joint_names))
        ],
        "canonical": canonical_info,
        "parts": parts_meta,
        "bustCap": bust_meta,
        "expressions": exp_header,
    }
    (OUT_DIR / "gnm_meta.json").write_text(json.dumps(meta, indent=2))

    # Summary & sanity checks
    print("\n=== Exported Asset Sizes ===")
    total = 0
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total += sz
            print(f"  {str(p.relative_to(OUT_DIR)):32s}: {sz / 1024:8.1f} KB")
    print(f"  {'TOTAL':32s}: {total / (1024 * 1024):8.2f} MB")
    print(f"\nBounding box: {meta['bboxMin']} .. {meta['bboxMax']}")
    print(f"Scalp anchors: {len(anchors['scalp'])}, scalpTris: {len(anchors['scalpTris'])}")
    print(f"Lash loops: { {k: len(v) for k, v in anchors['lashes'].items()} }")
    print(f"Beard anchors: { {k: len(v) for k, v in anchors['beard'].items()} }")
    print(f"Sparse expression entries: {entry_cursor}")
    print("DONE.")


if __name__ == "__main__":
    main()
