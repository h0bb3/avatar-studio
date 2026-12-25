# AGENTS.md — Avatar Studio

Photorealistic parametric 3D avatar bust studio in the browser (`https://h0bb3.github.io/avatar-studio/`), with natural semantic sliders, PBR skin/eyes/teeth/tongue, anchored hair/eyebrows/eyelashes/beard, custom expressions, autonomous life & lip-sync (including bilabial `p/b/m` closure), multi-photo fitting, and MCP control.

## Milestones

- **M1 (Current):** Parametric Google GNM OpenXR Head v4 bust, seamless studio shoulders, 25+ symmetric semantic sliders, PBR skin/eye/mouth shaders, anchored hair/brow/lash/beard cards, expression editor + 68 OpenXR blendshapes, autonomous blinking/saccades/breathing + text/audio/mic lip-sync, PNG snapshot & GLB export, live GitHub Pages deploy, Opus review (`m150`).
- **M2 (Planned):** Multi-photo fitting (3–10 photos) with open landmarking + photometric optimization (using Apache-2.0 GNM Head Prediction / MediaPipe + ROCm backend on `mira-ai` if needed) + delighted projected albedo blending.
- **M3 (Planned):** CoreCAD/Vesper-style MCP server & `vibedit.app` Connect relay so an AI agent can tune sliders, upload photos, run fitting, build expressions, render screenshots, and export GLB.

## Open Parametric Head Model License Audit

| Model / Source | License | Commercial Use | Decision & Rationale |
| --- | --- | --- | --- |
| **Google GNM Head v4** (`google/GNM`, HF `google/gnm-v4`, `gnm_openxr_head.npz`) | **Apache 2.0** | Yes | **CHOSEN PRIMARY.** 17,821 verts covering facial skin, cranial/neck surface, eyeballs (inner + outer cornea), upper/lower teeth & gums, and tongue. 253 linear identity PCA modes, 68 OpenXR blendshapes, 4-joint LBS rig (`neck`, `head`, `eye_l`, `eye_r`), UDIM UVs, `mirror_indices`, plus Apache-2.0 GNM Head Prediction fitting stack for M2. |
| **USC-ICT ICT-FaceKit** (`USC-ICT/ICT-FaceKit`) | **MIT** | Yes | Secondary reference only. 26,719 verts, 100 identity PCA modes, 53 ARKit blendshapes, Unreal-style eye occlusion/lacrimal/lash topology. |
| **MakeHuman / MPFB2 Assets** | **CC0 1.0** (assets only; plugin code is GPLv3) | Yes (assets) | Not primary. Lower face vertex density (~3k face verts); GPLv3 plugin code excluded. |
| **FLAME** (MPI) / **BFM** (Basel Face Model) | Non-commercial / research only | **No** | **REJECTED.** License forbids open commercial/product deployment. |
| **MetaHuman** (Epic Games) | Unreal Engine EULA | Engine-bound | Quality benchmark only — no assets copied. |

## Architecture & Directory Map

```text
avatar-studio/
├── AGENTS.md                 # Project decisions, licenses, and environment rules
├── index.html                # Studio shell (responsive desktop + 390px mobile)
├── style.css                 # Dark studio UI styling (MetaHuman / CoreCAD style)
├── vite.config.js            # Vite config (base: './' for GitHub Pages)
├── scripts/
│   └── build_gnm_assets.py   # Converts raw GNM v4 .npz -> compact browser assets
├── public/
│   └── assets/               # Generated web assets (GNM meshes, PCA, blendshapes, masks)
│       ├── gnm_meta.json
│       ├── gnm_mesh.bin
│       ├── gnm_identity.bin
│       ├── gnm_expressions.bin
│       ├── semantic_sliders.json
│       ├── anchors.json
│       └── textures/         # UV-baked skin/wrinkle/beard masks, pore normal, hair atlas
├── src/
│   ├── main.js               # Entry point & window.__avatarStudio API handle
│   ├── render/               # Three.js studio scene, lights, camera, PBR shaders
│   │   ├── scene.js
│   │   ├── skinShader.js
│   │   ├── eyeShader.js
│   │   ├── mouthShader.js
│   │   └── camera.js
│   ├── rig/                  # GNM runtime evaluator, LBS, anchored hair/beard, presets
│   │   ├── gnmModel.js
│   │   ├── hairSystem.js
│   │   └── presets.js
│   ├── anim/                 # Expression map, live performance, lip-sync, store
│   │   ├── blendshapeMap.js
│   │   ├── performance.js
│   │   ├── lipsync.js
│   │   └── expressionStore.js
│   └── ui/                   # Tabbed inspector UI, slider builders, HUD
└── tools/
    └── verify.mjs            # Headless Chromium WebGL2 screenshot & error verifier
```

## Runtime & Asset Design

- **Quantized Identity PCA:** Top `K` modes stored as `int16` with per-mode float scale + full `float32` `joint_identity_basis` so eye/neck pivots follow identity sliders accurately.
- **Sparse OpenXR Blendshapes:** Each of the 68 expressions stores only deltas `|d| > 1e-5 m` as `(uint16 origIdx, int16 dx, int16 dy, int16 dz)` with per-shape scale for fast download and sub-ms CPU evaluation.
- **UV Seam Split:** Render mesh splits per-corner UVs and anatomical part boundaries while keeping `renderToOrig` mapping to the 17,821 canonical GNM vertices.
- **Seamless Studio Bust:** Neck boundary ring is extended into sculpted collarbones/upper shoulders with dark studio drapery/pedestal finish, keeping the bust complete from all orbit angles.
- **Symmetric Semantic Sliders:** Derived via ridge regression in PCA space using GNM `mirror_indices` to enforce bilateral symmetry and locality, bounded in Mahalanobis norm so `[-1, +1]` stays anatomically natural.
- **Anchored Grooming:** Scalp hair, eyebrows, eyelashes, and beard/mustache cards bind via triangle barycentric coordinates on the canonical GNM mesh, deforming seamlessly across identity sliders and expressions.

## M1 Build & Verification Facts (Verified 2026-12-25)

- **Source Model:** `google/gnm-v4` `v4_0/gnm_openxr_head.npz` (Apache 2.0, SHA-256 `92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229`).
- **Generated Web Assets (`public/assets/`):** **11.14 MB raw** (~5 MB gzipped over HTTP/2):
  - `gnm_identity.bin`: top `K = 64` int16-quantized head PCA modes (98.24% variance, 0.0001 mm max quant error) + float32 `joint_identity_basis`.
  - `gnm_expressions.bin`: 68 sparse OpenXR blendshapes (`129,696` non-zero entries, 1,013 KB).
  - `gnm_mesh.bin`: UV-seam-split render buffers (`skin`, `eye_left/right_inner/outer`, `upper_teeth`, `lower_teeth`, `tongue`) + sculpted lower bust pedestal cap (1,197 KB).
  - `semantic_sliders.json`: 25 bilaterally symmetric, ridge-regressed semantic directions (verified locality e.g. `noseWidth 4.20 mm` target vs `0.39 mm` other, `jawWidth 6.00 mm` vs `0.93 mm`, `earSize 4.80 mm` vs `0.30 mm`).
  - `anchors.json`: 360 scalp anchors, 3,659 scalp tris, eyebrow ridge loops, 20/24 L&R eyelid lash loops, beard/mustache/goatee anchors, 12 canonical landmarks.
  - `textures/`: UV-baked `skin_masks.png`, `wrinkle_masks.png`, `beard_masks.png`, seamless `pore_normal.png`, `hair_strand_atlas.png`, `hair_strand_normal.png`, `eye_iris.png`.
- **Key M1 Shader & Rig Decisions:**
  - `int16` PCA & sparse expression deltas MUST divide by `32767` in `src/rig/gnmModel.js`.
  - Dynamic wrinkles are evaluated analytically per-fragment in `src/render/skinShader.js` (`evalSmoothWrinkles`) rather than differentiating coarse vertex-baked triangles (`wrinkle_masks.png`), avoiding diamond faceting; resting wrinkles fade out below `wrinkles = 0.18`.
  - Hair cards use symmetric Kajiya-Kay dual-specular (`pow(sinTH, exp)`) without sign-flipping `TdotH` attenuation so parting lines never blow out one half of the head. Alpha-cutout hair/beard meshes keep `castShadow = false` to avoid blocky quad shadows on the forehead.
  - Stubble uses distance-antialiased procedural follicles in `skinShader.js` (`540/820` freq) rather than 3D shingle cards.
  - Headless Chromium verification (`node tools/verify.mjs`) runs against `dist/` with SwiftShader WebGL2 and verifies 0 console/page/network errors, non-blank renders, mobile 390px overflow (`false`), and saves 8 diagnostic PNGs to `tmp/verify/`.
  - `createHairSystem` accepts either `(textures, modelOrAnchors)` or `(modelOrAnchors, textures)` defensively.
  - **M1.1 Hair/Beard Pass:** Upgraded `hair_strand_atlas.png` to 115 ultra-fine tapered fibers per strip with soft lateral envelopes; `src/rig/hairSystem.js` now uses two-pass rendering (`cutout` core + `soft` alpha-blended wispy overlay) for hair & beard cards and soft alpha-blended eyebrows/eyelashes. Deployed live via `gh-pages` branch (`https://h0bb3.github.io/avatar-studio/`).
  - **Known visual polish items for Opus review / M1.2:** forehead hairline clipping on `Angry` / `Warm Editorial` center part (due to world-Z `frontFade` instead of head-local Z), beard card density/feathered jaw contour, and pushing hair silhouette closer to MetaHuman strand grooming.

## Hard Rules

- **Privacy (ABSOLUTE):** Tobias's voice, photos, personal meshes, and secret avatar links MUST NEVER enter this public repo, `public/assets/`, logs, or screenshots. Photo fitting tests use only open, licensed test faces.
- **Publishing (`m100`):** This is Tobias's own project (`h0bb3/avatar-studio`). Agents push directly to `main` and deploy GitHub Pages without asking user approval.
- **Review (`m150`):** Visible changes are reviewed by a separate agent using a strong model from another family (Opus for Gemini builds) on desktop and 390px screenshots before closing a milestone.
- **Machine Safety (`mira-ai`, `m121`, `m131`):** No `sudo`. Never touch `llama-server` or `fredde`'s processes. Wrap heavy Python jobs with `systemd-run --user --scope -p MemoryMax=40G`.
- **GitHub CLI:** Use `~/.local/bin/gh-h0bb3` for `h0bb3` operations (see `/home/hobbe/jobb/README-github.md`). Never print or log tokens.
- **Simplicity (`m167`):** Build the cleanest solution that meets the stated goals without invented restrictions or legacy scaffolding.
- **Visual Quality (`m138`):** Tobias judges visual/3D quality himself — always include live links and screenshots; AI review is supporting evidence.
