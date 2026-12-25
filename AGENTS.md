# AGENTS.md — Avatar Studio

Photorealistic parametric 3D avatar bust studio in the browser (`https://h0bb3.github.io/avatar-studio/`), with natural semantic sliders, PBR skin/eyes/teeth/tongue, anchored hair/eyebrows/eyelashes/beard, custom expressions, autonomous life & lip-sync (including bilabial `p/b/m` closure), multi-photo fitting, and MCP control.

## Milestones

- **M1 (COMPLETE — Opus M1.5 PASS):** Parametric Google GNM OpenXR Head v4 bust, seamless studio shoulders, 25 symmetric semantic sliders, PBR skin/eye/mouth shaders, anchored hair/brow/lash/beard cards, expression editor + 68 OpenXR blendshapes, autonomous blinking/saccades/breathing + text/audio/mic lip-sync (sv+en numbers, `p/b/m` closure), PNG snapshot & 68-morph GLB export, live GitHub Pages deploy.
- **M2 (COMPLETE — Verified):** Browser-first multi-photo fitting (1–10 photos, 30 canonical + 10 extended GNM landmarks, offline YCbCr/HSV skin/feature detector + explicit override, alternating damped Gauss-Newton/LM 25-slider + weak-perspective pose fitter, calibrated appearance sampling, 1st-order `a + b·N` delighted 1024×1024 sRGB UV albedo projection + linear RGB GLB baking). All uploaded photos stay strictly in browser memory.
- **M3 (COMPLETE — Verified):** Hardened MCP server & `vibedit.app/AvatarStudio` browser-tab WebSocket relay modeled after BoardLab (`src/api/{schema,bridge,runner}.js`, `bridge/{tab-relay.cjs,server.js}`), exposing 14 Studio tools + `avatar_status` over Streamable HTTP MCP with zero `fs`/`child_process` inside the relay.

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
│   ├── photo/                # M2: offline detector, landmark map, fitter, UV projector
│   │   ├── landmarkMap.js
│   │   ├── faceDetector.js
│   │   ├── photoFitter.js
│   │   └── albedoProjector.js
│   ├── api/                  # M3: MCP tool schema, WS tab bridge, 14-tool runner
│   │   ├── schema.js
│   │   ├── bridge.js
│   │   └── runner.js
│   └── ui/                   # 6-tab inspector UI (Identity, Appearance, Hair, Expr, Photo, Studio)
├── bridge/                   # M3: Streamable HTTP MCP <-> WS tab relay (BoardLab pattern)
│   ├── package.json
│   ├── tab-relay.cjs         # Hardened CJS relay (zero fs/child_process)
│   ├── server.js             # Standalone ESM server (PORT=8791, /AvatarStudio)
│   └── test/relay.test.js    # 7-test MCP SDK + WS security/payload suite
└── tools/
    ├── verify.mjs            # M1 headless Chromium WebGL2 verifier (20 assertions)
    └── verify-m2-m3.mjs      # M2+M3 synthetic 5-view + real MCP SDK end-to-end verifier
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
  - **M1.1 Hair/Beard Pass:** Upgraded `hair_strand_atlas.png` and added two-pass rendering (`cutout` core + `soft` alpha-blended wispy overlay) for hair cards. Deployed live via `gh-pages` branch (`https://h0bb3.github.io/avatar-studio/`).
  - **M1.2 Fixes (All 15 Opus M1.1 Review Findings Addressed, Verified 2026-12-25):**
    - **License & Attribution:** Added `LICENSE` (Apache 2.0 from `google/GNM`) and `NOTICE` (Google GNM attribution + modifications + MIT notice for Salvador Medina 2022 tongue animation).
    - **Hair & Grooming (`src/rig/hairSystem.js`, `scripts/build_gnm_assets.py`):**
      - Fixed `highBun` explosion by replacing `.transformDirection()` with `.applyQuaternion()` (preserving meter lengths around `BUN_CENTER`).
      - Fitted collision ellipsoid directly to the GNM scalp mesh (`HEAD_CENTER = (0, 0.3194, 0.0256)`, `r = (0.0838, 0.0932, 0.1019)`) with dynamic `effMinPad` expansion for identity-deformed skulls.
      - Removed `scalpShell`; `bald` and `buzz` emit zero 3D hair ribbons (pure-shader Buzz Cut via `hairline_mask.png` G channel with `fwidth`-antialiased follicles).
      - Extracted `generate_hair_atlas()` producing crisp separated fibers (strips 0–1: 78/70 strands at ~52–55% body coverage; strips 2–3: airy 54/44 fibers at ~25–35% for beard tufts) with 70% of roots starting at `hy = 0.0` (zero flat horizontal root gap!). Removed shader `rootSoft` erasure and added part-line root interleaving (`distToPart < 0.026`).
      - Switched beard (`none`/`stubble` emit 0 cards) to soft alpha-blended multi-fiber tufts sampling airy strips 2–3 (`2.2–3.6 mm`, cheek feathering, uniform `anchors.beardTris` sampling). Eyebrows upgraded to `155` fine curved strokes/side; eyelashes `36` upper + `20` lower/eye.
    - **Shaders (`src/render/skinShader.js`, `eyeShader.js`, `mouthShader.js`, `scene.js`):**
      - All spatial masks/wrinkles/freckles/makeup/mouth-depth read rest-pose `aRestPos` -> `vSkinRestPos` so expressions never swim through textures.
      - Added `hairline_mask.png` (R=scalp root shadow, G=buzz density, B=beard base, A=dark nostril cavity), darker matte scalp under-shadow (`roughnessFactor -> 0.92`), targeted `uBeardMaskWeights` Vector4, neck-gated vascularity (`y > 0.205`), reduced skin waxiness, and softened `wRest` crow's-feet wrinkles.
      - Specular-only glass cornea dome (`CustomBlending`, Schlick Fresnel catchlights) + jet-black pupil; non-metallic molars (`frontVis` specular gate) + `fwidth`-antialiased tongue papillae; softer key shadow radius (`5.0`).
    - **Lip-Sync & Gaze (`src/anim/lipsync.js`, `performance.js`, `blendshapeMap.js`, `gnmModel.js`, `main.js`):**
      - Fixed `p/b/m` bilabial closure (`jaw_drop` `0.08–0.12`, `lips_toward = clamp(jaw * 1.05 + 0.08, 0, 0.36)`, `lip_pressor_l/r 0.36–0.46`) in both text and audio paths, attenuating all lower-face speech keys during active lip-sync.
      - Added `expandNumbersToWords()` (`"2026"` -> `1.636 s`, 18 segments) and stopped premature `speechSynthesis.cancel()`, waiting for `onend`/`onerror` with `onboundary` resync.
      - Unified gaze convention (`gaze.x > 0` = avatar left `+X`, `gaze.y > 0` = up `+Y`, pitch `-y * 0.34`, yaw `+x * 0.48`, VOR `-headYaw * 0.52`) + `getEyeForwardVectors()`.
    - **GLB Export & Framing (`src/rig/gnmModel.js`, `src/render/camera.js`, `src/ui/controls.js`):**
      - Rewrote `exportGLB()` to skip `userData.exportSkip` soft overlays, attach all 68 OpenXR relative morph targets, and bake per-avatar sRGB `CanvasTexture`s (`skin` 1024×1024, `eyes` 512×512, tinted `hairAtlas`).
      - Portrait horizontal FOV distance clamp keeps `390px` eyes/mouth/face framing uncropped with zero overflow.
      - `beardStyle` `'stubble'`/`'none'` updates `state.appearance.stubble` and the UI slider cleanly.
    - **Verification (`tools/verify.mjs`):** **16/16 assertions PASS**, 0 console/page/network/runtime errors, 13 diagnostic PNGs (`tmp/verify/`), `verts: 45227`, `tris: 59810`, GLB verified on `nordicStudio` (17.15 MB, 68 morphs, luma `185.97`) and `afroTexturedStudio` (17.18 MB, 68 morphs, luma `69`).
  - **M1.3 Fixes (Opus M1.2 Blockers A–E + Partial Items + Verifier Gaps, Verified 2026-12-25):**
    - **Opaque Masks & GLB Bake Fix (Bug A):** `hairline_mask.png` (`R=hl_core`, `G=hl_buzz`, `B=nostril_mask`, `A=255`) and `beard_masks.png` (`R=full`, `G=mustache`, `B=goatee`, `A=255`) are now strictly opaque so 2D canvas `readImagePixels()` in `exportGLB()` never premultiplies RGB to zero. Verified by new `glb_buzz_differs_from_bald` assertion (`296,941` pixels >8/255, max diff `142`).
    - **Nostril Interior Roof (Bug E):** Removed `* skin_ext` on `nostril_mask` (interior roof vertices are outside `skin_exterior`, like `mouth_sock`), lighting roof vertices to `B=247..254` while `noseTip` stays `0`, zeroing specular/clearcoat/SSS inside `hMask.b`.
    - **Smooth Brows (Bug D):** Deduplicated monotonic 11-point brow arcs in `anchors.json` + 4 iterations of endpoint-preserving interior Laplacian smoothing in `updateBrows()`, softened inner hair angle (`0.38 -> -0.22`).
    - **Poisson-Disc Hair & Hairline Baby-Hair Row (Bug B):** Removed square `sb_buzz` block; added grid-hashed `sampleTriPoolPoisson()` for uniform crown/side/back coverage (`950–1140` two-tier layered strands: 45% inner `10–13 mm` volume seal + 55% outer `6–9 mm` clumped detail + `160–175` dedicated hairline baby-hair row); closed nape split on parted styles (`backNoPart`). Pure 3D `vSkinRestPos` `follicle3D()` Buzz Cut & stubble fields (zero UV stretch/noise).
    - **Tapered Jaw-Hugging Beard (Bug C):** Excluded `ears` group and tightened back jaw Z cutoff (`ear-overlap=0`); Poisson-disc `beardTris` (`550–2000`), `uRootFade = 0.16` + root-and-tip width taper (no flat tops), finer `1.1–1.9 mm` wisps on airy strips 2–3, tangential mandible projection.
    - **Animation, Gaze, Eyes, Mouth & Licensing (#2–#4, #12–#13, #15):** Smooth ~100 ms `speechAttenBlend` ramp; unified eyelid morph follow (`eyes_look_*` driven from final gaze, verified `0.578`/`0.612`); Swedish+English `expandNumbersToWords(text, lang)`; matte iris stroma (`roughness 0.68`) + caruncle + tear line; softer tongue specular & key `shadow.radius = 7.0`; `LICENSE` & `NOTICE` copied into `public/` for live `HTTP 200`.
    - **Verification (`tools/verify.mjs`):** **18/18 assertions PASS**, 0 errors, `verts: 66395`, `tris: 78626`, 17 PNGs including true `desktop-profile.png` (`profileL`), `desktop-back.png` (`back`), `desktop-hair-angles.png` (5 styles × profile/back), `desktop-gaze-updown.png`, and `glb_buzz_differs_from_bald`.
  - **M1.4 Fixes (Opus M1.3 Final 5 Blockers + 3 Small Bugs, Verified 2026-12-25):**
    - **Whole Nostril Cavity (`scripts/build_gnm_assets.py`):** Switched `nostril_mask` to exact GNM interior nose vertex group (`skin & ~skin_ext & ~mouth_sock`, 152 verts) + 0.45 1-ring transition (`septum_wall` `B=203..254`, `nose_int` `min=154 mean=241.3`, `noseTip=0`).
    - **Smooth Continuous Beard Rear Edge & Dense Jaw Flow:** Replaced discontinuous `0.044/0.024` step at `y=0.215` with continuous `0.024 + 0.022 * smoothstep(0.195, 0.250, y)` in both `beard_masks.png` and `beard_pool`; boosted counts (`shortBoxed: 2200`, `fullBeard: 2800`), added mandible rearward tangent flow, and strengthened card-beard follicle bed.
    - **Continuous Skull-to-Neck Collider, Crown Whorl Seal & Tapered Hairline (`src/rig/hairSystem.js`):** Extended nape `scalpTris` (`3522 -> 4128`); replaced `y < 0.21` neck cylinder cliff with smooth capsule starting at `y < 0.30` and faded radial hug above occiput (`hugFade`), eliminating the `classicBob`/`mediumWavy` nape break. Added crown whorl seal cluster (`140` on `shortTextured`, `80` on `sweptBack`/`sidePart`), sharper root/tip taper (`0.38` root on hairline/sweptBack/sidePart/highBun), reduced rim wash (`0.14`), and darker scalp root shadow (`rootCol = mix(baseCol*0.08, effHairCol*0.34, 0.92)`).
    - **Small Bugs:** Rotated dual-octave `FOLLICLE_ROT` + `0.72` jitter kills Buzz Cut square grid pattern; up-gaze raises `upper_lid_raiser_l/r` (`+0.3825` at `y=+0.85`); Swedish comma decimals & spaced thousands expand cleanly (`"Hej 3,14 och 1 000"` -> `"Hej tre komma ett fyra och tusen"`).
    - **Verification (`tools/verify.mjs`):** **20/20 assertions PASS**, 0 errors, `verts: 71687`, `tris: 83330`, `short_textured_crown_coverage: 0/3041 (0.0%)`, `swedish_number_expansion: PASS`, `classicBob` & `mediumWavy` added to `desktop-hair-angles.png` (14 tiles).
  - **M1.5 Final Polish (Opus M1.4 Item 2 — `shortTextured` Crown Whorl & Temple Fringe, Verified 2026-12-25):**
    - **Opaque Hair-Matched Matte Scalp Underlay (`src/render/skinShader.js`, `src/main.js`):** Set `uHairlineTint = 1.0` for all card styles with opaque follicle-textured `rootCol = effHairCol * 0.26 * uNoise`, zeroing `clearcoat`, `sheenColor`, `sssScale`, and suppressing 90% specular on hair-covered scalp (`scalpUnder`). Added `setDebugScalpMagenta(enabled)` debug hook.
    - **Coherent Crown Sweep & Non-Grey Temples (`src/rig/hairSystem.js`):** Replaced diverging radial `shortTextured` crown flow with coherent forward-and-down sweep + 200 whorl cards overlapping backward (`-0.006 * flowDir`) to close the star-shaped gap; warmed hair specular toward `albedo` (68%), gated vertical temple specular (`crownSpecGate`), lowered `rimLight` (`0.08`) and `hairMatSoft` (`0.58`).
    - **Verification (`tools/verify.mjs`):** **20/20 assertions PASS**, 0 errors, `verts: 73955`, `tris: 85346`, native-res magenta-scalp crown audit (`bust`: `2.02%`, luma `40.45`; `profileL`: `4.87%`, luma `29.72`; `back`: `3.19%`, luma `15.02` — all dark matte roots, zero tan scalp), 3×3 `desktop-beards-grid.png` with profile row.
  - **M1.5 Opus Verdict:** **PASS** (no blockers). Two minor non-blocking underlay side effects logged by Opus M1.5 were immediately fixed inside M2's `skinShader.js` (`v7`): follicle-noised breakup along the hairline fade (`smoothstep(0.18, 0.74, noisyRoot)`) and softened/lighter `rootCol` (`mix(0.26, 0.44, earRearColW)`, `earRearFade 0.78`) behind the ear in profile.

## M2 Photo-to-Avatar Facts (Verified 2026-12-25)

- **Canonical Landmark Set (`src/photo/landmarkMap.js`):** 30 bilaterally symmetric canonical GNM landmarks (`maxErrorMm = 0.1960 mm`) + 10 extended ear/jaw/lip/temple landmarks (`ALL_LANDMARKS = 40`, `maxErrorMm = 0.2397 mm`).
- **Offline Browser Detector (`src/photo/faceDetector.js`):** Zero external models or CDN downloads. Supports explicit `landmarks2D` passthrough for deterministic/future overrides, plus offline YCbCr/HSV skin-mask + connected-region bbox + luminance/edge/Cr-Cb landmark estimation.
- **Multi-View Optimizer (`src/photo/photoFitter.js`):** Alternating damped Gauss-Newton / Levenberg-Marquardt solver over per-photo weak-perspective pose (`scale`, `yaw`, `pitch`, `roll`, `tx`, `ty`) and the 25 symmetric GNM semantic identity sliders (Huber loss + L2 prior), plus white-balanced appearance sampling (`skinTone`, `skinUndertone`, `eyeColor`, `lipColor`, `hairColor`).
  - **Camera Guidance:** Because the fitter and UV projector share a weak-perspective camera model, telephoto portrait photos (**85 mm+**, `~1 m+` distance) minimize foreshortening vs wide/close selfies (50 mm at 0.53 m showed ~16% nose foreshortening).
- **Delighted UV Albedo Projector (`src/photo/albedoProjector.js`):** Software z-buffer visibility culling, `pow(max(0, dot(N, V)), 3)` weighting, 1st-order `a + b·N` linear least-squares delighting + cross-view exposure harmonization, feathered anatomical UV alpha mask (excluding mouth interior, nostrils, hairline/scalp, rear ears, lower neck, back of head), 3px RGB gutter dilation, `SRGBColorSpace` `1024×1024` `CanvasTexture`.
- **Shader & GLB Integration (`skinShader.js` v7, `gnmModel.js`):** `uPhotoAlbedo` + `uPhotoAlbedoStrength` blend over `baseCol` masked out of `mouthSock`/`scalpUnder`/nostrils. `exportGLB()` composites active photo albedo in linear RGB onto the baked opaque (`A=255`) skin texture.
- **Privacy Guarantee:** All uploaded photos and projected textures live strictly in browser memory — never persisted to `localStorage`, never sent to any backend server, and never committed to git. Verification uses exclusively synthetic GNM renders.
- **UI:** 6th inspector tab **Photo** (3–10 photo upload dropzone/thumbnails, Fit Avatar, Albedo Blend slider, Clear Photo/Albedo, fit error/coverage/views/landmarks readout) + **Back** camera pill (`Bust | Face | Eyes | Mouth | 3/4 | Profile | Back`), zero overflow at `390px`.

## M3 MCP Relay & Browser Bridge Facts (Verified 2026-12-25)

- **Architecture (BoardLab Pattern):**
  - `src/api/schema.js`: 14 MCP tools (`get_state`, `list_presets`, `apply_preset`, `set_identity`, `set_appearance`, `set_hair`, `set_expressions`, `speak_text`, `upload_photos`, `fit_avatar_from_photos`, `set_photo_albedo_strength`, `set_studio`, `render_image`, `export_glb`).
  - `src/api/bridge.js`: Browser WebSocket client connecting to `wss://vibedit.app/AvatarStudio/ws` (localhost auto-detect + `?bridge=` localhost-only override), 144-bit random room code (24 base64url chars), **never persisted to storage on shared origins (`*.github.io`)**, `toContent()` converts PNG data URLs to MCP `{ type: 'image', data, mimeType: 'image/png' }`.
  - `src/api/runner.js`: Executes all 14 tools against the live studio controller (normalizes hex skin tones, radians/degrees, offscreen-resized `render_image`, GLB metadata + base64).
  - `bridge/tab-relay.cjs`: Hardened CommonJS relay mountable at `/AvatarStudio` (`status` tool: `avatar_status`), **zero `fs` / `child_process` usage**, strict Origin allowlist (`https://avatar-studio.vibedit.app`, `https://h0bb3.github.io`, plus localhost only when `allowLocal: true`), 32 MB message/body limits (supports multi-photo uploads & GLB exports), request timeouts, aborted-HTTP cleanup.
  - `bridge/server.js`: Standalone ESM host (`PORT=8791`, `ALLOW_LOCAL=1`, `SERVE_STATIC=1`, `/healthz`, `/AvatarStudio/health`, `WS /AvatarStudio/ws`, `POST /AvatarStudio/mcp/:code`).
- **UI:** **Connect AI (MCP)** card inside the **Studio** tab (Connect/Disconnect, read-only URL, Copy, New URL rotate, live status dot & last tool readout) + teal `• MCP` HUD badge when connected.
- **Verification Results (2026-12-25):**
  - `npm --prefix bridge test`: **7/7 PASS** (`node:test`, real `ws` + MCP SDK `Client`/`StreamableHTTPClientTransport`, 4 MB round-trip, Origin rejection, 404/400/405 checks, timeout handling).
  - `node tools/verify.mjs`: **20/20 PASS**, 0 console/page/network/runtime errors, `mobile_390_no_overflow: 390===390`, improved `short_textured_crown_coverage` (`bust`: `1.87%` / luma `37.66`, `profileL`: `4.72%` / luma `28.28`, `back`: `3.19%` / luma `15.02`).
  - `node tools/verify-m2-m3.mjs`: **PASS** — 15 advertised MCP tools (`avatar_status` + 14 studio), `get_state` (`73955` verts), `render_image` (`415 KB` PNG), `export_glb` (68 morphs), synthetic 5-view orthographic held-out GNM fit (`normalizedError = 0.006948`, 3D landmark RMS `2.676 mm` vs neutral `5.656 mm` = **`-52.7%`**, `pearson = 0.5673`, `albedoCoverage = 98.5%`, `hasProjectedPhotoSkin = true`, `GLB` differs from neutral, 0 console/page errors).

## Hard Rules

- **Privacy (ABSOLUTE):** Tobias's voice, photos, personal meshes, and secret avatar links MUST NEVER enter this public repo, `public/assets/`, logs, or screenshots. Photo fitting tests use only open, licensed test faces.
- **Publishing (`m100`):** This is Tobias's own project (`h0bb3/avatar-studio`). Agents push directly to `main` and deploy GitHub Pages without asking user approval.
- **Review (`m150`):** Visible changes are reviewed by a separate agent using a strong model from another family (Opus for Gemini builds) on desktop and 390px screenshots before closing a milestone. **Workflow rule:** Do NOT attach `task: "t1141"` when starting reviewer agents; reviewers report back solely via `message_agent` (never `task_done`), and the owner agent reports task progress/completion on `t1141`.
- **Machine Safety (`mira-ai`, `m121`, `m131`):** No `sudo`. Never touch `llama-server` or `fredde`'s processes. Wrap heavy Python jobs with `systemd-run --user --scope -p MemoryMax=40G`.
- **GitHub CLI:** Use `~/.local/bin/gh-h0bb3` for `h0bb3` operations (see `/home/hobbe/jobb/README-github.md`). Never print or log tokens.
- **Simplicity (`m167`):** Build the cleanest solution that meets the stated goals without invented restrictions or legacy scaffolding.
- **Visual Quality (`m138`):** Tobias judges visual/3D quality himself — always include live links and screenshots; AI review is supporting evidence.
