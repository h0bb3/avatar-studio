# AGENTS.md — Avatar Studio

Photorealistic parametric 3D avatar bust studio in the browser (`https://h0bb3.github.io/avatar-studio/`), with natural semantic sliders, PBR skin/eyes/teeth/tongue, anchored hair/eyebrows/eyelashes/beard, custom expressions, autonomous life & lip-sync (including bilabial `p/b/m` closure), multi-photo fitting, and MCP control.

## Milestones

- **M1 (COMPLETE — Opus M1.5 PASS + Sculpted Hair-Card Overhaul):** Parametric Google GNM OpenXR Head v4 bust, seamless studio shoulders, 25 symmetric semantic sliders + natural micro-asymmetry (`setAsymmetry`), PBR skin (`skinShader.js` v8: redness, under-eye shadow, moles, blemishes, age spots, birthmarks, 8 custom marks) / eye / mouth shaders, **scalp hair grown from the scalp as narrow alpha cards** (`t1249`, see «Scalp Hair» below), beards grown the same way since `t1426`, **520 orbital-ridge brow strands**, **276 zero-penetration eyelashes**, exact lip-corner mask, expression editor + 68 OpenXR blendshapes, autonomous life + lip-sync (sv+en numbers, `p/b/m` closure), PNG snapshot & GLB export (`includeMorphs` true/false), live GitHub Pages deploy.
- **Architectural decision (Tobias, `q8be511aa`, 2026-12-25):** Skin tones and lighting MUST stay strictly separated — do not bake photo lighting onto 3D skin by default. `fit_avatar_from_photos` and the Photo tab default to `applyAlbedo: false` (fitting 3D geometry and clean parametric PBR base tone only). AI agents connected over MCP (`set_identity`, `set_appearance`, `set_hair`, iterating with `render_image`) are the primary workflow for visual likeness refinement from photos. Photo-albedo projection remains an explicit opt-in, offered right after a fit (see «Photo Likeness Facts») / `{ applyAlbedo: true }`.
- **M2 (FIXED & VERIFIED — Opus `d6dafcc6` PASS, default `applyAlbedo: false`):** Self-hosted Apache-2.0 **MediaPipe Face Landmarker** (`@mediapipe/tasks-vision` v1.5.0 + `face_landmarker.task` in `public/assets/mediapipe/`, zero CDN) with overlapping portrait crop-retry fallback for half-body photos, blendshape smile/jawOpen expression detection (down-weighting affected landmarks + warning + smooth elliptical mouth-feather exclusion on albedo, zero painted teeth), calibrated 38 symmetric GNM landmarks (`maxErrorMm = 0.239 mm`), adaptive pinhole perspective `invD`, tuned regularization (`lambdaPrior = 4.0e-4`), quality gate (rejects blank/outlier/saturated fits; warns on `normalizedError > 0.025`, smile/open mouth, or high slider displacement `sliderRms > 0.30 || maxAbsSlider >= 0.75`), **frequency-separated UV reflectance equalization** (`64×64` weighted blur low-frequency removal anchored to `skinShader.js` `SKIN_STOPS` + undertone, `lowFreqBlend = 0.88` single-view / `0.62` multi-view) + adaptive initial blend (`0.55` on single-view/`warn` vs `0.85` on multi-view `good`), preset/clear cleanup, and honest landmark-free verifier scoring similarity-aligned ALL front-face vertices (`warmEditorial` `warn` `1v 1.18mm`/`3v 1.38mm` vs `2.05mm`, `cheekDist 34.4 vs 53.4`; `afroTexturedStudio` `good` `1v 1.66mm`/`3v 1.56mm` vs `2.07mm`, `cheekDist 43.6 vs 190.8`; `warmSmile` `warn`; `silverSage` with sculpted `shortBoxed` beard `good` `3v 2.67mm` vs `2.80mm`, `err=0.0241`, `sat=0`). **Opt-in uncropped NASA PD (`Akihiko Hoshide`, 960×1200) 6-patch check (`s=0.55`, vs photo cheek `191,144,119`):** `verifierPatch 24.6` (no-albedo `35.0`), `mirrorPatch 18.7` (`24.0`), `outerCheekL 23.6` (`15.4`, down from `92`), `outerCheekR 17.8` (`25.8`, down from `70`), `chin 26.1` (`18.2`), `forehead 27.4` (`18.8`) — `max 27.4`, `mean 23.0`. A visible curved highlight edge still runs from beside the nose down one cheek, with light marks at the temple where single-photo flash lighting clips near white; multi-view neutral lighting gives the most even skin.
- **M3 (PASS — Opus `d6dafcc6` & live-verified via `t1157`):** Hardened MCP relay (`bridge/tab-relay.cjs`, zero `fs`/`child_process`, Origin+Host check, 144-bit codes, 32 MB limits) is live at `https://vibedit.app/AvatarStudio/health` (`HTTP/2 200`), `wss://vibedit.app/AvatarStudio/ws`, and `POST /AvatarStudio/mcp/<code>` (mounted from `059f84e`; `bridge/tab-relay.cjs` unchanged since `059f84e`). Fixed `listPresets()` array-ID bug so `set_hair` validates string IDs properly, strict `set_appearance` key/`birthmark`/`undertone` validation, compact `export_glb` metadata default (base64 opt-in, **23 MiB raw cap checked before `btoa()`**), `includeMorphs: false` (`0` morphs: `2.06 MB` bald avatar, `11.6 MB` default `nordicStudio` prior to sculpted hair swap), honest MCP transient-relay privacy copy. **Live caveat:** `upload_photos` with a 10 MB payload took ~45 s in headless SwiftShader (vs 9 s raw relay); 90 s relay timeout applies — benchmark on a real GPU.

## Open Parametric Head Model License Audit

| Model / Source | License | Commercial Use | Decision & Rationale |
| --- | --- | --- | --- |
| **Google GNM Head v4** (`google/GNM`, HF `google/gnm-v4`, `gnm_openxr_head.npz`) | **Apache 2.0** | Yes | **CHOSEN PRIMARY.** 17,821 verts covering facial skin, cranial/neck surface, eyeballs (inner + outer cornea), upper/lower teeth & gums, and tongue. 253 linear identity PCA modes, 68 OpenXR blendshapes, 4-joint LBS rig (`neck`, `head`, `eye_l`, `eye_r`), UDIM UVs, `mirror_indices`, plus Apache-2.0 GNM Head Prediction fitting stack for M2. |
| **MediaPipe Tasks Vision & Face Landmarker** (`@mediapipe/tasks-vision` v1.5.0, `face_landmarker.task`) | **Apache 2.0** | Yes | **Self-hosted in `public/assets/mediapipe/`.** SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` (`float16` v1, 3.6 MB) + `vision_wasm_internal`/`module_internal` WASM runtime (unused `mask_tracker_wasm_*` removed). Runs 100% locally in the browser with zero CDN calls. |
| **USC-ICT ICT-FaceKit** (`USC-ICT/ICT-FaceKit`) | **MIT** | Yes | Secondary reference only. 26,719 verts, 100 identity PCA modes, 53 ARKit blendshapes, Unreal-style eye occlusion/lacrimal/lash topology. |
| **Ava-256** (Meta, 256 people, 80 cameras each; `facebookresearch/ava-256`) | **CC BY-NC 4.0** | No | **TRAINING DATA for head shapes and skin since `t1426`.** Real photos in even dome light. Only statistics and mixed fine layers of many people are published, never a person. Same licence for what is derived: `public/assets/skin/LICENSE.md`, `NOTICE` section 4. |
| **Ava256-FLAME-GNM** (`myned-ai` on Hugging Face) | **CC BY-NC 4.0** | No | The same people registered to the GNM topology. Read at build time only. |
| **FLAME** (MPI) / **BFM** (Basel Face Model) | Non-commercial / research only | No | Allowed since `m181` (the project is for fun, teaching and research), but not needed: no textures, login required, may not be redistributed. |
| **MetaHuman** (Epic Games) | Unreal Engine EULA | Engine-bound | Quality benchmark only — no assets copied. |

## Architecture & Directory Map

```text
avatar-studio/
├── AGENTS.md                 # Project decisions, licenses, and environment rules
├── index.html                # Studio shell (responsive desktop + 390px mobile)
├── style.css                 # Dark studio UI styling (MetaHuman / CoreCAD style)
├── vite.config.js            # Vite config (base: './' for GitHub Pages)
├── scripts/
│   ├── build_gnm_assets.py   # Converts raw GNM v4 .npz -> compact browser assets
│   ├── build_hair_grooms.py  # Grows the 8 scalp hairstyles, 4 beards and stubble -> public/assets/hair/*.bin (own work)
│   └── scans/                # Learns head shapes and skin from Ava-256 (see «Learned Heads and Skin»)
├── public/
│   ├── LICENSE / NOTICE      # Distributed Apache 2.0 + MIT + CC BY-NC 4.0 attributions
│   └── assets/               # Generated web assets (GNM meshes, PCA, blendshapes, masks)
│       ├── gnm_meta.json
│       ├── gnm_mesh.bin
│       ├── gnm_identity.bin
│       ├── gnm_expressions.bin
│       ├── semantic_sliders.json
│       ├── anchors.json
│       ├── skin/             # Learned skin: mean, variations, fine layers (CC BY-NC 4.0)
│       ├── hair/             # 8 grown hairstyles, 4 grown beards and stubble (`beard-*.bin`)
│       ├── mediapipe/        # Self-hosted Apache-2.0 Face Landmarker task + WASM
│       └── textures/         # UV-baked skin, beard and hairline masks, iris
├── src/
│   ├── main.js               # Entry point & window.__avatarStudio API handle
│   ├── render/               # Three.js studio scene, lights, camera, PBR shaders
│   │   ├── scene.js
│   │   ├── skinComposer.js   # Mixes the learned skin map from the settings
│   │   ├── skinShader.js
│   │   ├── eyeShader.js
│   │   ├── mouthShader.js
│   │   └── camera.js
│   ├── rig/                  # GNM runtime evaluator, LBS, anchored hair/beard, presets
│   │   ├── gnmModel.js
│   │   ├── sliders.js        # From named sliders to identity modes, for the rig and the photo fit
│   │   ├── groomHair.js      # Scalp hair: loading, fit to the head, shading, GLB geometry
│   │   ├── strandHair.js     # Grows single hairs from the locks on the GPU
│   │   ├── teeth.js          # Finds the 32 teeth and gives each person their own
│   │   ├── hairSystem.js     # Beards, brows, lashes; owns groomHair
│   │   ├── sparseMorphs.js   # Writes the expressions of a GLB without their zeros
│   │   ├── eyewear.js
│   │   ├── presets.js
│   │   └── recipeStore.js    # A whole avatar as JSON: capture, check, keep in the browser
│   ├── anim/                 # Expression map, live performance, lip-sync, store
│   │   ├── blendshapeMap.js
│   │   ├── personal.js       # How this person makes a smile, a laugh ...
│   │   ├── performance.js
│   │   ├── lipsync.js
│   │   └── expressionStore.js
│   ├── photo/                # M2: offline detector, landmark map, fitter, UV projector
│   │   ├── landmarkMap.js
│   │   ├── faceDetector.js
│   │   ├── photoFitter.js
│   │   ├── shapeFitter.js    # Second stage: 64 identity modes from 478 points
│   │   ├── appearance.js     # Eye, lip and brow colour and the light from photos
│   │   ├── skinReader.js     # The skin controls, solved with the light
│   │   ├── detailReader.js   # Pores, wrinkles, freckles, spots, stubble by comparing with drawn avatars
│   │   └── albedoProjector.js
│   ├── api/                  # M3: MCP tool schema, WS tab bridge, 16-tool runner
│   │   ├── schema.js         # Tools and limits of every setting; also the recipe format
│   │   ├── validate.js       # Checks a value against those limits
│   │   ├── bridge.js
│   │   └── runner.js
│   └── ui/                   # 6-tab inspector UI (Identity, Appearance, Hair, Expr, Photo, Studio)
├── bridge/                   # M3: Streamable HTTP MCP <-> WS tab relay (BoardLab pattern)
│   ├── package.json
│   ├── tab-relay.cjs         # Hardened CJS relay (zero fs/child_process)
│   ├── server.js             # Standalone ESM server (PORT=8791, /AvatarStudio)
│   └── test/relay.test.js    # 7-test MCP SDK + WS security/payload suite
└── tools/
    ├── likeness.mjs          # Fits photos and draws the avatar beside each photo
    ├── face-shots.mjs        # Large portraits of the presets
    ├── hair-shots.mjs        # Contact sheets of the hairstyles (views, colour, sliders, --magenta)
    ├── check-recipes.mjs     # The recipe checks verify.mjs runs
    ├── verify.mjs            # M1 headless Chromium WebGL2 verifier (20 assertions; --gpu: seconds, not minutes)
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
  - `textures/`: UV-baked `skin_masks.png`, `beard_masks.png`, `hairline_mask.png`, `eye_iris.png`.
- **Key M1 Shader & Rig Decisions:**
  - `int16` PCA & sparse expression deltas MUST divide by `32767` in `src/rig/gnmModel.js`.
  - Dynamic wrinkles are evaluated analytically per-fragment in `src/render/skinShader.js` (`evalSmoothWrinkles`) rather than differentiating coarse vertex-baked triangles, avoiding diamond faceting; resting wrinkles fade out below `wrinkles = 0.18`.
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

## M2 Photo-to-Avatar Facts (Landmark-Free Verified 2026-12-25)

- **Self-Hosted Detector (`src/photo/faceDetector.js`):** `@mediapipe/tasks-vision` v1.5.0 `FaceLandmarker` (Apache 2.0, CPU delegate, `outputFacialTransformationMatrixes: true`, zero CDN, no hallucinated fallback on blank/non-face images). Optional explicit `landmarks2D` & `yawEst` passthrough + `viewHint` yaw seeding.
- **Calibrated Landmark Set (`src/photo/landmarkMap.js`):** 38 calibrated MediaPipe 468 ↔ GNM symmetric outer-skin vertices (`maxErrorMm = 0.239 mm`, `mean front error = 1.37 mm`, `near 3/4 = 1.68 mm`). Verified `yawFromMatrix(mat) = Math.atan2(mat[8], mat[10])` sign across front and ±3/4 renders. Far-side occluded landmarks omitted at `|yaw| > 0.35`, silhouette contour points down-weighted at `|yaw| > 0.25`.
- **Adaptive Pinhole Optimizer & Quality Gate (`src/photo/photoFitter.js`):** Alternating damped GN/LM solver over per-photo pose + inverse-depth `invD` (`[0, 2.8]`, regularized toward `1.35 m⁻¹` so 50 mm selfies don't distort `faceWidth`/`jawAngle`) and the 25 symmetric semantic sliders (`lambdaPrior = 1.2e-4`, Huber loss). Quality gate rejects undetected/sparse photos (`< 8` landmarks), outlier views (`perPhotoErr > 0.055`), and bad global fits (`normalizedError > 0.055` or `saturatedCount >= 10`) without mutating the avatar.
- **Delighted UV Albedo Projector (`src/photo/albedoProjector.js`):** Projects only accepted views (`perPhotoErr <= 0.048`, `|yaw| <= 1.05 rad`), software z-buffer visibility culling, `pow(max(0, dot(N, V)), 4)` (`ncz > 0.25`), 1st-order `a + b·N` delighting + cross-view exposure harmonization, calibrated diffuse-reflectance gain (`albedoGain = 0.68`) to avoid washed-out re-lighting under PBR+ACES, feathered UV alpha mask, 3px gutter dilation, `SRGBColorSpace` `1024×1024` `CanvasTexture`.
- **Privacy Guarantee:** Photo tab fitting runs 100% locally in browser memory (never persisted or uploaded). When **Connect AI (MCP)** is enabled, `upload_photos`, `render_image`, and `export_glb` pass photo-derived payloads transiently through the relay (not stored). Photo albedo clears automatically on `applyPreset()` and `clearPhotos()`.

## M3 MCP Relay & Browser Bridge Facts (2026-12-25)

- **Architecture (BoardLab Pattern):**
  - `src/api/schema.js` & `src/api/runner.js`: 16 MCP tools with strict enum/key validation (rejects unknown presets, sliders, hair/brow/beard styles, cameras, expressions). `export_glb` returns compact metadata + triggers download by default; `includeBase64: true` is opt-in (**capped at 23 MiB raw before `btoa()`**); `includeMorphs: false` genuinely omits all 68 morph targets. `upload_photos` accepts optional `landmarks2D`/`yawEst`/`viewHint`.
  - `src/api/bridge.js`: Connects to `wss://vibedit.app/AvatarStudio/ws` (localhost auto-detect + `?bridge=` localhost-only override), `HOME_URL = 'https://h0bb3.github.io/avatar-studio/'`, 144-bit random room code (never persisted on `*.github.io`).
  - `bridge/tab-relay.cjs` & `bridge/server.js`: Zero `fs`/`child_process` inside `tab-relay.cjs`; `Origin` check enforced on both WS upgrade and `handleMcp` POST when header is present; 32 MB limits; timeout/disconnect cleanup. **Live relay deployed & verified at `https://vibedit.app/AvatarStudio/health` (`t1157`, Done).**
- **Verification Results (2026-12-25):**
  - `npm --prefix bridge test`: **7/7 PASS**.
  - `node tools/verify-m2-m3.mjs` (100% **landmark-free**, all 10,561 front-face vertices similarity-aligned RMS, 0 console/page errors):
    - `warmEditorial`: neutral `2.05 mm` → **1-view `1.07 mm`**, **3-view `1.30 mm`** (`err=0.0238`, `cheekDist=11.3` vs `53.4`, `cov=98.0%`).
    - `afroTexturedStudio`: neutral `2.07 mm` → **1-view `1.73 mm`**, **3-view `2.00 mm`** (`err=0.0199`, `cheekDist=6.8` vs `190.8`, `cov=98.3%`).
    - Real Public-Domain NASA portrait (`Akihiko Hoshide`, uncropped `960×1200` fetched to `tmp/verify/` only): `status=warn` (smile + moderate residual), `err=0.0344`, `sat=0`, `cov=59.3%`, `landmarksUsed=38`, 6-patch `max 27.4` / `mean 23.0` (`s=0.55`).
    - Known M2 polish backlog: single-view smiling flash photos bake slight smile teeth & darker flash tone relative to procedural base skin (auto-exposure matching + expression-neutral guidance recommended).

## Visual Overhaul Facts (2026-12-25 — Tobias Directives)

- **Lip Corner Mask (`scripts/build_gnm_assets.py`):** Restricted `lip_mask` to `skin_ext & (~mouth_sock)` with horizontal commissure taper ending at exact `lip_corner_x = 0.02450 m` (past-corner bleed: old `48` nonzero / max `209` → **`0` nonzero / max `0`**).
- **Eyebrows & Eyeball Clearance (`scripts/build_gnm_assets.py`):** Shared `brow_curve_y()` places both 14-pt `anchors.brows` arcs and `skin_masks.png` G directly on GNM's orbital brow ridge (`y = 0.316–0.321`, `+12.4..+17.6 mm` above eye center). Added least-squares `eyeCenters` spheres (`radius = 0.0145 m`) and stepped `anchors.lashes` loops to the 2-ring outer lid margin (`0` vertices inside eyeball).
- **Strand brows & lashes:** Retained **520** feathered orbital-ridge brow strands and **276** eyeball-clamped eyelashes (`minDist = 16.20 mm` at `blink=0` & `1`, approved by Tobias in `qba32a538`).
- **Rich Skin Complexion & Natural Asymmetry (`src/render/skinShader.js` v8, `src/rig/gnmModel.js`, `src/rig/presets.js`):** Multi-scale melanin/hemoglobin mottling, `skinRedness`, `underEyeShadow`, `moles` (raised micro-bump normals), `blemishes`, `ageSpots`, `skinSeed`, `birthmark` (`cafeAuLait`/`portWine`/`cheekPatch`/`foreheadMark`), 8 configurable custom marks (`uSkinMarkPos/Col[8]`), and `setAsymmetry`/`getAsymmetry` (`±1.4–2.4 mm` micro-asymmetry in canonical rest space before expressions & hair attachment). All composited into `exportGLB()` opaque baked skin texture.

## Scalp Hair (`t1249`, 2026-12-26)

- **Why:** The retargeted MakeHuman scalp meshes looked like helmets with loose bands (Tobias). They are shells modelled for another head: no roots, no fine edge, one shading layer. All scalp styles are now grown on the GNM head itself, so there is nothing to retarget or license.
- **Offline (`scripts/build_hair_grooms.py`, `.venv/bin/python`, needs numpy/scipy/numba/Pillow, ~3 s a style; name styles to build only those):** locks grow from points on the scalp through a combing field per style, against a signed distance field of head, neck and shoulders. Layers: undercoat, body, airy top, baby hairs along the hairline, a close row along partings, a patch over the crown. Light from six directions is baked per point (the self-shadow). The hairline is one curve by azimuth (`_HL`), used both for the roots and for `textures/hairline_mask.png` (R: scalp tint under hair, G: well inside the hairline, used only by the coverage test). B (nostrils) belongs to `build_gnm_assets.py`: rerun the groom script after that one.
- **Single hairs since `t1426` (`src/rig/strandHair.js`):** What you see is 90,000-120,000 separate hairs, grown from the locks on the GPU. The cards are still there, but only for the shadow and the GLB. Each hair has its real thickness (0.08 mm). A solid pass draws the hairs that fill a pixel, a soft pass gives the thin ones a visible width and less opacity. The width of a pixel is measured once per head: when it was measured per point, hairs broke into dashes. Touch devices draw 40 % of the hairs, and any device that keeps missing 30 frames a second draws fewer. Short hair is spread evenly instead of in tufts, or the scalp shows on the sides. Long hairs start at different depths, or the hairline becomes a saw. The locks at the hairline have finer hairs, spread wider, each with its own start (`edge` in `strandHair.js`). Otherwise they look like short blocks. A parting wanders a little (`line` in `long_style`), since a straight one looks like a seam. Hairs at the hairline are also lighter at the root and mostly drawn soft, and hair drawn back (`highBun`) thins out over 14 mm, or it looks like a fringe. Partings keep a line free of roots (`off_part`), or locks from both sides close them like a zip.
- **Long hair needs a round crown (Tobias, 2026-12-29: «flat on top makes the head look deformed»):** the skull was right, the hair lay flat on it. `body` in `long_style` says how thick the hair is where: most over the crown, a third of that at the forehead, half at the temples. The parting ends before the crown, or the head gets two lobes with a notch between. The hair behind it falls back and closes the outline. Behind the end of the parting it rises slowly, or a tuft stands there. Hairs that stand out of the crown are pressed down (`lay_down`), never dropped, since that left bald patches. More hair grows above the ear, where some falls forward and some back, or the scalp shows in a stripe.
- **A beard stays off the nose and the lips:** `beard_skin` keeps roots off the underside of the nose, the red of the lips and a ring round the corners of the mouth. `trim_at_lips` cuts what would lie on the lips or hang in front of them. Check with the mouth open and smiling, from the front and in profile.
- **Cards (`src/rig/groomHair.js`):** alpha cards with alpha-to-coverage, atlas drawn at start (no download), Kajiya-Kay/Marschner with R, TRT and TT lobes. The head matrix is applied on the GPU and blends to the still body below the jaw. Only identity changes run on the CPU: the cards follow a cage of 600 skin vertices. Nothing is rebuilt per frame. Expressions and the neck move the skin under the hair too: each root's offset goes to the GPU in a small texture (`uRoots`) and dies out over 25 mm of hair. The baked shadow lives in the head's axes, so lights are turned into them (`uLightHead`). Without multisampling alpha-to-coverage does nothing, and the cards fall back to a hard edge at half coverage.
- **Styles load on demand:** the one in use first, the rest in the background. After changing style, wait for `waitForHairReady()` before a picture or an export; `runner.js`, GLB export and PNG snapshot do. It answers `false` when the style could not be loaded and the previous one is still on.
- **Buzz is hair too.** The old shader-only buzz cut is gone.
- **Density** scales number of locks (undercoat stays longest), width, coverage and scalp tint. **Graying** mixes an even part and a per-hair part; a purely per-hair switch looks like noise at 390 px.
- **GLB:** cards are baked to ordinary geometry with vertex-colour shadow. Each triangle is written from both sides with a one-sided material, because `doubleSided` flips the normals and blackens hair seen from behind. Only cards in use are written, and every other point along long ones; a beard is written with every other lock, half as wide again. `src/rig/sparseMorphs.js` stores the expressions as sparse accessors, since three's exporter writes them in full and most of that is zeros. Worst case measured 19.3 MiB (limit over MCP 23): Medium Wavy, density 1.4, Short Boxed, glasses, all morphs. The learned expressions are three times as large as GNM's. An exported beard does not follow the jaw.
- **Coverage test:** `short_textured_crown_coverage` paints the scalp well inside the hairline magenta and allows 1 %. The hairline itself is meant to be thin.
- **Measured (Radeon 8060S, not a phone):** 81k-193k triangles in the whole scene. Refitting on a slider step takes about 9-15 ms, 35-57 ms with the CPU slowed four times. Not measured on a real phone.

## Learned Heads and Skin (`t1426`, 2026-12-28)

- **What the tool is for (Tobias, `q0f24402b`):** Photoreal results come from tweaking parameters, so that an agent can bring mesh and skin close to given images. The studio must never contain an exact copy of a real person. Scans are training data. The test is a person the model never saw: `HELD_OUT` in `scripts/scans/learn_shape.py`, twelve people who must stay out of all training.
- **Why:** The old faces looked like «smooth make up puppets». Research licences are fine here (`m181`).
- **Build (`scripts/scans/`, cache in `tmp/ava/`):** `collect.py` (uses `ava.py`, `shape.py`, `bake.py`; hours of download) → `learn_shape.py` → `export_shape.py` → `shade.py` → `learn_skin.py` → `learn_fine.py` (uses `spots.py`). For the expressions: `collect_expressions.py` → `learn_moves.py` → `learn_poses.py` → `export_moves.py`, after `build_gnm_assets.py`. `learn_fine.py --uneven` rebuilds only the uneven tone. Then run `scripts/build_hair_grooms.py`, since hair grows on the average head. `face_photos.py` and `test_photos.py` make photos for calibration and for the held-out test.
- **Shape:** 64 modes from the scans and their mirror images, in standard deviations. On unseen faces they leave 1.19 mm, GNM's own modes 2.91 mm. The rig, masks and anchors stay on GNM's template, and `gnm_identity.bin` carries the way to the average head. No camera sees into a nostril or behind the lips. `export_shape.py` therefore fills the nostrils and the inside of the mouth from the skin around them, and lets teeth and tongue follow the skin around the mouth. Before that the gums came through the chin in half of all smiles; `scripts/scans/check_mouth.py` counts it.
- **Skin colour:** log colour = mean + ten named controls (`skin.json`: tone, warmth, rosy, redness, underEye, lidShade, beardShadow, lipDepth, lipRed, neck) + 19 free variations. `skinDetail` holds 29 numbers: the variations, then a remainder per control. `src/render/skinComposer.js` draws the skin map on the GPU when a setting changes.
- **Shade is not colour:** The scanner's dome lights the brow ridge more than the socket. `shade.py` works this out by ray casting and `learn_skin.py` divides it away. The map of openness (`shine.webp` G) then dims indirect light in the shader.
- **Fine layers** (`even`, `pores`, `wrinkles`, `stubble`, `uneven`, blotches) are patches of many people sewn together. `tame` leaves out what stands out from the others there: hair, tattoos, seams. Freckles and sun spots are drawn in millimetres. Half of the skin seeds show the layers mirrored, so faces do not share their marks.
- **Eyes:** `gnmModel.js` follows both lid edges every time the face moves and hands them to `eyeShader.js`, which puts the shade, the pink and the line of tears where the lids really are. The wet lid rim and the red corner are a vertex attribute (`aLid`).
- **Eye white:** the shades of both lids and of the corner meet beyond the lashes, and multiplied they left 4 % of the light. The white therefore has a warm floor, and the cornea neither darkens nor mirrors the room at its rim.
- **Reflections in the eye** are drawn in `eyeShader.js` as the lamps' square screens. Lights without size, and the lamps in the coarse picture of the room, gave a round white blob like paint on glass, so both are held back there. A faint low reflection keeps eyes under heavy lids from looking dead.
- **Lips** have fine folds drawn in `skinShader.js` (`lipFolds`): short, broken and weak, or they look like wood grain. **Crow's feet and forehead lines** of an expression follow `wrinkles`.
- **Iris:** `write_iris_texture()` in `build_gnm_assets.py` draws thousands of fibres. Sine waves looked like a printed contact lens. The shader turns it differently for each eye and person.
- **Creases** are drawn at `aCrease`, not at the template position: the scans' points down the middle of the forehead sit 1 mm low, and every crease broke there.
- **Teeth** lose their light when the lips hardly part, or a smile shows a white thread.
- **Lost graphics context:** `scene.js` redraws the studio's surroundings when the context comes back. Without that the indirect light is gone and faces turn dark and hard. On `mira-ai` the GPU is shared, so run one GPU browser at a time and try again when a picture tool says «WebGL context lost».
- **Expressions (`gnm_expressions.bin`):** 15,000 frames of 244 people correct the 68 shapes. On unseen people they leave 1.27 mm of the movement, GNM's own 2.5. Lids and tongue keep GNM's shapes, and the lower teeth follow the chin. A style per person did not help on unseen people, so personality comes from `personal.js`: it changes how strongly each muscle takes part, from `faceSeed` and `faceVariation`. Only presets get it; weights set by hand stay exact.
- **Smiles reach the eyes:** `learn_poses.py` averages 440 smiles of 178 people, and `export_moves.py` puts what they do to cheeks and lids into `cheek_raiser_l/r`. A blink on top of that would push the lids past each other, so `lidsLeft` in `gnmModel.js` shortens it.
- **Pucker:** 80 puckers of 61 people push the lips eleven millimetres forward and make them swell. `export_moves.py` writes that into `lip_pucker_l/r` and closes the lips, which GNM's shape parts so that the teeth show. A spoken «oo» gets its opening from the jaw. The photo fit may not use it (`REST_SHAPES`): it explained full lips as puckered ones.
- **Lids lie on the eyeball:** `seatLids` lays the lid edges back after shape and asymmetry. Without it a gap opens at the outer corner.
- **Lips from thin to full (`lipFullness`, -2 to 2):** Tobias saw the first slider as pursed when full and the second as sucked in when thin. Both were one straight direction, and people's lips lie on a curve: thin ones are narrow but as far out as ordinary ones, and only full ones come forward. `lip_curve` in `export_shape.py` learns that curve. Below the average it counts only the fifth whose lips lie furthest out, since many thin-lipped people press them together. `src/rig/sliders.js` moves a head along it from where it is. A step is 7 mm on ordinary lips and shrinks towards the ends (`REACH`), so nobody passes what people have (8.6 to 28 mm between the 2nd and the 98th percentile). Everything that turns sliders into a head must go through `addSliders`. The teeth follow 60 % of the way (`ALONG`), or they come through in smiles. A smile or a pucker thins full lips (`thinner` in `gnmModel.js`). `check_mouth.py` tests both ends.
- **Full lips roll out (Tobias, 2026-12-29: the lower lip looked tense and sucked in at full):** many full-lipped people hold the lower lip against the teeth, so the full side of the curve counts only the 30 percent whose lower lip rolls out most (`HELD_IN`). A saved face with `lipFullness` above 0 therefore has somewhat fuller lips than before.
- **A jaw glides forward as it opens:** the chin goes back 6 mm at an opening of 19 mm, in GNM's shape 15 mm. That pulled the lower lip in under the upper one. `learn_poses.py` averages the opening of 120 people, and `open_mouth` in `export_moves.py` puts it into `jaw_drop`. `still_chin` lets only the jaw and chin shapes move the chin, since every learned muscle carried it back a little and a laugh added them up. Our laugh now opens 17 mm, real ones about 16. Dimples (`dimpler_`) pull the lower lip onto the teeth, so a wide laugh uses little of them. Relearning everything from the real jaw (`learn_moves.py`) made it worse. Smiles and laughs now need their own opening in `blendshapeMap.js`, and the photo fit lets the jaw open further (`REST_SHAPES`).
- **Lip colour:** an average of many faces has a blurred lip edge and too little red (0.32 against 0.41 per person), so `write_mean` in `learn_skin.py` gives it back (`--mean` rewrites only that). Lips of light people are darker and redder than their skin, those of dark people hardly are, so `skinComposer.js` lets lip colour follow the tone. Without this thin lips fade into the skin and look sucked in, whatever their shape.
- **Uneven skin is measured:** Our skin varied half as much as the median person's at every scale. `skinComposer.js` and `uneven.webp` are set from that comparison.
- **Shadows of the skin are cast by its near side** (`shadowSide`). With three's default, light leaked in where the nose meets the lip and drew a pale outline.
- **The gum line** is an arch drawn in `mouthShader.js`, since GNM's teeth end in a few straight edges.
- **Teeth (`teethShade`, `teethCrooked`, `teethSize`):** `teeth.js` turns, moves and lengthens each tooth by `faceSeed`.
- **Beards** are grown by `build_hair_grooms.py` (`beard-*.bin`). The skin below a full one is darkened, or pink holes show.
- **Stubble is hair too** (`beard-stubble.bin`, 17,000 single hairs). The `stubble` setting decides how many and how long (0.4-2.6 mm). The skin keeps a fifth of the painted dots, for hair still in it. Where no hairs are drawn (a GLB, and `detailReader.js` when it compares with a photo) all of it is painted. A full beard cut short does not work: its locks are too wide, and its baked shadow makes the hairs black.
- **Teeth and the lip's shadow:** light spreads inside enamel, so `mouthShader.js` takes only a third of the cast shadow. In full it drew a hard line across every smile.
- **Camera colours** are `raw ** 1.4` times the matrix in `bake.py`, fitted against RealDenseFace-Ava256's sRGB photos. Ava-256 stores `K` and `T` for row vectors.
- **The four leftovers of that review are mended (`t1498`, 2026-12-29):** pressed lips, beard tips over the gums, loops on the crown and the dotted fold at the corner of the mouth. The next six points say how.
- **Lips touch, they do not cut into each other:** `relax` in `learn_shape.py` closes every scan's lips to the template's overlap, so the lips cut 0.3-1.3 mm into each other and looked pressed. Relearning the shapes would reorder the modes and break saved faces, so `seatLips` in `gnmModel.js` lifts them apart on the finished head and leaves 0.2 mm (`LIP_SEAL`). `export_shape.py` writes the red of each lip as 5 rows of 29 points (`lips.upper`, `lips.lower` in `semantic_sliders.json`, from the inside out, corner to corner).
- **The line between the lips is shade, not geometry:** hardly any light gets in where lips meet. `shadeLips` measures after every expression how near the lips are and how far along the lip each point lies from the line of contact (`aLipNear`), and `skinShader.js` dims the light there. Without it the line is a pale scratch. The points down the middle of the lips sit a little off in the scans, which gave a notch: `mend_midline` puts them between their neighbours.
- **Corners of the mouth are evened out (`calm_corners`, in both `export_shape.py` and `export_moves.py`):** the points there lie tenths of a millimetre apart, and each shape and expression moved them a little differently, so triangles turned over in smiles and drew a thin dotted line. Within 6 mm of a corner every point now moves like its neighbours. It must be done to shapes and expressions both (shapes alone made it worse), and 16 rounds is the balance: fewer leave folds, more make smiles 2-4 mm narrower. Sharp folds in a laugh went from 3.1 a head to 0.1.
- **A beard is cut against moving mouths:** its hairs move rigidly with the skin at their root, so one cut clear of the resting lips swung over the gums in a laugh. `mouths` in `build_hair_grooms.py` poses the lips at rest, in a smile, a laugh and with the jaw open, and `trim_at_lips` cuts at the first point that touches any of them or the opening between them. Single hairs stand up to half a lock to either side, so locks near the lips are narrower (`room`). The beard build therefore reads `gnm_expressions.bin`, `semantic_sliders.json` and `blendshapeMap.js`: run it after `export_moves.py`, and again when the smile or laugh presets change.
- **Loops on the crown of long hair** had three causes. The patch over the crown stood on top of the hair behind the end of the parting, like a comb. The upper layers stood as loose bows at the front of the crown, where no hair comes from further forward to cover their first centimetres. And locks from the end of the parting ran across locks falling to the side. The patch now lies in the hair, the layers lie close there, and behind the parting hair rises less and bends slowly (`behind_part`). Seen from straight above the end of the parting is still a small bare star.
- **Hair grows on the template,** so new head shapes need no new hair. The build is repeatable: untouched styles come out byte for byte the same.
- **Verdict (Codex, 2026-12-28, after the lips, eyes and smiles):** still «clearly CGI at portrait size». The lips at rest and puckered are «borderline yes» against a photograph. After the lip curve, thin lips pass on four faces of four and full ones in a smile too; at rest the fullest upper lip is still a slightly too even dome on Lucia (`warmEditorial`), with little Cupid's bow. What gives the faces away now, worst first: the eyes (glassy, razor-thin lower lids without a wet edge, lashes that do not grow out of the lid, plain whites); teeth like plastic and a tongue floating in the dark; the grey beard's brush strokes and the stiff bob; stubble like black dashes and pinched nostrils; cheeks that stay smooth beside sharp folds in smiles and frowns.
- **Not usable:** 3D Scan Store's free head (its licence bars character makers), Digital Emily and Ira (no redistribution), FFHQ-UV-Intrinsics (no derivatives).

## Photo Likeness Facts (t1250, 2026-12-26)

- **Two-stage shape fit:** `photoFitter.js` still places the photos and runs the quality gate. `src/photo/shapeFitter.js` then solves all 64 identity modes from the 478 face points, together with pose, distance and a resting expression per photo. What the 25 sliders cannot hold is kept as `identityDetail`. The prior is centred halfway to the slider fit (`strength 0.4`). Since `t1426` the modes are in standard deviations and `strength` is 6.
- **Face points:** `public/assets/face_points.json` maps each MediaPipe point to a GNM vertex and its spread for seven yaws. It is measured on photos of the scanned people (`tools/calibrate-landmarks.mjs`, photos from `scripts/scans/face_photos.py`). Points that slide along the contour get a wide spread by themselves.
- **Colours are read, not projected:** `skinReader.js` solves the ten skin controls, the free variations and the colour and strength of the light together, with the correlations between the controls (`together` in `skin.json`) as prior. Dark skin in a bright photo still reads too light (0.48 for 0.83 on one unseen person), so compare the tone. Tried 2026-12-28 without gain on unseen people: the brightness of the eye white, a wider spread for tone, and an exposure that follows the skin. The white is shaded by the lids too differently from person to person. The iris is read from the most frontal photo only: from the side the points lie on the lid.
- **The skin reader skips the inner three rows of each lip (`SHADED_ROWS`):** where lips meet they shade each other, and in a smile those points land on the teeth. With them in, a small change of the mouth's shape moved the whole skin tone. A slightly resized copy of the same photo still moves the tone by 0.04, so limits in `verify-m2-m3.mjs` closer than that are noise: `warmEditorial` with three views beats the neutral cheek colour by only 1.5 (32.6 against 34.1).
- **Quality comes from the dense fit:** after `shapeFitter.js` has succeeded, its error (per 90 mm of face) replaces the coarse one for the warnings and for which photos may give skin.
- **Skin details are compared, not guessed:** `detailReader.js` draws the avatar from the photo's camera with and without a trait and sees where the photo lies between. Wrinkles count only as lines across the forehead. The `floor` values are the contrast smooth skin has in a photo.
- **Brow height is hair, not bone:** A fit reads the brow line from the darkness in the photo (`src/photo/browReader.js`), eight knots of `[x, y, half height]` in mm on the resting face, kept as `browLine`. The landmarks only give the starting height, since they sit up to several mm off. Without that start the reader locked on the eyelid. A line replaces the painted pigment in the skin map (`browTint` 0). `browShape` still moves strands and fill together.
- **Photo skin is a choice after the fit (Tobias, `q2e1d4f9c`, 2026-12-26):** It gives by far the most likeness, but photo lighting can come along, so the first fit is always clean. The Photo tab then offers «Clean skin» or «Skin from photos». A later fit keeps the choice and the amount until the photos are cleared or a preset is loaded. Over MCP, `set_photo_albedo_strength` above 0 after a fit does the same, as does `applyAlbedo: true` in the fit.
- **Before photo skin:** Put on the glasses and choose the hairstyle. The frame is then left out of the skin, and a bald avatar has no hairline seam. The frame must be updated on the new face before it is masked. Hair in the photo is kept off a bald scalp by its darkness, so light hair can still slip through.
- **Lips (`src/anim/lipsync.js`):** `puckered` (oo, u, w) is mostly pucker, because the funnel shapes bare the teeth. Rounding starts up to 95 ms before the sound, and vowels open towards their middle instead of holding still.
- **Resting expressions:** A fit may leave a small `restingFace`. Setting an expression replaces it, so explicit weights stay absolute.
- **Eyewear (`src/rig/eyewear.js`, `set_eyewear`):** Frames are built from the fitted face, never from a fixed size. `lensHeight` makes an oval rounder. Match the frame in the photo before choosing photo skin, or its rim stays on the cheek. Only thick frames cast a shadow, since a thin wire left broken dark lines under the shadow's `normalBias`.
- **Shadows:** three.js ignores `shadow.radius` for `PCFSoftShadowMap`. `scene.js` replaces the lookup with a softbox, where `radius` is the light's size as seen from the face, times 100.
- **Skin normals:** Derivatives of UV and position are around 1e-4, so guards on their squares must be near 1e-24. The old 1e-10 switched the pores off in ordinary views.
- **Checks:** `tools/verify-shape-fit.mjs 8` (unknown random heads, root mean square after alignment: average 3.50 mm, sliders 3.27, both stages 2.95-3.01) and `tools/verify-appearance.mjs` (measured 2026-12-28: tone error 0.08, eye colour 28 of 441, brow height 2.1 mm and ends 5.0 mm, a line read in 15 of 15). `tools/align.mjs` compares heads after the best translation, turn and scale, since people carry their heads differently. Verifiers must start from the average head (`meanPos`), not the template, and with `faceVariation` 0.

## Avatar Recipes (`t1470`, 2026-12-29)

- **One format:** a recipe is a preset with a `format`, a `version` and a name. `applyAvatar` in `main.js` puts on both, and what is left out gets its usual value. The Studio tab, the JSON files, `get_state` (`recipe`) and `apply_recipe` all use it.
- **One list of settings:** `recipeSchema` in `schema.js` is built from the settings of the `set_` tools, without second names such as `lipStrength`. A new setting that the UI has but no tool must be added there, or recipes lose it. `check-recipes.mjs` changes something in every part, so extend its `CHANGES` too.
- **Strict in, forgiving out:** reading refuses any unknown key or value outside its limits before anything changes. Capturing clamps instead, since some tools let odd values through, so a saved recipe can always be read.
- **When a setting is removed or changes meaning,** raise `RECIPE_VERSION` and convert old recipes in `readRecipe`. People have them in files.
- **Never in a recipe:** photos, skin taken from photos, addresses, camera. A face fitted to photos is still described by its numbers (`identityDetail`, `skinDetail`, `browLine`), and the panel says so. Such a recipe of Tobias never goes into this repo.
- **Saving throws** when the browser keeps nothing, unlike the expression store, so that nobody believes a lost avatar is safe.
- **The backdrop's lighter spot** follows the backdrop's own color unless it is the one of the lighting preset. Before, it depended on the order in which light and color were set.

## Hard Rules

- **Privacy (ABSOLUTE):** Tobias's voice, photos, personal meshes, and secret avatar links MUST NEVER enter this public repo, `public/assets/`, logs, or screenshots. Photo fitting tests use only open, licensed test faces.
- **Visits:** GoatCounter counts page views as `/avatar-studio/` (2026-12-28, t1442: Tobias wants visits as a basis for what to work on). One tag last in `<head>` of `index.html`, pinned with `integrity`, no cookies, nothing from localhost. It sends the page address and its query, never photos, settings or models. Never put it on the secret avatar links.
- **Publishing (`m100`):** This is Tobias's own project (`h0bb3/avatar-studio`). Agents push directly to `main` and deploy GitHub Pages without asking user approval.
- **Deploy:** Copy `dist/` to `gh-pages` with `rsync --checksum`, keep `.nojekyll`, and open the live page afterwards. Without `--checksum` a fresh checkout can hide a changed `index.html` of the same size, and the site then asks for a script that is gone (2026-12-28).
- **Review (`m150`):** Visible changes are reviewed by a separate agent using a strong model from another family (Opus for Gemini builds) on desktop and 390px screenshots before closing a milestone. **Workflow rule:** Do NOT attach `task: "t1141"` when starting reviewer agents; reviewers report back solely via `message_agent` (never `task_done`), and the owner agent reports task progress/completion on `t1141`.
- **Machine Safety (`mira-ai`, `m121`, `m131`):** No `sudo`. Never touch `llama-server` or `fredde`'s processes. Wrap heavy Python jobs with `systemd-run --user --scope -p MemoryMax=40G`.
- **Close what a check starts (`t1384`):** Every script that launches a browser or a server closes both in `try/finally`, and a run you interrupt is followed by a look for leftover `chromium --headless` processes of your own. A forgotten SwiftShader browser once used 16 of 32 cores for two days.
- **GitHub CLI:** Use `~/.local/bin/gh-h0bb3` for `h0bb3` operations (see `/home/hobbe/jobb/README-github.md`). Never print or log tokens.
- **Simplicity (`m167`):** Build the cleanest solution that meets the stated goals without invented restrictions or legacy scaffolding.
- **Visual Quality (`m138`):** Tobias judges visual/3D quality himself — always include live links and screenshots; AI review is supporting evidence.
