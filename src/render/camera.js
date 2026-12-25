/**
 * Studio camera controller with tuned GNM bust presets, smooth damped transitions,
 * physically calibrated focal length (35/50/85 mm on 24 mm sensor height), and
 * seamless Perspective <-> Orthographic projection switching.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

// GNM bust spans y=0.066..0.407, eye line y≈0.303, nose tip (0,0.270,0.147), mouth (0,0.231,0.125)
export const CAMERA_PRESETS = {
  bust: {
    label: 'Bust',
    pos: [0.0, 0.285, 0.88],
    target: [0.0, 0.252, 0.02],
  },
  face: {
    label: 'Face',
    pos: [0.0, 0.292, 0.58],
    target: [0.0, 0.278, 0.05],
  },
  eyes: {
    label: 'Eyes',
    pos: [0.0, 0.304, 0.31],
    target: [0.0, 0.303, 0.10],
  },
  mouth: {
    label: 'Mouth',
    pos: [0.0, 0.236, 0.30],
    target: [0.0, 0.232, 0.115],
  },
  threeQuarterL: {
    label: '3/4 L',
    pos: [0.46, 0.295, 0.58],
    target: [0.0, 0.268, 0.03],
  },
  threeQuarterR: {
    label: '3/4 R',
    pos: [-0.46, 0.295, 0.58],
    target: [0.0, 0.268, 0.03],
  },
  profileL: {
    label: 'Profile L',
    pos: [0.76, 0.282, 0.05],
    target: [0.0, 0.270, 0.03],
  },
  profileR: {
    label: 'Profile R',
    pos: [-0.76, 0.282, 0.05],
    target: [0.0, 0.270, 0.03],
  },
  back: {
    label: 'Back',
    pos: [0.0, 0.300, -0.78],
    target: [0.0, 0.285, 0.02],
  },
};

// Minimum horizontal framing widths (meters) enforced on portrait viewports (aspect < 1.0)
const PRESET_MIN_WIDTH = {
  eyes: 0.155,
  mouth: 0.125,
  face: 0.215,
  bust: 0.275,
  threeQuarterL: 0.275,
  threeQuarterR: 0.275,
  profileL: 0.275,
  profileR: 0.275,
  back: 0.275,
};

function focalLengthToFov(mm) {
  // 24 mm vertical sensor height (standard 35 mm full-frame 36x24)
  return THREE.MathUtils.radToDeg(2 * Math.atan(12 / mm));
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export function createStudioCamera(domElement, opts = {}) {
  const initWidth = domElement.clientWidth || window.innerWidth || 1280;
  const initHeight = domElement.clientHeight || window.innerHeight || 720;
  const aspect = initWidth / Math.max(initHeight, 1);

  let focalLength = opts.focalLength || 50;
  let mode = opts.projection || 'perspective'; // 'perspective' | 'orthographic'
  let currentAspect = aspect;
  let activePresetName = opts.preset || 'bust';
  let userMoved = false;

  const persp = new THREE.PerspectiveCamera(focalLengthToFov(focalLength), aspect, 0.02, 25);
  const ortho = new THREE.OrthographicCamera(-0.3 * aspect, 0.3 * aspect, 0.3, -0.3, 0.02, 25);

  const _tmpOffset = new THREE.Vector3();
  const _startPos = new THREE.Vector3();
  const _startTarget = new THREE.Vector3();
  const _endPos = new THREE.Vector3();
  const _endTarget = new THREE.Vector3();

  function getMinWidthForPreset(name) {
    return PRESET_MIN_WIDTH[name] ?? 0.275;
  }

  function computeMinHorizontalDist(minWidth) {
    if (currentAspect >= 1.0) return 0;
    const halfTanV = Math.tan(THREE.MathUtils.degToRad(persp.fov * 0.5));
    const halfTanH = halfTanV * currentAspect;
    return (minWidth * 0.5) / Math.max(halfTanH, 1e-4);
  }

  function computePresetPose(name, outPos, outTarget) {
    const preset = CAMERA_PRESETS[name] || CAMERA_PRESETS.bust;
    outPos.set(...preset.pos);
    outTarget.set(...preset.target);
    if (currentAspect < 1.0) {
      const reqDist = computeMinHorizontalDist(getMinWidthForPreset(name));
      _tmpOffset.copy(outPos).sub(outTarget);
      const curDist = _tmpOffset.length();
      if (curDist < reqDist && curDist > 1e-5) {
        _tmpOffset.setLength(Math.min(reqDist, 2.4));
        outPos.copy(outTarget).add(_tmpOffset);
      }
    }
  }

  const initialPresetName = CAMERA_PRESETS[opts.preset || 'bust'] ? (opts.preset || 'bust') : 'bust';
  activePresetName = initialPresetName;
  computePresetPose(initialPresetName, _endPos, _endTarget);
  persp.position.copy(_endPos);
  ortho.position.copy(_endPos);

  let activeCamera = mode === 'orthographic' ? ortho : persp;

  const controls = new OrbitControls(activeCamera, domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.minDistance = 0.16;
  controls.maxDistance = 2.4;
  controls.minPolarAngle = 0.12;
  controls.maxPolarAngle = Math.PI - 0.18;
  controls.target.copy(_endTarget);
  controls.update();

  // Transition state
  let transition = null;

  // Cancel preset animation immediately if the user grabs/orbits/zooms
  controls.addEventListener('start', () => {
    transition = null;
    userMoved = true;
  });

  function syncOrthoFrustum() {
    const dist = Math.max(persp.position.distanceTo(controls.target), 0.1);
    const halfH = Math.tan(THREE.MathUtils.degToRad(persp.fov * 0.5)) * dist;
    const halfW = halfH * currentAspect;
    ortho.left = -halfW;
    ortho.right = halfW;
    ortho.top = halfH;
    ortho.bottom = -halfH;
    ortho.zoom = 1;
    ortho.updateProjectionMatrix();
  }

  function enforcePortraitFitOnActive() {
    if (userMoved || !activePresetName || currentAspect >= 1.0) return;
    const reqDist = Math.min(computeMinHorizontalDist(getMinWidthForPreset(activePresetName)), controls.maxDistance);
    _tmpOffset.copy(activeCamera.position).sub(controls.target);
    const curDist = _tmpOffset.length();
    if (curDist < reqDist - 1e-4 && curDist > 1e-5) {
      _tmpOffset.setLength(reqDist);
      activeCamera.position.copy(controls.target).add(_tmpOffset);
      persp.position.copy(activeCamera.position);
      ortho.position.copy(activeCamera.position);
      syncOrthoFrustum();
    }
  }

  function resize(w, h) {
    if (!w || !h) return;
    currentAspect = w / h;
    persp.aspect = currentAspect;
    persp.updateProjectionMatrix();
    if (activePresetName && !userMoved) {
      if (transition) {
        computePresetPose(activePresetName, _endPos, _endTarget);
      } else {
        computePresetPose(activePresetName, _endPos, _endTarget);
        activeCamera.position.copy(_endPos);
        persp.position.copy(_endPos);
        ortho.position.copy(_endPos);
        controls.target.copy(_endTarget);
        controls.update();
      }
    }
    syncOrthoFrustum();
  }

  function setFocalLength(mm) {
    const clamped = THREE.MathUtils.clamp(Number(mm) || 50, 24, 135);
    // Keep apparent subject size at target roughly constant when changing focal length
    const prevTan = Math.tan(THREE.MathUtils.degToRad(persp.fov * 0.5));
    const newFov = focalLengthToFov(clamped);
    const newTan = Math.tan(THREE.MathUtils.degToRad(newFov * 0.5));
    const ratio = prevTan / Math.max(newTan, 1e-4);

    focalLength = clamped;
    persp.fov = newFov;
    persp.updateProjectionMatrix();

    // Gently move camera along view axis so framing matches real portrait lens compression!
    const offset = activeCamera.position.clone().sub(controls.target);
    const nextDist = THREE.MathUtils.clamp(offset.length() * ratio, controls.minDistance, controls.maxDistance);
    offset.setLength(nextDist);
    activeCamera.position.copy(controls.target).add(offset);
    persp.position.copy(activeCamera.position);
    ortho.position.copy(activeCamera.position);
    enforcePortraitFitOnActive();
    syncOrthoFrustum();
    controls.update();
  }

  function setProjection(nextMode) {
    const targetMode = nextMode === 'orthographic' ? 'orthographic' : 'perspective';
    if (targetMode === mode) return activeCamera;

    // Copy pose cleanly between perspective and orthographic camera
    const prevCam = activeCamera;
    mode = targetMode;
    if (mode === 'orthographic') {
      ortho.position.copy(prevCam.position);
      ortho.quaternion.copy(prevCam.quaternion);
      syncOrthoFrustum();
      activeCamera = ortho;
    } else {
      // Match perspective distance to current ortho visible height
      const halfH = (ortho.top - ortho.bottom) * 0.5 / Math.max(ortho.zoom, 1e-4);
      const dist = halfH / Math.tan(THREE.MathUtils.degToRad(persp.fov * 0.5));
      const dir = prevCam.position.clone().sub(controls.target).normalize();
      persp.position.copy(controls.target).addScaledVector(dir, THREE.MathUtils.clamp(dist, controls.minDistance, controls.maxDistance));
      persp.quaternion.copy(prevCam.quaternion);
      persp.updateProjectionMatrix();
      activeCamera = persp;
    }
    controls.object = activeCamera;
    controls.update();
    return activeCamera;
  }

  function goToPreset(name, instant = false, durationSec = 0.55) {
    const preset = CAMERA_PRESETS[name];
    if (!preset) return;
    activePresetName = name;
    userMoved = false;
    computePresetPose(name, _endPos, _endTarget);

    if (instant || durationSec <= 0) {
      transition = null;
      activeCamera.position.copy(_endPos);
      persp.position.copy(_endPos);
      ortho.position.copy(_endPos);
      controls.target.copy(_endTarget);
      syncOrthoFrustum();
      controls.update();
      return;
    }

    _startPos.copy(activeCamera.position);
    _startTarget.copy(controls.target);
    transition = {
      elapsed: 0,
      duration: durationSec,
    };
  }

  function update(dt = 1 / 60) {
    if (transition) {
      transition.elapsed += Math.min(dt, 0.05);
      const raw = THREE.MathUtils.clamp(transition.elapsed / transition.duration, 0, 1);
      const e = easeInOutCubic(raw);
      activeCamera.position.lerpVectors(_startPos, _endPos, e);
      controls.target.lerpVectors(_startTarget, _endTarget, e);
      persp.position.copy(activeCamera.position);
      ortho.position.copy(activeCamera.position);
      if (raw >= 1) transition = null;
    } else {
      enforcePortraitFitOnActive();
    }
    controls.update();
    if (mode === 'perspective') {
      ortho.position.copy(persp.position);
    } else {
      persp.position.copy(ortho.position);
      syncOrthoFrustum();
    }
  }

  function dispose() {
    controls.dispose();
  }

  return {
    get camera() {
      return activeCamera;
    },
    get mode() {
      return mode;
    },
    get focalLength() {
      return focalLength;
    },
    persp,
    ortho,
    controls,
    resize,
    setFocalLength,
    setProjection,
    goToPreset,
    setPreset: goToPreset,
    update,
    dispose,
  };
}
