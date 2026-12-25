/**
 * Autonomous life & performance controller for Avatar Studio.
 *
 * Drives deterministic, natural micro-motion without external dependencies:
 * - Asymmetric blinking (2.5-5.2 s stochastic interval, speech-pause blinks,
 *   subtle ±12 ms L/R lead, crisp 64-92 ms close, smooth 110-177 ms open)
 * - Conjugate eye saccades with micro-tremor, smooth damping, and VOR
 *   head-turn compensation (plus OpenXR eyelid follow-through deltas)
 * - Breathing (~0.27 Hz) and subtle speech-emphasis head nod & brow beats
 */

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

function easeInCubic(t) {
  return t * t * t;
}

function easeOutCubic(t) {
  const u = 1 - t;
  return 1 - u * u * u;
}

/**
 * Deterministic 32-bit LCG PRNG for repeatable animation & headless tests.
 * @param {number} seed
 */
function createPrng(seed = 1337) {
  let state = seed >>> 0;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
  return {
    next,
    range: (min, max) => min + (max - min) * next(),
    reset: (newSeed) => {
      state = newSeed >>> 0;
    },
  };
}

/**
 * Create an autonomous facial performance controller.
 * @param {number} [seed=1337]
 */
export function createPerformanceController(seed = 1337) {
  const rng = createPrng(seed);

  let enabled = true;
  const options = {
    blinks: true,
    saccades: true,
    breathing: true,
    headMotion: true,
  };

  let time = 0;

  // --- Blink state ---
  let blinkCooldown = rng.range(2.5, 5.2);
  let blinkPauseCooldown = 0;
  let wasSpeaking = false;
  let prevSpeechActive = false;
  let prevSpeechEnergy = 0;

  /** @type {{ elapsed: number, closeDur: number, holdDur: number, openDur: number, leadL: number, leadR: number, amp: number, pendingDouble: boolean } | null} */
  let activeBlink = null;
  let doubleBlinkTimer = -1;
  let blinkL = 0;
  let blinkR = 0;

  // --- Saccade & gaze state ---
  let saccadeTimer = rng.range(1.4, 2.8);
  let isFixatedAway = false;
  let targetGazeX = 0;
  let targetGazeY = 0;
  let currentGazeX = 0;
  let currentGazeY = 0;
  let gazeX = 0;
  let gazeY = 0;

  // --- Head & emphasis state ---
  let headYaw = 0;
  let headPitch = 0;
  let headRoll = 0;
  let driftYaw = 0;
  let driftPitch = 0;
  let driftRoll = 0;
  let targetDriftYaw = 0;
  let targetDriftPitch = 0;
  let targetDriftRoll = 0;
  let driftTimer = rng.range(2.2, 4.6);

  let nodImpulse = 0;
  let nodVel = 0;
  let browBeat = 0;

  /** @type {Record<string, number>} */
  const expressions = {};

  function scheduleNextBlink() {
    blinkCooldown = rng.range(2.5, 5.2);
  }

  function startBlink(amp = 1.0, allowDouble = true) {
    const closeDur = rng.range(0.064, 0.092);
    const holdDur = rng.range(0.012, 0.028);
    const openDur = rng.range(0.110, 0.177);
    // Subtle asymmetric lead within ±12 ms
    const lead = rng.range(-0.012, 0.012);
    const leadL = lead > 0 ? lead : 0;
    const leadR = lead < 0 ? -lead : 0;
    const pendingDouble = allowDouble && rng.next() < 0.14;

    activeBlink = {
      elapsed: 0,
      closeDur,
      holdDur,
      openDur,
      leadL,
      leadR,
      amp,
      pendingDouble,
    };
  }

  function evaluateSingleEyeBlink(localT, closeDur, holdDur, openDur, amp) {
    if (localT <= 0) return 0;
    if (localT < closeDur) {
      return amp * easeInCubic(localT / closeDur);
    }
    const holdEnd = closeDur + holdDur;
    if (localT < holdEnd) {
      return amp;
    }
    const openEnd = holdEnd + openDur;
    if (localT < openEnd) {
      return amp * (1 - easeOutCubic((localT - holdEnd) / openDur));
    }
    return 0;
  }

  function updateBlinks(dt, speechSignal) {
    if (!options.blinks) {
      activeBlink = null;
      doubleBlinkTimer = -1;
      blinkL = 0;
      blinkR = 0;
      return;
    }

    blinkPauseCooldown = Math.max(0, blinkPauseCooldown - dt);

    const speechActive = Boolean(speechSignal && speechSignal.active);
    const speechEnergy = speechSignal && Number.isFinite(speechSignal.energy) ? speechSignal.energy : 0;

    // Speech-pause-triggered blink: falling edge from energetic speech to pause or end
    const enteredPause =
      (prevSpeechActive && !speechActive) ||
      (speechActive && prevSpeechEnergy > 0.28 && speechEnergy < 0.08 && wasSpeaking);

    if (speechActive && speechEnergy > 0.25) {
      wasSpeaking = true;
    }
    if (!speechActive) {
      wasSpeaking = false;
    }

    if (enteredPause && !activeBlink && blinkPauseCooldown <= 0 && rng.next() < 0.65) {
      startBlink(rng.range(0.92, 1.0), false);
      blinkPauseCooldown = rng.range(1.6, 2.8);
      scheduleNextBlink();
    }

    prevSpeechActive = speechActive;
    prevSpeechEnergy = speechEnergy;

    // Stochastic timer blink
    if (!activeBlink) {
      if (doubleBlinkTimer >= 0) {
        doubleBlinkTimer -= dt;
        if (doubleBlinkTimer <= 0) {
          startBlink(rng.range(0.84, 0.96), false);
          doubleBlinkTimer = -1;
        }
      } else {
        blinkCooldown -= dt;
        if (blinkCooldown <= 0) {
          startBlink(1.0, true);
          scheduleNextBlink();
        }
      }
    }

    if (activeBlink) {
      activeBlink.elapsed += dt;
      blinkL = evaluateSingleEyeBlink(
        activeBlink.elapsed - activeBlink.leadL,
        activeBlink.closeDur,
        activeBlink.holdDur,
        activeBlink.openDur,
        activeBlink.amp,
      );
      blinkR = evaluateSingleEyeBlink(
        activeBlink.elapsed - activeBlink.leadR,
        activeBlink.closeDur,
        activeBlink.holdDur,
        activeBlink.openDur,
        activeBlink.amp,
      );

      const maxTotal =
        Math.max(activeBlink.leadL, activeBlink.leadR) +
        activeBlink.closeDur +
        activeBlink.holdDur +
        activeBlink.openDur;

      if (activeBlink.elapsed >= maxTotal) {
        const shouldDouble = activeBlink.pendingDouble;
        activeBlink = null;
        blinkL = 0;
        blinkR = 0;
        if (shouldDouble) {
          doubleBlinkTimer = rng.range(0.16, 0.26);
        }
      }
    } else {
      blinkL = 0;
      blinkR = 0;
    }
  }

  function updateHeadMotion(dt, speechSignal) {
    // Breathing cycle (~0.27 Hz with subtle secondary harmonic so it feels organic)
    const breathPhase = time * 0.27 * Math.PI * 2;
    const breathSlow = Math.sin(time * 0.11 * Math.PI * 2 + 1.3);
    const breathPitch = options.breathing ? Math.sin(breathPhase) * 0.011 + breathSlow * 0.004 : 0;
    const breathRoll = options.breathing ? Math.sin(breathPhase * 0.5 + 0.7) * 0.005 : 0;

    if (options.headMotion) {
      driftTimer -= dt;
      if (driftTimer <= 0) {
        const speaking = Boolean(speechSignal && speechSignal.active);
        const rangeScale = speaking ? 1.35 : 1.0;
        targetDriftYaw = rng.range(-0.045, 0.045) * rangeScale;
        targetDriftPitch = rng.range(-0.025, 0.025) * rangeScale;
        targetDriftRoll = rng.range(-0.028, 0.028) * rangeScale;
        driftTimer = speaking ? rng.range(1.4, 2.8) : rng.range(2.6, 5.2);
      }

      const driftAlpha = 1 - Math.exp(-dt * 1.45);
      driftYaw += (targetDriftYaw - driftYaw) * driftAlpha;
      driftPitch += (targetDriftPitch - driftPitch) * driftAlpha;
      driftRoll += (targetDriftRoll - driftRoll) * driftAlpha;

      // Subtle speech-emphasis nod beats (critically-damped spring)
      const emphasis =
        speechSignal && speechSignal.active && Number.isFinite(speechSignal.emphasis)
          ? speechSignal.emphasis
          : 0;
      const energy =
        speechSignal && speechSignal.active && Number.isFinite(speechSignal.energy)
          ? speechSignal.energy
          : 0;

      if (emphasis > 0.18) {
        nodVel += (emphasis * 0.18 + energy * 0.04) * dt * 16;
        browBeat = Math.max(browBeat, clamp(emphasis * 0.34, 0, 0.32));
      }

      const springK = 36;
      const damping = 10.5;
      const accel = -springK * nodImpulse - damping * nodVel;
      nodVel += accel * dt;
      nodImpulse += nodVel * dt;
      browBeat *= Math.exp(-dt * 4.5);
    } else {
      const decay = Math.exp(-dt * 6);
      driftYaw *= decay;
      driftPitch *= decay;
      driftRoll *= decay;
      nodImpulse *= decay;
      nodVel *= decay;
      browBeat *= decay;
    }

    headYaw = driftYaw;
    headPitch = breathPitch + driftPitch + nodImpulse;
    headRoll = breathRoll + driftRoll + (options.headMotion ? Math.sin(time * 0.43) * 0.004 : 0);
  }

  function updateSaccades(dt) {
    if (!options.saccades) {
      const decay = Math.exp(-dt * 8);
      currentGazeX *= decay;
      currentGazeY *= decay;
      gazeX = currentGazeX;
      gazeY = currentGazeY;
      return;
    }

    saccadeTimer -= dt;
    if (saccadeTimer <= 0) {
      if (isFixatedAway) {
        // Return toward viewer for longer steady dwell
        isFixatedAway = false;
        targetGazeX = rng.range(-0.04, 0.04);
        targetGazeY = rng.range(-0.03, 0.03);
        saccadeTimer = rng.range(1.8, 4.0);
      } else {
        // Brief quick fixation away
        isFixatedAway = true;
        const angle = rng.range(0, Math.PI * 2);
        const radius = rng.range(0.09, 0.24);
        targetGazeX = Math.cos(angle) * radius;
        targetGazeY = Math.sin(angle) * radius * 0.68;
        saccadeTimer = rng.range(0.55, 1.45);
      }
    }

    // Fast ballistic saccade damping
    const saccadeAlpha = 1 - Math.exp(-dt * 18);
    currentGazeX += (targetGazeX - currentGazeX) * saccadeAlpha;
    currentGazeY += (targetGazeY - currentGazeY) * saccadeAlpha;

    // Subtle organic micro-tremor (non-repeating ratio frequencies)
    const microX = Math.sin(time * 6.7) * 0.0035 + Math.sin(time * 11.3 + 1.2) * 0.0022;
    const microY = Math.cos(time * 5.9 + 0.5) * 0.0030 + Math.sin(time * 13.1 + 2.4) * 0.0018;

    // VOR head-turn compensation: eyes counter-rotate so gaze stays natural
    const vorX = -headYaw * 0.52;
    const vorY = headPitch * 0.42;

    gazeX = clamp(currentGazeX + microX + vorX, -0.55, 0.55);
    gazeY = clamp(currentGazeY + microY + vorY, -0.45, 0.45);
  }

  function rebuildExpressions() {
    for (const k of Object.keys(expressions)) {
      delete expressions[k];
    }

    if (blinkL > 0.001) expressions.eyes_closed_l = clamp(blinkL, 0, 1);
    if (blinkR > 0.001) expressions.eyes_closed_r = clamp(blinkR, 0, 1);

    // Subtle lid tighten follow-through near peak blink
    if (blinkL > 0.2) expressions.lid_tightener_l = clamp(blinkL * 0.09, 0, 0.12);
    if (blinkR > 0.2) expressions.lid_tightener_r = clamp(blinkR * 0.09, 0, 0.12);

    // Unified gaze convention across Avatar Studio:
    //   gaze.x > 0 -> avatar looks LEFT  (+X world, viewer's right) -> eyes_look_left_l/r
    //   gaze.x < 0 -> avatar looks RIGHT (-X world, viewer's left)  -> eyes_look_right_l/r
    //   gaze.y > 0 -> avatar looks UP    (+Y world)                 -> eyes_look_up_l/r
    //   gaze.y < 0 -> avatar looks DOWN  (-Y world)                 -> eyes_look_down_l/r
    const lookUp = clamp(gazeY * 1.1, 0, 1);
    const lookDown = clamp(-gazeY * 1.1, 0, 1);
    const lookLeft = clamp(gazeX * 1.1, 0, 1);
    const lookRight = clamp(-gazeX * 1.1, 0, 1);

    if (lookUp > 0.01) {
      expressions.eyes_look_up_l = lookUp;
      expressions.eyes_look_up_r = lookUp;
    }
    if (lookDown > 0.01) {
      expressions.eyes_look_down_l = lookDown;
      expressions.eyes_look_down_r = lookDown;
    }
    if (lookLeft > 0.01) {
      expressions.eyes_look_left_l = lookLeft;
      expressions.eyes_look_left_r = lookLeft;
    }
    if (lookRight > 0.01) {
      expressions.eyes_look_right_l = lookRight;
      expressions.eyes_look_right_r = lookRight;
    }

    // Subtle speech-emphasis brow beat
    if (browBeat > 0.01) {
      expressions.inner_brow_raiser_l = browBeat;
      expressions.inner_brow_raiser_r = browBeat;
      expressions.outer_brow_raiser_l = browBeat * 0.65;
      expressions.outer_brow_raiser_r = browBeat * 0.65;
    }
  }

  return {
    setEnabled(flag) {
      enabled = Boolean(flag);
      if (!enabled) {
        activeBlink = null;
        doubleBlinkTimer = -1;
        blinkL = 0;
        blinkR = 0;
        headYaw = 0;
        headPitch = 0;
        headRoll = 0;
        gazeX = 0;
        gazeY = 0;
        browBeat = 0;
        for (const k of Object.keys(expressions)) delete expressions[k];
      }
    },

    setOptions(next = {}) {
      if (typeof next.blinks === 'boolean') options.blinks = next.blinks;
      if (typeof next.saccades === 'boolean') options.saccades = next.saccades;
      if (typeof next.breathing === 'boolean') options.breathing = next.breathing;
      if (typeof next.headMotion === 'boolean') options.headMotion = next.headMotion;
    },

    triggerBlink() {
      if (!enabled || !options.blinks) return;
      startBlink(1.0, false);
      scheduleNextBlink();
    },

    update(dt, speechSignal = null) {
      const safeDt = Number.isFinite(dt) ? clamp(dt, 0, 0.1) : 0;
      if (!enabled) return this.getPose();

      time += safeDt;
      updateBlinks(safeDt, speechSignal);
      updateHeadMotion(safeDt, speechSignal);
      updateSaccades(safeDt);
      rebuildExpressions();
      return this.getPose();
    },

    getPose() {
      return {
        expressions: { ...expressions },
        headPose: {
          yaw: headYaw,
          pitch: headPitch,
          roll: headRoll,
        },
        gaze: {
          x: gazeX,
          y: gazeY,
        },
        blinkL,
        blinkR,
      };
    },

    reset(newSeed = seed) {
      rng.reset(newSeed);
      time = 0;
      activeBlink = null;
      doubleBlinkTimer = -1;
      blinkL = 0;
      blinkR = 0;
      scheduleNextBlink();
      blinkPauseCooldown = 0;
      wasSpeaking = false;
      prevSpeechActive = false;
      prevSpeechEnergy = 0;
      saccadeTimer = rng.range(1.4, 2.8);
      isFixatedAway = false;
      targetGazeX = 0;
      targetGazeY = 0;
      currentGazeX = 0;
      currentGazeY = 0;
      gazeX = 0;
      gazeY = 0;
      headYaw = 0;
      headPitch = 0;
      headRoll = 0;
      driftYaw = 0;
      driftPitch = 0;
      driftRoll = 0;
      targetDriftYaw = 0;
      targetDriftPitch = 0;
      targetDriftRoll = 0;
      driftTimer = rng.range(2.2, 4.6);
      nodImpulse = 0;
      nodVel = 0;
      browBeat = 0;
      for (const k of Object.keys(expressions)) delete expressions[k];
    },
  };
}
