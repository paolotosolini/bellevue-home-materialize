// Hand poses from MediaPipe landmarks, and the gesture rules on top of them.
// Screen coordinates: x 0..1 left->right as the user sees the mirrored preview, y 0..1 top->down.
//
// Navigation needs BOTH hands in view (a dead-man's switch: one hand touching your face,
// scratching or waving does nothing). Left/right = as seen in the mirrored preview.
//   both open                 -> walk forward
//   left fist + right open    -> turn right
//   left open + right fist    -> turn left
//   both fists (or hands down) -> stand still
// Staging (either hand, held ~0.6 s; a held pose, so hands moving or resting can't trigger it)
//   thumbs up                 -> toggle STAGED <-> EMPTY
//   to toggle again, drop the thumb first

const TIP = { thumb: 4, index: 8, middle: 12, ring: 16, pinky: 20 };
const PIP = { index: 6, middle: 10, ring: 14, pinky: 18 };

const d2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
// 3D distance in roughly isotropic units (x, y normalised by a 4:3 frame; MediaPipe z ~ x scale).
// Fingers pointing at the camera look short in 2D; in 3D they still read as extended.
const d3 = (a, b) => Math.hypot(a.x - b.x, (a.y - b.y) * 0.75, (a.z ?? 0) - (b.z ?? 0));

export function classifyHand(lm) {
  const wrist = lm[0];
  const scale = d2(wrist, lm[9]) || 1e-6; // wrist -> middle knuckle
  const ext = {};
  for (const f of ["index", "middle", "ring", "pinky"]) {
    ext[f] = d3(wrist, lm[TIP[f]]) > d3(wrist, lm[PIP[f]]) * 1.12;
  }
  const pinchDist = d2(lm[TIP.thumb], lm[TIP.index]) / scale;
  const nExt = ["index", "middle", "ring", "pinky"].filter((f) => ext[f]).length;
  let pose = "other";
  // pinch: thumb meets index tip *away from the palm* (in a fist the thumb also touches the
  // curled index, but the fingertip is tucked near the palm)
  const indexReach = d2(wrist, lm[TIP.index]) / scale;
  // thumb tip to the index base knuckle: large when the thumb is raised, small when pressed down
  const thumbGap = d2(lm[TIP.thumb], lm[5]) / scale;
  // thumbs up/down: fingers curled, thumb straight out and roughly vertical, its tip clearly the
  // highest (up) or lowest (down) point of the hand. Checked before "fist", which it resembles.
  const tv = { x: lm[TIP.thumb].x - lm[2].x, y: (lm[TIP.thumb].y - lm[2].y) * 0.75 };
  const tLen = Math.hypot(tv.x, tv.y);
  const others = lm.filter((_, i) => i !== TIP.thumb && i !== 3);
  const minY = Math.min(...others.map((q) => q.y)), maxY = Math.max(...others.map((q) => q.y));
  const thumbOut = nExt === 0 && tLen > 0.45 * scale;
  if (thumbOut && -tv.y > 0.75 * tLen && lm[TIP.thumb].y < minY - 0.15 * scale) pose = "thumbs_up";
  else if (thumbOut && tv.y > 0.75 * tLen && lm[TIP.thumb].y > maxY + 0.15 * scale) pose = "thumbs_down";
  else if (nExt === 4) pose = "open";
  else if (nExt === 0) pose = "fist";
  // point: index out, middle curled (ring/pinky often drift half-open in a relaxed point)
  else if (ext.index && !ext.middle) pose = "point";
  const mirror = (p) => ({ x: 1 - p.x, y: p.y });
  const palm = mirror({ x: (lm[0].x + lm[5].x + lm[17].x) / 3, y: (lm[0].y + lm[5].y + lm[17].y) / 3 });
  const pinchPt = mirror({ x: (lm[TIP.thumb].x + lm[TIP.index].x) / 2, y: (lm[TIP.thumb].y + lm[TIP.index].y) / 2 });
  return { pose, tip: mirror(lm[TIP.index]), palm, pinchPt, scale, pinchDist, thumbGap };
}

// 1-euro filter for jitter-free pointers
class OneEuro {
  constructor(minCutoff = 1.2, beta = 0.02, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff, x: null, dx: 0, t: null });
  }
  alpha(cutoff, dt) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
  filter(v, t) {
    if (this.x === null) { this.x = v; this.t = t; return v; }
    const dt = Math.max(1e-3, t - this.t); this.t = t;
    const dx = (v - this.x) / dt;
    this.dx += this.alpha(this.dCutoff, dt) * (dx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += this.alpha(cutoff, dt) * (v - this.x);
    return this.x;
  }
  reset() { this.x = null; }
}
class Filter2 {
  constructor(...a) { this.fx = new OneEuro(...a); this.fy = new OneEuro(...a); }
  filter(p, t) { return { x: this.fx.filter(p.x, t), y: this.fy.filter(p.y, t) }; }
  reset() { this.fx.reset(); this.fy.reset(); }
}

// per-hand pose debounce: a pose must hold `need` frames to take over
class PoseTracker {
  constructor(need = 4) { this.need = need; this.reset(); }
  reset() { this.pose = "none"; this.candidate = "none"; this.count = 0; }
  update(raw) {
    if (raw === this.candidate) this.count++;
    else { this.candidate = raw; this.count = 1; }
    if (this.count >= this.need) this.pose = raw;
    return this.pose;
  }
}

const THUMB_HOLD = 0.6; // s a thumbs up/down must be held to switch

const HOLD = 0.25; // s a two-hand command must hold before it acts

export class GestureInterpreter {
  constructor(handlers) {
    this.h = handlers; // { walk(steer | null), look(dx, dt), reveal(target, p), status(s), arm(progress) }
    this.track = { left: new PoseTracker(), right: new PoseTracker() };
    this.thumb = { pose: null, since: 0, lastSeen: -1 }; // the thumbs pose being held
    this.thumbLatched = null; // the pose that just fired; must be dropped before it fires again
    this.cmd = { name: "none", since: 0 };
    this.revealCooldownUntil = 0;
    this.state = "idle";
  }

  // hands: array of classifyHand() results sorted left->right on screen; t: seconds
  update(hands, t, dt) {
    // assign sides: with two hands, the screen-left one is the left hand; with one, by position
    const side = {};
    if (hands.length >= 2) { side.left = hands[0]; side.right = hands[hands.length - 1]; }
    else if (hands.length === 1) side[hands[0].palm.x < 0.5 ? "left" : "right"] = hands[0];
    const pose = {};
    for (const k of ["left", "right"]) {
      if (side[k]) pose[k] = this.track[k].update(side[k].pose);
      else { this.track[k].reset(); pose[k] = "none"; }
    }

    // thumbs up / down, held (either hand). Brief misreads (< 0.2 s) don't reset the hold.
    const th = hands.find((hd) => hd.pose === "thumbs_up");
    if (th) {
      if (th.pose !== this.thumb.pose || t - this.thumb.lastSeen > 0.2) this.thumb = { pose: th.pose, since: t, lastSeen: t };
      this.thumb.lastSeen = t;
    } else if (t - this.thumb.lastSeen > 0.2) {
      this.thumb.pose = null;
      this.thumbLatched = null;
    }
    if (this.thumb.pose) {
      this.stop(); this.cmd = { name: "none", since: 0 };
      if (this.thumbLatched === this.thumb.pose) { this.h.arm?.(0); return this.setState("👍"); }
      const prog = Math.min(1, (t - this.thumb.since) / THUMB_HOLD);
      this.h.arm?.(prog);
      if (prog >= 1) {
        this.thumbLatched = this.thumb.pose;
        this.h.arm?.(0);
        this.h.reveal?.("toggle", { x: 0.5, y: 0.62 });
        return this.setState("👍 switching");
      }
      return this.setState("hold 👍 to switch…");
    }
    this.h.arm?.(0);

    // two-hand navigation
    if (!side.left || !side.right) { this.stop(); this.cmd = { name: "none", since: 0 }; return this.setState(hands.length ? "show both hands to move" : "no hands"); }
    const L = pose.left, R = pose.right;
    let name = "still";
    if (L === "open" && R === "open") name = "walk";
    else if (L === "fist" && R === "open") name = "right";
    else if (L === "open" && R === "fist") name = "left";
    if (name !== this.cmd.name) this.cmd = { name, since: t };
    const held = t - this.cmd.since >= HOLD;
    if (!held || name === "still") {
      this.stop();
      return this.setState(name === "still" ? "standing" : "…");
    }
    if (name === "walk") { this.h.look?.(0, dt); this.h.walk?.(0); return this.setState("walking"); }
    this.h.walk?.(null);
    this.h.look?.(name === "right" ? 0.6 : -0.6, dt);
    return this.setState(name === "right" ? "turning →" : "turning ←");
  }

  stop() { this.h.walk?.(null); this.h.look?.(0, 0); }

  setState(s) {
    if (s !== this.state) { this.state = s; this.h.status?.(s); }
    return s;
  }
}

// MediaPipe wrapper: webcam -> landmarks -> classifyHand
export async function startHandTracking(video, onHands, base = new URL(import.meta.env.BASE_URL, location.href).href) {
  const { FilesetResolver, HandLandmarker } = await import("@mediapipe/tasks-vision");
  const vision = await FilesetResolver.forVisionTasks(base + "mediapipe");
  const landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: base + "models/hand_landmarker.task", delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.5,
  });
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" }, audio: false,
  });
  video.srcObject = stream;
  await video.play();
  let last = -1;
  let running = true;
  const loop = () => {
    if (!running) return;
    if (video.currentTime !== last && video.readyState >= 2) {
      last = video.currentTime;
      const res = landmarker.detectForVideo(video, performance.now());
      const raw = res.landmarks || [];
      onHands(raw.map(classifyHand).sort((a, b) => a.palm.x - b.palm.x), raw);
    }
    requestAnimationFrame(loop);
  };
  loop();
  return () => { running = false; stream.getTracks().forEach((t) => t.stop()); landmarker.close(); };
}
