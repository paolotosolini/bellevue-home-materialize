import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { makeRevealUniforms, makeRevealModifier, RevealController } from "./reveal.js";
import { GestureInterpreter, startHandTracking } from "./gestures.js";

const $ = (id) => document.getElementById(id);
// all assets resolve against the page's base (works at / in dev and /<repo>/ on GitHub Pages)
const BASE = new URL(import.meta.env.BASE_URL, location.href).href;
const [cfg, lodFiles] = await Promise.all(
  ["scene.json", "scans/lod.json"].map(async (f) => (await fetch(BASE + f)).json()),
);
let splash = true; // the loading/tutorial screen is up: gestures are recognised but don't move you

// ------------------------------------------------------------------ renderer / scene
const renderer = new THREE.WebGLRenderer({ antialias: false });
const qs = new URLSearchParams(location.search);
// render resolution adapts to the frame rate (see the frame loop)
const res = { ratio: Math.min(window.devicePixelRatio, 1.25), min: 0.6, max: Math.min(window.devicePixelRatio, 1.5) };
renderer.setPixelRatio(res.ratio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.domElement.className = "three";
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0f12);
const camera = new THREE.PerspectiveCamera(70, window.innerWidth / window.innerHeight, 0.05, 200);
camera.rotation.order = "YXZ";
// LoD: Spark keeps only the ~2.5M splats that matter for the current view (instead of 6M / 11.6M)
const spark = new SparkRenderer({
  renderer,
  lodSplatScale: Number(qs.get("lod")) || 1.0,
  lodRenderScale: 1.5, // skip sub-1.5-pixel splats
});
scene.add(spark);

// the scans live in a group that levels the house (world up = +Y, floor at cfg.floorY)
const group = new THREE.Group();
group.quaternion.fromArray(cfg.groupQuaternion);
scene.add(group);

const U = makeRevealUniforms();
const fp = cfg.footprint;

// tiny preview of the empty house (~3 MB): on screen within a second, behind the splash
const preview = new SplatMesh({ url: BASE + cfg.scans.preview, lod: false });
group.add(preview);

// the full scans load in the background; until they're ready, a stand-in reveal controller
const scans = {};
const progress = { empty: 0, staged: 0 };
const loaded = { empty: false, staged: false };
function showProgress() {
  for (const name of ["empty", "staged"]) {
    const el = $(name === "empty" ? "stepEmpty" : "stepStaged");
    el.querySelector("b").textContent = loaded[name] ? "✓" : `${Math.round(progress[name] * 100)}%`;
    el.classList.toggle("done", loaded[name]);
    el.classList.toggle("active", !loaded[name] && progress[name] > 0 && progress[name] < 1);
  }
  const downloaded = progress.empty >= 1 && progress.staged >= 1;
  const ready = loaded.empty && loaded.staged;
  $("stepDetail").classList.toggle("active", downloaded && !ready);
  $("stepDetail").classList.toggle("done", ready);
  $("loadBar").style.width = `${Math.round(((progress.empty + progress.staged) / 2) * 85 + (ready ? 15 : 0))}%`;
}
// each scan is one SPZ with a precomputed LoD tree (bake-lod.html), cut into parts to fit GitHub's
// file limit: fetch the parts one after another and stream them into Spark as a single file
function partsStream({ parts }, onBytes) {
  let next = 0, reader = null;
  return new ReadableStream({
    async pull(ctrl) {
      for (;;) {
        if (!reader) {
          if (next >= parts.length) return ctrl.close();
          const res = await fetch(BASE + "scans/" + parts[next++]);
          if (!res.ok) throw new Error(`${parts[next - 1]}: HTTP ${res.status}`);
          reader = res.body.getReader();
        }
        const { done, value } = await reader.read();
        if (done) { reader = null; continue; }
        onBytes(value.length);
        return ctrl.enqueue(value);
      }
    },
  });
}
for (const name of ["empty", "staged"]) {
  const r = makeRevealModifier(U);
  const file = lodFiles[name];
  let got = 0;
  const mesh = new SplatMesh({
    stream: partsStream(file, (n) => { got += n; progress[name] = got / file.bytes; showProgress(); }),
    streamLength: file.bytes,
    fileType: "spz",
    lod: true, // uses the tree in the file: nothing is built here
    objectModifier: r.modifier,
  });
  mesh.visible = false;
  group.add(mesh);
  scans[name] = { mesh, side: r.side, trail: r.trail };
  mesh.initialized.then(() => { loaded[name] = true; progress[name] = 1; showProgress(); });
}
let reveal = { busy: true, current: "empty", update() {}, start() { return false; } };
Promise.all(Object.values(scans).map((s) => s.mesh.initialized)).then(() => {
  reveal = new RevealController(U, scans, { duration: 3.2 });
  group.remove(preview);
  preview.dispose?.();
  $("enterBtn").disabled = false;
  $("enterBtn").textContent = "Enter the house →";
  $("splashNote").textContent = "Ready.";
});
showProgress();

// ------------------------------------------------------------------ walls (5 cm map from the empty scan)
const W = cfg.walls;
const wallBits = Uint8Array.from(atob(W.bits), (c) => c.charCodeAt(0));
function isWall(x, z) {
  const i = Math.floor((x - W.x0) / W.cell), k = Math.floor((z - W.z0) / W.cell);
  if (i < 0 || k < 0 || i >= W.nx || k >= W.nz) return true; // outside the house box
  const n = k * W.nx + i;
  return (wallBits[n >> 3] >> (7 - (n & 7))) & 1;
}
// floor height per cell (the house has a sunken room ~0.55 m down): metres relative to cfg.floorY
const floorCm = new Int8Array(Uint8Array.from(atob(cfg.floor.cm), (c) => c.charCodeAt(0)).buffer);
function floorAt(x, z) {
  const i = THREE.MathUtils.clamp(Math.floor((x - W.x0) / W.cell), 0, W.nx - 1);
  const k = THREE.MathUtils.clamp(Math.floor((z - W.z0) / W.cell), 0, W.nz - 1);
  return floorCm[k * W.nx + i] / 100;
}
const CLEAR = 0.15; // hard limit: the eye never gets closer to a wall (doorways in the map are narrow)
const COMFORT = 0.35; // while walking, walls closer than this gently push you away
function blocked(x, z) {
  for (let a = 0; a < 8; a++) {
    const t = (a / 8) * Math.PI * 2;
    if (isWall(x + Math.cos(t) * CLEAR, z + Math.sin(t) * CLEAR)) return true;
  }
  return isWall(x, z);
}
// furthest free point along a straight path
function freeAlong(from, to) {
  const d = Math.hypot(to.x - from.x, to.z - from.z);
  const n = Math.max(1, Math.ceil(d / 0.05));
  let last = { x: from.x, z: from.z };
  for (let s = 1; s <= n; s++) {
    const x = from.x + ((to.x - from.x) * s) / n, z = from.z + ((to.z - from.z) * s) / n;
    if (blocked(x, z)) break;
    last = { x, z };
  }
  return last;
}

// ------------------------------------------------------------------ camera
// eye height above the floor: ?eye=1.5 in the URL, or R / F keys at runtime
let eyeHeight = Number(qs.get("eye")) || 1.4;
// (walking is limited to the main floor, which is level: a fixed height avoids bobbing on the
// few-cm noise of the per-cell floor map)
const eyeAt = () => cfg.floorY + eyeHeight;
function setEyeHeight(h) {
  eyeHeight = THREE.MathUtils.clamp(h, 0.9, 1.9);
  cam.pos.y = eyeAt(cam.pos.x, cam.pos.z);
  status(`eye height ${eyeHeight.toFixed(2)} m`);
}
const cam = { pos: new THREE.Vector3().fromArray(cfg.start.position), yaw: 0, pitch: 0, glide: null };
cam.pos.y = eyeAt(cam.pos.x, cam.pos.z);
{
  const d = new THREE.Vector3().fromArray(cfg.start.lookAt).sub(cam.pos);
  cam.yaw = Math.atan2(-d.x, -d.z);
}
// the view stays level (a hair below the horizon): you only turn left/right, so you can't
// get stuck staring at the floor or the ceiling
cam.pitch = THREE.MathUtils.degToRad(-4);
function applyCamera() {
  camera.position.copy(cam.pos);
  camera.rotation.set(cam.pitch, cam.yaw, 0);
}
applyCamera();

const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -cfg.floorY);
const raycaster = new THREE.Raycaster();
// screen point (0..1, 0..1) -> floor hit within 15 m, else null
function floorHit(p) {
  raycaster.setFromCamera(new THREE.Vector2(p.x * 2 - 1, -(p.y * 2 - 1)), camera);
  const hit = new THREE.Vector3();
  if (!raycaster.ray.intersectPlane(floorPlane, hit)) return null;
  if (hit.distanceTo(camera.position) > 15) return null;
  return hit;
}

function glideTo(hit) {
  const stop = freeAlong(cam.pos, hit);
  const dist = Math.hypot(stop.x - cam.pos.x, stop.z - cam.pos.z);
  if (dist < 0.1) { status("can't go there (wall)"); return; }
  cam.glide = { from: cam.pos.clone(), to: new THREE.Vector3(stop.x, 0, stop.z), t: 0,
                dur: Math.max(0.6, dist / 1.6) };
}

// ------------------------------------------------------------------ reveal
function revealAt(target, p) {
  if (reveal.busy) return;
  let origin = p ? floorHit(p) : null;
  if (!origin) {
    origin = new THREE.Vector3(0, 0, -3).applyEuler(camera.rotation).add(camera.position);
  }
  origin.y = cfg.floorY + 1.0; // grow from mid-height
  let reach = 0;
  for (const x of [fp.xMin, fp.xMax]) for (const z of [fp.zMin, fp.zMax]) {
    reach = Math.max(reach, Math.hypot(x - origin.x, z - origin.z, 2.5));
  }
  const local = group.worldToLocal(origin.clone());
  if (reveal.start(target, local, reach)) {
    cam.glide = null;
    status(target === "staged" ? "materializing…" : "emptying…");
  }
}
function setModeLabel() {
  const el = $("modeLabel");
  el.textContent = reveal.current.toUpperCase();
  el.className = reveal.current === "staged" ? "staged" : "";
}

// ------------------------------------------------------------------ HUD helpers
let statusTimer;
function status(s, sticky = false) {
  $("status").textContent = s;
  clearTimeout(statusTimer);
  if (!sticky) statusTimer = setTimeout(() => {
    $("status").textContent = handsOn ? "Hand control on — see Gestures" :
      "Keyboard: ↑/W walk · ←/→ turn · drag to turn · Space materialize · R/F eye height · H hands";
  }, 2500);
}
function setArm(p) {
  $("arm").classList.toggle("hidden", p <= 0.01);
  $("armFill").style.strokeDashoffset = String(251.3 * (1 - Math.min(1, p)));
}

// ------------------------------------------------------------------ gestures
const look = { yaw: 0 };
const walk = { steer: null, v: 0, heading: 0 }; // steer -1..1 while pinching, null otherwise
const tick = (id) => $(id).classList.add("done");
const gestures = new GestureInterpreter({
  walk: (steer) => { walk.steer = splash ? null : steer; },
  look: (dx) => { look.yaw = splash ? 0 : -dx * 1.4; },
  // "toggle" = the other scan
  reveal: (target, p) => {
    if (splash) return;
    revealAt(target === "toggle" ? (reveal.current === "empty" ? "staged" : "empty") : target, p);
  },
  status: (s) => {
    $("gesture").textContent = s;
    if (!splash) return;
    // the splash's warm-up cards tick off as each gesture is recognised
    if (s === "walking") tick("gWalk");
    if (s.startsWith("turning")) tick("gTurn");
    if (s.startsWith("👍 switching")) tick("gThumb");
  },
  arm: (p) => setArm(p),
});
let handsOn = false, stopHands = null, lastHandsT = 0;
const overlay = $("overlay").getContext("2d");
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function drawHands(raw, hands) {
  const c = overlay, w = 320, h = 240;
  c.clearRect(0, 0, w, h);
  raw.forEach((lm) => {
    c.strokeStyle = "rgba(242,194,122,.9)"; c.lineWidth = 2;
    for (const [a, b] of BONES) {
      c.beginPath(); c.moveTo((1 - lm[a].x) * w, lm[a].y * h); c.lineTo((1 - lm[b].x) * w, lm[b].y * h); c.stroke();
    }
  });
  c.fillStyle = "#fff"; c.font = "12px system-ui";
  hands.forEach((hd) => c.fillText(hd.pose, hd.palm.x * w - 12, hd.palm.y * h + 24));
}
async function toggleHands() {
  if (handsOn) {
    stopHands?.(); stopHands = null; handsOn = false;
    $("cam").classList.add("hidden"); $("handBtn").textContent = "Enable hand control";
    return;
  }
  $("handBtn").textContent = "Starting camera…";
  try {
    $("cam").classList.remove("hidden");
    stopHands = await startHandTracking($("video"), (hands, raw) => {
      const t = performance.now() / 1000;
      const dt = Math.min(0.1, t - (lastHandsT || t)); lastHandsT = t;
      look.yaw = 0;
      gestures.update(hands, t, dt);
      drawHands(raw, hands);
    });
    handsOn = true; $("handBtn").textContent = "Disable hand control";
    status("Hand control on — see Gestures");
  } catch (err) {
    console.error(err);
    $("cam").classList.add("hidden");
    $("handBtn").textContent = "Enable hand control";
    status(`Camera / hand tracking unavailable: ${err.message || err}`, true);
  }
}
$("handBtn").addEventListener("click", toggleHands);
$("camBtn").addEventListener("click", async () => {
  $("camBtn").disabled = true; $("camBtn").textContent = "Starting camera…";
  await toggleHands();
  $("camBtn").textContent = handsOn ? "Camera on — try the moves" : "Camera unavailable — use the keyboard";
});
function enter() {
  if (!splash || !(reveal instanceof RevealController)) return; // not loaded yet
  splash = false;
  document.body.classList.remove("splash");
  $("loading").classList.add("hidden");
  // back to the start pose (the splash slowly looked around)
  const d = new THREE.Vector3().fromArray(cfg.start.lookAt).sub(cam.pos);
  cam.yaw = Math.atan2(-d.x, -d.z);
  setModeLabel();
  status(handsOn ? "Hand control on — see Gestures" : "Keyboard: ↑/W walk · ←/→ turn · drag to turn · Space materialize · H hands");
}
$("enterBtn").addEventListener("click", enter);

// ------------------------------------------------------------------ keyboard + mouse fallback
const keys = new Set();
window.addEventListener("keydown", (e) => {
  if (e.repeat) return;
  if (splash) { if (e.code === "Enter") enter(); return; }
  keys.add(e.code);
  if (e.code === "Space") { revealAt(reveal.current === "empty" ? "staged" : "empty", { x: 0.5, y: 0.62 }); e.preventDefault(); }
  if (e.code === "KeyH") toggleHands();
  if (e.code === "KeyR") setEyeHeight(eyeHeight + 0.05);
  if (e.code === "KeyF") setEyeHeight(eyeHeight - 0.05);
});
window.addEventListener("keyup", (e) => keys.delete(e.code));
let drag = null;
renderer.domElement.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; });
window.addEventListener("pointerup", () => { drag = null; });
window.addEventListener("pointermove", (e) => {
  if (!drag) return;
  cam.yaw -= (e.clientX - drag.x) * 0.004;
  drag = { x: e.clientX, y: e.clientY };
});
renderer.domElement.addEventListener("dblclick", (e) => {
  const hit = floorHit({ x: e.clientX / window.innerWidth, y: e.clientY / window.innerHeight });
  if (hit) glideTo(hit);
});
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ------------------------------------------------------------------ walking with wall avoidance
const WALK_SPEED = 1.2; // m/s
const LOOK_AHEAD = 0.5; // m: start steering around walls this early
const dirOf = (h) => ({ x: -Math.sin(h), z: -Math.cos(h) });
const freeAt = (h, d) => { const v = dirOf(h); return !blocked(cam.pos.x + v.x * d, cam.pos.z + v.z * d); };
// step along `heading`; if a wall is ahead, bend around it (trying small detours first, on the
// side you're steering toward, else the side with more room) and let the view follow the bend
const DETOURS = [0.25, 0.5, 0.8, 1.1, 1.4];
function walkStep(heading, dist, steer, dt) {
  let chosen = null;
  if (freeAt(heading, LOOK_AHEAD) && freeAt(heading, dist)) chosen = 0;
  else {
    for (const off of DETOURS) {
      let sides = steer > 0.1 ? [-1, 1] : steer < -0.1 ? [1, -1]
        : (freeAt(heading + off, LOOK_AHEAD * 2.5) ? [1, -1] : [-1, 1]);
      for (const sgn of sides) {
        if (freeAt(heading + sgn * off, LOOK_AHEAD) && freeAt(heading + sgn * off, dist)) { chosen = sgn * off; break; }
      }
      if (chosen !== null) break;
    }
  }
  if (chosen === null) {
    // boxed in: slide along whichever axis is free, else stop
    const v = dirOf(heading);
    if (!blocked(cam.pos.x + v.x * dist, cam.pos.z)) cam.pos.x += v.x * dist;
    else if (!blocked(cam.pos.x, cam.pos.z + v.z * dist)) cam.pos.z += v.z * dist;
    else walk.v = 0;
    return;
  }
  const v = dirOf(heading + chosen);
  const d = dist * Math.max(0.35, Math.cos(chosen)); // slow down on sharp detours
  cam.pos.x += v.x * d; cam.pos.z += v.z * d;
  // soft push away from nearby walls: keeps you off them in rooms, centres you in doorways
  let px = 0, pz = 0;
  for (let a = 0; a < 12; a++) {
    const t = (a / 12) * Math.PI * 2, cx = Math.cos(t), cz = Math.sin(t);
    for (const r of [0.2, 0.275, COMFORT]) {
      if (isWall(cam.pos.x + cx * r, cam.pos.z + cz * r)) { const w = 1 - r / (COMFORT + 0.05); px -= cx * w; pz -= cz * w; break; }
    }
  }
  const push = Math.min(1, Math.hypot(px, pz)) * 0.6 * dt; // up to 0.6 m/s sideways
  const pl = Math.hypot(px, pz) || 1;
  const nx = cam.pos.x + (px / pl) * push, nz = cam.pos.z + (pz / pl) * push;
  if (!blocked(nx, nz)) { cam.pos.x = nx; cam.pos.z = nz; }
  if (chosen) {
    cam.yaw += chosen * 1.2 * dt;     // view follows the detour
    walk.heading += chosen * 1.2 * dt;
  }
}

// ------------------------------------------------------------------ frame loop
const clock = new THREE.Timer();
let wasBusy = false;
const fps = { n: 0, t0: 0, value: 0 };
renderer.setAnimationLoop(() => {
  clock.update();
  const dt = Math.min(0.05, clock.getDelta());
  const t = clock.getElapsed();
  fps.n++;
  if (t - fps.t0 > 1) {
    fps.value = fps.n / (t - fps.t0); fps.n = 0; fps.t0 = t;
    // adaptive resolution: aim for 45-58 fps
    const r = fps.value < 45 ? res.ratio * 0.85 : fps.value > 58 ? res.ratio * 1.08 : res.ratio;
    const nr = THREE.MathUtils.clamp(r, res.min, res.max);
    if (Math.abs(nr - res.ratio) > 0.02) { res.ratio = nr; renderer.setPixelRatio(nr); }
  }

  // splash: slowly look around the (blurred) preview; nothing else moves
  if (splash) cam.yaw += 0.12 * dt;
  // turn (gesture joystick)
  cam.yaw += look.yaw * dt;
  // keyboard
  const turn = (keys.has("ArrowLeft") ? 1 : 0) - (keys.has("ArrowRight") ? 1 : 0);
  cam.yaw += turn * 1.4 * dt;
  // pinch walk: ease in to walking speed, ease out after release
  const walking = walk.steer !== null || keys.has("ArrowUp");
  const steer = walk.steer ?? 0;
  walk.v += ((walking ? WALK_SPEED : 0) - walk.v) * Math.min(1, dt * (walking ? 3 : 6));
  if (walking) {
    cam.glide = null;
    cam.yaw -= steer * 0.9 * dt;              // the view swings toward where you steer
    walk.heading = cam.yaw - steer * 0.45;    // and you head a bit further that way
  }
  if (walk.v > 0.01) walkStep(walk.heading, walk.v * dt, steer, dt);
  const fwd = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
  const strafe = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
  if (fwd || strafe) {
    cam.glide = null;
    const sp = 1.6 * dt;
    const dx = (-Math.sin(cam.yaw) * fwd + Math.cos(cam.yaw) * strafe) * sp;
    const dz = (-Math.cos(cam.yaw) * fwd - Math.sin(cam.yaw) * strafe) * sp;
    if (!blocked(cam.pos.x + dx, cam.pos.z)) cam.pos.x += dx;
    if (!blocked(cam.pos.x, cam.pos.z + dz)) cam.pos.z += dz;
  }
  // glide
  if (cam.glide) {
    const g = cam.glide;
    g.t = Math.min(1, g.t + dt / g.dur);
    const e = g.t < 0.5 ? 2 * g.t * g.t : 1 - Math.pow(-2 * g.t + 2, 2) / 2;
    const y = cam.pos.y;
    cam.pos.lerpVectors(g.from, g.to, e);
    cam.pos.y = y;
    if (g.t >= 1) cam.glide = null;
  }
  // eye height follows the floor (steps down into the sunken room), smoothed
  cam.pos.y += (eyeAt(cam.pos.x, cam.pos.z) - cam.pos.y) * Math.min(1, dt * 5);
  applyCamera();

  reveal.update(dt, t);
  if (wasBusy && !reveal.busy) { setModeLabel(); status(reveal.current === "staged" ? "staged" : "empty"); }
  wasBusy = reveal.busy;
  renderer.render(scene, camera);
});

// debugging / automated checks
window.app = { get reveal() { return reveal; }, get splash() { return splash; }, enter, loaded, progress,
  fps, floorAt, res, walk, walkStep, setEyeHeight, spark, cam, revealAt, glideTo, floorHit, gestures, isWall, blocked, scans, camera, cfg };

