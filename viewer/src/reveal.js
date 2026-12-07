// "Materialize" wave: a sphere grows from an origin. One scan is visible inside it, the other
// outside. Splats near the front turn into small glowing particles: the incoming scan's splats
// settle into place as the front passes, the outgoing scan's splats drift up and fade behind it.
import * as THREE from "three";
import { dyno } from "@sparkjsdev/spark";

const {
  dynoBlock, Gsplat, splitGsplat, combineGsplat, dynoFloat, dynoVec3, dynoConst,
  distance, sub, add, mul, smoothstep, mix, select, greaterThan, hashVec3, hashFloat,
  sin,
} = dyno;

const f = (x) => dynoConst("float", x);

// Uniforms shared by both scans (object space of the splat files = the scans' group space).
export function makeRevealUniforms() {
  return {
    origin: dynoVec3(new THREE.Vector3()),
    radius: dynoFloat(1e4),
    band: dynoFloat(0.45),
    time: dynoFloat(0),
  };
}

// Per scan: side = -1 -> visible INSIDE the sphere, +1 -> visible OUTSIDE.
// trail = 1 -> splats just behind the front linger as drifting particles (outgoing scan).
export function makeRevealModifier(U) {
  const side = dynoFloat(-1);
  const trail = dynoFloat(0);
  const modifier = dynoBlock({ gsplat: Gsplat }, { gsplat: Gsplat }, ({ gsplat }) => {
    const { center, scales, rgb, opacity, index } = splitGsplat(gsplat).outputs;
    const s = mul(sub(distance(center, U.origin), U.radius), side); // > 0: visible side
    const visible = greaterThan(s, f(0));
    // 1 at the front, 0 one band-width into the visible side
    const eVis = sub(f(1), smoothstep(f(0), U.band, s));
    // hidden side: 1 at the front, 0 one band-width behind it (only for the outgoing scan)
    const eHid = mul(smoothstep(mul(U.band, f(-1)), f(0), s), trail);
    const e = select(visible, eVis, eHid);

    const h = hashFloat(index);
    const rnd = sub(mul(hashVec3(index), f(2)), f(1)); // -1..1 per splat
    const twinkle = add(f(0.55), mul(f(0.45), sin(add(mul(U.time, f(9)), mul(h, f(40))))));
    const drift = select(visible, mul(eVis, f(0.18)), add(mul(sub(f(1), eHid), f(0.7)), f(0.08)));
    const up = mul(dynoConst("vec3", new THREE.Vector3(0, 1, 0)), mul(drift, add(f(0.6), h)));
    const newCenter = add(center, add(mul(rnd, mul(drift, f(0.6))), up));

    const alphaVis = mul(opacity, mix(f(1), twinkle, eVis));
    const alphaHid = mul(opacity, mul(mul(eHid, eHid), twinkle)); // fade fast behind the front
    const newOpacity = select(visible, alphaVis, alphaHid);

    const glow = dynoConst("vec3", new THREE.Vector3(1.0, 0.86, 0.6));
    // trailing splats become bright motes, not smudges of their old colour
    const newRgb = mix(rgb, glow, select(visible, mul(e, f(0.85)), f(0.92)));
    const newScales = mul(scales, select(visible, mix(f(1), f(0.3), e), f(0.16)));

    return {
      gsplat: combineGsplat({ gsplat, center: newCenter, scales: newScales, rgb: newRgb,
                              opacity: newOpacity }),
    };
  });
  return { modifier, side, trail };
}

// Drives a transition between two scans that already carry reveal modifiers.
export class RevealController {
  constructor(U, scans, { duration = 3.2, maxRadius = 30 } = {}) {
    this.U = U;
    this.scans = scans; // { empty: {mesh, side, trail}, staged: {...} }
    this.duration = duration; // seconds for the front to cross the whole house
    this.maxRadius = maxRadius;
    this.current = "empty";
    this.active = null;
    this.setStatic("empty");
  }

  setStatic(name) {
    for (const [k, s] of Object.entries(this.scans)) {
      s.side.value = -1;
      s.trail.value = 0;
      s.mesh.visible = k === name;
      s.mesh.updateVersion();
    }
    this.U.radius.value = 1e4;
    this.current = name;
  }

  get busy() { return !!this.active; }

  // origin: THREE.Vector3 in the scans' group (object) space
  start(target, origin, reachRadius) {
    if (this.active || target === this.current) return false;
    const incoming = this.scans[target];
    const outgoing = this.scans[this.current];
    this.U.origin.value.copy(origin);
    this.U.radius.value = 0;
    incoming.side.value = -1; incoming.trail.value = 0; incoming.mesh.visible = true;
    outgoing.side.value = 1; outgoing.trail.value = 1; outgoing.mesh.visible = true;
    this.active = { target, incoming, outgoing, t0: null,
                    end: Math.min(this.maxRadius, reachRadius) + this.U.band.value * 2 };
    return true;
  }

  update(dt, time) {
    this.U.time.value = time;
    if (!this.active) return;
    const a = this.active;
    if (a.t0 === null) a.t0 = time;
    // time-based, so slow frames don't stretch it: slow start near you, faster further out
    const u = Math.min(1, (time - a.t0) / this.duration);
    this.U.radius.value = a.end * (0.35 * u + 0.65 * u * u);
    a.incoming.mesh.updateVersion();
    a.outgoing.mesh.updateVersion();
    if (this.U.radius.value >= a.end) {
      this.active = null;
      this.setStatic(a.target);
    }
  }
}
