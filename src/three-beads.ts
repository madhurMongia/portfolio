import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  IcosahedronGeometry,
  InstancedMesh,
  Matrix4,
  MeshStandardMaterial,
  Points,
  PointsMaterial,
  SRGBColorSpace,
  Vector3,
  type Object3D,
} from 'three';

/**
 * Event tokens: small brass beads, one per simulated event.
 *
 *   arrive    the bead rides its lane on the routing bed, climbs the riser and enters an
 *             ingest port; it then waits in the outbox (the pucks show how many wait)
 *   dispatch  it leaves the outbox for the dispatcher and rides the rotor while the call
 *             is in flight
 *   deliver   it spirals off the rotor and out through the dispatch window
 *
 * Points are anchored in their layer's local space, so tokens follow the modules when the
 * instrument opens. The inbound leg always takes exactly `transit` seconds, which is the
 * delay the scene adds to an event's later steps: the picture is the model's own timeline,
 * shifted by one constant transport time.
 */

export interface BeadRig {
  base: Object3D;
  ingress: Object3D;
  worker: Object3D;
  /** Lane centre-lines, base-local. */
  lanes: Vector3[][];
  /** Riser centre-lines up to the port mouth, ingress-local. */
  risers: Vector3[][];
  /** Rotor blade mid-plane centre, worker-local, and the radii tokens ride and leave at. */
  rotorCenter: Vector3;
  rotorRide: number;
  rotorOut: number;
  /** Worker-local z of the front face. */
  frontZ: number;
}

interface Anchor {
  space: Object3D;
  p: Vector3;
}

interface PolyLeg {
  kind: 'poly';
  pts: Anchor[];
  cum: number[];
  dur: number;
  /** Fraction of the leg over which the token shrinks into a port (0 = none). */
  shrink: number;
}
interface SpiralLeg {
  kind: 'spiral';
  dur: number;
  from: number;
  to: number;
  r0: number;
}
interface ExitLeg {
  kind: 'exit';
  dur: number;
  drift: number;
}
type Leg = PolyLeg | SpiralLeg | ExitLeg;

type State = 'lane' | 'held' | 'ride' | 'out';

interface Bead {
  id: number;
  state: State;
  legs: Leg[];
  leg: number;
  t: number;
  /** Ride phase relative to the rotor, and how long it has ridden. */
  phase: number;
  rode: number;
}

const RADIUS = 0.0018;
/** Halo diameter, in bead radii. */
const HALO = 7;

/** A soft round falloff, drawn once: the halo every live event carries. */
function softDot() {
  const S = 64;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const g = c.getContext('2d')!;
  const r = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  r.addColorStop(0, 'rgba(255,255,255,1)');
  r.addColorStop(0.22, 'rgba(255,255,255,0.42)');
  r.addColorStop(0.5, 'rgba(255,255,255,0.08)');
  r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r;
  g.fillRect(0, 0, S, S);
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  return t;
}

const tmpA = new Vector3();
const tmpB = new Vector3();
const out = new Vector3();
const m4 = new Matrix4();

function anchorPos(a: Anchor, target: Vector3) {
  // Layers only ever translate (they stack on dowels), so local → parent is an add.
  return target.copy(a.p).add(a.space.position);
}

function makePoly(pts: Anchor[], shrink: number): PolyLeg {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) {
    anchorPos(pts[i - 1], tmpA);
    anchorPos(pts[i], tmpB);
    cum.push(cum[i - 1] + tmpA.distanceTo(tmpB));
  }
  return { kind: 'poly', pts, cum, dur: 1, shrink };
}

const TAU = Math.PI * 2;

export class Beads {
  readonly mesh: InstancedMesh;
  readonly material: MeshStandardMaterial;
  /** One additive halo per bead, so a live event reads as light, not as a speck of metal. */
  readonly halo: Points;
  private haloPos: Float32Array;
  private haloScale: Float32Array;
  private beads: Bead[] = [];
  private byId = new Map<number, Bead>();
  private inbound: Leg[][] = [];
  private anon = -1;

  constructor(
    private rig: BeadRig,
    private max: number,
    readonly transit: number,
  ) {
    // Brighter than the brass lanes they ride on: a lit bead, not a polished one.
    this.material = new MeshStandardMaterial({
      color: '#cfa95f',
      metalness: 0.35,
      roughness: 0.3,
      emissive: '#e9b95e',
      emissiveIntensity: 0.95,
    });
    this.mesh = new InstancedMesh(new IcosahedronGeometry(1, 2), this.material, max);
    this.mesh.frustumCulled = false;
    this.mesh.count = 0;
    this.mesh.name = 'event-tokens';

    this.haloPos = new Float32Array(max * 3);
    this.haloScale = new Float32Array(max);
    const hg = new BufferGeometry();
    hg.userData.dynamicCpu = true;
    hg.setAttribute('position', new BufferAttribute(this.haloPos, 3));
    hg.setAttribute('aScale', new BufferAttribute(this.haloScale, 1));
    hg.setDrawRange(0, 0);
    const hm = new PointsMaterial({
      map: softDot(),
      color: '#c8ad71',
      size: RADIUS * HALO,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
      blending: AdditiveBlending,
      toneMapped: false,
    });
    // World-sized points under any (off-axis) projection, pulled a little toward the camera in
    // depth only, so a bead's halo isn't cut off by the bed it rides on.
    hm.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader
        .replace('void main() {', 'attribute float aScale;\nvoid main() {')
        .replace(
          'gl_PointSize = size;',
          'gl_PointSize = size * aScale * projectionMatrix[1][1] * scale / max(1e-4, -mvPosition.z);\n\tgl_Position.z -= 0.0008 * gl_Position.w;',
        )
        .replace('if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );', '');
    };
    this.halo = new Points(hg, hm);
    this.halo.frustumCulled = false;
    this.halo.name = 'event-halos';

    const { base, ingress, lanes, risers } = rig;
    for (let k = 0; k < Math.min(lanes.length, risers.length); k++) {
      const lane = lanes[k];
      const riser = risers[k];
      const rz = riser[0].z;
      // Ride on top of the lane, stopping where the lane passes under the module's face.
      const pts: Anchor[] = [];
      for (let i = 0; i < lane.length; i++) {
        const p = lane[i];
        const prev = lane[i - 1];
        if (p.z < rz && prev && prev.z >= rz) {
          const f = (prev.z - rz) / Math.max(1e-6, prev.z - p.z);
          const c = prev.clone().lerp(p, f);
          pts.push({ space: base, p: c.setY(c.y + RADIUS) });
          break;
        }
        pts.push({ space: base, p: p.clone().setY(p.y + RADIUS) });
      }
      // Up the riser (ingress-local) from bed height, then into the port mouth.
      const last = pts[pts.length - 1].p;
      const bedLocal = last.y - RADIUS - ingress.position.y;
      const up: Anchor[] = [{ space: base, p: last.clone() }];
      up.push({ space: ingress, p: new Vector3(riser[0].x, bedLocal + RADIUS, rz + RADIUS) });
      for (let i = 1; i < riser.length; i++) {
        const r = riser[i];
        up.push({ space: ingress, p: new Vector3(r.x, r.y, r.z + (i < riser.length - 1 ? RADIUS : 0)) });
      }
      const mouth = riser[riser.length - 1];
      up.push({ space: ingress, p: new Vector3(mouth.x, mouth.y, mouth.z - 0.012) });
      const laneLeg = makePoly(pts, 0);
      const upLeg = makePoly(up, 0.3);
      // Constant transport speed along the whole inbound path, scaled to take `transit`.
      const a = laneLeg.cum[laneLeg.cum.length - 1];
      const b = upLeg.cum[upLeg.cum.length - 1];
      laneLeg.dur = (transit * a) / (a + b);
      upLeg.dur = (transit * b) / (a + b);
      this.inbound.push([laneLeg, upLeg]);
    }
  }

  get alive() {
    return this.beads.length;
  }

  /** Events waiting in the outbox (arrived at a port, not yet dispatched). */
  get held() {
    let n = 0;
    for (const b of this.beads) if (b.state === 'held') n++;
    return n;
  }

  private add(b: Bead) {
    if (this.beads.length >= this.max) return false;
    this.beads.push(b);
    if (b.id >= 0) this.byId.set(b.id, b);
    return true;
  }

  private remove(i: number) {
    const b = this.beads[i];
    if (b.id >= 0 && this.byId.get(b.id) === b) this.byId.delete(b.id);
    this.beads.splice(i, 1);
  }

  /** An event arrives at the bed and will reach its ingest port after `transit` seconds. */
  arrive(id: number) {
    if (!this.inbound.length) return;
    const lane = ((id % this.inbound.length) + this.inbound.length) % this.inbound.length;
    this.add({ id, state: 'lane', legs: this.inbound[lane], leg: 0, t: 0, phase: 0, rode: 0 });
  }

  /** The event leaves the outbox and rides the dispatcher while its call is in flight. */
  dispatch(id: number, rotorAngle: number) {
    let b = this.byId.get(id);
    if (!b) {
      b = { id, state: 'held', legs: [], leg: 0, t: 0, phase: 0, rode: 0 };
      if (!this.add(b)) return;
    }
    b.state = 'ride';
    b.phase = Math.random() * TAU - rotorAngle;
    b.rode = 0;
  }

  /** The call succeeded: the bead spirals off the rotor and out of the dispatch window. */
  deliver(id: number, rotorAngle: number) {
    const b = this.byId.get(id);
    if (!b) return this.send(rotorAngle);
    if (b.state !== 'ride') this.dispatch(id, rotorAngle);
    this.leave(b, rotorAngle + b.phase, this.rig.rotorRide);
  }

  /** Snapshot mode (no per-event log): one more event dispatched and delivered. */
  send(rotorAngle: number) {
    const b: Bead = { id: this.anon--, state: 'out', legs: [], leg: 0, t: 0, phase: 0, rode: 0 };
    if (!this.add(b)) return;
    this.leave(b, rotorAngle + Math.random() * TAU, this.rig.rotorRide * 0.5);
  }

  /** Snapshot mode: one more event arrives (it vanishes into the outbox at its port). */
  receive() {
    this.arrive(this.anon--);
  }

  private leave(b: Bead, from: number, r0: number) {
    // Sweep forward with the rotor to the next pass of the front window (angle ≡ 0).
    let to = Math.ceil((from + 0.9) / TAU) * TAU;
    if (to - from > 4.5) to -= TAU;
    b.state = 'out';
    b.legs = [
      { kind: 'spiral', dur: 0.34, from, to, r0 },
      { kind: 'exit', dur: 0.48, drift: 0.008 + Math.random() * 0.01 },
    ];
    b.leg = 0;
    b.t = 0;
  }

  clear() {
    this.beads.length = 0;
    this.byId.clear();
    this.mesh.count = 0;
    this.halo.geometry.setDrawRange(0, 0);
  }

  update(dt: number, scale: number, rotorAngle: number) {
    const rig = this.rig;
    const w = rig.worker.position;
    let n = 0;
    for (let i = 0; i < this.beads.length; i++) {
      const b = this.beads[i];
      let s = 1;
      if (b.state === 'held') continue;
      if (b.state === 'ride') {
        b.rode += dt;
        const a = rotorAngle + b.phase;
        const r = rig.rotorRide;
        out.set(Math.sin(a) * r, 0, Math.cos(a) * r).add(rig.rotorCenter).add(w);
        s = Math.min(1, b.rode / 0.18);
      } else {
        b.t += dt;
        let leg = b.legs[b.leg];
        while (leg && b.t >= leg.dur) {
          b.t -= leg.dur;
          b.leg++;
          leg = b.legs[b.leg];
        }
        if (!leg) {
          if (b.state === 'lane') {
            // Through the port: the event is persisted and waits in the outbox.
            b.state = 'held';
            if (b.id < 0) {
              this.remove(i);
              i--;
            }
          } else {
            this.remove(i);
            i--;
          }
          continue;
        }
        const u = Math.min(1, b.t / leg.dur);
        if (leg.kind === 'poly') {
          const total = leg.cum[leg.cum.length - 1];
          const d = u * total;
          let j = 1;
          while (j < leg.cum.length - 1 && leg.cum[j] < d) j++;
          const seg = leg.cum[j] - leg.cum[j - 1];
          const f = seg > 0 ? (d - leg.cum[j - 1]) / seg : 0;
          anchorPos(leg.pts[j - 1], tmpA);
          anchorPos(leg.pts[j], tmpB);
          out.copy(tmpA).lerp(tmpB, f);
          if (b.leg === 0 && u < 0.05) s = u / 0.05;
          if (leg.shrink > 0 && u > 1 - leg.shrink) s = Math.max(0, (1 - u) / leg.shrink);
        } else if (leg.kind === 'spiral') {
          const e = u * u * (3 - 2 * u);
          const a = leg.from + (leg.to - leg.from) * e;
          const r = leg.r0 + (rig.rotorOut - leg.r0) * e;
          out.set(Math.sin(a) * r, 0, Math.cos(a) * r).add(rig.rotorCenter).add(w);
          s = leg.r0 < rig.rotorRide ? Math.min(1, u / 0.3) : 1;
        } else {
          const z0 = rig.rotorCenter.z + rig.rotorOut;
          const z1 = rig.frontZ + 0.05;
          const e = 1 - (1 - u) * (1 - u);
          out.set(rig.rotorCenter.x + leg.drift * e, rig.rotorCenter.y, z0 + (z1 - z0) * e).add(w);
          s = u < 0.45 ? 1 : Math.max(0, 1 - (u - 0.45) / 0.55);
        }
      }
      const r = RADIUS * scale * s;
      m4.makeScale(r, r, r).setPosition(out);
      this.mesh.setMatrixAt(n, m4);
      this.haloPos[n * 3] = out.x;
      this.haloPos[n * 3 + 1] = out.y;
      this.haloPos[n * 3 + 2] = out.z;
      this.haloScale[n] = scale * s;
      n++;
    }
    this.mesh.count = n;
    if (n) this.mesh.instanceMatrix.needsUpdate = true;
    const hg = this.halo.geometry;
    hg.setDrawRange(0, n);
    if (n) {
      (hg.attributes.position as BufferAttribute).needsUpdate = true;
      (hg.attributes.aScale as BufferAttribute).needsUpdate = true;
    }
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.halo.geometry.dispose();
    const hm = this.halo.material as PointsMaterial;
    hm.map?.dispose();
    hm.dispose();
  }
}
