import * as THREE from 'three';
import { deinterleaveGeometry, mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  EMPH_GLSL,
  PALETTE,
  clamp01,
  disposeTree,
  patch,
  rng,
  smooth,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';
import { loadSurfaced } from './surface';

/*
 * The hero: an operator console from the bench instrument's family (blender/build_terminal.py).
 * A display head tilted back on a brushed yoke (porcelain bezel, rack handles, cooling slots, a
 * status lamp and a brass toggle, a cover glass over the display) over a plinth with brass lanes,
 * and a docked keyboard deck (porcelain letters, teal modifiers, one brass Enter, a jog dial).
 * Its surfaces are baked: one mask (occlusion, edge wear) and the shared detail map (./surface).
 *
 * The screen is a canvas: 40 columns by 14 rows of real text in the site's mono face, printed and
 * scrolled like a terminal, with the prompt and a block cursor on the last row. It is drawn only
 * when its content or the cursor's phase changes; power and warm-up are uniforms. Body text stays
 * under the scene's bloom threshold (0.9); `live` and `alert` lines are lifted a little above it.
 *
 * Local frame: origin at the centre of the footprint on the surface it stands on, the screen
 * faces +Z. About 6.5 m wide, 4.7 m tall, 4.5 m deep.
 */

export type Tone = 'dim' | 'text' | 'live' | 'alert';

export interface Terminal extends WorldObject {
  /** Append a line to the screen; it wraps and scrolls like a terminal. */
  print(text: string, tone?: Tone): void;
  /** The line being typed after the prompt ('' shows just the prompt and cursor). */
  setInput(text: string): void;
  clear(): void;
  /** 0 = dark, 1 = on. Powering on plays a short, restrained warm-up (no CRT kitsch). */
  setPower(p: number): void;
  setEmphasis(e: number): void;
  /** Centre of the display in the group's local space (for camera framing). */
  readonly screenCenter: THREE.Vector3;
  /** Character grid of the display. */
  readonly cols: number;
  readonly rows: number;
}

const COLS = 40;
const ROWS = 14;
const PROMPT = 'madhur@prod:~$ ';
const FACE = '"IBM Plex Mono"';
const STACK = `${FACE}, ui-monospace, "SF Mono", Menlo, Consolas, monospace`;
/** Margins as fractions of the canvas (blender/build_terminal.py sets the poster's prompt on the same grid). */
const MARGIN_X = 0.033;
const MARGIN_Y = 0.039;

const INK: Record<Tone, string> = { dim: '#5f8f8a', text: '#d3dbd2', live: PALETTE.brass, alert: PALETTE.red };
/** Soft halo under the glyphs: [colour, blur in ems]. */
const HALO: Record<Tone, [string, number]> = {
  dim: ['rgba(95, 143, 138, 0.3)', 0.16],
  text: ['rgba(211, 219, 210, 0.3)', 0.16],
  live: ['rgba(200, 173, 113, 0.75)', 0.42],
  alert: ['rgba(175, 99, 88, 0.75)', 0.42],
};

const KEY_TRAVEL = 0.032;
const KEY_TIME = 0.08;
const WARM_UP = 0.9;
const POWER_DOWN = 0.3;

const SCREEN_GLSL = /* glsl */ `
uniform float uBack;
uniform float uInk;
uniform float uDrain;
vec3 screenLight(vec3 c, float row) {
  float peak = max(c.r, max(c.g, c.b));
  // Glyphs against the backlit ground. Brass and red are the only warm inks: brass is lifted
  // just over the bloom threshold, red a little less so it stays the palette's red.
  float ink = smoothstep(0.045, 0.2, peak);
  float warm = smoothstep(0.06, 0.24, c.r - c.b);
  float red = smoothstep(0.18, 0.28, c.r - c.g);
  // On the flight to the gate the text leaves the glass from the top row down (as the points
  // that take its place set off: see "Glyphs that leave").
  float keep = 1.0 - smoothstep(0.0, 0.07, uDrain - 0.04 - row * 0.2);
  return c * (1.0 + 1.25 * warm - 0.45 * red) * mix(uBack, uInk, ink * keep);
}
`;

interface Line {
  text: string;
  tone: Tone;
}

export async function create(opts: ObjectOptions & { base?: string }): Promise<Terminal> {
  const high = opts.quality === 'high';
  const R = rng(opts.seed ?? 404);
  const emphasis = { value: 1 };
  const group = new THREE.Group();
  group.name = 'terminal';

  /* Display ---------------------------------------------------------------------------------- */
  const W = high ? 1024 : 768;
  const H = high ? 666 : 500;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext('2d');
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = false; // glTF UVs: v = 0 is the top of the image
  tex.anisotropy = high ? 8 : 4;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;

  const mx = W * MARGIN_X;
  const my = H * MARGIN_Y;
  const cellW = (W - 2 * mx) / COLS;
  const cellH = (H - 2 * my) / ROWS;
  let fontPx = cellW / 0.6;
  let font = `400 ${fontPx.toFixed(2)}px ${STACK}`;
  let ground: CanvasGradient | string = '#0c2324';
  if (g) {
    // The bench petrol, faintly lit from the upper left like the room.
    const gr = g.createRadialGradient(W * 0.32, H * 0.24, 0, W * 0.5, H * 0.5, W * 0.78);
    gr.addColorStop(0, '#12302f');
    gr.addColorStop(0.55, '#0d2526');
    gr.addColorStop(1, '#0a1d1e');
    ground = gr;
  }
  /** Size the face so one advance is exactly one cell, whichever mono font is in use. */
  const fit = () => {
    if (!g) return;
    g.font = `400 100px ${STACK}`;
    const advance = g.measureText('0000000000').width / 1000;
    fontPx = Math.min(cellW / Math.max(advance, 0.3), cellH * 0.94);
    font = `400 ${fontPx.toFixed(2)}px ${STACK}`;
  };

  const lines: Line[] = [];
  let input = '';
  let cursorOn = true;
  let dirty = true;
  let disposed = false;

  const renderScreen = (ctx: CanvasRenderingContext2D, cw: number, ch: number, sc: number) => {
    const smx = mx * sc;
    const smy = my * sc;
    const scellW = cellW * sc;
    const scellH = cellH * sc;
    const sfontPx = fontPx * sc;
    const put = (text: string, col: number, row: number, tone: Tone) => {
      if (!text) return;
      const halo = HALO[tone];
      ctx.shadowColor = halo[0];
      ctx.shadowBlur = sfontPx * halo[1];
      ctx.fillStyle = INK[tone];
      ctx.fillText(text, smx + col * scellW, smy + row * scellH + scellH * 0.5 + sfontPx * 0.34);
    };
    ctx.shadowBlur = 0;
    ctx.shadowColor = 'transparent';
    ctx.fillStyle = ground;
    ctx.fillRect(0, 0, cw, ch);
    ctx.font = sc === 1 ? font : `400 ${sfontPx.toFixed(2)}px ${STACK}`;
    ctx.textBaseline = 'alphabetic';
    // The prompt row wraps like any other; one cell is always kept for the cursor.
    const typed = PROMPT + input;
    const inputRows = Math.min(ROWS, Math.ceil((typed.length + 1) / COLS));
    const skip = Math.max(0, Math.ceil((typed.length + 1) / COLS) - inputRows) * COLS;
    const shown = Math.min(lines.length, ROWS - inputRows);
    let row = 0;
    for (let i = lines.length - shown; i < lines.length; i++, row++) put(lines[i].text, 0, row, lines[i].tone);
    for (let r = 0; r < inputRows; r++, row++) {
      const from = skip + r * COLS;
      const promptEnd = Math.max(from, Math.min(from + COLS, PROMPT.length));
      if (promptEnd > from) put(typed.slice(from, promptEnd), 0, row, 'dim');
      put(typed.slice(promptEnd, from + COLS), promptEnd - from, row, 'text');
    }
    if (cursorOn) {
      const at = typed.length - skip;
      ctx.shadowColor = HALO.text[0];
      ctx.shadowBlur = sfontPx * 0.2;
      ctx.fillStyle = INK.text;
      ctx.fillRect(
        smx + (at % COLS) * scellW + scellW * 0.06,
        smy + (row - inputRows + Math.floor(at / COLS)) * scellH + scellH * 0.11,
        scellW * 0.88,
        scellH * 0.8,
      );
    }
  };

  const draw = () => {
    dirty = false;
    if (!g) return;
    renderScreen(g, W, H, 1);
    tex.needsUpdate = true;
  };

  const refit = () => {
    if (disposed) return;
    fit();
    dirty = true;
  };
  fit();
  // The site loads IBM Plex Mono; wait for it briefly so the first frame is already set in it,
  // and re-set the screen if it (or any face) arrives later.
  let fontReady: Promise<unknown> = Promise.resolve();
  if (typeof document !== 'undefined' && document.fonts) {
    const face = document.fonts.load(`400 20px ${FACE}`).then(refit, () => undefined);
    fontReady = Promise.race([face, new Promise((done) => setTimeout(done, 1200))]);
    document.fonts.ready.then(refit, () => undefined);
  }

  const uBack = { value: 1 };
  const uInk = { value: 1 };
  /** How far along the flight to the gate (0 at the console, 1 at the ring). */
  const uDrain = { value: 0 };
  // Dark glass over the canvas: the text is emitted, the room is mirrored by the same surface.
  const screenMat = new THREE.MeshStandardMaterial({
    color: '#040b0c',
    roughness: 0.2,
    metalness: 0,
    emissive: '#ffffff',
    emissiveMap: tex,
    envMapIntensity: 0.7,
  });
  screenMat.onBeforeCompile = (s) => {
    s.uniforms.uBack = uBack;
    s.uniforms.uInk = uInk;
    s.uniforms.uDrain = uDrain;
    s.uniforms.uMix = emphasis;
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', `#include <common>\n${EMPH_GLSL}\n${SCREEN_GLSL}`)
      .replace(
        '#include <emissivemap_fragment>',
        '#include <emissivemap_fragment>\n  totalEmissiveRadiance = screenLight(totalEmissiveRadiance, vEmissiveMapUv.y);',
      )
      .replace('#include <tonemapping_fragment>', 'gl_FragColor.rgb = emph(gl_FragColor.rgb);\n#include <tonemapping_fragment>');
  };
  screenMat.customProgramCacheKey = () => 'terminal-screen-2';

  const lampMat = new THREE.MeshStandardMaterial({
    color: '#1b2e2e',
    roughness: 0.26,
    metalness: 0,
    emissive: PALETTE.brass,
    emissiveIntensity: 0,
  });
  patch(lampMat, { emphasis });

  /* Model ------------------------------------------------------------------------------------ */
  // The keycaps and the bezel's lower lip face the lamp squarely; at full albedo they sit on the
  // bloom threshold (0.9). This instance's glaze is a fifth darker so they keep their shading,
  // and every surface is held just under the threshold; metal may glint a hair above it.
  const [surfaced] = await Promise.all([
    loadSurfaced({
      base: opts.base ?? import.meta.env.BASE_URL,
      asset: 'terminal',
      quality: opts.quality,
      scale: 10,
      emphasis,
      hold: (finish) => (finish === 'brass' ? 0.98 : finish === 'silver' ? 0.95 : 0.86),
      tint: { porcelain: 0.8 },
    }),
    fontReady,
  ]);
  const gltf = { scene: surfaced.scene };
  const named: Record<string, THREE.Material> = { screen: screenMat, lamp: lampMat };
  const stale = new Set<THREE.Material>();
  gltf.scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const was = mesh.material as THREE.Material;
    const now = named[was.name];
    if (!now) return;
    stale.add(was);
    mesh.material = now;
  });
  stale.forEach((m) => m.dispose());
  // Merge static base/deck/head/keys sub-meshes that share an identical material and identity transform
  // to slash per-frame draw calls across main, shadow, reflection, and GTAO passes.
  {
    const staticRoots = new Set(['base', 'deck', 'head', 'keys']);
    const idQ = new THREE.Quaternion();
    const idS = new THREE.Vector3(1, 1, 1);
    const isIdentityChain = (node: THREE.Object3D, stop: THREE.Object3D) => {
      for (let cur: THREE.Object3D | null = node; cur && cur !== stop; cur = cur.parent) {
        if (cur.position.lengthSq() > 1e-8 || cur.quaternion.angleTo(idQ) > 1e-6 || cur.scale.distanceToSquared(idS) > 1e-8) return false;
      }
      return true;
    };
    const buckets = new Map<THREE.Material, THREE.Mesh[]>();
    for (const child of gltf.scene.children) {
      if (!staticRoots.has(child.name)) continue;
      if (!isIdentityChain(child, gltf.scene)) continue;
      child.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh || Array.isArray(mesh.material)) return;
        if (mesh.material === screenMat || mesh.material === lampMat || mesh.material.transparent) return;
        if (!isIdentityChain(mesh, gltf.scene)) return;
        const list = buckets.get(mesh.material) ?? [];
        list.push(mesh);
        buckets.set(mesh.material, list);
      });
    }
    for (const [mat, list] of buckets) {
      if (list.length < 2) continue;
      const geos = list.map((m) => {
        const g = m.geometry.clone();
        deinterleaveGeometry(g);
        return g;
      });
      const merged = mergeGeometries(geos, false);
      geos.forEach((g) => g.dispose());
      if (!merged) continue;
      const combined = new THREE.Mesh(merged, mat);
      combined.name = `terminal-static-${mat.name || 'part'}`;
      gltf.scene.add(combined);
      for (const m of list) {
        m.geometry.dispose();
        m.removeFromParent();
      }
    }
    // Flat ink legends printed on key tops cast no distinct shadow; skip them in the shadow pass.
    gltf.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && m.parent?.name.startsWith('key_') && (m.material as THREE.Material)?.name === 'ink') {
        m.userData.noShadow = true;
      }
    });
  }
  group.add(gltf.scene);
  group.updateMatrixWorld(true);

  const box = new THREE.Box3().setFromObject(group);
  const size = box.getSize(new THREE.Vector3());
  group.userData.extent = Math.max(size.x, size.y, size.z);
  const screenCenter = new THREE.Vector3(0, 2.87, -0.83);
  const screen = gltf.scene.getObjectByName('screen');
  if (screen) box.setFromObject(screen).getCenter(screenCenter);

  /* Glyphs that leave -------------------------------------------------------------------------- */
  // On the flight to the gate the screen empties into the hall: every lit pixel of the text
  // becomes a point that leaves the glass (top row first), swirls, and runs to the ring with
  // the traffic. It is a pure function of the flight's position, so it plays back in reverse.
  const MAX_GLYPHS = high ? 6000 : 1500;
  const glyphFrom = new Float32Array(MAX_GLYPHS * 3);
  const glyphSeed = new Float32Array(MAX_GLYPHS * 2);
  const glyphCol = new Float32Array(MAX_GLYPHS * 3);
  const glyphGeo = new THREE.BufferGeometry();
  glyphGeo.userData.dynamicCpu = true;
  glyphGeo.setAttribute('position', new THREE.BufferAttribute(glyphFrom, 3));
  glyphGeo.setAttribute('aSeed', new THREE.BufferAttribute(glyphSeed, 2));
  glyphGeo.setAttribute('aCol', new THREE.BufferAttribute(glyphCol, 3));
  glyphGeo.setDrawRange(0, 0);
  const glyphMat = new THREE.ShaderMaterial({
    uniforms: {
      uP: uDrain,
      uTime: { value: 0 },
      uTo: { value: new THREE.Vector3(0, 6, -20) },
      uSize: { value: 3.2 * Math.min(2, window.devicePixelRatio || 1) },
    },
    vertexShader: /* glsl */ `
attribute vec2 aSeed;
attribute vec3 aCol;
uniform float uP;
uniform float uTime;
uniform float uSize;
uniform vec3 uTo;
varying vec3 vCol;
varying float vA;
void main() {
  // Gone by 0.6 of the flight: the console is in frame until then and not after.
  float k = clamp((uP - 0.04 - aSeed.x) / 0.36, 0.0, 1.0);
  float e = k * k * (3.0 - 2.0 * k);
  float a = aSeed.y * 6.2832;
  // Each point has its own line through the ring's opening.
  vec3 to = uTo + vec3(cos(a), sin(a), 0.0) * (0.25 + 1.5 * fract(aSeed.y * 7.13));
  vec3 pos = mix(position, to, e * e);
  // A swirl that is nothing at either end: off the glass first, then gathered in.
  float w = sin(3.1416 * k);
  pos += vec3(
    sin(position.y * 3.1 + uTime * 0.9 + a),
    0.6 + cos(position.x * 2.7 + uTime * 0.7 + a * 2.0),
    1.2 * sin(position.x * 1.9 + a * 3.0)
  ) * 0.7 * w;
  vec4 mv = modelViewMatrix * vec4(pos, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uSize * (0.7 + 0.9 * w) * clamp(12.0 / -mv.z, 0.3, 2.5);
  vA = smoothstep(0.0, 0.03, k) * (1.0 - smoothstep(0.88, 1.0, k));
  vCol = aCol;
}`,
    fragmentShader: /* glsl */ `
varying vec3 vCol;
varying float vA;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  float r = dot(d, d);
  if (r > 0.25) discard;
  gl_FragColor = vec4(vCol * (1.0 - r * 3.4) * vA * 1.7, 1.0);
}`,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
  const glyphs = new THREE.Points(glyphGeo, glyphMat);
  glyphs.frustumCulled = false;
  glyphs.visible = false;
  glyphs.renderOrder = 6;
  group.add(glyphs);
  // The glass as a plane: where a canvas pixel (u, v) is, in this object's frame. A least
  // squares fit over the screen mesh's own vertices and UVs.
  const glassO = new THREE.Vector3();
  const glassU = new THREE.Vector3();
  const glassV = new THREE.Vector3();
  let glass = false;
  gltf.scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (glass || !mesh.isMesh || mesh.material !== screenMat) return;
    const pos = mesh.geometry.getAttribute('position');
    const uv = mesh.geometry.getAttribute('uv');
    if (!pos || !uv) return;
    const ata = new THREE.Matrix3();
    const sum = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    const rhs = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    const at = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      const row = [1, uv.getX(i), uv.getY(i)];
      at.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) sum[r * 3 + c] += row[r] * row[c];
        rhs[r].addScaledVector(at, row[r]);
      }
    }
    ata.set(sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7], sum[8]);
    if (Math.abs(ata.determinant()) < 1e-9) return;
    const inv = ata.invert().elements; // column-major
    const solve = (r: number, out: THREE.Vector3) =>
      out.set(0, 0, 0).addScaledVector(rhs[0], inv[r]).addScaledVector(rhs[1], inv[r + 3]).addScaledVector(rhs[2], inv[r + 6]);
    solve(0, glassO);
    solve(1, glassU);
    solve(2, glassV);
    glass = true;
  });
  const hash01 = (n: number) => {
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
    return x - Math.floor(x);
  };
  const sampleStep = high ? 3 : 4;
  const sW = Math.ceil(W / sampleStep);
  const sH = Math.ceil(H / sampleStep);
  const sampleCanvas = document.createElement('canvas');
  sampleCanvas.width = sW;
  sampleCanvas.height = sH;
  const sampleCtx = sampleCanvas.getContext('2d', { willReadFrequently: true });
  /**
   * Renders the current 14-row text directly onto a tiny CPU-backed canvas (avoiding any
   * GPU->CPU readback stall from the 1024x666 display canvas) and stands a point on every lit pixel.
   */
  const sampleGlyphs = () => {
    if (!sampleCtx || !glass) return;
    renderScreen(sampleCtx, sW, sH, sW / W);
    const data = sampleCtx.getImageData(0, 0, sW, sH).data;
    const lit: number[] = [];
    for (let y = 0; y < sH; y++) {
      for (let x = 0; x < sW; x++) {
        const i = (y * sW + x) * 4;
        if (Math.max(data[i], data[i + 1], data[i + 2]) > 96) lit.push(i);
      }
    }
    const stride = Math.max(1, lit.length / MAX_GLYPHS);
    let n = 0;
    for (let c = 0; n < MAX_GLYPHS && Math.floor(c) < lit.length; c += stride, n++) {
      const i = lit[Math.floor(c)];
      const px = (i / 4) % sW;
      const py = Math.floor(i / 4 / sW);
      const u = px / sW;
      const v = py / sH;
      glyphFrom[n * 3] = glassO.x + glassU.x * u + glassV.x * v;
      glyphFrom[n * 3 + 1] = glassO.y + glassU.y * u + glassV.y * v;
      glyphFrom[n * 3 + 2] = glassO.z + glassU.z * u + glassV.z * v;
      glyphSeed[n * 2] = v * 0.2;
      glyphSeed[n * 2 + 1] = hash01(i);
      for (let k = 0; k < 3; k++) glyphCol[n * 3 + k] = Math.pow(data[i + k] / 255, 2.2);
    }
    glyphGeo.setDrawRange(0, n);
    glyphGeo.attributes.position.needsUpdate = true;
    glyphGeo.attributes.aSeed.needsUpdate = true;
    glyphGeo.attributes.aCol.needsUpdate = true;
  };
  let glyphsArmed = false;
  const gateAt = new THREE.Vector3();

  // The keys that travel: key_0.. and key_enter, each along its own normal (local +Y).
  const keys: THREE.Object3D[] = [];
  for (let i = 0; ; i++) {
    const k = gltf.scene.getObjectByName(`key_${i}`);
    if (!k) break;
    keys.push(k);
  }
  const enter = gltf.scene.getObjectByName('key_enter');
  const enterAt = enter ? keys.push(enter) - 1 : -1;
  const rest = keys.map((k) => k.position.clone());
  const travel = keys.map((k) => new THREE.Vector3(0, -KEY_TRAVEL, 0).applyQuaternion(k.quaternion));
  /** Seconds into each key's press; negative = waiting its turn, >= KEY_TIME = at rest. */
  const press = new Float32Array(keys.length).fill(KEY_TIME);
  const strike = (k: number, delay: number) => {
    if (k >= 0 && k < press.length && press[k] >= KEY_TIME) press[k] = -delay;
  };
  const strikeSome = (n: number) => {
    if (opts.reduced || !keys.length) return;
    for (let j = 0; j < n; j++) strike(Math.floor(R() * keys.length), j * 0.035);
  };

  /* State ------------------------------------------------------------------------------------ */
  let power = 1;
  let powerSet = false;
  let powerTarget = 1;
  let now = 0;
  let blinkFrom = 0;

  const push = (text: string, tone: Tone) => {
    lines.push({ text, tone });
    if (lines.length > ROWS) lines.shift();
  };

  draw();

  return {
    group,
    screenCenter,
    cols: COLS,
    rows: ROWS,
    print(text, tone = 'text') {
      const ink: Tone = tone in INK ? tone : 'text';
      for (const raw of String(text).split('\n')) {
        let rest = raw.replace(/\t/g, '  ').replace(/[\u0000-\u001f\u007f]/g, '');
        if (!rest) push('', ink);
        while (rest) {
          if (rest.length <= COLS) {
            push(rest, ink);
            break;
          }
          // Break at a space when one falls in the last third of the row, else mid-word.
          const space = rest.lastIndexOf(' ', COLS);
          const cut = space > COLS * 0.66 ? space : COLS;
          push(rest.slice(0, cut), ink);
          rest = rest.slice(cut).replace(/^ /, '');
        }
      }
      dirty = true;
      strikeSome(2 + Math.floor(R() * 3));
    },
    setInput(text) {
      const next = String(text).replace(/[\u0000-\u001f\u007f]/g, '');
      if (next === input) return;
      if (!opts.reduced) {
        if (!next) strike(enterAt, 0);
        else if (next.length > input.length) strikeSome(1);
      }
      input = next;
      blinkFrom = now; // the cursor holds solid while typing
      cursorOn = true;
      dirty = true;
    },
    clear() {
      lines.length = 0;
      dirty = true;
    },
    setPower(p) {
      powerTarget = clamp01(p);
      // The first value is where the console starts (dark until the world opens), not a ramp.
      if (!powerSet) {
        powerSet = true;
        power = powerTarget;
      }
    },
    setEmphasis(e) {
      emphasis.value = clamp01(e);
    },
    update(f: WorldFrame) {
      const reduced = opts.reduced || f.reduced;
      const dt = Math.min(f.dt, 0.1);
      now = f.t;

      // Warm-up: the backlight swells first (a soft over-bright that settles), the text comes
      // in after it. No flicker, no scan, no roll.
      if (reduced) power = powerTarget;
      else if (power < powerTarget) power = Math.min(powerTarget, power + dt / WARM_UP);
      else if (power > powerTarget) power = Math.max(powerTarget, power - dt / POWER_DOWN);
      const swell = Math.sin(power * Math.PI);
      uBack.value = smooth(0, 0.5, power) * (1 + 2.2 * swell * swell);
      uInk.value = smooth(0.4, 1, power);

      const on = reduced || power < 0.02 || (f.t - blinkFrom) % 1 < 0.5;
      if (on !== cursorOn) {
        cursorOn = on;
        dirty = true;
      }
      if (dirty) draw();

      // The flight to the gate (leg 0): the text leaves the glass and runs to the ring.
      const drain = reduced ? 0 : (f.v ?? 0) >= 1 ? 1 : (f.leg ?? 0) === 0 ? clamp01(f.p ?? 0) : 0;
      uDrain.value = drain;
      if (drain <= 0.001) glyphsArmed = false;
      else if (!glyphsArmed) {
        glyphsArmed = true;
        sampleGlyphs();
      }
      glyphs.visible = drain > 0.001 && drain < 0.999;
      if (glyphs.visible) {
        glyphMat.uniforms.uTime.value = f.t;
        const gate = (opts as { stations?: Record<string, THREE.Vector3> }).stations?.portal;
        if (gate) (glyphMat.uniforms.uTo.value as THREE.Vector3).copy(group.worldToLocal(gateAt.copy(gate)));
      }

      lampMat.emissiveIntensity = smooth(0.1, 0.7, power) * (reduced ? 2.1 : 2.0 + 0.5 * Math.sin(f.t * 1.2));

      for (let k = 0; k < press.length; k++) {
        const p = press[k];
        if (p >= KEY_TIME) continue;
        const q = reduced ? KEY_TIME : p + dt;
        press[k] = q;
        const dip = q > 0 && q < KEY_TIME ? Math.sin((q / KEY_TIME) * Math.PI) : 0;
        keys[k].position.copy(rest[k]).addScaledVector(travel[k], dip);
      }
    },
    dispose() {
      disposed = true;
      disposeTree(group, [tex]);
      surfaced.dispose();
    },
  };
}
