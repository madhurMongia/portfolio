import {
  AdditiveBlending,
  BackSide,
  Color,
  DirectionalLight,
  Mesh,
  PMREMGenerator,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  Vector3,
  type Texture,
  type WebGLRenderer,
} from 'three';

/**
 * The instrument's reflections come from a small authored environment, not a stock studio: the
 * site's own dark room. The posters' Blender studio mirrors exactly this room (blender/README.md,
 * "Poster lights"), so live and poster reflections agree: a petrol floor, horizon and sky with a
 * faint horizon line, the bench lamp (a hot core in a soft diffuser) upper left, a warm fill card
 * low front right, the lamp's pool on the bench behind left, its spill on the ceiling behind,
 * and a cool rim. Round lobes and soft bands, never softbox rectangles.
 */
const vert = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = normalize(position);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const frag = /* glsl */ `
varying vec3 vDir;
uniform vec3 uFloor;
uniform vec3 uBench;
uniform vec3 uHorizon;
uniform vec3 uSky;
uniform vec3 uKey;
uniform vec3 uKeyDir;
uniform vec3 uFill;
uniform vec3 uFillDir;
uniform vec3 uPool;
uniform vec3 uPoolDir;
uniform vec3 uTop;
uniform vec3 uTopDir;
float lobe(vec3 d, vec3 c, float k) { return pow(max(dot(d, c), 0.0), k); }
void main() {
  vec3 d = normalize(vDir);
  float h = d.y;
  // Below: the bench, lamp-lit petrol, brighter close under the instrument (as the posters'
  // bench reads in reflections), then the room's floor past its edge.
  vec3 bench = uBench * mix(1.6, 0.55, smoothstep(-0.95, -0.12, h));
  vec3 col = mix(bench, uFloor, smoothstep(-0.12, -0.04, h));
  col = mix(col, uHorizon, smoothstep(-0.04, 0.05, h));
  col = mix(col, uSky, smoothstep(0.05, 0.9, h));
  // A faint horizon line (about 6 degrees up) gives flat faces a clean, continuous reflection.
  float q = (h - 0.1) / 0.045;
  col += uHorizon * 1.4 * exp(-q * q);
  // The lamp's own disc, as smooth glaze mirrors it (the key light draws its highlight on
  // rougher metal). The rim is a light only, as in the posters.
  col += uKey * lobe(d, uKeyDir, 160.0);
  col += uFill * lobe(d, uFillDir, 3.0);
  col += uPool * lobe(d, uPoolDir, 3.0);
  col += uTop * lobe(d, uTopDir, 4.0);
  gl_FragColor = vec4(col, 1.0);
}`;

const rad = (deg: number) => (deg * Math.PI) / 180;
const dir = (azimuthDeg: number, elevationDeg: number) => {
  const a = rad(azimuthDeg);
  const e = rad(elevationDeg);
  return new Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e));
};

const linear = (hex: string, k = 1) => new Color(hex).multiplyScalar(k);

/**
 * Where the bench lamp hangs, in world angles around the instrument (radians): upper left of the
 * hero camera, the posters' key (30 degrees left of the camera, 48 up; blender/README.md).
 */
export const LAMP = { azimuth: rad(-30), elevation: rad(48) };

export function createEnvironment(renderer: WebGLRenderer): Texture & { dispose(): void } {
  const scene = new Scene();
  const material = new ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    side: BackSide,
    depthWrite: false,
    uniforms: {
      uFloor: { value: linear('#0a1d1e', 0.5) },
      uBench: { value: linear('#102b2c', 1) },
      uHorizon: { value: linear('#16393a', 0.9) },
      uSky: { value: linear('#102b2c', 0.7) },
      uKey: { value: linear('#fff2e3', 6) },
      uKeyDir: { value: dir(-30, 48) },
      uFill: { value: linear('#d9d2c2', 0.8) },
      uFillDir: { value: dir(58, -12) },
      uPool: { value: linear('#d2ccbe', 0.55) },
      uPoolDir: { value: dir(-108.5, -8) },
      uTop: { value: linear('#e6eee8', 1.1) },
      uTopDir: { value: dir(175, 50) },
    },
  });
  const sky = new Mesh(new SphereGeometry(10, 64, 32), material);
  scene.add(sky);
  const pmrem = new PMREMGenerator(renderer);
  const rt = pmrem.fromScene(scene, 0.012);
  pmrem.dispose();
  sky.geometry.dispose();
  material.dispose();
  const tex = rt.texture as Texture & { dispose(): void };
  const dispose = tex.dispose.bind(tex);
  tex.dispose = () => {
    dispose();
    rt.dispose();
  };
  return tex;
}

/**
 * The bench lamp's lobes alone (its disc, the fill card, the pool and the ceiling spill), as a
 * shell that adds them over whatever is drawn behind it. The world wraps it round a station
 * while it photographs the hall from there (src/world/world.ts, "hall probes"), so an object's
 * environment is the place it stands in and glaze still mirrors the lamp.
 */
export function createLampLobes(): Mesh {
  const material = new ShaderMaterial({
    vertexShader: vert,
    fragmentShader: /* glsl */ `
varying vec3 vDir;
uniform vec3 uKey;
uniform vec3 uKeyDir;
uniform vec3 uFill;
uniform vec3 uFillDir;
uniform vec3 uPool;
uniform vec3 uPoolDir;
uniform vec3 uTop;
uniform vec3 uTopDir;
float lobe(vec3 d, vec3 c, float k) { return pow(max(dot(d, c), 0.0), k); }
void main() {
  vec3 d = normalize(vDir);
  vec3 col = uKey * lobe(d, uKeyDir, 160.0) + uFill * lobe(d, uFillDir, 3.0) + uPool * lobe(d, uPoolDir, 3.0) + uTop * lobe(d, uTopDir, 4.0);
  gl_FragColor = vec4(col, 1.0);
}`,
    side: BackSide,
    blending: AdditiveBlending,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    fog: false,
    uniforms: {
      uKey: { value: linear('#fff2e3', 6) },
      uKeyDir: { value: dir(-30, 48) },
      uFill: { value: linear('#d9d2c2', 0.8) },
      uFillDir: { value: dir(58, -12) },
      uPool: { value: linear('#d2ccbe', 0.55) },
      uPoolDir: { value: dir(-108.5, -8) },
      uTop: { value: linear('#e6eee8', 1.1) },
      uTopDir: { value: dir(175, 50) },
    },
  });
  const shell = new Mesh(new SphereGeometry(200, 48, 24), material);
  shell.frustumCulled = false;
  shell.renderOrder = 1000;
  shell.visible = false;
  return shell;
}

export interface Lights {
  key: DirectionalLight;
  rim: DirectionalLight;
  /**
   * Aim the key from spherical angles (radians) around `origin` (the instrument's seat in the
   * world; the shadow camera follows it, so shadows stay sharp wherever the instrument stands).
   */
  aim(azimuth: number, elevation: number, origin?: Vector3): void;
}

/** `scale` is the instrument's size in the world (1 = real size, metres). */
export function createLights(scene: Scene, shadows: boolean, scale = 1): Lights {
  const key = new DirectionalLight('#fff2e3', 3.5);
  const rim = new DirectionalLight('#d6e7e2', 1.15);
  const rimDir = dir(158, 18).multiplyScalar(1.2 * scale);
  rim.position.copy(rimDir);
  scene.add(key, key.target, rim, rim.target);
  if (shadows) {
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    const c = key.shadow.camera;
    // Wide enough for the registry's two towers side by side.
    c.left = -0.32 * scale;
    c.right = 0.32 * scale;
    c.top = 0.34 * scale;
    c.bottom = -0.24 * scale;
    c.near = 0.2 * scale;
    c.far = 2.4 * scale;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.0012 * scale;
    key.shadow.radius = 4;
  }
  key.target.position.set(0, 0.08 * scale, 0);
  const at = new Vector3();
  return {
    key,
    rim,
    aim(azimuth, elevation, origin) {
      if (origin) at.copy(origin);
      key.position
        .set(Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation))
        .multiplyScalar(1.1 * scale)
        .add(at);
      key.position.y += 0.08 * scale;
      key.target.position.set(at.x, at.y + 0.08 * scale, at.z);
      rim.position.copy(rimDir).add(at);
      rim.target.position.copy(at);
    },
  };
}
