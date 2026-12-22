/*
 * KLAYRS scroll scene (source). The page loads the bundled js/cups.min.js.
 * Rebuild after editing:
 *   npm i three esbuild
 *   npx esbuild js/cups.js --bundle --minify --format=iife --outfile=js/cups.min.js
 */
import {
  BackSide, BoxGeometry, BufferAttribute, BufferGeometry, CanvasTexture, CatmullRomCurve3, Color,
  CylinderGeometry, DirectionalLight, Group, LatheGeometry, Mesh, MeshBasicMaterial,
  MeshPhysicalMaterial, MeshStandardMaterial, NeutralToneMapping, PCFShadowMap, PerspectiveCamera,
  PlaneGeometry, PMREMGenerator, Scene, ShadowMaterial, SRGBColorSpace, TubeGeometry, Vector2, Vector3, WebGLRenderer,
} from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

const TAU = Math.PI * 2;
const UP = new Vector3(0, 1, 0);
const LAYER = 0.033;  // height of one printed layer
const REAL_LAYERS = 71; // layers of the real piece, shown in the counter; the model is drawn with fewer
const BEAD = 0.074;   // width of the clay strand

/* profile: radius from foot to rim. sides/twist: the polygon foot that turns into a round rim.
   depth: how far the glaze runs down, as a share of the height. */
const CUPS = [
  { id: 'schale', layers: 42, sides: 9, twist: 0.55, profile: [0.66, 0.77, 0.87, 0.95, 0.99, 1.0], depth: 0.5,
    thin: '#86b8a2', thick: '#1488a8', inside: '#3d8371', speck: 1, gloss: 1, halo: 0.35 },
  { id: 'twist380', layers: 43, sides: 9, twist: 0.6, profile: [0.47, 0.57, 0.66, 0.72, 0.75, 0.73], depth: 0.47,
    thin: '#a3b8cf', thick: '#809dc0', inside: '#7391b3', speck: 0, gloss: 0.25, halo: 1 },
  { id: 'twist170', layers: 28, sides: 9, twist: 0.75, profile: [0.47, 0.56, 0.62, 0.635, 0.61, 0.55], depth: 0.48,
    thin: '#d4685c', thick: '#b02a2a', inside: '#9c2522', speck: 0, gloss: 1, halo: 0.15 },
  { id: 'twist70', layers: 21, sides: 7, twist: 0.6, profile: [0.31, 0.375, 0.42, 0.45, 0.47, 0.465], depth: 0.62,
    thin: '#c2aa84', thick: '#ad9269', inside: '#a68c64', speck: 0, gloss: 0.8, halo: 0 },
];

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const mix = (a, b, t) => a + (b - a) * t;
const ramp = (a, b, x) => clamp((x - a) / (b - a));
const smooth = (a, b, x) => { const t = ramp(a, b, x); return t * t * (3 - 2 * t); };

/* ---------- shape ---------- */

function sampleProfile(points, v) {
  const n = points.length - 1;
  const x = clamp(v) * n;
  const i = Math.min(n - 1, Math.floor(x));
  const t = x - i;
  const p1 = points[i], p2 = points[i + 1];
  const p0 = i > 0 ? points[i - 1] : 2 * p1 - p2;
  const p3 = i < n - 1 ? points[i + 2] : 2 * p2 - p1;
  return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t);
}

function radiusAt(cup, theta, v) {
  const step = TAU / cup.sides;
  const a = (((theta + cup.twist * v) % step) + step) % step;
  const polygon = Math.cos(step / 2) / Math.cos(a - step / 2);
  const facet = 1 - smooth(0.25, 1, v);
  return sampleProfile(cup.profile, v) * mix(1, polygon * 1.03, facet * 0.88);
}

/* The nozzle path: a spiral for the floor, then a helix for the wall. t counts turns. */
function pathAt(cup, t, out) {
  const theta = t * TAU;
  if (t < cup.floor) {
    const r = radiusAt(cup, theta, 0) * (t / cup.floor);
    return out.set(Math.cos(theta) * r, LAYER / 2, Math.sin(theta) * r);
  }
  const v = Math.min((t - cup.floor) / (cup.layers - 1), 1);
  const r = radiusAt(cup, theta, v);
  return out.set(Math.cos(theta) * r, LAYER * (0.5 + v * (cup.layers - 1)), Math.sin(theta) * r);
}

function buildStrand(cup, perTurn, ring) {
  const start = 0.2;
  const segments = Math.round((cup.turns - start) * perTurn);
  const count = (segments + 1) * ring;
  const position = new Float32Array(count * 3);
  const normal = new Float32Array(count * 3);
  const wall = new Float32Array(count * 3);
  const info = new Float32Array(count * 3); // turn, outwardness (-1 inside .. 1 outside), groove
  const index = new Uint32Array(segments * ring * 6);
  const p = new Vector3(), a = new Vector3(), b = new Vector3();
  const halfW = BEAD / 2, halfH = LAYER * 0.6;
  let k = 0, q = 0;

  for (let i = 0; i <= segments; i++) {
    const t = start + (i / segments) * (cup.turns - start);
    pathAt(cup, t, p); pathAt(cup, t - 0.002, a); pathAt(cup, t + 0.002, b);
    const tx = b.x - a.x, tz = b.z - a.z, len = Math.hypot(tx, tz) || 1;
    const ox = tz / len, oz = -tx / len; // horizontal outward direction
    const onFloor = t < cup.floor;
    const v = (t - cup.floor) / (cup.layers - 1);
    const slope = onFloor ? 0
      : (sampleProfile(cup.profile, v + 0.01) - sampleProfile(cup.profile, v - 0.01)) / (0.02 * (cup.layers - 1) * LAYER);
    const wl = Math.hypot(1, slope);

    for (let j = 0; j < ring; j++) {
      const ang = (j / ring) * TAU;
      const c = Math.cos(ang), s = Math.sin(ang);
      // squashed strand: a superellipse, flatter on its sides than a round tube
      const m = Math.pow(Math.pow(Math.abs(c), 3) + Math.pow(Math.abs(s), 3), -1 / 3);
      const x = c * m, y = s * m;
      let nx = (Math.sign(x) * Math.pow(Math.abs(x), 2)) / halfW;
      let ny = (Math.sign(y) * Math.pow(Math.abs(y), 2)) / halfH;
      const nl = Math.hypot(nx, ny); nx /= nl; ny /= nl;

      position[k * 3] = p.x + ox * x * halfW;
      position[k * 3 + 1] = p.y + y * halfH;
      position[k * 3 + 2] = p.z + oz * x * halfW;
      normal[k * 3] = ox * nx; normal[k * 3 + 1] = ny; normal[k * 3 + 2] = oz * nx;
      const side = c >= 0 ? 1 : -1;
      if (onFloor) wall[k * 3 + 1] = 1;
      else {
        wall[k * 3] = (side * ox) / wl; wall[k * 3 + 1] = (-side * slope) / wl; wall[k * 3 + 2] = (side * oz) / wl;
      }
      info[k * 3] = t;
      info[k * 3 + 1] = onFloor ? (s > -0.3 ? -1 : 1) : c;
      info[k * 3 + 2] = onFloor ? Math.abs(x) : Math.abs(y);
      k++;
      if (i < segments) {
        const v0 = i * ring + j, v1 = i * ring + ((j + 1) % ring), v2 = v0 + ring, v3 = v1 + ring;
        index[q++] = v0; index[q++] = v1; index[q++] = v2;
        index[q++] = v1; index[q++] = v3; index[q++] = v2;
      }
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(position, 3));
  g.setAttribute('normal', new BufferAttribute(normal, 3));
  g.setAttribute('aWall', new BufferAttribute(wall, 3));
  g.setAttribute('aInfo', new BufferAttribute(info, 3));
  g.setIndex(new BufferAttribute(index, 1));
  g.computeBoundingSphere();
  g.userData = { segments, ring, start };
  return g;
}

/* ---------- clay and glaze material ---------- */

const VERTEX_HEAD = /* glsl */`
attribute vec3 aWall; attribute vec3 aInfo;
varying vec3 vP; varying vec3 vWall; varying vec3 vInfo;
#include <common>`;

const FRAGMENT_HEAD = /* glsl */`
#include <common>
varying vec3 vP; varying vec3 vWall; varying vec3 vInfo;
uniform float uTurn, uFlow, uSweep, uBack, uHeight, uDepth, uSpeck, uGloss, uHalo, uSeed;
uniform vec3 uThin, uThick, uInside;
float hash(vec3 p){ p = fract(p * .3183099 + vec3(.1,.2,.3)); p *= 17.; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float noise(vec3 x){
  vec3 i = floor(x), f = fract(x); f = f*f*(3.-2.*f);
  return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);
}
/* Height of the lower glaze edge, built from sine waves so it is always rounded.
   Some stretches flow faster than others, but all end on the same soft line.
   Every term only grows with uFlow, so the glaze can never move back up. */
float glazeEdge(float theta, float inner){
  vec3 c = vec3(cos(theta), sin(theta), uSeed);
  float s = uSeed;
  float order = fract((theta - uBack) / 6.2831853);
  float local = clamp((uFlow - .05 - order * uSweep) / (.94 - uSweep), 0., 1.);
  float pace = .5 + .25 * sin(4. * theta + s * 2.1) + .25 * sin(7. * theta + s * 3.7 + sin(2. * theta));
  float run = 1. - pow(1. - local, mix(1.3, 3.4, pace));
  float wave = .075 * sin(theta + s) + .06 * sin(2. * theta + s * 1.7) + .04 * sin(3. * theta + s * 2.9)
             + .03 * sin(5. * theta + s * 4.3 + .8 * sin(theta)) + .085 * (pace - .5);
  float depth = (uDepth + wave) * run;
  float inside = 1.15 * smoothstep(.0, .75, uFlow) + (noise(c * 5.) - .5) * .2 * step(.001, uFlow);
  return uHeight * (1. - mix(depth, inside, inner)) + .03 * (1. - smoothstep(0., .06, mix(local, uFlow, inner)));
}`;

const FRAGMENT_COLOR = /* glsl */`
#include <color_fragment>
float theta = atan(vP.z, vP.x);
float inner = smoothstep(.05, -.05, vInfo.y);
float groove = smoothstep(.45, 1., vInfo.z);
float edge = glazeEdge(theta, inner);
float above = vP.y - edge + groove * .016;            // glaze creeps further along the grooves
float px = fwidth(vP.y) + .0015;
float glaze = smoothstep(-px, px, above);
float pool = exp(-max(above, 0.) * 5.5);                // thicker towards its lower edge

float grain = noise(vP * 95.), blot = noise(vP * 5.);
vec3 clay = mix(vec3(.52,.40,.26), vec3(.60,.475,.325), blot * .6 + grain * .4);
clay *= 1. - .5 * step(.93, noise(vP * 62. + 9.)) * grain;
clay *= mix(1., .62, groove);
float fresh = exp(-max(uTurn - vInfo.x, 0.) * .55);    // just extruded clay is still wet
clay *= mix(1., .66, fresh);
float halo = exp(-abs(above) * 32.) * step(.001, uFlow) * (1. - inner);
clay = mix(clay, vec3(.46,.19,.055), halo * uHalo * .75);

float cloud = noise(vP * vec3(4.,7.,4.) + 20.);
float body = clamp(groove * .65 + pool * .95 + (cloud - .5) * .7, 0., 1.);
vec3 coat = mix(uThin, uThick, body);
coat = mix(coat, uInside * mix(1.1, .75, groove), inner * .85);
coat *= .93 + .14 * noise(vP * 130.);
float speck = smoothstep(.80, .88, noise(vP * vec3(27.,15.,27.) + 40.)) * smoothstep(.3, .6, noise(vP * 70.));
coat = mix(coat, vec3(.13,.025,.008), speck * uSpeck * .9);
diffuseColor.rgb = mix(clay, coat, glaze);`;

function clayMaterial(cup, seed) {
  const material = new MeshPhysicalMaterial({ roughness: 0.92, clearcoat: 1, clearcoatRoughness: 0.09, envMapIntensity: 0.95 });
  const uniforms = {
    uTurn: { value: 0 }, uFlow: { value: 0 }, uSweep: { value: 0 }, uBack: { value: 0 },
    uHeight: { value: cup.height }, uDepth: { value: cup.depth }, uSpeck: { value: cup.speck },
    uGloss: { value: cup.gloss }, uHalo: { value: cup.halo }, uSeed: { value: seed },
    uThin: { value: new Color(cup.thin) }, uThick: { value: new Color(cup.thick) }, uInside: { value: new Color(cup.inside) },
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', VERTEX_HEAD)
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvP = position; vInfo = aInfo; vWall = normalMatrix * aWall;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', FRAGMENT_HEAD)
      .replace('#include <color_fragment>', FRAGMENT_COLOR)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(mix(.93, .5, fresh), mix(.62, .3, uGloss), glaze);`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        vec3 up = normalize((viewMatrix * vec4(0.,1.,0.,0.)).xyz);
        float fill = glaze * abs(vInfo.y) * mix(.45, .85, pool);
        normal = normalize(mix(normal, normalize(vWall), fill));
        float lip = glaze * exp(-above * 60.) * (1. - inner);
        normal = normalize(normal - up * lip * .9);
        normal = normalize(normal + (vec3(grain, noise(vP*90.+5.), noise(vP*90.+11.)) - .5) * mix(.30, .035, glaze));`)
      .replace('#include <clearcoat_normal_fragment_maps>', `#include <clearcoat_normal_fragment_maps>
        clearcoatNormal = normal;`)
      .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
        material.clearcoat *= max(glaze * uGloss, fresh * .25);`);
  };
  material.userData = uniforms;
  return material;
}

/* ---------- objects ---------- */

function createCup(cup, i, quality) {
  cup.height = cup.layers * LAYER;
  cup.floor = Math.max(4, Math.round(cup.profile[0] / (BEAD * 0.95)));
  cup.turns = cup.floor + cup.layers;
  cup.rim = cup.profile[cup.profile.length - 1];
  const geometry = buildStrand(cup, Math.round((i === 0 ? 170 : 120) * quality), quality < 1 ? 10 : 12);
  const material = clayMaterial(cup, i * 7.3 + 1.7);
  const mesh = new Mesh(geometry, material);
  mesh.castShadow = mesh.receiveShadow = true;
  const group = new Group();
  group.add(mesh);
  const { segments, ring, start } = geometry.userData;
  return {
    ...cup, group, mesh, uniforms: material.userData,
    print(amount) {
      const turn = mix(start, cup.turns, clamp(amount));
      const n = Math.floor(clamp(amount) * segments);
      geometry.setDrawRange(0, n * ring * 6);
      mesh.visible = n > 0;
      material.userData.uTurn.value = amount >= 1 ? cup.turns + 50 : turn;
      return turn;
    },
  };
}

/* Clay extruder: steel nozzle, auger housing with a clay hose, stepper motor, carried by an arm. */
function createNozzle() {
  const g = new Group();
  const steel = new MeshStandardMaterial({ color: '#e4e2dc', metalness: 0.85, roughness: 0.3, envMapIntensity: 1.7 });
  const nut = new MeshStandardMaterial({ color: '#cfccc4', metalness: 0.85, roughness: 0.38, envMapIntensity: 1.6, flatShading: true });
  const alu = new MeshStandardMaterial({ color: '#d3d2cd', metalness: 0.6, roughness: 0.5, envMapIntensity: 1.3 });
  const black = new MeshStandardMaterial({ color: '#2b2b29', metalness: 0.2, roughness: 0.6 });
  const hose = new MeshPhysicalMaterial({ color: '#c9b18a', roughness: 0.45, clearcoat: 0.7, clearcoatRoughness: 0.25 });
  const add = (geometry, material, x, y, z) => {
    const m = new Mesh(geometry, material);
    m.position.set(x, y, z);
    m.castShadow = m.receiveShadow = true;
    g.add(m);
    return m;
  };
  const tube = (radius, h, material, y, sides = 48) => add(new CylinderGeometry(radius, radius, h, sides), material, 0, y + h / 2, 0);

  add(new LatheGeometry([
    [0, 0], [0.034, 0], [0.039, 0.012], [0.042, 0.1], [0.05, 0.13], [0.088, 0.27], [0.088, 0.3], [0, 0.3],
  ].map(([x, y]) => new Vector2(x, y)), 48), steel, 0, 0, 0);
  tube(0.118, 0.085, nut, 0.3, 6);
  tube(0.1, 0.42, alu, 0.385);
  tube(0.135, 0.03, steel, 0.4);
  tube(0.135, 0.03, steel, 0.79);

  // four long bolts hold the housing together
  for (let i = 0; i < 4; i++) {
    const a = Math.PI / 4 + (i * Math.PI) / 2, x = Math.cos(a) * 0.119, z = Math.sin(a) * 0.119;
    add(new CylinderGeometry(0.009, 0.009, 0.4, 12), steel, x, 0.605, z);
    add(new CylinderGeometry(0.017, 0.017, 0.018, 6), nut, x, 0.392, z);
  }

  // clay feed: a side port and the hose that leads up and out of the picture
  const port = add(new CylinderGeometry(0.066, 0.066, 0.12, 32), steel, -0.14, 0.62, 0);
  port.rotation.z = Math.PI / 2;
  const curve = new CatmullRomCurve3([
    [-0.17, 0.62, 0], [-0.3, 0.63, 0], [-0.43, 0.75, -0.02], [-0.47, 1.0, -0.06], [-0.42, 1.5, -0.14], [-0.3, 2.4, -0.25], [-0.2, 4.5, -0.3],
  ].map((v) => new Vector3(...v)));
  add(new TubeGeometry(curve, 260, 0.05, 28), hose, 0, 0, 0);

  // coupling and stepper motor
  tube(0.075, 0.08, steel, 0.82);
  add(new RoundedBoxGeometry(0.33, 0.045, 0.33, 4, 0.016), alu, 0, 0.92, 0);
  add(new RoundedBoxGeometry(0.33, 0.2, 0.33, 4, 0.03), black, 0, 1.04, 0);
  add(new RoundedBoxGeometry(0.33, 0.045, 0.33, 4, 0.016), alu, 0, 1.16, 0);

  // the arm that carries the head: slotted aluminium profile
  add(new RoundedBoxGeometry(0.3, 0.3, 0.04, 3, 0.012), black, 0, 0.98, -0.19);
  add(new BoxGeometry(7, 0.16, 0.1), alu, 3.4, 0.99, -0.26);
  add(new BoxGeometry(7, 0.026, 0.004), black, 3.4, 0.99, -0.209);
  return g;
}

/* A small photo studio, only used for reflections. */
function studioEnvironment(renderer) {
  const room = new Scene();
  room.add(new Mesh(new BoxGeometry(20, 12, 20), new MeshBasicMaterial({ color: '#8d877c', side: BackSide })));
  const box = (w, h, x, y, z, power) => {
    const m = new Mesh(new PlaneGeometry(w, h), new MeshBasicMaterial({ color: new Color('#fff8ec').multiplyScalar(power) }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
  };
  box(4.5, 6, -8, 4, 4, 9);
  box(2, 7, 9, 3, 2, 5);
  box(9, 5, 0, 5.8, -1, 4);
  const pmrem = new PMREMGenerator(renderer);
  const texture = pmrem.fromScene(room, 0.025).texture;
  pmrem.dispose();
  return texture;
}

function contactTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const x = c.getContext('2d');
  const g = x.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgba(25,18,8,.85)'); g.addColorStop(0.55, 'rgba(25,18,8,.6)');
  g.addColorStop(0.75, 'rgba(25,18,8,.18)'); g.addColorStop(1, 'rgba(25,18,8,0)');
  x.fillStyle = g; x.fillRect(0, 0, 128, 128);
  return new CanvasTexture(c);
}

/* ---------- page ---------- */

function init() {
  const section = document.querySelector('.making');
  const stage = section.querySelector('.stage');
  const canvas = section.querySelector('canvas');
  const steps = [...section.querySelectorAll('.step')];
  const labels = [...section.querySelectorAll('.label')];
  const counter = section.querySelector('.counter');
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const small = matchMedia('(max-width: 760px)').matches;

  let renderer;
  try { renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true }); }
  catch { return; } // without WebGL the section stays plain text
  document.documentElement.classList.add(still ? 'still' : 'live');

  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;

  const scene = new Scene();
  scene.environment = studioEnvironment(renderer);
  scene.environmentIntensity = 0.8;
  const camera = new PerspectiveCamera(26, 1, 0.1, 60);
  const key = new DirectionalLight('#fff6ea', 1.9);
  key.position.set(-4.5, 6, 4);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.radius = 5;
  key.shadow.normalBias = 0.012;
  Object.assign(key.shadow.camera, { left: -4.2, right: 4.2, top: 4.2, bottom: -4.2, near: 1, far: 18 });
  scene.add(key);

  const floor = new Mesh(new PlaneGeometry(40, 40), new ShadowMaterial({ color: '#1a1206', opacity: 0.2 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const cups = CUPS.map((c, i) => createCup(c, i, small ? 0.75 : 1));
  const contact = contactTexture();
  cups.forEach((cup) => {
    cup.contact = new Mesh(new PlaneGeometry(1, 1), new MeshBasicMaterial({ map: contact, transparent: true, depthWrite: false }));
    cup.contact.rotation.x = -Math.PI / 2;
    cup.contact.scale.setScalar(cup.profile[0] * 2.75);
    scene.add(cup.group, cup.contact);
  });
  const hero = cups[0];
  const nozzle = createNozzle();
  scene.add(nozzle); // not part of the turning cup: the arm keeps its direction

  const stream = new Mesh(new CylinderGeometry(0.028, 0.034, 1, 20),
    new MeshPhysicalMaterial({ color: '#2a9db8', roughness: 0.2, clearcoat: 1, clearcoatRoughness: 0.05 }));
  hero.group.add(stream);

  const SPIN_AT_POUR = 1.1;
  hero.uniforms.uSweep.value = 0.55;
  // The pour starts and ends at the back of the cup, where the seam is out of sight.
  const back = -Math.PI / 2 + SPIN_AT_POUR + 0.5;
  hero.uniforms.uBack.value = back;

  const paper = new Color('#e9e5dc'), clayTone = new Color('#cdb78f'), lake = new Color('#0e3d47');
  const background = new Color();
  const point = new Vector3(), look = new Vector3();
  let width = 0, height = 0, narrow = false;

  function resize() {
    width = stage.clientWidth; height = stage.clientHeight;
    narrow = width <= 760;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
  }

  function draw(p) {
    const lineup = smooth(0.76, 0.86, p);

    const spin = mix(0.2, SPIN_AT_POUR, ramp(0, 0.48, p)) + ramp(0.48, 1, p) * 0.7;

    // 1. print
    const amount = mix(0.03, 1, ramp(0, 0.42, p));
    const turn = hero.print(amount);
    pathAt(hero, turn, point);
    const lift = smooth(0.42, 0.5, p);
    point.applyAxisAngle(UP, spin);
    nozzle.position.set(point.x, point.y + LAYER * 0.55 + lift * 6, point.z);
    nozzle.visible = lift < 1;
    const layer = clamp(Math.ceil(((turn - hero.floor) / hero.layers) * REAL_LAYERS), 1, REAL_LAYERS);
    counter.textContent = `Schicht ${layer} von ${REAL_LAYERS}`;

    // 2. pour
    const flow = ramp(0.48, 0.73, p);
    hero.uniforms.uFlow.value = flow;
    const angle = back + clamp((flow - 0.05) / 0.55) * TAU;
    const top = hero.height + (1 - ramp(0.6, 0.68, flow)) * 6;
    const bottom = hero.height + (1 - ramp(0, 0.05, flow)) * 6;
    stream.visible = flow > 0 && top - bottom > 0.01;
    stream.scale.y = Math.max(top - bottom, 0.01);
    stream.position.set(Math.cos(angle) * hero.rim, (top + bottom) / 2, Math.sin(angle) * hero.rim);

    // 3. line-up
    const slots = narrow
      ? [[-0.95, -1.6], [1.05, -1.6], [-0.95, 2.0], [1.05, 2.0]]
      : [[-2.35, 0], [-0.25, 0], [1.42, 0], [2.78, 0]];
    cups.forEach((cup, i) => {
      const s = i === 0 ? lineup : 1;
      cup.group.position.set(slots[i][0] * s, 0, slots[i][1] * s);
      cup.group.rotation.y = i === 0
        ? spin
        : 0.6 * i + (1 - smooth(0.78, 1, p)) * 1.6;
      let printed = amount;
      if (i > 0) {
        printed = ramp(0.785 + i * 0.012, 0.87 + i * 0.012, p);
        cup.print(printed);
        cup.uniforms.uFlow.value = ramp(0.86 + i * 0.012, 0.945 + i * 0.012, p);
      }
      cup.contact.position.set(cup.group.position.x, 0.002 + i * 0.0004, cup.group.position.z);
      cup.contact.material.opacity = smooth(0, 0.35, printed) * 0.75;
    });

    // camera: low and close on the first layers, rising with the cup, looking into it for the pour
    const rise = smooth(0, 0.42, p), pour = smooth(0.43, 0.54, p);
    const elevation = mix(mix(mix(0.5, 0.2, rise), 0.36, pour), narrow ? 0.75 : 0.2, lineup);
    const lookY = mix(mix(mix(0.22, 0.62, rise), 0.68, pour), narrow ? 0.35 : 0.6, lineup);
    const tallHero = mix(mix(1.9, 2.6, rise), 2.45, pour) * (narrow ? 1.25 : 1);
    const wideHero = mix(2.5, 2.8, rise);
    const tall = mix(tallHero, narrow ? 6.4 : 3.1, lineup);
    const wide = mix(wideHero, narrow ? 4.2 : 7.7, lineup);
    const share = mix(narrow ? 1 : 0.618, 1, lineup);
    const view = Math.max(tall, wide / (camera.aspect * share));
    const distance = view / (2 * Math.tan((camera.fov * Math.PI) / 360));
    look.set(0, lookY, 0);
    camera.position.set(0, lookY + Math.sin(elevation) * distance, Math.cos(elevation) * distance);
    camera.lookAt(look);
    const shiftX = narrow ? 0 : mix(0.191, 0, lineup); // centre of the 61.8% column
    const shiftY = mix(narrow ? -0.1 : 0.02, narrow ? 0.05 : 0.07, lineup);
    camera.setViewOffset(width, height, -shiftX * width, -shiftY * height, width, height);
    camera.updateMatrixWorld();

    // page around the model
    background.copy(paper).lerp(clayTone, smooth(0.0, 0.1, p)).lerp(lake, smooth(0.43, 0.5, p)).lerp(paper, smooth(0.75, 0.81, p));
    stage.style.backgroundColor = `#${background.getHexString()}`;
    const shown = [1 - smooth(0.41, 0.445, p), smooth(0.485, 0.52, p) * (1 - smooth(0.735, 0.76, p)), smooth(0.8, 0.84, p)];
    steps.forEach((el, i) => {
      el.style.opacity = shown[i];
      el.style.visibility = shown[i] < 0.01 ? 'hidden' : 'visible';
    });
    labels.forEach((el, i) => {
      const cup = cups[i];
      point.set(slots[i][0], 0, slots[i][1] + cup.profile[0]).project(camera);
      el.style.transform = `translate(${((point.x + 1) / 2) * width}px, ${((1 - point.y) / 2) * height + 18}px) translateX(-50%)`;
      el.style.opacity = smooth(0.9 + i * 0.012, 0.94 + i * 0.012, p);
    });

    renderer.render(scene, camera);
  }

  // Draw only while something changes and the scene is on screen.
  let current = null, frame = 0, last = 0;
  const target = () => {
    if (still) return 1;
    const r = section.getBoundingClientRect();
    return clamp(-r.top / (r.height - innerHeight));
  };
  const onScreen = () => {
    const r = section.getBoundingClientRect();
    return r.top < innerHeight * 1.2 && r.bottom > -innerHeight * 0.2;
  };
  function tick(now) {
    frame = 0;
    if (!onScreen()) { current = null; return; }
    const goal = target();
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    current = current === null ? goal : current + (goal - current) * (1 - Math.exp(-dt * 9));
    if (Math.abs(goal - current) < 0.00004) current = goal;
    draw(current);
    if (current !== goal) request();
  }
  function request() { if (!frame) frame = requestAnimationFrame(tick); }

  addEventListener('scroll', request, { passive: true });
  new ResizeObserver(() => { resize(); request(); }).observe(stage);
  resize();
  request();
}

init();
