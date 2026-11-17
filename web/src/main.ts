// The globe: a WebGL sphere textured with the Go server's Web Mercator
// tiles (stitched into one atlas), a field and lead-time picker, drag to
// turn, wheel to zoom, click for the value under the cursor.
import { apply, pick, transpose, viewRotation, xyzToLatLon } from "./geo.ts";

interface Field {
  id: string;
  dataset: string;
  name: string;
  units: string;
  leads_h: number[];
  start: string;
  min: number;
  max: number;
  palette: string;
}

const PALETTES: Record<string, number[][]> = {
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  diverging: [[33, 102, 172], [103, 169, 207], [247, 247, 247], [239, 138, 98], [178, 24, 43]],
  rain: [[250, 250, 250], [161, 218, 180], [65, 182, 196], [34, 94, 168], [37, 52, 148]],
};
const ZOOM = 3; // 8 x 8 tiles of 256 px

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("globe");
const gl = canvas.getContext("webgl")!;

const VS = `
attribute vec2 ll;            // lat, lon in radians
uniform mat3 rot;             // world -> view
uniform float dist, fov, aspect;
varying vec2 vll;
varying float shade;
void main() {
  vec3 p = vec3(cos(ll.x) * cos(ll.y), cos(ll.x) * sin(ll.y), sin(ll.x));
  vec3 v = rot * p;           // camera on +x at dist
  float depth = dist - v.x;
  float t = tan(fov / 2.0);
  gl_Position = vec4(v.y / (depth * t * aspect), v.z / (depth * t), (depth - (dist - 1.0)) / 2.0 - 0.5, 1.0);
  vll = ll;
  shade = 0.55 + 0.45 * max(v.x, 0.0);
}`;
const FS = `
precision highp float;
varying vec2 vll;
varying float shade;
uniform sampler2D atlas;
void main() {
  float lat = clamp(vll.x, -1.4844, 1.4844);
  float y = 0.5 - log(tan(0.7853981634 + lat / 2.0)) / 6.283185307;
  float x = fract((vll.y + 3.14159265) / 6.283185307);
  vec3 c = texture2D(atlas, vec2(x, y)).rgb;
  if (abs(vll.x) > 1.4844) c = vec3(0.55);
  gl_FragColor = vec4(c * shade, 1.0);
}`;

function shader(type: number, src: string) {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
  return s;
}
const prog = gl.createProgram()!;
gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
gl.useProgram(prog);

// the sphere: a latitude-longitude mesh
const NLAT = 90, NLON = 180;
const verts: number[] = [];
for (let j = 0; j <= NLAT; j++) for (let i = 0; i <= NLON; i++) verts.push(-Math.PI / 2 + (Math.PI * j) / NLAT, -Math.PI + (2 * Math.PI * i) / NLON);
const idx: number[] = [];
for (let j = 0; j < NLAT; j++)
  for (let i = 0; i < NLON; i++) {
    const a = j * (NLON + 1) + i, b = a + NLON + 1;
    idx.push(a, b, a + 1, a + 1, b, b + 1);
  }
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, "ll");
gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.enable(gl.DEPTH_TEST);

const view = { lat: 30, lon: 15, dist: 3.2, fov: 0.6 };
let fields: Field[] = [];
let current: Field | null = null;
let lead = 0;
let loadToken = 0;

function draw() {
  const w = canvas.clientWidth * devicePixelRatio, h = canvas.clientHeight * devicePixelRatio;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const r = viewRotation(view.lat, view.lon);
  // GLSL mat3 is column-major: pass the transpose of our row-major matrix
  gl.uniformMatrix3fv(gl.getUniformLocation(prog, "rot"), false, new Float32Array(transpose(r)));
  gl.uniform1f(gl.getUniformLocation(prog, "dist"), view.dist);
  gl.uniform1f(gl.getUniformLocation(prog, "fov"), view.fov);
  gl.uniform1f(gl.getUniformLocation(prog, "aspect"), w / h);
  gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_SHORT, 0);
}

/** all tiles of the zoom level, stitched on a canvas, become the texture */
async function loadAtlas() {
  if (!current) return;
  const token = ++loadToken;
  const n = 1 << ZOOM;
  const atlas = document.createElement("canvas");
  atlas.width = atlas.height = 256 * n;
  const ctx = atlas.getContext("2d")!;
  const jobs: Promise<void>[] = [];
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const img = new Image();
      img.src = `/tiles/${current.id}/${lead}/${ZOOM}/${x}/${y}.png`;
      jobs.push(img.decode().then(() => ctx.drawImage(img, 256 * x, 256 * y)));
    }
  $("status").textContent = "loading tiles…";
  await Promise.all(jobs);
  if (token !== loadToken) return;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, atlas);
  $("status").textContent = "";
  draw();
}

function legend(f: Field) {
  const c = $<HTMLCanvasElement>("bar");
  const ctx = c.getContext("2d")!;
  const p = PALETTES[f.palette] ?? PALETTES.viridis;
  for (let i = 0; i < c.width; i++) {
    const t = (i / (c.width - 1)) * (p.length - 1);
    const k = Math.min(Math.floor(t), p.length - 2), w = t - k;
    const col = p[k].map((v, j) => Math.round((1 - w) * v + w * p[k + 1][j]));
    ctx.fillStyle = `rgb(${col.join(",")})`;
    ctx.fillRect(i, 0, 1, c.height);
  }
  $("vmin").textContent = fmt(f.min);
  $("vmax").textContent = `${fmt(f.max)} ${f.units}`;
}

const fmt = (v: number) => (Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(1));

function updateLabels() {
  if (!current) return;
  const h = current.leads_h[lead];
  const valid = new Date(Date.parse(current.start + "Z") + h * 3600e3);
  $("lead-label").textContent = `+${h} h (valid ${valid.toISOString().slice(0, 13).replace("T", " ")} UTC)`;
}

function selectField(id: string) {
  current = fields.find((f) => f.id === id) ?? null;
  if (!current) return;
  const s = $<HTMLInputElement>("lead");
  s.max = String(current.leads_h.length - 1);
  lead = Math.min(lead, current.leads_h.length - 1);
  s.value = String(lead);
  legend(current);
  updateLabels();
  loadAtlas();
}

async function main() {
  const r = await fetch("/api/catalog");
  fields = (await r.json()).fields;
  const sel = $<HTMLSelectElement>("field");
  for (const f of fields) sel.add(new Option(`${f.dataset}: ${f.name}`, f.id));
  sel.onchange = () => selectField(sel.value);
  const s = $<HTMLInputElement>("lead");
  s.oninput = () => {
    lead = Number(s.value);
    updateLabels();
    loadAtlas();
  };
  selectField(fields[0].id);
  // drag to turn, wheel to zoom, click for a value
  let drag: { x: number; y: number; moved: boolean } | null = null;
  canvas.onpointerdown = (e) => {
    drag = { x: e.clientX, y: e.clientY, moved: false };
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
    view.lon -= dx * 0.3 * (view.dist - 1);
    view.lat = Math.max(-89, Math.min(89, view.lat + dy * 0.3 * (view.dist - 1)));
    drag.x = e.clientX;
    drag.y = e.clientY;
    draw();
  };
  canvas.onpointerup = async (e) => {
    const moved = drag?.moved;
    drag = null;
    if (moved || !current) return;
    const b = canvas.getBoundingClientRect();
    const sx = ((e.clientX - b.left) / b.width) * 2 - 1, sy = 1 - ((e.clientY - b.top) / b.height) * 2;
    const p = pick(sx, sy, view.dist, view.fov, b.width / b.height);
    if (!p) return;
    const [lat, lon] = xyzToLatLon(apply(transpose(viewRotation(view.lat, view.lon)), p));
    const v = await (await fetch(`/api/value?field=${current.id}&lead=${lead}&lat=${lat}&lon=${lon}`)).json();
    $("value").textContent = `${lat.toFixed(1)}°, ${lon.toFixed(1)}°: ${fmt(v.value)} ${v.units}`;
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    view.dist = Math.max(1.3, Math.min(6, view.dist * Math.exp(e.deltaY * 0.001)));
    draw();
  };
  addEventListener("resize", draw);
}

main().catch((e) => ($("status").textContent = String(e)));
