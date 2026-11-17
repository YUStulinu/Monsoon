// Geometry of the globe: rotations, the ray from a click to the sphere,
// latitude/longitude, and Web Mercator.

export type Vec3 = [number, number, number];
export type Mat3 = number[]; // row-major 3x3

const RAD = Math.PI / 180;

export function latLonToXyz(lat: number, lon: number): Vec3 {
  return [Math.cos(lat * RAD) * Math.cos(lon * RAD), Math.cos(lat * RAD) * Math.sin(lon * RAD), Math.sin(lat * RAD)];
}

export function xyzToLatLon(p: Vec3): [number, number] {
  const r = Math.hypot(p[0], p[1], p[2]);
  return [Math.asin(p[2] / r) / RAD, Math.atan2(p[1], p[0]) / RAD];
}

/** the view rotation: the point (lat, lon) faces the camera (on +X of view space, z up) */
export function viewRotation(lat: number, lon: number): Mat3 {
  const a = -lon * RAD, b = lat * RAD;
  const rz = [Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a), 0, 0, 0, 1];
  const ry = [Math.cos(b), 0, Math.sin(b), 0, 1, 0, -Math.sin(b), 0, Math.cos(b)];
  return mul(ry, rz);
}

export function mul(a: Mat3, b: Mat3): Mat3 {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[3 * i + j] += a[3 * i + k] * b[3 * k + j];
  return o;
}

export function apply(m: Mat3, v: Vec3): Vec3 {
  return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
}

export const transpose = (m: Mat3): Mat3 => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];

/**
 * The camera sits on the view-space +X axis at distance d, looking at the
 * origin with a vertical field of view fov (radians); screen coordinates
 * sx, sy are in [-1, 1] (y up), aspect = width / height. Returns the point
 * of the unit sphere hit, in view space, or null.
 */
export function pick(sx: number, sy: number, d: number, fov: number, aspect: number): Vec3 | null {
  const t = Math.tan(fov / 2);
  // direction: toward -X, screen right = +Y, screen up = +Z
  const dir: Vec3 = [-1, sx * t * aspect, sy * t];
  const n = Math.hypot(...dir);
  const u: Vec3 = [dir[0] / n, dir[1] / n, dir[2] / n];
  const o: Vec3 = [d, 0, 0];
  const b = o[0] * u[0];
  const c = d * d - 1;
  const disc = b * b - c;
  if (disc < 0) return null;
  const s = -b - Math.sqrt(disc);
  return [o[0] + s * u[0], s * u[1], s * u[2]];
}

/** Web Mercator y in [0, 1] (0 at the top, 85.05 N) for a latitude, clamped */
export function mercatorY(lat: number): number {
  const l = Math.max(-85.0511, Math.min(85.0511, lat)) * RAD;
  return 0.5 - Math.log(Math.tan(Math.PI / 4 + l / 2)) / (2 * Math.PI);
}
