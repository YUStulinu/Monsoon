import { test } from "node:test";
import assert from "node:assert/strict";
import { apply, latLonToXyz, mercatorY, pick, transpose, viewRotation, xyzToLatLon } from "../src/geo.ts";

const close = (a: number, b: number, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test("lat/lon round trip", () => {
  for (const [lat, lon] of [[0, 0], [45, 90], [-30, -120], [89, 179]]) {
    const [a, b] = xyzToLatLon(latLonToXyz(lat, lon));
    close(a, lat);
    close(b, lon);
  }
});

test("the view rotation turns the chosen point to the camera axis", () => {
  for (const [lat, lon] of [[30, 15], [-60, 200], [0, -90]]) {
    const v = apply(viewRotation(lat, lon), latLonToXyz(lat, lon));
    close(v[0], 1);
    close(v[1], 0);
    close(v[2], 0);
  }
});

test("a click at the screen centre hits the point facing the camera", () => {
  const p = pick(0, 0, 3, 0.6, 1.5)!;
  close(p[0], 1);
  const [lat, lon] = xyzToLatLon(apply(transpose(viewRotation(30, 15)), p));
  close(lat, 30);
  close(lon, 15);
  assert.equal(pick(0.99, 0.99, 3, 0.6, 1), null); // off the globe
});

test("Web Mercator", () => {
  close(mercatorY(0), 0.5);
  close(mercatorY(85.0511), 0, 1e-5);
  close(mercatorY(-90), 1, 1e-5);
});
