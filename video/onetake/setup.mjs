// Copies the libraries and fonts the page loads out of node_modules, so that a render needs no network.
import { cpSync, mkdirSync } from "node:fs";

const N = "node_modules/";
mkdirSync("lib/lines", { recursive: true });
mkdirSync("assets/fonts", { recursive: true });
for (const f of ["three.module.js", "three.core.js"]) cpSync(`${N}three/build/${f}`, `lib/${f}`);
for (const f of ["LineMaterial.js", "LineSegments2.js", "LineSegmentsGeometry.js"]) cpSync(`${N}three/examples/jsm/lines/${f}`, `lib/lines/${f}`);
cpSync(`${N}gsap/dist/gsap.min.js`, "lib/gsap.min.js");
for (const w of [500, 600, 700]) cpSync(`${N}@fontsource/barlow-semi-condensed/files/barlow-semi-condensed-latin-${w}-normal.woff2`, `assets/fonts/barlow-${w}.woff2`);
