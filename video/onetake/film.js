// Draws the robot's head (three.js) and the marks on the real wall. Every frame is a function of its number; film.py decided what happens when.
import * as THREE from "three";
import { LineMaterial } from "./lib/lines/LineMaterial.js";
import { LineSegments2 } from "./lib/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "./lib/lines/LineSegmentsGeometry.js";

const W = 1920, H = 1080, APERTURE = 20.955;
const C = { ground: 0x14110d, paper: 0xe9dfcd, ink: 0x14110d, pick: 0xff8a1f, fall: 0xff2f47, arm: 0x9b9384 };
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (x) => ((x = clamp(x)), x * x * (3 - 2 * x));
const outExpo = (x) => (x >= 1 ? 1 : 1 - 2 ** (-10 * clamp(x)));
const bin = async (u, T) => new T(await (await fetch(u)).arrayBuffer());

async function load() {
  const film = await (await fetch("assets/film.json")).json();
  const [pose, arm, cam, ...clouds] = await Promise.all([
    bin("assets/pose.bin", Int16Array), bin("assets/arm.bin", Float32Array), bin("assets/cam.bin", Float32Array),
    ...[0, 1, 2, 3, 4, 5].map((k) => bin(`assets/look_${k}.bin`, Uint8Array)),
  ]);
  await Promise.all(["500 40px Barlow", "600 40px Barlow", "700 40px Barlow"].map((f) => document.fonts.load(f)));
  return { film, pose, arm, cam, clouds };
}

function build({ film, pose, arm, cam, clouds }) {
  const B = film.beats, { fps, n, slots } = film;
  const canvas = document.getElementById("mind"), tags = document.getElementById("tags").getContext("2d");
  const R = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  R.setPixelRatio(1);
  R.setSize(W, H, false);
  R.localClippingEnabled = true;
  R.shadowMap.enabled = true;
  R.shadowMap.type = THREE.PCFShadowMap;
  const scene = new THREE.Scene(), eye = new THREE.PerspectiveCamera(45, W / H, 0.05, 60);
  eye.up.set(0, 0, 1);
  scene.add(new THREE.HemisphereLight(0xfff4e2, 0x4a4238, 1.5));
  const key = new THREE.DirectionalLight(0xfff1dc, 2.6);
  key.position.set(-2.2, -4.5, 4.6);
  key.target.position.set(0, 0.2, 1);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -2.6, right: 2.6, top: 2.6, bottom: -2.6, near: 1, far: 12 });
  key.shadow.bias = -0.0008;
  key.shadow.normalBias = 0.012;
  scene.add(key, key.target);

  // ---- the point clouds
  const itemCol = new THREE.DataTexture(new Float32Array(256 * 4), 256, 1, THREE.RGBAFormat, THREE.FloatType);
  const strides = [2, 4, 4, 4, 4, 3];
  const dots = clouds.map((u8, k) => {
    const m = u8.length / 8, i16 = new Int16Array(u8.buffer), p = new Float32Array(m * 3), a = new Float32Array(m * 2);
    for (let j = 0; j < m; j++) {
      p[3 * j] = i16[4 * j] / 1000; p[3 * j + 1] = i16[4 * j + 1] / 1000; p[3 * j + 2] = i16[4 * j + 2] / 1000;
      a[2 * j] = u8[8 * j + 6] / 255; a[2 * j + 1] = u8[8 * j + 7];
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("a", new THREE.BufferAttribute(a, 2));
    const mat = new THREE.ShaderMaterial({
      uniforms: { fat: { value: 1 }, walls: { value: 1 }, F: { value: 1200 }, step: { value: strides[k] }, items: { value: itemCol }, show: { value: 1 }, bare: { value: 0.5 }, sweep: { value: 9 }, head: { value: new THREE.Vector3(-0.8, -3.1, 2.05) } },
      vertexShader: `attribute vec2 a; uniform float F, step, bare, sweep, show, fat, walls; uniform sampler2D items; uniform vec3 head; varying vec3 c; varying float keep;
        void main() {
          vec4 v = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * v;
          float x = gl_Position.x / gl_Position.w, d = distance(position, head);
          vec4 t = texture2D(items, vec2((a.y + 0.5) / 256.0, 0.5));
          vec3 paper = vec3(0.914, 0.875, 0.804), low = vec3(0.10, 0.085, 0.07);
          vec3 lum = mix(low, paper, pow(a.x, 1.5));
          c = a.y > 0.5 ? mix(lum, t.rgb * (0.35 + 0.75 * a.x), t.a) : lum * bare;
          float near = clamp(1.0 - (sweep - x) * 7.0, 0.0, 1.0);
          c = mix(c, vec3(1.0, 0.86, 0.68), near * near);
          keep = x < sweep && t.a < 1.5 ? show * (a.y > 0.5 ? 1.0 : walls) : 0.0;
          gl_PointSize = max(1.3, d / 1200.0 * step * F / -v.z * 1.08 * fat) * keep;
          if (keep < 0.05) gl_Position = vec4(9.0);
        }`,
      fragmentShader: `varying vec3 c; varying float keep; void main() { vec2 q = gl_PointCoord - 0.5; if (dot(q, q) > 0.25) discard; gl_FragColor = vec4(c, 1.0); }`,
    });
    const o = new THREE.Points(g, mat);
    o.frustumCulled = false;
    o.visible = false;
    scene.add(o);
    return o;
  });

  // ---- items as solids with ink edges; one set of meshes per item list
  const cube = new THREE.BoxGeometry(1, 1, 1), tube = new THREE.CylinderGeometry(0.5, 0.5, 1, 40), paper = new THREE.Color(C.paper);
  const cubeE = new THREE.EdgesGeometry(cube).attributes.position.array, ring = [];
  for (const y of [-0.5, 0.5]) for (let k = 0; k < 40; k++) for (const j of [k, k + 1]) ring.push(0.5 * Math.cos((j * Math.PI) / 20), y, 0.5 * Math.sin((j * Math.PI) / 20));
  const lines = (arr, color, width) => {
    const g = new LineSegmentsGeometry();
    g.setPositions(arr);
    const m = new LineMaterial({ color, linewidth: width, transparent: true });
    m.resolution.set(W, H);
    return new LineSegments2(g, m);
  };
  function solids(list) {
    const grp = new THREE.Group();
    grp.visible = false;
    scene.add(grp);
    grp.userData.items = list.map((o, j) => {
      const cyl = o.kind.startsWith("cyl"), [w, d, h] = o.size, holder = new THREE.Group();
      const clip = new THREE.Plane(new THREE.Vector3(0, -1, 0), 99);
      const tone = 0.86 + 0.14 * (((o.id * 7919) % 97) / 97);
      const mat = new THREE.MeshStandardMaterial({ color: paper.clone().multiplyScalar(tone), roughness: 0.95, metalness: 0, clippingPlanes: [clip], polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2, transparent: true });
      const pos = cyl ? Array.from(ring) : Array.from(cubeE), inner = new THREE.Group();
      if (cyl) {  // three's cylinder stands along y
        inner.scale.set(w, o.kind === "cyl_v" ? h : d, w);
        if (o.kind === "cyl_v") inner.rotation.x = Math.PI / 2;
      } else inner.scale.set(w, d, h);
      const mesh = new THREE.Mesh(cyl ? tube : cube, mat), e = lines(pos, C.ink, 2.2);
      e.material.clippingPlanes = [clip];
      e.material.clipping = true;
      mesh.castShadow = mesh.receiveShadow = true;
      inner.add(mesh, e);
      holder.add(inner);
      holder.traverse((x) => (x.frustumCulled = false));
      grp.add(holder);
      if (o.c) {
        holder.position.set(...o.c);
        holder.quaternion.set(o.q[1], o.q[2], o.q[3], o.q[0]);
      }
      return { ...o, j, holder, mesh, mat, edge: e, clip, base: mat.color.clone(), front: o.c ? o.c[1] - 0.5 * Math.hypot(w, d) : 0, deep: Math.hypot(w, d) };
    });
    return grp;
  }
  const looks = {};
  const look = (t) => (looks[t] ??= film.looks[t] ? solids(film.looks[t]) : new THREE.Group());
  const real = solids(film.truth), P = film.plan, neat = solids(P.at.map((_, k) => ({ id: k, kind: "box", size: P.size })));

  // ---- container (inside 2.3 x 2.69 m, back wall at 0.67 m), drawn as lines
  const x = 1.15, y0 = -0.8, y1 = 0.67, z = 2.69, q = [];
  const seg = (...v) => q.push(...v);
  for (const s of [-x, x]) seg(s, y0, 0, s, y1, 0, s, y0, z, s, y1, z, s, y0, 0, s, y0, z, s, y1, 0, s, y1, z);
  seg(-x, y1, 0, x, y1, 0, -x, y1, z, x, y1, z, -x, y0, 0, x, y0, 0, -x, y0, z, x, y0, z);
  const shell = lines(q, 0x6f6658, 2);
  shell.frustumCulled = false;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.MeshStandardMaterial({ color: 0x1b1712, roughness: 1 }));
  floor.receiveShadow = true;
  floor.position.z = -0.004;
  scene.add(shell, floor);

  // ---- the arm as it is planned: bones between the joints, and the vacuum pad
  const armG = new THREE.Group(), bone = new THREE.CylinderGeometry(1, 1, 1, 24), ball = new THREE.SphereGeometry(1, 24, 16);
  const am = new THREE.MeshStandardMaterial({ color: C.arm, roughness: 0.9 });
  const RAD = [0.24, 0.2, 0.15, 0.11, 0.1, 0.09, 0.07], bones = RAD.map((r) => new THREE.Mesh(bone, am)), balls = RAD.map((r) => new THREE.Mesh(ball, am));
  const pad = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.3, 0.12), am), padE = lines(Array.from(new THREE.EdgesGeometry(pad.geometry).attributes.position.array), C.ink, 2.2);
  const padG = new THREE.Group();
  pad.position.z = padE.position.z = -0.06;
  padG.add(pad, padE);
  armG.add(...bones, ...balls, padG);
  armG.traverse((o) => ((o.receiveShadow = true), (o.frustumCulled = false)));  // its shadow would hide the wall
  scene.add(armG);
  const up = new THREE.Vector3(0, 1, 0), pa = new THREE.Vector3(), pb = new THREE.Vector3();
  function setArm(f) {
    const o = f * 31;
    for (let k = 0; k < 7; k++) {
      pa.fromArray(arm, o + 3 * k);
      pb.fromArray(arm, o + 3 * k + 3);
      const L = pa.distanceTo(pb);
      bones[k].position.copy(pa).lerp(pb, 0.5);
      bones[k].quaternion.setFromUnitVectors(up, pb.clone().sub(pa).normalize());
      bones[k].scale.set(RAD[k], Math.max(0.001, L), RAD[k]);
      balls[k].position.copy(pb);
      balls[k].scale.setScalar(RAD[Math.min(6, k + 1)] * 1.12);
    }
    padG.position.fromArray(arm, o + 24);
    padG.quaternion.set(arm[o + 28], arm[o + 29], arm[o + 30], arm[o + 27]);
  }

  const setPose = (it, f) => {
    const o = (f * slots + it.j) * 7;
    it.holder.position.set(pose[o] / 1000, pose[o + 1] / 1000, pose[o + 2] / 1000);
    it.holder.quaternion.set(pose[o + 4], pose[o + 5], pose[o + 6], pose[o + 3]).normalize();
    it.holder.visible = pose[o] < 4000 && (pose[o] || pose[o + 1] || pose[o + 2]) !== 0;
  };
  const moved = (it, f, f0) => {
    const o = (f * slots + it.j) * 7, k = (f0 * slots + it.j) * 7;
    return Math.hypot(pose[o] - pose[k], pose[o + 1] - pose[k + 1], pose[o + 2] - pose[k + 2]) / 1000;
  };
  const home = (o) => (o.holder.position.set(...o.c), o.holder.quaternion.set(o.q[1], o.q[2], o.q[3], o.q[0]));  // where the picture had it: a frame must not depend on the one drawn before
  const paint = (it, color, mix) => it.mat.color.copy(it.base).lerp(tmp.set(color), mix);
  const tmp = new THREE.Color();
  const hasClip = new Set((document.body.dataset.clips || "").split(" ").filter(Boolean));

  // order in which the items are counted: from the top left, row by row, as an eye would do it
  const first = film.looks[0], order = [...first].sort((a, b) => Math.round((b.c[2] - a.c[2]) / 0.5) || a.c[0] - b.c[0]).map((o) => o.id);
  const tagAt = (id) => {  // seconds after the beat: slow at first, then faster and faster
    const k = order.indexOf(id);
    return k < 3 ? 0.35 + k * 0.55 : 1.75 + 1.75 * Math.pow((k - 3) / (order.length - 4), 0.6);
  };

  const state = (f) => {
    let lo = 0, hi = film.states.length - 1;
    while (lo < hi) {
      const m = (lo + hi + 1) >> 1;
      film.states[m].f <= f ? (lo = m) : (hi = m - 1);
    }
    return { ...film.states[lo].s, f0: film.states[lo].f, f1: film.states[lo + 1]?.f ?? n };
  };
  let line = W;  // where the sensor's light line stands, px
  const v = new THREE.Vector3();
  const px = (p) => (v.set(...p).project(eye), [(v.x + 1) * W / 2, (1 - v.y) * H / 2, v.z]);

  function chip(id, p, s, fill = "#fff", ink = "#14110d") {
    const [u, w_] = px(p), t = String(id);
    tags.font = "700 30px Barlow";
    const hw = tags.measureText(t).width / 2 + 9;
    tags.save();
    tags.translate(u, w_);
    tags.scale(s, s);
    tags.fillStyle = fill;
    tags.beginPath();
    tags.roundRect(-hw, -19, 2 * hw, 38, 7);
    tags.fill();
    tags.fillStyle = ink;
    tags.textAlign = "center";
    tags.textBaseline = "middle";
    tags.fillText(t, 0, 2);
    tags.restore();
  }
  const faceOf = (o) => {  // the point of an item that the sensor sees best
    const c = new THREE.Vector3(...o.c), d = new THREE.Vector3(-0.8, -3.1, 2.05).sub(c).normalize(), Q = new THREE.Quaternion(o.q[1], o.q[2], o.q[3], o.q[0]), l = d.applyQuaternion(Q.clone().invert());
    const h = o.size.map((s) => s / 2), t = Math.min(...[l.x, l.y, l.z].map((a, i) => h[i] / Math.max(1e-6, Math.abs(a))));
    return l.multiplyScalar(t).applyQuaternion(Q).add(c).toArray();
  };

  function draw(time) {
    const f = clamp(Math.round(time * fps), 0, n - 1), s = state(f), sec = (b) => (f - B[b]) / fps;
    const c = cam.subarray(f * 7, f * 7 + 7), F = (c[6] / APERTURE) * W;
    eye.position.set(c[0], c[1], c[2]);
    eye.fov = (2 * Math.atan(H / 2 / F) * 180) / Math.PI;
    eye.lookAt(c[3], c[4], c[5]);
    eye.updateProjectionMatrix();
    eye.updateMatrixWorld();
    tags.clearRect(0, 0, W, H);
    line = W;
    for (const d of dots) d.visible = false;
    for (const g of Object.values(looks)) g.visible = false;
    real.visible = armG.visible = shell.visible = floor.visible = false;
    canvas.style.clipPath = "none";
    const isReal = s.w === "real", clipName = document.body.dataset.stand === "1" ? null : "x";
    R.setClearColor(C.ground, isReal || s.w === "race" || s.w === "pair" ? 0 : 1);
    neat.visible = path.visible = false;
    if (s.w === "plan") return plan(f, s), R.render(scene, eye);
    if (f >= B.race && f < B.in) race(f);
    if (s.w === "pair") pair(f);
    if (s.w === "race" || s.w === "pair") return R.render(scene, eye);

    if (isReal && !clipName) {  // stand-in while the clip of the real wall is not rendered yet
      R.setClearColor(0x8a8f94, 1);
      real.visible = floor.visible = shell.visible = armG.visible = true;
      for (const it of real.userData.items) (setPose(it, f), (it.clip.constant = 99));
      setArm(f);
    }
    if (isReal && f >= B.sweep && f < B.points) {  // the sensor's line runs over the wall; behind it only dots are left
      const u = (f - B.sweep) / (B.points - B.sweep), e = -0.72 + 1.44 * smooth(u), X = ((e + 1) / 2) * W;
      cloud(0, { bare: 0.55, sweep: e, fat: 1.7 });
      R.setClearColor(C.ground, 1);
      real.visible = floor.visible = shell.visible = armG.visible = false;
      canvas.style.clipPath = `inset(0 ${W - X}px 0 0)`;
      tags.fillStyle = "#ffe2bd";
      tags.fillRect(X - 2.5, 0, 5, H);
    }
    if (!isReal) mind(f, s, sec);
    if (s.under) canvas.style.clipPath = `inset(0 ${W - clamp(line, 0, W)}px 0 0)`;
    tally(f, s);
    if (isReal && s.look > 5 && s.look < 48) marks(f, s);
    R.render(scene, eye);
  }

  // the first picture: a program for boxes in their places. A box keeps its slot while it becomes one of the real wall
  const path = lines(P.at.slice(0, -1).flatMap((a, k) => [a[0], P.front - 0.01, a[2], P.at[k + 1][0], P.front - 0.01, P.at[k + 1][2]]), C.pick, 5);
  path.material.depthTest = false;
  path.frustumCulled = false;
  scene.add(path);
  function plan(f, s) {
    const u = s.mess ? smooth((f - B.mess) / 34) : 0, now = u > 0.5, k = Math.min(5, Math.floor(f0_(f) / P.beat)), on = f0_(f) % P.beat;
    shell.visible = floor.visible = path.visible = armG.visible = true;
    neat.visible = !now;
    real.visible = now;
    for (const o of neat.userData.items) {
      setPose(o, f);
      plain(o);
      paint(o, C.pick, !s.mess && o.id === k ? 1 : 0);
      o.clip.constant = 99;
      if (o.id >= P.gone) grow(o, real.userData.items.find((r) => r.id === P.to[o.id - P.gone]).size, u);
    }
    for (const o of real.userData.items) {
      setPose({ holder: o.holder, j: P.gone + P.to.indexOf(o.id) }, f);
      plain(o);
      paint(o, C.pick, 0);
      o.clip.constant = 99;
      grow(o, P.size, 1 - u);
    }
    path.material.opacity = 0.9;
    setArm(f);
    P.at.forEach((a, j) => {  // the written grips; red where the pad would no longer lie on a box
      if (j < P.gone && s.mess) return;
      const bad = f >= B.miss && !P.fits[j], q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, z]) => px([a[0] + x * 0.09, P.front - 0.01, a[2] + z * 0.075]));
      poly(q, bad ? "#ff2f47" : "#ff8a1f", 4, bad && f >= B.miss && j === k && on >= 7 ? 0.8 : 0);
    });
  }
  const f0_ = (f) => (f < B.mess ? f : f < B.miss ? B.mess - 1 : Math.min(6 * P.beat - 1, f - B.miss + P.gone * P.beat));
  const grow = (o, to, u) => {  // the mesh of an item on its way to another size
    const [w, d, h] = o.size.map((a, i) => a + (to[i] - a) * u), i = o.mesh.parent.scale;
    o.kind.startsWith("cyl") ? i.set(w, o.kind === "cyl_v" ? h : d, w) : i.set(w, d, h);
  };
  function poly(q, color, width, fill = 0) {
    tags.beginPath();
    q.forEach(([x, y], i) => (i ? tags.lineTo(x, y) : tags.moveTo(x, y)));
    tags.closePath();
    tags.lineJoin = "round";
    if (fill) (tags.globalAlpha = fill), (tags.fillStyle = color), tags.fill();
    tags.globalAlpha = 1;
    tags.strokeStyle = color;
    tags.lineWidth = width;
    tags.stroke();
  }

  // one tube, two deciders: where they tried to put the pad, one place after the other
  function pair(f) {
    ["rule", "opus"].forEach((key, side) => {
      const { aims, every } = film.pair[key], a = B[side ? "seven" : "five"], end = side ? B.yes + 26 : B.left, k = Math.min(aims.length - 1, Math.floor((f - a - 3) / every));
      if (stand) (tags.fillStyle = side ? "#8a8f94" : "#7d8287"), tags.fillRect(side * W / 2, 0, W / 2, H);
      if (f < a + 3 || f >= end) return;
      const good = side && k === aims.length - 1, at = (q) => q.map(([x, y]) => [x + side * W / 2, y]);
      if (!good) for (let j = 0; j < k; j++) poly(at(aims[j]), "rgba(224, 26, 60, 0.55)", 3);
      poly(at(aims[k]), good ? "#ff8a1f" : "#e01a3c", 9, good ? 0.45 : 0.18);
    });
    tags.fillStyle = "#14110d";
    tags.fillRect(W / 2 - 4, 0, 8, H);
  }

  // the opening: the counts beside and on the ten walls. Without race.mp4 (not rendered yet) the walls are plain fields
  const out = [], stand = !document.getElementById("race");
  ["rule", "opus"].forEach((key, r) => out.push({ side: [...document.getElementById("side_" + key).querySelectorAll("b")], wall: film.race[r].map((_, j) => document.getElementById(`wall_${key}_${j}`).firstElementChild) }));
  function race(f) {
    const k = film.frame[Math.min(f, B.dive - 1) - B.race], [gx, gy, w, h, dx, dy] = film.tile;
    out.forEach((o, r) => {
      const v_ = film.race[r].map((c) => c[k]);
      o.side.forEach((e, i) => (e.textContent = v_.reduce((a, c) => a + c[i], 0)));
      o.wall.forEach((e, j) => {
        e.textContent = v_[j][0];
        if (stand && f < B.dive) (tags.fillStyle = "#8a8f94"), tags.fillRect(gx + j * (w + dx), gy + r * (h + dy), w, h);
      });
    });
  }

  function cloud(k, { bare = 0.5, sweep = 9, show = 1, fat = 1, walls = 1 } = {}) {
    const d = dots[k], F = (cam[0], eye.projectionMatrix.elements[5] * H / 2);
    d.visible = show > 0;
    Object.assign(d.material.uniforms.F, { value: F });
    d.material.uniforms.bare.value = bare;
    d.material.uniforms.sweep.value = sweep;
    d.material.uniforms.show.value = show;
    d.material.uniforms.fat.value = fat;
    d.material.uniforms.walls.value = walls;
  }
  const colour = (id, r, g, b, a) => {
    itemCol.image.data.set([r, g, b, a], id * 4);
    itemCol.needsUpdate = true;
  };

  function mind(f, s, sec) {
    itemCol.image.data.fill(0);
    itemCol.needsUpdate = true;
    if (s.show === "points") return cloud(0, { bare: 0.55, fat: 1.7 - 0.7 * smooth((sec("points") - 0.2) / 1.2) });
    if (s.show === "tag" || s.show === "rise") {
      const t = sec("tag"), rise = sec("rise");
      const list = look(0).userData.items;
      for (const o of list) {
        const a = t - tagAt(o.id);
        if (a < 0) continue;
        const hot = 1 - smooth((a - 0.12) / 0.35), tone = 0.8 + 0.35 * (((o.id * 7919) % 97) / 97);
        colour(o.id, 1.0 * hot + 0.93 * tone * (1 - hot), 0.5 * hot + 0.88 * tone * (1 - hot), 0.12 * hot + 0.8 * tone * (1 - hot), 1);
      }
      const up = clamp((rise - 0.5) / 2.0);
      cloud(0, { bare: 0.55, walls: 1 - smooth(rise / 0.45), show: 1 - smooth((rise - 2.2) / 0.5) });
      if (rise > 0.3) {
        look(0).visible = true;
        for (const o of list) {
          home(o);
          const late = clamp((o.c[2] - 0.1) / 2.4) * 0.35, u = smooth((up - late) / 0.65);
          o.clip.constant = u >= 1 ? 99 : o.front + u * o.deep + (u <= 0 ? -9 : 0);
          o.holder.visible = u > 0;
          if (u > 0.12) colour(o.id, 0, 0, 0, 2);  // the solid takes the place of its dots
          paint(o, C.pick, 0.85 * (1 - smooth((up - late - 0.45) / 0.4)));
          plain(o);
        }
        shell.visible = floor.visible = true;
        depthMark(list.find((o) => o.id === 41), rise - 2.1);
      }
      for (const o of list) {
        const a = t - tagAt(o.id), gone = smooth((rise - 0.1) / 0.3);
        if (a >= 0 && gone < 1) chip(o.id, faceOf(o), (0.6 + 0.4 * outExpo(a / 0.25)) * (1 - gone), a < 0.3 ? "#ff8a1f" : "#fff");
      }
      return;
    }
    shell.visible = floor.visible = true;
    const g = look(s.look), list = g.userData.items;
    g.visible = true;
    if (s.show === "again") {  // sweep, dots, boxes, the next one out
      const t0 = B[`look${s.look}`], d = (s.look < 5 ? 0.85 : 1.0) * fps, u = (f - t0) / d, e = -1.05 + 2.1 * smooth(u / 0.3);
      const pick = film.picks[s.look];
      if (s.look > 1 && e < 1) {  // ahead of the line the wall still is as it was seen last
        const old = look(s.look - 1);
        old.visible = true;
        for (const o of old.userData.items) {
          plain(o);
          paint(o, C.pick, 0);
          o.clip.constant = 99;
          home(o);
          o.holder.visible = o.id !== film.picks[s.look - 1] && (px(o.c)[0] / W) * 2 - 1 >= e;
        }
      }
      for (const o of list) {
        const [X] = px(o.c), nx = (X / W) * 2 - 1;
        plain(o);
        o.clip.constant = 99;
        home(o);
        o.holder.visible = nx < e;
        const out = s.look < 5 && o.id === pick ? smooth((u - 0.5) / 0.5) : 0;
        paint(o, C.pick, s.look < 5 && o.id === pick ? smooth((u - 0.32) / 0.12) : 0.9 * (1 - smooth((e - nx) / 0.5)));
        if (out) o.holder.position.set(o.c[0], o.c[1] - 1.9 * out * out, o.c[2] + 0.12 * out);
        if (out >= 1) o.holder.visible = false;
      }
      cloud(s.look, { bare: 0.4, show: 1 - smooth((u - 0.3) / 0.2) , sweep: e });
      if (e < 1) {
        line = ((e + 1) / 2) * W;
        tags.fillStyle = "#ffe2bd";
        tags.fillRect(line - 2.5, 0, 5, H);
      }
      return;
    }
    if (s.show === "rule") {  // the rule's own list on the same wall, one try after the other
      const t = sec("rule0") - 0.45, k = t < 0 ? -1 : t < 1.0 ? 0 : Math.min(film.rule0.length - 1, 1 + Math.floor((t - 1.0) / 0.25)), c = film.rule0[k], last = k === film.rule0.length - 1;
      for (const o of list) {
        home(o);
        plain(o);
        o.holder.visible = true;
        o.clip.constant = 99;
        paint(o, o.id === c?.item ? C.pick : C.fall, o.id === c?.item || c?.fell.includes(o.id) ? 1 : 0);
      }
      film.rule0.slice(0, k + 1).forEach((r, j) => {
        const o = list.find((x) => x.id === r.item), now = j === k;
        chip(r.item, faceOf(o), now && last ? 1.5 : 1, now ? "#fff" : "#ff5a6c");
      });
      return;
    }
    // a try: recorded poses of the preview
    const f0 = B[{ 41: "mine41", 56: "try56", 21: "try21", 11: "try11" }[s.pick]], bad = s.look === 5 && s.pick === 56 ? film.fell[56] : [];
    for (const o of list) {
      setPose(o, f);
      o.clip.constant = 99;
      plain(o);
      const k = o.id === s.pick ? smooth((f - f0) / 8) : 0;
      if (k) paint(o, C.pick, k);
      else if (bad.includes(o.id)) paint(o, C.fall, smooth((moved(o, f, f0) - 0.02) / 0.08));
      else paint(o, C.pick, 0);
    }
    armG.visible = !!s.arm;
    if (s.arm) setArm(f);
    const p = list.find((o) => o.id === s.pick), a = (f - f0) / fps;
    if (s.pick === 21 && a > 0.55) paint(p, C.fall, 1);  // the arm finds no way
    if (p && !s.arm) chip(p.id, faceOf(p), 1.5 * (0.6 + 0.4 * outExpo(a / 0.25)));
  }

  // the guess: an unseen depth is taken as 0.45 m, drawn along the top edge of one box
  function depthMark(o, t) {
    if (t <= 0) return;
    const Q = new THREE.Quaternion(o.q[1], o.q[2], o.q[3], o.q[0]), ax = [0, 1, 2].map((i) => new THREE.Vector3(+(i === 0), +(i === 1), +(i === 2)).applyQuaternion(Q));
    const deep = ax.reduce((b, a, i) => (Math.abs(a.y) > Math.abs(ax[b].y) ? i : b), 0), top = ax.reduce((b, a, i) => (Math.abs(a.z) > Math.abs(ax[b].z) ? i : b), 0), side = 3 - deep - top;
    const at = (i, s) => ax[i].clone().multiplyScalar(Math.sign([ax[i].x, ax[i].y, ax[i].z][i === side ? 0 : i === deep ? 1 : 2]) * s * o.size[i] / 2);
    const mid = new THREE.Vector3(...o.c).add(at(side, 1)).add(at(top, 1)), u = outExpo(t / 0.5);
    const a = mid.clone().add(at(deep, -1)), b = a.clone().lerp(mid.clone().add(at(deep, 1)), u), A = px(a.toArray()), E = px(b.toArray());
    tags.strokeStyle = "#ff8a1f";
    tags.lineWidth = 9;
    tags.lineCap = "round";
    tags.beginPath();
    tags.moveTo(A[0], A[1]);
    tags.lineTo(E[0], E[1]);
    tags.stroke();
  }
  function tally(f, s) {
    if (f < B.fast || f >= B.end) return;
    const done = (s.run && f - s.f0 > 0.6 * (s.f1 - s.f0)) || (!s.run && !s.scan && !s.hand);
    const v_ = film.score[done ? s.look : s.look - 1];
    ["n_out", "n_fell", "n_hand"].forEach((id, k) => (document.getElementById(id).textContent = v_[k]));
  }
  function plain(o) {
    o.mat.opacity = 1;
    o.mat.colorWrite = true;
    o.mesh.visible = true;
    o.edge.material.color.set(C.ink);
    o.edge.material.opacity = 1;
    o.edge.material.linewidth = 2.2;
  }

  // on the real wall: outlines of what the robot believes is there, the chosen one filled
  function marks(f, s) {
    const g = look(s.look);
    if (!g.userData.items) return;
    g.visible = true;
    const d = s.f1 - s.f0, u = (f - s.f0) / Math.max(1, d), e = s.scan ? -1.05 + 2.1 * smooth(u / 0.55) : 9;
    for (const o of g.userData.items) {
      const mine = o.id === s.pick, [X] = px(o.c), nx = (X / W) * 2 - 1;
      o.clip.constant = 99;
      home(o);
      o.holder.visible = nx < e;
      o.mat.color.set(C.pick);
      o.mat.colorWrite = mine;
      o.mat.opacity = mine ? (s.run ? 0.55 * (1 - smooth(u / 0.45)) : 0.55 * smooth(s.hand ? (u - 0.1) / 0.1 : (u - 0.6) / 0.2)) : 1;
      o.edge.material.color.set(mine ? C.pick : 0xffffff);
      o.edge.material.linewidth = mine ? 5 : 2;
      o.edge.material.opacity = s.run ? (mine ? 1 : 0.6) * (1 - smooth((u - 0.1) / 0.4)) : mine ? 1 : 0.75;
    }
    if (s.scan && e < 1) {
      const X = ((e + 1) / 2) * W;
      tags.fillStyle = "#ffe2bd";
      tags.fillRect(X - 2.5, 0, 5, H);
    }
  }
  return draw;
}

window.__film = load().then((d) => {
  const draw = build(d);
  window.addEventListener("hf-seek", (e) => draw(e.detail.time));
  window.__draw = draw;
  draw(window.__t0 || 0);
});
if (window.__hf) (window.__hf.buildReady ??= {}).film = window.__film;
