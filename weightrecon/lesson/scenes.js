// One function per chapter. Each returns { scene, camera, labels, update }.
//   update(s, time): s is the beat number plus progress through it (2.5 = halfway through the third beat)
//   camera: [s, position, look-at] keys
//   labels: { text, at: () => Vector3, from, to } pointer labels, shown between two values of s
import * as THREE from 'three';
import { C, FONT, at, box, brushed, clamp, cylinder, ease, fabric, group, lerp, pcb, plane, random, row, std, studio, sun, text, texture, tile, wood } from './kit.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const where = (o, dx = 0, dy = 0, dz = 0) => () => o.localToWorld(V(dx, dy, dz));
const QUESTION = ['Why', 'is', 'the', 'sky', 'blue', '?'];
const ANSWER = 'Sunlight holds every color. Air scatters blue light far more than red, so blue reaches your eyes from every part of the sky.'.split(' ');

// ---------------------------------------------------------------- 1. a phone on a table

function drawPhone(g, w, h, shown) {
  g.fillStyle = '#e9e8e4'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#26292d'; g.font = `600 30px ${FONT}`; g.textAlign = 'left'; g.fillText('9:41', 42, 58);
  g.beginPath(); g.roundRect(w / 2 - 62, 30, 124, 36, 18); g.fill();
  g.textAlign = 'center'; g.fillText('New chat', w / 2, 124);
  g.fillStyle = '#3a7d9f'; g.beginPath(); g.roundRect(w - 318, 170, 282, 122, 26); g.fill();
  g.fillStyle = '#f3f3f0'; g.textAlign = 'left'; g.font = `600 36px ${FONT}`; g.fillText('Why is the', w - 290, 220); g.fillText('sky blue?', w - 290, 264);
  g.font = `500 34px ${FONT}`; let x = 40, y = 366;
  for (let i = 0; i < shown; i++) {
    const width = g.measureText(ANSWER[i] + ' ').width; if (x + width > w - 30) { x = 40; y += 50; }
    if (i === shown - 1 && shown < ANSWER.length) { g.fillStyle = '#dcb35c'; g.fillRect(x - 5, y - 32, width, 42); }
    g.fillStyle = '#26292d'; g.fillText(ANSWER[i], x, y); x += width;
  }
  g.strokeStyle = '#b9b8b3'; g.lineWidth = 2; g.beginPath(); g.roundRect(32, h - 112, w - 64, 70, 35); g.stroke();
  g.fillStyle = '#8b8a86'; g.font = `400 28px ${FONT}`; g.fillText('Ask anything', 62, h - 67);
}

function question() {
  const scene = new THREE.Scene(); scene.background = new THREE.Color('#a9a295');
  sun(scene, { pos: [-4, 6, 4], power: 2.6, color: '#ffe9cf', size: 5 });
  const table = box(7, 0.14, 3.6, wood([1.4, 0.8]), 0.03); table.position.y = -0.07; scene.add(table);
  const runner = plane(2.4, 3.6, fabric('#cfc4ae', [14, 20])); runner.rotation.x = -Math.PI / 2; runner.position.set(0, 0.004, 0); scene.add(runner);
  for (const x of [-0.95, -0.82, 0.82, 0.95]) { const s = plane(0.05, 3.6, fabric(Math.abs(x) > 0.9 ? '#4f7480' : '#9a5a44', [1, 20])); s.rotation.x = -Math.PI / 2; s.position.set(x, 0.007, 0); scene.add(s); }
  // sofa and wall, out of the way behind
  const sofa = fabric('#69767b', [8, 5]);
  scene.add(at(box(8, 1.3, 0.8, sofa, 0.2), 0, 0.35, -4.3), at(box(8, 0.5, 1.8, sofa, 0.16), 0, -0.5, -3.5));
  for (const [x, c, a] of [[-2.5, '#a08350', 0.1], [2.2, '#8c523f', -0.12], [0.2, '#b8b0a0', 0]]) { const p = box(1.1, 0.95, 0.32, fabric(c, [4, 4]), 0.15); p.position.set(x, 0.55, -3.65); p.rotation.set(-0.2, a, a); scene.add(p); }
  scene.add(at(plane(60, 16, std(C.plaster, 0.95)), 0, 2, -5.2));
  // books, mug, pencil
  const books = [['#7d3b34', 0.2], ['#3d5a63', 0.17], ['#b39a62', 0.23]]; let y = 0;
  books.forEach(([c, h], i) => { const cover = std(c, 0.7), b = group(at(box(1.15, 0.025, 0.8, cover, 0.01), 0, h / 2, 0), at(box(1.15, 0.025, 0.8, cover, 0.01), 0, -h / 2, 0),
    at(box(0.03, h, 0.8, cover, 0.01), -0.56, 0, 0), at(box(1.08, h - 0.02, 0.76, std(C.paper, 0.95), 0.005), 0.01, 0, 0)); b.position.set(1.85, y + h / 2 + 0.013, -0.35); b.rotation.y = -0.25 + i * 0.13; y += h + 0.026; scene.add(b); });
  const mug = new THREE.Mesh(new THREE.LatheGeometry([[0, 0], [0.2, 0], [0.22, 0.03], [0.22, 0.46], [0.2, 0.47], [0.19, 0.45], [0.19, 0.05], [0, 0.04]].map(([a, b]) => new THREE.Vector2(a, b)), 48), std('#d5cfc2', 0.32));
  mug.castShadow = mug.receiveShadow = true; const handle = new THREE.Mesh(new THREE.TorusGeometry(0.12, 0.03, 12, 30), mug.material); handle.position.set(-0.24, 0.25, 0); handle.castShadow = true;
  const coffee = cylinder(0.19, 0.19, 0.01, std('#2b1a10', 0.12)); coffee.position.y = 0.38; const cup = group(mug, handle, coffee); cup.position.set(-1.75, 0, -0.15); scene.add(cup);
  // phone: layers stacked along z, so the exploded view just spreads them
  const phone = new THREE.Group(), W = 0.86, H = 1.8; phone.position.set(0, 0.98, 0.1); phone.rotation.x = -0.2; scene.add(phone);
  const screenTex = texture(512, 1072, (g, w, h) => drawPhone(g, w, h, 0));
  const screen = plane(W - 0.05, H - 0.06, new THREE.MeshStandardMaterial({ color: '#111', emissive: '#fff', emissiveMap: screenTex, emissiveIntensity: 0.8, roughness: 0.25 })); screen.position.z = 0.013;
  const glass = group(box(W, H, 0.022, std('#0e0f11', 0.12, 0.2), 0.01), screen);
  const frame = group(); const metal = brushed('#9a9da0', 0.35);
  frame.add(at(box(0.03, H, 0.08, metal, 0.012), -W / 2 + 0.015, 0, 0), at(box(0.03, H, 0.08, metal, 0.012), W / 2 - 0.015, 0, 0), at(box(W, 0.03, 0.08, metal, 0.012), 0, H / 2 - 0.015, 0), at(box(W, 0.03, 0.08, metal, 0.012), 0, -H / 2 + 0.015, 0));
  const battery = group(box(0.5, 1.15, 0.05, std('#2c2e31', 0.55), 0.02), at(text('Li-ion 15.2 Wh', 0.055, { color: '#a9a8a3', weight: 500 }), 0, 0.35, 0.027)); battery.position.set(-0.12, -0.15, 0);
  const board = group(box(0.22, 1.5, 0.02, pcb([0.3, 1.6]), 0.004)); [0.45, 0.1, -0.3].forEach((v, i) => board.add(at(box(0.15, i ? 0.13 : 0.2, 0.03, std(C.graphite, 0.45), 0.006), 0, v, 0.022))); board.position.set(0.28, 0, 0);
  const back = box(W, H, 0.025, std('#3c4448', 0.35, 0.2), 0.012);
  const layers = [glass, frame, battery, board, back], rest = [0.045, 0, 0, 0, -0.045], spread = [1.05, 0.6, 0.2, -0.2, -0.65];
  phone.add(...layers);
  const stand = std('#33373b', 0.5, 0.3); scene.add(at(box(0.7, 0.09, 0.8, stand, 0.03), 0, 0.045, 0.02), at(box(0.7, 0.14, 0.05, stand, 0.02), 0, 0.12, 0.38));
  // numbers rising out of the phone
  const r = random(3), chips = new THREE.Group(); scene.add(chips);
  for (let i = 0; i < 26; i++) { const v = (r() * 0.05 + 0.004) * (r() > 0.5 ? 1 : -1), t = tile(v.toFixed(3), { h: 0.17, color: v > 0 ? C.amber : C.blue }); // same colors as chapter 4
    t.goal = V((i % 7 - 3) * 0.68 + (r() - 0.5) * 0.25, 1.3 + Math.floor(i / 7) * 0.4 + (r() - 0.5) * 0.2, -0.7 + r() * 0.5); t.turn = (r() - 0.5) * 0.5; chips.add(t); }
  let last = -1;
  return { scene, camera: [[0, [1.5, 1.7, 3.6], [0.1, 0.95, 0]], [0.9, [0.5, 1.35, 2.7], [0, 1, 0]], [1.25, [3, 1.9, 2.9], [0, 1, 0.2]], [1.9, [2.6, 1.6, 3.1], [0, 1, 0.2]], [2.3, [0, 1.9, 4.7], [0, 1.5, 0]], [4, [-0.7, 2, 4.9], [0, 1.5, 0]]],
    labels: [{ text: 'Screen', at: where(glass, 0.3, 0.8), from: 1.3, to: 2 }, { text: 'Battery', at: where(battery, 0, 0.5), from: 1.4, to: 2 }, { text: 'Phone chip', at: where(board, 0, 0.45), from: 1.5, to: 2 }, { text: 'Weights', at: where(chips.children[4]), from: 2.6, to: 4 }],
    update(s, time) {
      const shown = Math.round(clamp((s - 0.15) / 0.75) * ANSWER.length); if (shown !== last) { screenTex.redraw((g, w, h) => drawPhone(g, w, h, shown)); last = shown; }
      const open = ease(s, 1, 1.4) - ease(s, 1.95, 2.25); layers.forEach((l, i) => { l.position.z = rest[i] + spread[i] * open; });
      chips.children.forEach((t, i) => { const p = ease(s, 2.1 + i * 0.015, 2.7 + i * 0.015); t.visible = p > 0.001; t.position.lerpVectors(V(0, 1, 0.12), t.goal, p); t.position.y += Math.sin(time * 0.7 + i) * 0.03; t.scale.setScalar(Math.max(p, 0.001)); t.rotation.y = t.turn * p; });
    } };
}

// ---------------------------------------------------------------- 2. the data center aisle

function rackFront() {
  const units = 21, r = random(8), rows = Array.from({ length: units }, () => [r() > 0.12, r()]);
  const map = texture(512, 1024, (g, w, h) => { g.fillStyle = '#17191c'; g.fillRect(0, 0, w, h); const u = h / units;
    rows.forEach(([on], i) => { const y = i * u; g.fillStyle = on ? '#2a2d31' : '#1d1f22'; g.fillRect(26, y + 3, w - 52, u - 6); if (!on) return;
      g.fillStyle = '#121416'; for (let x = 44; x < 300; x += 9) for (let k = 0; k < 4; k++) g.fillRect(x + (k % 2) * 4, y + 9 + k * 8, 5, 5);
      g.fillStyle = '#45494e'; for (let k = 0; k < 4; k++) g.fillRect(322 + k * 32, y + 9, 26, u - 19); }); });
  const glow = texture(512, 1024, (g, w, h) => { g.fillStyle = '#000'; g.fillRect(0, 0, w, h); const u = h / units;
    rows.forEach(([on], i) => { if (on) for (let k = 0; k < 4; k++) { g.fillStyle = r() > 0.25 ? '#6fae86' : r() > 0.4 ? '#6f9fc0' : '#c79a4a'; g.fillRect(326 + k * 32, i * u + 13, 6, 5); } }); });
  return std('#ffffff', 0.5, 0.35, { map, emissive: '#ffffff', emissiveMap: glow, emissiveIntensity: 1.5 });
}

function tokens() {
  const scene = new THREE.Scene(); scene.background = new THREE.Color('#aeb1b2'); scene.fog = new THREE.Fog('#aeb1b2', 12, 34);
  sun(scene, { pos: [1.5, 9, 6], power: 1.5, color: '#f2f5f7', size: 9, target: [0, 0, -3] });
  const N = 14, side = std('#1f2225', 0.5, 0.5), front = rackFront();
  const floorMap = texture(512, 512, (g, w, h) => { const r = random(5); g.fillStyle = '#a9aaa7'; g.fillRect(0, 0, w, h); for (let i = 0; i < 9000; i++) { g.fillStyle = `rgba(${r() > 0.5 ? '255,255,255' : '40,40,40'},.10)`; g.fillRect(r() * w, r() * h, 2, 2); }
    g.fillStyle = '#4c4e4f'; for (let x = 24; x < 240; x += 16) for (let y = 24; y < 240; y += 16) { g.beginPath(); g.arc(x, y, 3.2, 0, 7); g.fill(); }
    g.strokeStyle = '#6d6f6f'; g.lineWidth = 4; g.strokeRect(0, 0, 256, 256); g.strokeRect(256, 0, 256, 256); g.strokeRect(0, 256, 256, 256); g.strokeRect(256, 256, 256, 256); }, { repeat: [10, 20] });
  const floor = plane(12, 24, std('#ffffff', 0.38, 0.05, { map: floorMap })); floor.rotation.x = -Math.PI / 2; floor.position.z = -6; scene.add(floor);
  const bodies = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 2.5, 0.78), side, N * 2), fronts = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.72, 2.4), front, N * 2), m = new THREE.Object3D();
  bodies.castShadow = bodies.receiveShadow = fronts.receiveShadow = true;
  for (let i = 0; i < N * 2; i++) { const k = i % 2 ? 1 : -1, z = 2.6 - Math.floor(i / 2) * 0.82; m.rotation.set(0, 0, 0); m.position.set(k * 1.95, 1.25, z); m.updateMatrix(); bodies.setMatrixAt(i, m.matrix); m.position.x = k * 1.445; m.rotation.y = -k * Math.PI / 2; m.updateMatrix(); fronts.setMatrixAt(i, m.matrix); }
  scene.add(bodies, fronts);
  const yellow = std('#b8923a', 0.55, 0.1), dark = std('#4a4e52', 0.6, 0.4);
  for (const k of [-1, 1]) { scene.add(at(box(0.28, 0.1, 12, yellow, 0.01), k * 1.6, 2.78, -3), at(box(0.05, 0.004, 12, yellow, 0.001), k * 0.95, 0.003, -3)); for (let z = 2; z > -9; z -= 2.2) scene.add(at(box(0.04, 1.2, 0.04, dark, 0.005), k * 1.6, 3.4, z)); }
  const lamp = std('#ffffff', 0.5, 0, { emissive: '#f3f6f8', emissiveIntensity: 1.6 }); for (let z = 1; z > -10; z -= 2.6) scene.add(at(box(1.4, 0.05, 0.16, lamp, 0.01), 0, 3.7, z), at(box(7, 0.12, 0.18, dark, 0.01), 0, 3.95, z - 1.3));
  // the question, first whole, then in pieces, then as ids
  const strip = tile('Why is the sky blue ?', { h: 0.34, w: 2.55 }); scene.add(strip);
  const words = row(QUESTION.map((q) => tile(q, { h: 0.27 })), 0.08), ids = ['8241', '318', '262', '6766', '4171', '30'].map((q, i) => { const t = tile(q, { h: 0.27, color: '#55879c' }); t.rotation.y = Math.PI; return t; });
  row(ids, 0.08); const cards = words.map((w, i) => { const g = group(w, ids[i]); ids[i].position.set(0, 0, -0.075); w.position.x = 0; scene.add(g); g.wordX = w.home; g.idX = ids[i].home; return g; });
  // the row of weights behind "sky"
  const r = random(21), cells = new THREE.Group(); scene.add(cells);
  for (let i = 0; i < 16; i++) { const v = r() * 2 - 1, c = box(0.12, 0.12, 0.12, std(v > 0 ? C.amber : C.blue, 0.5), 0.015); c.goal = V((i - 7.5) * 0.145, 1.05, 0.3); c.v = v; cells.add(c); }
  const table = new THREE.Group(); scene.add(table); // the embedding table, as thin rows
  const rowMap = texture(512, 512, (g, w, h) => { const q = random(6); for (let y = 0; y < 32; y++) for (let x = 0; x < 16; x++) { const v = q(); g.fillStyle = v > 0.5 ? `hsl(37 45% ${38 + v * 20}%)` : `hsl(200 38% ${32 + v * 30}%)`; g.fillRect(x * 32 + 1, y * 16 + 1, 30, 14); } });
  table.add(at(box(2.5, 1.62, 0.05, std(C.graphite, 0.5, 0.3), 0.02), 0, 0, -0.03), plane(2.32, 1.5, std('#ffffff', 0.55, 0, { map: rowMap })));
  const slot = box(2.4, 0.07, 0.03, std(C.orange, 0.5, 0, { emissive: C.orange, emissiveIntensity: 0.35 }), 0.01); slot.position.set(0, -0.12, 0.02); table.add(slot);
  const back = tile('sky', { h: 0.34, color: C.amber }); scene.add(back);
  return { scene, camera: [[0, [0.3, 1.8, 6.2], [0, 1.6, -2]], [0.45, [0, 1.65, 3.4], [0, 1.6, 0]], [1, [-0.4, 1.7, 3.1], [0, 1.6, 0]], [2, [0.4, 1.65, 3], [0, 1.6, 0]], [2.5, [0.9, 1.5, 3.3], [0, 1.45, -0.2]], [3, [0.3, 1.55, 3.2], [0, 1.45, -0.2]], [4, [-0.3, 1.6, 3.4], [0, 1.45, -0.2]]],
    labels: [{ text: 'Tokens', at: where(cards[2], 0, 0.16), from: 0.65, to: 1 }, { text: 'Token IDs', at: where(cards[3], 0, 0.16), from: 1.5, to: 2 }, { text: 'Embedding table', at: where(table, 0.9, 0.78), from: 2.35, to: 4 }],
    update(s, time) {
      const cut = ease(s, 0.5, 0.65), flip = (i) => ease(s, 1.1 + i * 0.05, 1.35 + i * 0.05), go = ease(s, 2, 2.25);
      strip.visible = cut < 0.02; strip.position.set(0, 1.62, lerp(-7, 0, ease(s, 0, 0.42)));
      cards.forEach((c, i) => { c.visible = cut >= 0.02 && (i === 3 ? s < 2.55 : go < 0.98); const f = flip(i), sky = i === 3; words[i].visible = f < 0.5; ids[i].visible = f >= 0.5; c.rotation.y = f * Math.PI;
        c.position.set(lerp(c.wordX, c.idX, f) * lerp(0.8, 1, cut), 1.62 + Math.sin(time * 0.9 + i * 0.6) * 0.012, 0); if (sky) { c.position.x = lerp(c.position.x, 0, go); c.position.y += go * 0.95; } else c.scale.setScalar(Math.max(1 - go, 0.001)); if (sky) c.scale.setScalar(1 - 0.3 * ease(s, 2.4, 2.55)); });
      table.visible = s > 2.02; table.position.set(0, 1.95, -0.9); table.scale.setScalar(Math.max(ease(s, 2, 2.3), 0.001)); slot.visible = s > 2.3;
      cells.children.forEach((c, i) => { const p = ease(s, 2.4 + i * 0.008, 2.65 + i * 0.008); c.visible = p > 0.01; c.position.lerpVectors(V(c.goal.x, 1.83, -0.85), c.goal, p); c.scale.set(1, 1 + Math.abs(c.v) * 2.2 * p, 1); });
      const b = ease(s, 3.25, 3.5); back.visible = b > 0.01; back.position.set(0, 1.3 + 0.12 * b, 0.4); back.scale.setScalar(Math.max(b, 0.001));
    } };
}

// ---------------------------------------------------------------- 3. inside the file

function file(d) {
  const scene = new THREE.Scene(); studio(scene); sun(scene, { pos: [-4, 8, 6], power: 2.5, size: 7 });
  const metal = brushed('#a3a6a8', 0.4), size = tile('8 bytes', { h: 0.26, color: C.orange, w: 0.95 }); // orange plate on the first block
  const first = group(box(0.5, 1.1, 1.1, std('#7c4429', 0.45, 0.4), 0.04)); size.scale.setScalar(0.48); size.position.set(0, 0.2, 0.56); first.add(size);
  const header = group(box(1.5, 1.1, 1.1, std('#d2cdc1', 0.75), 0.04));
  const page = texture(1024, 640, (g, w, h) => { g.fillStyle = '#ded9cd'; g.fillRect(0, 0, w, h); g.fillStyle = '#2b2e31'; g.font = '600 30px ui-monospace, Consolas, monospace'; g.fillText('header', 36, 54);
    d.file.entries.forEach((e, i) => { const y = 122 + i * 122; g.fillStyle = '#7a3f22'; g.font = '600 32px ui-monospace, Consolas, monospace'; g.fillText(e.name, 36, y, w - 70); g.fillStyle = '#3b4045'; g.font = '400 29px ui-monospace, Consolas, monospace'; g.fillText(`type ${e.dtype}   shape ${e.shape.join(' × ')}`, 66, y + 42); }); g.fillStyle = '#85807a'; g.fillText(`… and ${d.file.tensors - d.file.entries.length} more`, 36, h - 22); });
  const sheet = group(box(2.5, 1.58, 0.03, std('#bdb8ac', 0.8), 0.01), at(plane(2.44, 1.52, std('#ffffff', 0.85, 0, { map: page })), 0, 0, 0.017)); header.add(sheet);
  const data = new THREE.Group(), blocks = [], r = random(14), tones = ['#4a6f80', '#587a86', '#3f6272', '#68828a'];
  for (let i = 0; i < 18; i++) { const w = 0.16 + r() * 0.13, b = box(w, 1.1, 1.1, std(tones[i % 4], 0.45, 0.35), 0.02); b.w = w; blocks.push(b); data.add(b); } let x = 0; for (const b of blocks) { b.x = x + b.w / 2; b.position.x = b.x; x += b.w + 0.012; }
  const model = group(first, header, data); model.position.y = 0.72; scene.add(model);
  const cradle = box(7.4, 0.12, 1.5, metal, 0.03); cradle.position.y = 0.08; scene.add(cradle);
  const head = group(at(box(0.12, 1.5, 0.12, metal, 0.02), 0, 0.9, 0), at(box(0.34, 0.1, 1.3, std(C.orange, 0.45, 0.2), 0.03), 0, 0.12, 0)); scene.add(head);
  const chosen = blocks[11];
  // a pickle file, stopped at the gate
  const bad = group(box(0.9, 0.9, 0.9, std('#5d3431', 0.6), 0.05), at(text('.bin', 0.3, { color: '#e2d6cc' }), 0, 0, 0.456)); scene.add(bad);
  const post = std('#4c5054', 0.5, 0.5), bar = group(at(box(2, 0.12, 0.08, std('#c9c4b9', 0.5), 0.02), 1, 0, 0)); for (let i = 0; i < 4; i++) bar.add(at(box(0.24, 0.125, 0.085, std(C.red, 0.5), 0.01), 0.35 + i * 0.48, 0, 0));
  const gate = group(at(box(0.16, 1.1, 0.16, post, 0.02), 0, 0.55, 0), at(bar, 0, 0.95, 0)); gate.position.set(-1, 0, 3.4); scene.add(gate);
  const lay = (open) => { first.position.x = -2.35 - open * 0.75; header.position.x = -1.32 - open * 0.3; data.position.x = -0.52 + open * 0.28; };
  return { scene, camera: [[0, [4.2, 2.8, 6.6], [0.2, 0.7, 0]], [0.9, [1.4, 2.4, 7.6], [0.3, 0.7, 0]], [1.3, [-3.4, 2.5, 3.9], [-2, 0.7, 0]], [1.95, [-3.1, 2.4, 3.7], [-2, 0.7, 0]], [2.3, [-1.2, 2.3, 6], [-0.9, 1.25, 0]], [2.95, [-1, 2.2, 5.7], [-0.9, 1.25, 0]], [3.3, [2.6, 3, 5.2], [1, 1, 0]], [3.95, [3.2, 2.6, 4.4], [1.3, 1.1, 0]], [4.3, [1.6, 2, 7.6], [0, 0.6, 3]], [5, [1, 1.8, 7.3], [0, 0.6, 3]]],
    labels: [{ text: 'Header length', at: where(first, 0, 0.56), from: 1.35, to: 2 }, { text: 'Header', at: where(sheet, 0.9, 0.78), from: 2.3, to: 3 }, { text: 'Weights', at: () => blocks[4].localToWorld(V(0, 0.55, 0)), from: 2.3, to: 3.2 }, { text: 'The one we want', at: where(chosen, 0, 0.55), from: 3.6, to: 4 }, { text: 'Refused', at: where(bad, 0, 0.45), from: 4.45, to: 5 }],
    update(s) {
      lay(ease(s, 1, 1.35)); const up = ease(s, 2.05, 2.35) - ease(s, 3, 3.2); sheet.visible = up > 0.01; sheet.position.set(0, 0.3 + up * 1.15, 0.3); sheet.rotation.x = -0.12; sheet.scale.setScalar(Math.max(up, 0.001));
      const run = ease(s, 3.1, 3.5), lift = ease(s, 3.5, 3.75) - ease(s, 4, 4.2); head.position.set(lerp(-2.9, data.position.x + chosen.x, run), 1.32, 0); head.visible = s > 3 && s < 4.3; head.position.y += lift * 0.8; chosen.position.y = lift * 0.8;
      chosen.material.emissive.set(C.amber); chosen.material.emissiveIntensity = 0.25 * lift;
      bad.position.set(lerp(5, 0.95, ease(s, 4, 4.4)), 0.46, lerp(3.4, 4.15, 0)); bad.position.x = lerp(6, 1.75, ease(s, 4, 4.4)); gate.position.x = -0.7; bar.rotation.z = lerp(1.35, 0, ease(s, 4.05, 4.3)); bad.visible = gate.visible = s > 3.9;
    } };
}

// ---------------------------------------------------------------- 4. a field of weights

function weights(d) {
  const scene = new THREE.Scene(); studio(scene); sun(scene, { pos: [-5, 7, 3], power: 2.7, size: 5 });
  const N = 48, n = N * N, cell = 0.085, all = d.weights.flat(), dead = d.dead.flat(), max = 0.075;
  scene.add(at(box(N * cell + 0.5, 0.16, N * cell + 0.5, brushed('#85888a', 0.5), 0.04), 0, 0.08, 0));
  const posts = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), std('#ffffff', 0.5, 0.08), n); posts.castShadow = posts.receiveShadow = true; posts.frustumCulled = false; scene.add(posts);
  // where each post goes in the hill: 32 columns, filled from the front
  const bins = 32, fill = Array(bins).fill(0), deep = 5, hill = all.map((v) => { const b = clamp(Math.floor((v / max + 1) / 2 * bins), 0, bins - 1), k = fill[b]++; return [(b - (bins - 1) / 2) * 0.125, Math.floor(k / deep), (k % deep - (deep - 1) / 2) * 0.085]; });
  const low = new THREE.Color('#2f6f90'), mid = new THREE.Color('#a9a69d'), high = new THREE.Color('#bd8128'), c = new THREE.Color(), paint = (v) => c.lerpColors(mid, v > 0 ? high : low, clamp(Math.abs(v) / 0.04));
  const o = new THREE.Object3D(); let last = null;
  const pin = V(0, 0, 0);
  return { scene, camera: [[0, [3.6, 3.2, 4.4], [0, 0.3, 0]], [0.6, [1.2, 1.3, 3.3], [0, 0.35, 0]], [0.95, [-1.6, 1.8, 3.8], [0, 0.4, 0]], [1.5, [0, 2, 5.4], [0, 1, 0]], [2, [0.7, 1.9, 5.2], [0, 1, 0]], [2.45, [2.7, 3.3, 3.7], [0, 0.2, 0]], [3, [2, 2.8, 3.7], [0, 0.2, 0]], [4, [-2.4, 3, 4], [0, 0.2, 0]]],
    labels: [{ text: 'Close to zero', at: () => pin.set(0, 2.15, 0), from: 1.6, to: 2 }, { text: 'Below zero', at: () => pin.set(-1.2, 0.55, 0), from: 1.6, to: 2 }, { text: 'Above zero', at: () => pin.set(1.2, 0.55, 0), from: 1.6, to: 2 }, { text: 'Dead rows', at: () => pin.set(1.4, 0.22, 0), from: 2.5, to: 4 }],
    update(s) {
      const grow = ease(s, 0, 0.35), swap = ease(s, 2, 2.35), key = `${grow}|${swap}|${s > 1 && s < 2.35 ? s : 0}`; if (key === last) return; last = key;
      for (let i = 0; i < n; i++) { const a = Math.floor(i / N), b = i % N, wave = (i % 97) / 97 * 0.2, h = ease(s, 1.05 + wave, 1.35 + wave) * (1 - swap), v = lerp(all[i], dead[i], swap);
        const gx = (b - (N - 1) / 2) * cell, gz = (a - (N - 1) / 2) * cell, tall = Math.max(Math.abs(v) / max * 0.75 * grow, 0.006);
        const [hx, hy, hz] = hill[i]; o.position.set(lerp(gx, hx, h), lerp(0.17 + tall / 2, 0.19 + hy * 0.045, h) + Math.sin(h * Math.PI) * 0.6, lerp(gz, hz, h)); o.scale.set(lerp(cell * 0.82, 0.112, h), lerp(tall, 0.041, h), lerp(cell * 0.82, 0.078, h)); o.updateMatrix(); posts.setMatrixAt(i, o.matrix); posts.setColorAt(i, paint(v)); }
      posts.instanceMatrix.needsUpdate = true; posts.instanceColor.needsUpdate = true;
    } };
}

// ---------------------------------------------------------------- 5. a stack of layers

function layers(d) {
  const scene = new THREE.Scene(); studio(scene); sun(scene, { pos: [5, 9, 5], power: 2.5, size: 7 });
  scene.add(at(box(3.4, 0.14, 2.6, brushed('#7f8386', 0.5), 0.04), 0, 0.07, 0));
  const face = texture(512, 384, (g, w, h) => { const r = random(31); g.fillStyle = '#8d9599'; g.fillRect(0, 0, w, h); for (let y = 0; y < 24; y++) for (let x = 0; x < 32; x++) { const v = r(); g.fillStyle = v > 0.5 ? `hsla(36 30% ${44 + v * 12}% / .8)` : `hsla(203 26% ${36 + v * 24}% / .8)`; g.fillRect(x * 16 + 1, y * 16 + 1, 14, 14); } });
  const slabs = d.sweep.map((v, i) => { const mat = std('#6d7b83', 0.4, 0.45), slab = group(box(2.6, 0.16, 1.9, mat, 0.03), at(plane(2.4, 1.7, std('#ffffff', 0.5, 0.1, { map: face })), 0, 0.082, 0)); slab.children[1].rotation.x = -Math.PI / 2; const tag = text(`${i}`, 0.13, { color: '#e4e1d8' }); tag.position.set(-1.15, 0, 0.957); slab.add(tag);
    const score = tile(v.toFixed(0), { h: 0.19, w: 0.42, color: i === 5 ? '#a94f2a' : '#c4bfb3' }); slab.add(score); slab.mat = mat; slab.score = score; scene.add(slab); return slab; });
  const ring = new THREE.Group(), glow = std('#d6a650', 0.4, 0, { emissive: '#d99a35', emissiveIntensity: 1.3 }); for (const z of [-1.08, 1.08]) ring.add(at(box(3, 0.03, 0.03, glow, 0.01), 0, 0, z)); for (const x of [-1.48, 1.48]) ring.add(at(box(0.03, 0.03, 2.16, glow, 0.01), x, 0, 0)); scene.add(ring);
  // the copied pair, shown as two plates that slide together
  const plate = () => group(box(1.3, 0.95, 0.05, std('#59626a', 0.45, 0.4), 0.02), at(plane(1.2, 0.85, std('#ffffff', 0.5, 0, { map: face })), 0, 0, 0.027)), a = plate(), b = plate(); scene.add(a, b);
  return { scene, camera: [[0, [4.2, 1.8, 5], [0, 1, 0]], [0.9, [3.8, 2.9, 6.6], [0, 1.9, 0]], [1.95, [2.6, 2.6, 7], [0, 1.95, 0]], [2.35, [2.9, 2.5, 5], [0.7, 1.85, 0.3]], [2.95, [2.5, 2.3, 4.7], [0.7, 1.85, 0.3]], [3.4, [2.8, 3.4, 6.9], [0.7, 2.6, 0.4]], [4, [2, 3.3, 6.6], [0.7, 2.6, 0.4]]],
    labels: [{ text: 'Layer 5', at: where(slabs[5], 0.6, 0.08, 0.6), from: 2.3, to: 3 }, { text: 'Layer 8', at: where(a, 0, 0.48), from: 3.2, to: 3.6 }, { text: 'Layer 9', at: where(b, 0, 0.48), from: 3.2, to: 3.6 }, { text: 'Identical', at: where(a, 0, 0.48), from: 3.72, to: 4 }],
    update(s) {
      const open = ease(s, 0.25, 0.8), scan = clamp((s - 1.1) / 0.75) * 12, out = ease(s, 2, 2.3) - ease(s, 3, 3.25);
      slabs.forEach((l, i) => { l.position.set(i === 5 ? out * 0.95 : 0, 0.24 + i * lerp(0.165, 0.3, open), i === 5 ? out * 0.4 : 0); const seen = ease(scan, i + 0.3, i + 1.1), odd = i === 5 ? ease(s, 2, 2.2) : 0; l.score.visible = seen > 0.02; l.score.position.set(1.3 + 0.38 * seen, 0, 0.85); l.score.scale.setScalar(Math.max(seen, 0.001)); l.mat.color.set('#6d7b83').lerp(new THREE.Color('#a65a34'), odd); });
      ring.visible = s > 1.05 && s < 1.92; ring.position.y = 0.24 + (scan - 0.5) * 0.3;
      const p = ease(s, 3, 3.3), join = ease(s, 3.5, 3.72); a.visible = b.visible = p > 0.01; for (const [m, i, k] of [[a, 8, -1], [b, 9, 1]]) { m.position.set(lerp(0, 2 + k * 0.72 * (1 - join), p), lerp(0.24 + i * 0.3, 2.85, p), lerp(0.9, 1.25 + (k < 0 ? 0.06 : 0), p)); m.scale.setScalar(Math.max(p, 0.001)); m.rotation.y = 0.25 * p; }
    } };
}

// ---------------------------------------------------------------- 6. directions and words

function directions(d) {
  const scene = new THREE.Scene(); studio(scene); sun(scene, { pos: [-4, 9, 6], power: 2.5, size: 7 });
  scene.add(at(box(5.6, 0.2, 1.3, wood([1.2, 0.3]), 0.03), 0, 0.1, 0));
  const unit = 1.1, pipes = d.spectrum.map((v, i) => { const h = v * unit, p = cylinder(0.12, 0.12, 1, brushed(i ? '#a2a5a6' : '#a8763a', 0.35)); p.h = h; p.position.x = (i - 7.5) * 0.32; scene.add(p); return p; });
  const sheet = box(5.7, 0.025, 1.4, new THREE.MeshPhysicalMaterial({ color: '#a9c2c9', roughness: 0.08, transparent: true, opacity: 0.38, clearcoat: 1 }), 0.01); sheet.castShadow = false; scene.add(sheet);
  const top = pipes[0].position.x, words = d.words.map((w, i) => { const t = tile(w.token[0].toUpperCase() + w.token.slice(1), { h: 0.3, color: C.amber, w: 1.05 }); t.goal = V(-0.35 + (i % 3) * 1.18, 3.05 - Math.floor(i / 3) * 0.44, 0.35); scene.add(t); return t; });
  const r = random(17), crowd = Array.from({ length: 34 }, (_, i) => { const t = tile(`word${Math.floor(r() * 496)}`, { h: 0.22, w: 0.95, color: '#8d9294' }); t.goal = V((r() - 0.5) * 7.5, 1.3 + r() * 2.6, -1.6 - r() * 2.4); t.lag = i * 0.004; scene.add(t); return t; });
  const beam = cylinder(0.018, 0.018, 1, std('#d9a441', 0.4, 0, { emissive: '#d99a35', emissiveIntensity: 1.2 })); beam.castShadow = false; scene.add(beam);
  const from = V(top, 0.2 + pipes[0].h, 0), axis = V(0, 1, 0);
  return { scene, camera: [[0, [-3.6, 2.2, 5], [-0.6, 1.3, 0]], [0.9, [1.4, 2.4, 6.6], [0, 1.4, 0]], [1.3, [-2, 2, 6.8], [-0.9, 1.6, 0]], [1.95, [-2.8, 2.3, 6.5], [-0.9, 1.6, 0]], [2.5, [0.4, 2.5, 6.8], [0, 1.9, 0]], [4, [-0.5, 2.4, 6.4], [0, 1.9, 0]]],
    labels: [{ text: 'Random noise stops here', at: where(sheet, 0.9, 0, 0.6), from: 1.25, to: 2 }, { text: 'Strongest direction', at: () => V(top, 0.2 + pipes[0].h, 0), from: 1.5, to: 2.3 }, { text: 'Words from the dictionary', at: where(crowd[5]), from: 2.25, to: 2.6 }],
    update(s, time) {
      pipes.forEach((p, i) => { const g = Math.max(ease(s, 0.05 + i * 0.03, 0.4 + i * 0.03), 0.001); p.scale.y = p.h * g; p.position.y = 0.2 + p.h * g / 2; });
      const g = ease(s, 1, 1.25); sheet.visible = g > 0.01; sheet.position.set(0, 0.2 + d.edge * unit, lerp(-3, 0, g)); sheet.material.opacity = 0.38 * g;
      crowd.forEach((t, i) => { const p = ease(s, 2 + t.lag, 2.25 + t.lag); t.visible = p > 0.01; t.position.copy(t.goal); t.position.y += (1 - p) * 2 + Math.sin(time * 0.5 + i) * 0.03; t.position.z -= 2.5 * ease(s, 2.55, 2.75); t.scale.setScalar(Math.max(p, 0.001)); });
      const reach = ease(s, 2.3, 2.5); beam.visible = reach > 0.01; const end = from.clone().lerp(V(-0.88, 2.6, 0.35), reach), v = end.clone().sub(from); beam.scale.y = Math.max(v.length(), 0.001); beam.position.copy(from).addScaledVector(v, 0.5); beam.quaternion.setFromUnitVectors(axis, v.normalize());
      words.forEach((t, i) => { const p = ease(s, 2.45 + i * 0.02, 2.65 + i * 0.02); t.visible = p > 0.01; t.position.lerpVectors(V(-0.88, 2.6, 0.35), t.goal, p); t.scale.setScalar(Math.max(p, 0.001)); });
    } };
}

// ---------------------------------------------------------------- 7. the analyst on its circuit board

function analyst() {
  const scene = new THREE.Scene(); studio(scene, '#57493d', -0.1); sun(scene, { pos: [-4, 8, 4], power: 2.6, size: 7 });
  scene.add(at(box(9, 0.12, 6, pcb([1.6, 1.1]), 0.03), 0, 0, 0));
  const black = std('#26282b', 0.5, 0.1), gold = brushed('#a88a4c', 0.35), r = random(40);
  for (let i = 0; i < 46; i++) { const x = (r() - 0.5) * 8.4, z = (r() - 0.5) * 5.4; if (z > 0.6 || (Math.abs(x) < 3.7 && z > -2.45)) continue; scene.add(r() > 0.4 ? at(box(0.2, 0.1, 0.12, r() > 0.5 ? black : std('#8a7a62', 0.6), 0.01), x, 0.11, z) : at(cylinder(0.11, 0.11, 0.3, brushed('#85888b', 0.4)), x, 0.2, z)); }
  // the chip, in layers
  const base = box(2, 0.1, 2, std('#365443', 0.5), 0.02), pads = new THREE.Group(); for (let i = 0; i < 14; i++) for (const [x, z] of [[(i - 6.5) * 0.135, 0.93], [(i - 6.5) * 0.135, -0.93], [0.93, (i - 6.5) * 0.135], [-0.93, (i - 6.5) * 0.135]]) pads.add(at(box(0.07, 0.02, 0.07, gold, 0.005), x, 0.055, z)); base.add(pads);
  const dieMap = texture(512, 512, (g, w, h) => { const q = random(77); g.fillStyle = '#474d55'; g.fillRect(0, 0, w, h); for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { g.fillStyle = `hsl(${205 + q() * 16} ${10 + q() * 12}% ${34 + q() * 15}%)`; g.fillRect(x * 64 + 3, y * 64 + 3, 58, 58); g.fillStyle = 'rgba(20,24,28,.35)'; for (let k = 0; k < 6; k++) g.fillRect(x * 64 + 8, y * 64 + 9 + k * 8, 48, 3); } });
  const die = box(1.05, 0.07, 1.05, std('#ffffff', 0.25, 0.6, { map: dieMap }), 0.01), memory = new THREE.Group(); for (const x of [-0.72, 0.72]) for (const z of [-0.36, 0.36]) memory.add(at(box(0.27, 0.12, 0.58, std('#3b3f44', 0.4, 0.2), 0.02), x, 0, z));
  const lid = group(box(1.85, 0.14, 1.85, brushed('#96999b', 0.45), 0.05)), mark = text('ANALYST', 0.27, { color: '#2a2d30' }); mark.rotation.x = -Math.PI / 2; mark.position.y = 0.073; lid.add(mark); const chip = group(base, die, memory, lid); chip.position.y = 0.11; scene.add(chip);
  // tool modules and the traces to them
  const tools = [['overview', -2.7, -1.5], ['layer_sweep', 0, -2.1], ['spectrum', 2.7, -1.5], ['tensor_stats', -2.7, 0.9], ['direction_tokens', 2.7, 0.9]].map(([name, x, z]) => { const mat = std('#2d3033', 0.5, 0.1, { emissive: C.amber, emissiveIntensity: 0 }), m = group(box(1.5, 0.22, 0.62, mat, 0.03)), t = text(name, 0.16, { color: '#d9d5ca', mono: true, weight: 600 }); t.rotation.x = -Math.PI / 2; t.position.y = 0.113; t.scale.setScalar(Math.min(1, 1.38 / t.geometry.parameters.width)); m.add(t); m.position.set(x, 0.17, z); scene.add(m);
    const dir = V(x, 0, z), a = V(Math.sign(x) * (x ? 1 : 0), 0.07, x ? z * 0.45 : -1), b = V(x ? x - Math.sign(x) * 0.7 : 0, 0.07, x ? z : -1.8), len = a.distanceTo(b), wire = box(len, 0.012, 0.05, gold, 0.004); wire.position.copy(a).lerp(b, 0.5); wire.rotation.y = -Math.atan2(b.z - a.z, b.x - a.x); scene.add(wire); return { m, mat, a, b, dir }; });
  const pulse = box(0.16, 0.06, 0.16, std('#e0b052', 0.4, 0, { emissive: '#dd9c36', emissiveIntensity: 1.6 }), 0.02); scene.add(pulse);
  // findings pile up in front
  const sheets = ['Layer 5: low-rank edit', 'Layers 8 and 9 match', '20 dead rows', 'One unused token', 'Report'].map((t, i) => { const map = texture(420, 540, (g, w, h) => { g.fillStyle = '#e2ddd1'; g.fillRect(0, 0, w, h); g.fillStyle = '#2a2d30'; g.font = `700 ${i === 4 ? 60 : 35}px ${FONT}`; g.fillText(t, 34, 74, w - 60); g.fillStyle = i === 4 ? '#7a3f22' : '#a9a498'; g.fillRect(34, 98, i === 4 ? 200 : 90, 6); g.fillStyle = '#b4afa3'; for (let k = 0; k < 11; k++) g.fillRect(34, 140 + k * 34, (w - 68) * (k % 4 === 3 ? 0.55 : 0.94), 9); });
    const p = group(box(1.05, 0.015, 1.35, std('#c9c4b8', 0.9), 0.004), at(plane(1.05, 1.35, std('#ffffff', 0.92, 0, { map })), 0, 0.009, 0)); p.children[1].rotation.x = -Math.PI / 2; scene.add(p); return p; });
  const order = [0, 1, 2, 4, 3];
  return { scene, camera: [[0, [2.6, 2.6, 4.4], [0, 0.4, 0]], [0.5, [2.2, 2.2, 3.4], [0, 0.7, 0]], [0.95, [-1.8, 2.5, 3.7], [0, 0.6, 0]], [1.3, [0, 5.4, 4.4], [0, 0, -0.3]], [2, [0.6, 5.2, 4.5], [0, 0, -0.3]], [2.4, [0.3, 3.9, 5.6], [0, 0.2, 1.4]], [3.2, [0, 3.1, 5.1], [0, 0.3, 1.8]], [4, [0.4, 2.9, 5], [0, 0.4, 1.8]], [5, [3.4, 3.4, 5.6], [0, 0.2, 0.4]]],
    labels: [{ text: 'Second AI', at: where(die, 0, 0.04), from: 0.4, to: 1 }, { text: 'Our tools', at: where(tools[1].m, 0.3, 0.11), from: 1.15, to: 2 }, { text: 'Evidence', at: where(sheets[1], 0.2, 0.01, -0.3), from: 2.4, to: 2.74 }],
    update(s) {
      const open = ease(s, 0.1, 0.4) - ease(s, 0.95, 1.15); die.position.y = 0.09 + open * 0.38; memory.position.y = 0.11 + open * 0.2; lid.position.y = 0.2 + open * 1.05; lid.rotation.z = open * -0.12;
      const t = clamp((s - 1.12) / 0.86) * 5, k = Math.min(Math.floor(t), 4), f = t - k, live = s > 1.12 && s < 1.98; pulse.visible = live; tools.forEach((x) => { x.mat.emissiveIntensity = 0; });
      if (live) { const x = tools[order[k]], p = f < 0.5 ? ease(f, 0.02, 0.4) : 1 - ease(f, 0.6, 0.98); pulse.position.lerpVectors(x.a, x.b, p); pulse.position.y = 0.12; x.mat.emissiveIntensity = 0.4 * (ease(f, 0.3, 0.42) - ease(f, 0.7, 0.95)); }
      sheets.forEach((p, i) => { const q = i < 4 ? ease(s, 2.05 + i * 0.12, 2.3 + i * 0.12) : ease(s, 2.72, 2.95); p.visible = q > 0.01; const goal = i < 4 ? V((i - 1.5) * 1.2, 0.09, 2.15) : V(0, 1.0, 2.45); p.position.lerpVectors(V(0, 0.5, 0), goal, q); p.position.y += Math.sin(q * Math.PI) * 0.7; p.scale.setScalar(Math.max(q, 0.001)); p.rotation.x = i === 4 ? 1.0 * q : 0; });
    } };
}

export const builders = { question, tokens, file, weights, layers, directions, analyst };
