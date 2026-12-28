// Materials, textures and props. Every surface is drawn in code, so there are no image files.
// Base colors stay within the range of real materials (nothing pure black, white or fully saturated).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export const C = {
  oak: '#a87f56', graphite: '#24272b', steel: '#8b9095', aluminium: '#b9bcbe', paper: '#e6e1d6', plaster: '#cfcac0',
  blue: '#4a7f97', amber: '#c98f32', orange: '#b8562b', green: '#2f5d43', red: '#8f3a32', navy: '#22303f', ink: '#16191d',
};
export const FONT = '"Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif';

export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
/** 0 before a, 1 after b, smooth between. Scenes are pure functions of time, so seeking always works. */
export const ease = (s, a, b) => { const x = clamp((s - a) / (b - a)); return x * x * x * (x * (6 * x - 15) + 10); };
export const lerp = (a, b, x) => a + (b - a) * x;

export function random(seed = 1) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export function texture(w, h, draw, { repeat, color = true } = {}) {
  const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
  const g = canvas.getContext('2d'); draw(g, w, h);
  const t = new THREE.CanvasTexture(canvas);
  if (color) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }
  t.redraw = (fn) => { fn(g, w, h); t.needsUpdate = true; };
  return t;
}

export const std = (color, roughness = 0.6, metalness = 0, extra = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness, metalness, ...extra });

const speckle = (g, w, h, n, alpha, r) => { for (let i = 0; i < n; i++) {
  g.fillStyle = r() > 0.5 ? `rgba(255,255,255,${alpha})` : `rgba(0,0,0,${alpha})`; g.fillRect(r() * w, r() * h, 1.5, 1.5); } };

export function wood(repeat = [1, 1]) {
  const paint = (tone) => (g, w, h) => {
    const r = random(4), planks = 5;
    for (let p = 0; p < planks; p++) {
      const y = (p * h) / planks, l = tone ? 46 + r() * 7 : 60;
      g.fillStyle = tone ? `hsl(${29 + r() * 4} 30% ${l}%)` : '#999'; g.fillRect(0, y, w, h / planks);
      for (let i = 0; i < 90; i++) { // long, slightly wavy grain
        const gy = y + (r() * h) / planks, amp = r() * 5, ph = r() * 6;
        g.strokeStyle = tone ? `hsla(24 34% ${22 + r() * 16}% / ${0.05 + r() * 0.16})` : `rgba(40,40,40,${r() * 0.25})`;
        g.lineWidth = 0.6 + r() * 1.8; g.beginPath();
        for (let x = 0; x <= w; x += 32) g.lineTo(x, clamp(gy + Math.sin(x / 190 + ph) * amp, y, y + h / planks));
        g.stroke();
      }
      g.fillStyle = 'rgba(25,15,8,.55)'; g.fillRect(0, y, w, 1.5);
    }
  };
  return new THREE.MeshStandardMaterial({ map: texture(1024, 1024, paint(true), { repeat }),
    roughnessMap: texture(1024, 1024, paint(false), { repeat, color: false }), roughness: 0.95 });
}

export function fabric(color, repeat = [6, 6]) {
  const weave = texture(128, 128, (g, w, h) => { const r = random(2);
    for (let y = 0; y < h; y += 4) for (let x = 0; x < w; x += 4) {
      const v = 120 + (((x + y) / 4) % 2) * 60 + r() * 40; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(x, y, 4, 4); }
  }, { repeat, color: false });
  return std(color, 0.95, 0, { bumpMap: weave, bumpScale: 1.2 });
}

export function brushed(color = C.aluminium, roughness = 0.42) {
  const streaks = texture(256, 256, (g, w, h) => { const r = random(9); g.fillStyle = '#aaa'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 700; i++) { const v = 120 + r() * 120; g.fillStyle = `rgba(${v},${v},${v},.35)`; g.fillRect(r() * w - 60, r() * h, 60 + r() * 200, 1); }
  }, { repeat: [1, 1], color: false });
  return std(color, roughness * 1.25, 1, { roughnessMap: streaks });
}

export function pcb(repeat = [1, 1]) {
  return std('#ffffff', 0.5, 0.05, { map: texture(1024, 1024, (g, w, h) => {
    const r = random(12); g.fillStyle = '#21402f'; g.fillRect(0, 0, w, h);
    g.lineCap = 'round';
    for (let i = 0; i < 170; i++) { // traces run straight, then turn 45 degrees
      let x = Math.round(r() * 64) * 16, y = Math.round(r() * 64) * 16; const dir = Math.floor(r() * 4) * Math.PI / 2, n = 60 + r() * 260;
      g.strokeStyle = r() > 0.5 ? '#2f5a42' : '#2a4f3b'; g.lineWidth = 3; g.beginPath(); g.moveTo(x, y);
      x += Math.cos(dir) * n; y += Math.sin(dir) * n; g.lineTo(x, y);
      const turn = dir + (r() > 0.5 ? 1 : -1) * Math.PI / 4; x += Math.cos(turn) * 60; y += Math.sin(turn) * 60; g.lineTo(x, y); g.stroke();
      g.fillStyle = '#8f7a44'; g.beginPath(); g.arc(x, y, 5, 0, 7); g.fill(); g.fillStyle = '#1a2b21'; g.beginPath(); g.arc(x, y, 2, 0, 7); g.fill();
    }
    speckle(g, w, h, 5000, 0.04, r);
  }, { repeat }) });
}

export function box(w, h, d, material, r = 0.02) {
  const m = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 3, Math.min(r, w / 2.1, h / 2.1, d / 2.1)), material);
  m.castShadow = m.receiveShadow = true; return m;
}
export function cylinder(r1, r2, h, material, seg = 40) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r1, r2, h, seg), material); m.castShadow = m.receiveShadow = true; return m;
}
export function plane(w, h, material) { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), material); m.receiveShadow = true; return m; }
export const at = (o, x, y, z) => { o.position.set(x, y, z); return o; };
export const group = (...kids) => { const g = new THREE.Group(); if (kids.length) g.add(...kids); return g; };

/** Flat text on a transparent plane, sized to its own aspect ratio. */
export function text(str, height, { color = C.ink, weight = 700, sub, mono = false } = {}) {
  const px = 96, font = (n, w) => `${w} ${n}px ${mono ? 'ui-monospace, Consolas, monospace' : FONT}`;
  const probe = document.createElement('canvas').getContext('2d'); probe.font = font(px, weight);
  const w = Math.ceil(probe.measureText(str).width) + 16, h = sub ? 170 : 124;
  const map = texture(w, h, (g) => { g.fillStyle = color; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = font(px, weight); g.fillText(str, w / 2, 64); if (sub) { g.font = font(44, 500); g.fillText(sub, w / 2, 140, w); } });
  const m = plane((height * w) / 124, (height * h) / 124, new THREE.MeshStandardMaterial({ map, transparent: true, roughness: 0.7, depthWrite: false }));
  m.castShadow = false; return m;
}

/** A painted tile with a word on it. */
export function tile(str, { h = 0.34, color = C.blue, w, ...rest } = {}) {
  const label = text(str, h * 0.62, rest), width = w ?? label.geometry.parameters.width + h * 0.55;
  const body = box(width, h, 0.07, new THREE.MeshPhysicalMaterial({ color, roughness: 0.42, clearcoat: 0.5, clearcoatRoughness: 0.25 }), 0.03);
  const g = group(body, at(label, 0, 0, 0.037)); g.width = width; g.body = body; return g;
}

/** Lay tiles left to right, centered on x = 0. */
export function row(tiles, gap = 0.1) {
  const total = tiles.reduce((a, t) => a + t.width + gap, -gap); let x = -total / 2;
  for (const t of tiles) { t.home = x + t.width / 2; t.position.x = t.home; x += t.width + gap; } return tiles;
}

export function sun(scene, { pos = [4, 7, 5], power = 2.4, color = '#fff1de', size = 6, target = [0, 0, 0] } = {}) {
  const l = new THREE.DirectionalLight(color, power); l.position.set(...pos); l.target.position.set(...target); l.castShadow = true;
  l.shadow.mapSize.set(2048, 2048); l.shadow.bias = -0.0004; l.shadow.normalBias = 0.02; l.shadow.radius = 5;
  Object.assign(l.shadow.camera, { left: -size, right: size, top: size, bottom: -size, near: 0.1, far: 40 });
  scene.add(l, l.target); return l;
}

/** A studio bench: a table that fades into the background. */
export function studio(scene, color = '#57493d', y = 0) {
  scene.background = new THREE.Color(color).multiplyScalar(0.8); scene.fog = new THREE.Fog(scene.background, 8, 26);
  const floor = plane(120, 120, std(color, 0.7, 0, { dithering: true })); floor.rotation.x = -Math.PI / 2; floor.position.y = y; scene.add(floor); return floor;
}
