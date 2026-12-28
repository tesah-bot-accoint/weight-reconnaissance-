// The player: timeline, camera, narration and controls.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { chapters as script } from './script.js';
import { builders } from './scenes.js';

const $ = (id) => document.getElementById(id);
const data = await (await fetch('data.json')).json();
const chapters = script(data);
const lines = await (await fetch('voice/lines.json')).json(); // how long each recorded line lasts
chapters.forEach((c) => c.beats.forEach((b, i) => { b.voice = `voice/${c.id}-${i + 1}.mp3`; b.seconds = Math.max(lines[`${c.id}-${i + 1}`].seconds + 0.6, 5); }));
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas: $('view'), powerPreference: 'high-performance' }); } catch {
  $('message').textContent = 'This lesson needs WebGL. Turn on hardware acceleration in your browser settings, or try another browser.'; throw new Error('no WebGL');
}
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.8; // a film-like curve: deep shadows, soft highlights
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 80), controls = new OrbitControls(camera, $('view'));
controls.enableDamping = true; controls.minDistance = 1; controls.maxDistance = 14; controls.maxPolarAngle = 1.55;

const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 }));
const empty = new THREE.Scene(), pass = new RenderPass(empty, camera), shade = new GTAOPass(empty, camera, 4, 4), bloom = new UnrealBloomPass(new THREE.Vector2(4, 4), 0.12, 0.5, 0.95);
shade.updateGtaoMaterial({ radius: 0.35, distanceExponent: 1.4, thickness: 1 }); shade.blendIntensity = 0.9;
composer.addPass(pass); composer.addPass(shade); composer.addPass(bloom); composer.addPass(new OutputPass());

// ---- state ---------------------------------------------------------------
const built = {};
let chapter = 0, s = 0, playing = false, free = false, voice = true, high = true, spoken = -1, shownBeat = null, current;
const beatsOf = (c) => chapters[c].beats;

function load(index, at = 0) {
  chapter = index; s = at; free = false; spoken = -1; shownBeat = null; hush();
  const { id } = chapters[index];
  if (!built[id]) { built[id] = builders[id](data); built[id].scene.environment = environment; built[id].scene.environmentIntensity = 0.5;
    built[id].tags = built[id].labels.map((l) => { const e = document.createElement('div'); e.className = 'tag'; e.innerHTML = '<span></span><i></i>'; e.firstChild.textContent = l.text; return e; }); }
  current = built[id]; pass.scene = shade.scene = current.scene; $('tags').replaceChildren(...current.tags);
  $('number').textContent = `${index + 1} of ${chapters.length}`; $('title').textContent = chapters[index].title;
  [...$('chapters').children].forEach((b, i) => { i === index ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'); });
  const tab = $('chapters').children[index]; $('chapters').scrollLeft = tab.offsetLeft - ($('chapters').clientWidth - tab.offsetWidth) / 2;
  $('seek').max = beatsOf(index).length; showCode(); beatsOf(index).forEach((b) => recording(b).catch(() => recordings.delete(b)));
  if (!calm) { $('fade').classList.remove('go'); void $('fade').offsetWidth; $('fade').classList.add('go'); }
}

// ---- narration -----------------------------------------------------------
const audio = new AudioContext(), recordings = new Map();
let source = null;
const recording = (b) => { if (!recordings.has(b)) recordings.set(b, fetch(b.voice).then((r) => r.arrayBuffer()).then((d) => audio.decodeAudioData(d))); return recordings.get(b); };
function hush() { say.now = null; try { source?.stop(); } catch { /* it had not started */ } source = null; }
/** Speak from wherever the picture is, so pausing and seeking stay in step. */
async function say(index) {
  hush(); if (!voice) return;
  const beat = beatsOf(chapter)[index], ticket = say.now = {};
  try {
    const sound = await recording(beat); await audio.resume();
    const at = Math.max(s - index, 0) * beat.seconds;
    if (say.now !== ticket || Math.floor(s) !== index || at >= sound.duration) return;
    source = audio.createBufferSource(); source.buffer = sound; source.connect(audio.destination); source.start(0, at);
  } catch (e) { console.warn('narration failed', e); } // the captions carry on
}

// ---- controls ------------------------------------------------------------
function play(on) { const end = beatsOf(chapter).length; if (on && s >= end) { if (chapter < chapters.length - 1) load(chapter + 1); else load(0); }
  playing = on; free = on ? false : free; spoken = -1; if (!on) hush(); $('play').textContent = on ? 'Pause' : 'Play'; document.body.classList.toggle('playing', on); }
function step(by) { const n = beatsOf(chapter).length, b = Math.min(Math.floor(s), n - 1) + by; spoken = -1; hush(); free = false;
  if (b < 0) { if (chapter) load(chapter - 1, beatsOf(chapter - 1).length - 1); else s = 0; } else if (b >= n) { if (chapter < chapters.length - 1) load(chapter + 1); } else s = b;
  if (!playing) s = Math.floor(s) + 0.97; } // when paused, show the finished picture for that step
function showCode() { $('snippets').replaceChildren(...(data.code[chapters[chapter].id] ?? []).map((c) => { const f = document.createElement('figure'), h = document.createElement('figcaption'), p = document.createElement('pre'); h.textContent = `${c.name}() in ${c.file}`; p.textContent = c.source; p.tabIndex = 0; f.append(h, p); return f; })); }
function toggleCode(on = $('code').hidden) { $('code').hidden = !on; $('codeButton').setAttribute('aria-expanded', on); if (on) play(false); resize(); }

$('chapters').replaceChildren(...chapters.map((c, i) => { const b = document.createElement('button'); b.textContent = c.title; b.onclick = () => { load(i); play(true); }; return b; }));
$('play').onclick = () => play(!playing); $('back').onclick = () => step(-1); $('next').onclick = () => step(1);
$('start').onclick = () => { $('intro').remove(); play(true); $('play').focus(); };
$('voice').onclick = () => { voice = !voice; hush(); spoken = -1; $('voice').setAttribute('aria-pressed', voice); };
$('quality').onclick = () => setQuality(!high);
$('codeButton').onclick = () => toggleCode(); $('closeCode').onclick = () => { toggleCode(false); $('codeButton').focus(); };
$('guided').onclick = () => { free = false; };
$('seek').oninput = () => { s = +$('seek').value; spoken = -1; free = false; hush(); };
controls.addEventListener('start', () => { free = true; });
addEventListener('keydown', (e) => { if (e.ctrlKey || e.metaKey || e.altKey || $('intro')) return;
  if (e.key === 'Escape') toggleCode(false); else if (e.target.matches('input, pre')) return;
  else if (e.key === ' ' && !e.target.matches('button')) { e.preventDefault(); play(!playing); } else if (e.key === 'ArrowRight') step(1); else if (e.key === 'ArrowLeft') step(-1); });
document.addEventListener('visibilitychange', () => { if (document.hidden && playing) play(false); });

function setQuality(on) { high = on; shade.enabled = bloom.enabled = on; $('quality').setAttribute('aria-pressed', on); resize(); }
function resize() { const w = $('stage').clientWidth, h = $('stage').clientHeight, ratio = Math.min(devicePixelRatio, high ? 1.75 : 1);
  renderer.setPixelRatio(ratio); renderer.setSize(w, h, false); composer.setPixelRatio(ratio); composer.setSize(w, h); camera.aspect = w / h; camera.fov = w < h ? 62 : 41;
  camera.setViewOffset(w, h, 0, h * 0.08, w, h); } // lift the picture, leaving room for the caption
addEventListener('resize', resize);

// ---- every frame ---------------------------------------------------------
const A = new THREE.Vector3(), B = new THREE.Vector3(), look = new THREE.Vector3();
function guide(time) { const keys = current.camera; let i = keys.findIndex((k) => k[0] > s); if (i < 0) i = keys.length;
  const a = keys[Math.max(i - 1, 0)], b = keys[Math.min(i, keys.length - 1)]; let x = a === b ? 1 : (s - a[0]) / (b[0] - a[0]); x = calm ? Math.round(x) : x * x * (3 - 2 * x);
  A.set(...a[1]).lerp(B.set(...b[1]), x); look.set(...a[2]).lerp(B.set(...b[2]), x);
  if (!calm) { A.x += Math.sin(time * 0.23) * 0.03; A.y += Math.sin(time * 0.31) * 0.02; } // a slight handheld drift
  camera.position.copy(A); controls.target.copy(look); camera.lookAt(look); }
function overlay() { const n = beatsOf(chapter).length, i = Math.min(Math.floor(s), n - 1), beat = beatsOf(chapter)[i];
  if (shownBeat !== beat) { shownBeat = beat; $('caption').textContent = beat.say; $('stat').hidden = !beat.stat; if (beat.stat) { $('statNumber').textContent = beat.stat[0]; $('statLabel').textContent = beat.stat[1]; }
    $('command').hidden = !beat.command; $('command').textContent = beat.command ?? ''; }
  $('seek').value = s; $('seek').setAttribute('aria-valuetext', `Step ${i + 1} of ${n}`); $('guided').hidden = !free;
  const w = $('stage').clientWidth, h = $('stage').clientHeight;
  current.labels.forEach((l, k) => { const e = current.tags[k], on = s >= l.from && s < l.to; e.classList.toggle('on', on); if (!on) return;
    A.copy(l.at()).project(camera); e.style.visibility = A.z < 1 && Math.abs(A.x) < 1 && Math.abs(A.y) < 1 ? '' : 'hidden'; const x = ((A.x + 1) / 2) * w, y = ((1 - A.y) / 2) * h, half = e.firstChild.offsetWidth / 2 + 8;
    e.style.transform = `translate(${x}px, ${y}px)`; e.classList.toggle('below', y < 90); // keep the words on screen
    e.firstChild.style.left = `${Math.min(Math.max(x, half), w - half) - x}px`; }); }

let before = performance.now(), slow = 0;
function frame(now) {
  const raw = (now - before) / 1000, dt = Math.min(raw, 0.1); before = now;
  if (playing) { const n = beatsOf(chapter).length, i = Math.floor(s);
    if (i < n) { if (spoken !== i) { spoken = i; say(i); } s += dt / beatsOf(chapter)[i].seconds; }
    if (s >= n) { if (chapter < chapters.length - 1) load(chapter + 1); else { s = n; play(false); } }
    slow = raw > 0.045 && raw < 0.5 ? slow + 1 : Math.max(0, slow - 1); if (slow > 60 && high) { slow = 0; setQuality(false); } } // drop effects on slower PCs
  draw(now / 1000); requestAnimationFrame(frame);
}
function draw(time) { current.update(Math.min(s, beatsOf(chapter).length - 0.001), calm ? 0 : time); if (free) controls.update(); else guide(time); current.scene.updateMatrixWorld(); camera.updateMatrixWorld(); overlay(); composer.render(); }

/** Jump to a chapter (from 1) and time without playing. Used by the screenshot check, and handy in the console. */
window.lesson = { chapters, audio, speaking: () => !!source, show(c, at, quality = true) { $('intro')?.remove(); play(false); load(c - 1, at); setQuality(quality); draw(0); } };
resize(); load(0); $('message').remove(); $('start').disabled = false; requestAnimationFrame(frame);
