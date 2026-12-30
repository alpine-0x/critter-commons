// Main application controller for Critter Commons 3D WASM-driven WebGL2 Frontend.
import { EcologyCharts } from './charts.js';
import { CreatureInspector } from './inspector.js';
import { lerp } from './math3d.js';
import {
  BIOME_TARGETS,
  FIELD_LAYER,
  MAP_PRESETS,
  START_ORIGINS,
  WEATHER_MODES,
  WEATHER_NAMES,
  SimConnection,
  WorldClientState,
} from './protocol.js';
import { WorldRenderer } from './renderer.js';
import { wasmCore } from './wasm_bridge.js';

const state = new WorldClientState();
const glCanvas = document.getElementById('gl-canvas');
const worldLabelsEl = document.getElementById('world-labels');
const renderer = new WorldRenderer(glCanvas, worldLabelsEl);
const inspector = new CreatureInspector((entityId) => {
  conn.send({ cmd: 'locate_entity', id: entityId });
});

let followMode = false;
let selectedFallbackPos = null;
let selectedDeceased = false;
let activeTool = 'select';
let importedGenomeBytes = null;
let importedGenomeName = '';
let toastTimer = null;
const keysHeld = new Set();
let qHoldStartMs = 0;
let eHoldStartMs = 0;
const QE_HOLD_THRESHOLD_MS = 180;

function packRgba(r, g, b, a) {
  return (((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
}

const BRUSH_COL_DEFAULT = packRgba(88, 196, 114, 230);
const BRUSH_COL_CULL = packRgba(232, 93, 86, 230);
const BRUSH_COL_RAISE = packRgba(240, 180, 60, 235);
const BRUSH_COL_LOWER = packRgba(76, 201, 232, 235);

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 2600);
}

function updateProjectionButton() {
  const btn = document.getElementById('btn-proj');
  if (!btn) return;
  const isPersp = renderer.projectionMode === 'persp';
  btn.textContent = isPersp ? 'Persp' : 'Ortho';
  btn.classList.toggle('active', isPersp);
}

function isActivelyFollowing() {
  return followMode && renderer.selectedId > 0 && !selectedDeceased;
}

function updateFollowUi() {
  const pill = document.getElementById('follow-pill');
  const statusEl = document.getElementById('follow-status');
  const btnInsp = document.getElementById('btn-follow');
  const btnBar = document.getElementById('btn-follow-mode');

  if (btnBar) {
    btnBar.classList.toggle('active', followMode);
  }
  if (btnInsp) {
    btnInsp.classList.toggle('active', followMode);
    btnInsp.textContent = followMode ? 'Following' : 'Follow';
  }
  if (!pill) return;

  if (followMode) {
    if (statusEl) {
      if (renderer.selectedId > 0 && !selectedDeceased) {
        statusEl.textContent = `Following #${renderer.selectedId}`;
      } else if (renderer.selectedId > 0 && selectedDeceased) {
        statusEl.textContent = `Follow Mode • #${renderer.selectedId} deceased (click a creature)`;
      } else {
        statusEl.textContent = 'Follow Mode • Click a creature';
      }
    }
    pill.classList.remove('hidden');
  } else {
    pill.classList.add('hidden');
  }
}

function frameSelectedIfFar() {
  if (renderer.camera.distance > 420) {
    renderer.camera.distance = 220;
    renderer.camera.pitch = Math.min(renderer.camera.pitch, 0.62);
  }
}

function setFollowMode(enabled, { frame = true, announce = false } = {}) {
  const next = Boolean(enabled);
  const changed = next !== followMode;
  followMode = next;
  if (followMode && frame && renderer.selectedId > 0 && !selectedDeceased) {
    frameSelectedIfFar();
    sendCameraView(true);
  }
  updateFollowUi();
  if (announce && changed) {
    if (followMode) {
      showToast(
        renderer.selectedId > 0 && !selectedDeceased
          ? `Follow Mode ON — tracking #${renderer.selectedId}`
          : 'Follow Mode ON — click any creature to follow'
      );
    } else {
      showToast('Follow Mode OFF');
    }
  }
}

function computeOverlayMask() {
  let mask = FIELD_LAYER.PLANT | FIELD_LAYER.DETRITUS;
  if (renderer.overlays.nutrient) mask |= FIELD_LAYER.NUTRIENT;
  if (renderer.overlays.temp) mask |= FIELD_LAYER.TEMPERATURE;
  if (renderer.overlays.phero) {
    mask |= FIELD_LAYER.PHERO0 | FIELD_LAYER.PHERO1 | FIELD_LAYER.PHERO2;
  }
  return mask;
}

function syncClimateSlidersFromWorld(w) {
  const setKnob = (id, valId, val, fmt) => {
    const el = document.getElementById(id);
    if (el) el.value = String(val);
    const vel = document.getElementById(valId);
    if (vel) vel.textContent = fmt(val);
  };
  setKnob('k-temp', 'kv-temp', w.baseTemperature, (v) => v.toFixed(1));
  setKnob('k-season', 'kv-season', w.tempSeasonAmp, (v) => v.toFixed(1));
  setKnob('k-day', 'kv-day', w.tempDayAmp, (v) => v.toFixed(1));
  setKnob('k-plant', 'kv-plant', w.plantGrowthRate, (v) => v.toFixed(2));
  setKnob('k-flow', 'kv-flow', w.currentStrength, (v) => v.toFixed(0));
  setKnob('k-mut', 'kv-mut', w.mutationRateScale, (v) => v.toFixed(1));
  setKnob('k-abio', 'kv-abio', w.abiogenesisFloor, (v) => String(Math.round(v)));
  setKnob('k-weather-inten', 'kv-weather-inten', w.weatherIntensity !== undefined ? w.weatherIntensity : 1.0, (v) => v.toFixed(1));
  const kWeatherEnable = document.getElementById('k-weather-enable');
  if (kWeatherEnable) kWeatherEnable.checked = w.enableWeather !== false;
  const selWeatherMode = document.getElementById('k-weather-mode');
  if (selWeatherMode) {
    const wmMeta = WEATHER_MODES[w.weatherMode || 0] || WEATHER_MODES[0];
    selWeatherMode.value = wmMeta.key;
  }
  document.getElementById('k-ecology').checked = w.enableEcology;
  document.getElementById('k-repro').checked = w.enableReproduction;
  const kSocial = document.getElementById('k-social');
  if (kSocial) kSocial.checked = w.enableSocial !== false;

  document.getElementById('nw-seed').value = String(w.seed);
  document.getElementById('nw-size').value = String(Math.round(w.worldWidth));
  document.getElementById('nw-grid').value = String(w.gridWidth);
  document.getElementById('nw-topo').value = w.topology === 1 ? 'bounded' : 'toroidal';

  const presetMeta = MAP_PRESETS[w.mapPreset] || MAP_PRESETS[5] || MAP_PRESETS[0];
  const biomeMeta = BIOME_TARGETS[w.biomeTarget || 0] || BIOME_TARGETS[0];
  const originMeta = START_ORIGINS[w.startOrigin] || START_ORIGINS[0];
  const selPreset = document.getElementById('nw-preset');
  if (selPreset) selPreset.value = presetMeta.key;
  const selBiome = document.getElementById('nw-biome');
  if (selBiome) selBiome.value = biomeMeta.key;
  const selOrigin = document.getElementById('nw-origin');
  if (selOrigin) selOrigin.value = originMeta.key;

  const badge = document.getElementById('topo-badge');
  if (badge) {
    badge.textContent = (biomeMeta.id > 0)
      ? `${presetMeta.label.toUpperCase()} • ${biomeMeta.label.toUpperCase()}`
      : presetMeta.label.toUpperCase();
    badge.title = `${presetMeta.label} • ${biomeMeta.label} • ${originMeta.label} • ${w.topology === 1 ? 'Bounded' : 'Toroidal'}`;
  }
}

function updateTopbarMeta(meta) {
  document.getElementById('hud-tick').textContent = meta.tick.toLocaleString();
  document.getElementById('hud-alive').textContent = meta.aliveCount.toLocaleString();
  document.getElementById('hud-tps').textContent = meta.paused ? 'PAUSED' : meta.tps.toFixed(1);

  const btnPause = document.getElementById('btn-pause');
  btnPause.textContent = meta.paused ? 'Play' : 'Pause';

  const btnTurbo = document.getElementById('btn-turbo');
  btnTurbo.classList.toggle('active', meta.turbo);

  const selSpeed = document.getElementById('sel-speed');
  if (selSpeed && document.activeElement !== selSpeed && meta.speedX10 > 0) {
    const spdStr = String(meta.speedX10 / 10);
    for (const opt of selSpeed.options) {
      if (opt.value === spdStr) {
        selSpeed.value = spdStr;
        break;
      }
    }
  }

  const dayStr = meta.dayPhase < 0.5 ? 'Day' : 'Night';
  const seasonIdx = Math.floor(((meta.seasonPhase % 1) + 1) % 1 * 4);
  const seasonStr = ['Spring', 'Summer', 'Autumn', 'Winter'][seasonIdx] || 'Spring';
  const weatherStr = meta.enableWeather === false
    ? 'Calm'
    : (WEATHER_NAMES[meta.weatherKind || 0] || 'Clear');
  const windSpd = Math.round(Math.hypot(meta.windVx || 0, meta.windVy || 0));
  const cycleEl = document.getElementById('hud-cycle');
  cycleEl.textContent = `${dayStr} • ${seasonStr} • ${weatherStr}`;
  const cyclePill = document.getElementById('hud-cycle-pill');
  if (cyclePill) {
    cyclePill.title = `Sunlight ${Math.round(meta.sunlight * 100)}% • Weather: ${weatherStr} • Wind ${windSpd} u/s • Cloud ${Math.round((meta.cloudCover || 0) * 100)}%`;
  }
}

const charts = new EcologyCharts((speciesId) => {
  conn.send({ cmd: 'locate_species', species_id: speciesId });
});

const conn = new SimConnection({
  onConnection(online) {
    const dot = document.getElementById('conn-dot');
    dot.classList.toggle('online', online);
    if (online) {
      conn.send({ cmd: 'set_overlays', mask: computeOverlayMask() });
      sendCameraView(true);
    }
  },
  onBinary(buf) {
    const ev = state.decodeBinary(buf, performance.now());
    if (!ev) return;
    if (ev.type === 'world_init') {
      syncClimateSlidersFromWorld(ev.world);
      renderer.setProjectionMode('ortho');
      updateProjectionButton();
      renderer.fitWorld(ev.world);
      renderer.selectedId = 0;
      renderer.inspectorData = null;
      selectedFallbackPos = null;
      selectedDeceased = false;
      setFollowMode(false);
      inspector.clear();
      charts.reset();
      conn.send({ cmd: 'set_overlays', mask: computeOverlayMask() });
      sendCameraView(true);
    } else if (ev.type === 'frame_delta') {
      updateTopbarMeta(ev.meta);
    }
  },
  onJson(msg) {
    if (!msg || !msg.type) return;
    if (msg.type === 'inspector') {
      renderer.inspectorData = msg;
      if (msg.found && msg.id > 0) {
        renderer.selectedId = msg.id;
        selectedDeceased = false;
        if (Number.isFinite(msg.x) && Number.isFinite(msg.y)) {
          selectedFallbackPos = {
            id: msg.id,
            x: msg.x,
            y: msg.y,
            z: Number.isFinite(msg.z) ? msg.z : (state.world ? state.world.seaZ : 60),
          };
        }
      } else if (!msg.found && msg.id === renderer.selectedId) {
        selectedDeceased = true;
        selectedFallbackPos = null;
      }
      updateFollowUi();
      inspector.update(msg);
    } else if (msg.type === 'picked') {
      if (msg.found) {
        renderer.selectedId = msg.id;
        selectedDeceased = false;
        if (Number.isFinite(msg.x) && Number.isFinite(msg.y)) {
          selectedFallbackPos = {
            id: msg.id,
            x: msg.x,
            y: msg.y,
            z: Number.isFinite(msg.z) ? msg.z : (state.world ? state.world.seaZ : 60),
          };
        } else {
          selectedFallbackPos = null;
        }
        if (followMode) {
          frameSelectedIfFar();
          sendCameraView(true);
        }
        updateFollowUi();
        switchTab('inspector');
      } else {
        renderer.selectedId = 0;
        renderer.inspectorData = null;
        selectedFallbackPos = null;
        selectedDeceased = false;
        updateFollowUi();
        inspector.clear();
      }
    } else if (msg.type === 'located') {
      if (msg.found) {
        const tz = msg.z !== undefined ? msg.z : (state.world ? state.world.seaZ : 60);
        renderer.selectedId = msg.id;
        selectedDeceased = false;
        selectedFallbackPos = { id: msg.id, x: msg.x, y: msg.y, z: tz };
        renderer.camera.targetX = msg.x;
        renderer.camera.targetY = msg.y;
        renderer.camera.targetZ = tz;
        renderer.camera.distance = Math.min(renderer.camera.distance, 210);
        renderer.camera.pitch = Math.min(renderer.camera.pitch, 0.58);
        setFollowMode(true, { frame: false });
        sendCameraView(true);
        switchTab('inspector');
      } else {
        showToast('No living creature found in that species clade.');
      }
    } else if (msg.type === 'analytics_history') {
      charts.setHistory(msg.samples || []);
      const last = (msg.samples && msg.samples.length > 0) ? msg.samples[msg.samples.length - 1] : null;
      if (last) document.getElementById('hud-species').textContent = String(last.extant_species || 0);
    } else if (msg.type === 'analytics') {
      document.getElementById('hud-species').textContent = String(msg.extant_species || 0);
      charts.pushSample(msg);
    } else if (msg.type === 'phylogeny') {
      charts.updatePhylogeny(msg);
    } else if (msg.type === 'toast') {
      showToast(msg.msg || '');
    }
  },
});

function switchTab(tabName) {
  document.querySelectorAll('.tab-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tabName);
  });
  document.querySelectorAll('.tab-panel').forEach((p) => {
    p.classList.toggle('active', p.id === `tab-${tabName}`);
  });
  if (tabName === 'analytics') {
    charts.renderAll();
  }
}

// --- UI Event Wiring ---

document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

document.getElementById('btn-toggle-drawer').addEventListener('click', () => {
  document.getElementById('drawer').classList.toggle('collapsed');
});

document.getElementById('btn-pause').addEventListener('click', () => {
  conn.send({ cmd: 'set_pause', paused: !state.frameMeta.paused });
});

document.getElementById('btn-step').addEventListener('click', () => {
  conn.send({ cmd: 'step', count: 1 });
});

document.getElementById('sel-speed').addEventListener('change', (ev) => {
  const spd = parseFloat(ev.target.value) || 1.0;
  conn.send({ cmd: 'set_speed', speed: spd, turbo: false });
});

document.getElementById('btn-turbo').addEventListener('click', () => {
  const nextTurbo = !state.frameMeta.turbo;
  conn.send({ cmd: 'set_speed', turbo: nextTurbo });
});

const selQuality = document.getElementById('sel-quality');
if (selQuality) {
  renderer.setQuality(selQuality.value || 'pixel2x');
  selQuality.addEventListener('change', (ev) => {
    renderer.setQuality(ev.target.value);
    showToast(`Pixel-3D mode: ${ev.target.value.toUpperCase()}`);
  });
}

const btnRotCcw = document.getElementById('btn-rot-ccw');
if (btnRotCcw) {
  btnRotCcw.addEventListener('click', () => {
    renderer.rotateSnap(-1);
    sendCameraView(true);
  });
}

const btnRotCw = document.getElementById('btn-rot-cw');
if (btnRotCw) {
  btnRotCw.addEventListener('click', () => {
    renderer.rotateSnap(1);
    sendCameraView(true);
  });
}

const btnProj = document.getElementById('btn-proj');
if (btnProj) {
  updateProjectionButton();
  btnProj.addEventListener('click', () => {
    const next = renderer.toggleProjection();
    updateProjectionButton();
    sendCameraView(true);
    showToast(next === 'ortho' ? 'Orthographic Isometric Camera' : 'Perspective Chase Camera');
  });
}

const btnFollowMode = document.getElementById('btn-follow-mode');
if (btnFollowMode) {
  btnFollowMode.addEventListener('click', () => {
    setFollowMode(!followMode, { announce: true });
  });
}

document.getElementById('btn-fit').addEventListener('click', () => {
  setFollowMode(false);
  renderer.setProjectionMode('ortho');
  updateProjectionButton();
  renderer.fitWorld(state.world);
  sendCameraView(true);
});

document.getElementById('btn-topdown').addEventListener('click', () => {
  renderer.setTopDown(state.world);
  sendCameraView(true);
});

// Overlays
document.querySelectorAll('.ov-btn[data-ov]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const key = btn.dataset.ov;
    renderer.overlays[key] = !renderer.overlays[key];
    btn.classList.toggle('active', renderer.overlays[key]);
    conn.send({ cmd: 'set_overlays', mask: computeOverlayMask() });
  });
});

// Tool Palette
document.querySelectorAll('.tool-btn[data-tool]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tool-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    activeTool = btn.dataset.tool;
    renderer.activeTool = activeTool;
  });
});

const brushRadInput = document.getElementById('brush-radius');
const brushStrInput = document.getElementById('brush-strength');
renderer.brushRadius = parseFloat(brushRadInput.value) || 64;
brushRadInput.addEventListener('input', () => {
  renderer.brushRadius = parseFloat(brushRadInput.value) || 64;
});

// Inspector Action Buttons
document.getElementById('btn-follow').addEventListener('click', () => {
  setFollowMode(!followMode, { announce: true });
});
document.getElementById('btn-unfollow').addEventListener('click', () => setFollowMode(false));

document.getElementById('btn-insp-mutate').addEventListener('click', () => {
  if (renderer.selectedId > 0) {
    conn.send({ cmd: 'mutate_entity', id: renderer.selectedId, intensity: 1.5 });
    showToast(`Mutated Creature #${renderer.selectedId}`);
  }
});

document.getElementById('btn-insp-kill').addEventListener('click', () => {
  if (renderer.selectedId > 0) {
    conn.send({ cmd: 'kill_entity', id: renderer.selectedId });
    selectedDeceased = true;
    selectedFallbackPos = null;
    updateFollowUi();
  }
});

document.getElementById('btn-insp-export').addEventListener('click', () => {
  if (renderer.selectedId > 0) {
    window.location.href = `/api/genome/export?id=${renderer.selectedId}`;
  }
});

// Save / Load .ccworld & Import .ccgenome
document.getElementById('btn-save-world').addEventListener('click', () => {
  window.location.href = '/api/world/download';
});

const fileLoadWorld = document.getElementById('file-load-world');
document.getElementById('btn-load-world').addEventListener('click', () => fileLoadWorld.click());
fileLoadWorld.addEventListener('change', async () => {
  const file = fileLoadWorld.files && fileLoadWorld.files[0];
  fileLoadWorld.value = '';
  if (!file) return;
  try {
    const buf = await file.arrayBuffer();
    const res = await fetch('/api/world/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: buf,
    });
    const j = await res.json();
    if (j.ok) showToast(`Loaded world (tick ${j.tick}, ${j.alive} alive)`);
    else showToast(`Load failed: ${j.error || 'invalid file'}`);
  } catch (e) {
    showToast(`Load error: ${e.message}`);
  }
});

const fileImportGenome = document.getElementById('file-import-genome');
document.getElementById('btn-import-genome').addEventListener('click', () => fileImportGenome.click());
fileImportGenome.addEventListener('change', async () => {
  const file = fileImportGenome.files && fileImportGenome.files[0];
  fileImportGenome.value = '';
  if (!file) return;
  importedGenomeBytes = await file.arrayBuffer();
  importedGenomeName = file.name;
  document.getElementById('imported-genome-status').textContent =
    `Loaded "${file.name}" (${importedGenomeBytes.byteLength} B). Use Spawn tool with "Imported .ccgenome" to place.`;
  document.getElementById('spawn-archetype').value = 'imported';
  document.querySelectorAll('.tool-btn').forEach((b) => b.classList.toggle('active', b.dataset.tool === 'spawn'));
  activeTool = 'spawn';
  renderer.activeTool = 'spawn';
  showToast(`Imported ${file.name} — click terrain to spawn!`);
});

// Climate Knobs
let climateTimer = null;
function sendClimateKnobs() {
  clearTimeout(climateTimer);
  climateTimer = setTimeout(() => {
    conn.send({
      cmd: 'set_climate',
      base_temperature: parseFloat(document.getElementById('k-temp').value),
      temp_season_amp: parseFloat(document.getElementById('k-season').value),
      temp_day_amp: parseFloat(document.getElementById('k-day').value),
      plant_growth_rate: parseFloat(document.getElementById('k-plant').value),
      current_strength: parseFloat(document.getElementById('k-flow').value),
      mutation_rate_scale: parseFloat(document.getElementById('k-mut').value),
      abiogenesis_floor: parseInt(document.getElementById('k-abio').value, 10),
      enable_ecology: document.getElementById('k-ecology').checked,
      enable_reproduction: document.getElementById('k-repro').checked,
      enable_social: document.getElementById('k-social').checked,
      enable_weather: document.getElementById('k-weather-enable') ? document.getElementById('k-weather-enable').checked : true,
      weather_mode: document.getElementById('k-weather-mode') ? document.getElementById('k-weather-mode').value : 'dynamic',
      weather_intensity: document.getElementById('k-weather-inten') ? parseFloat(document.getElementById('k-weather-inten').value) : 1.0,
    });
  }, 60);
}

const knobPairs = [
  ['k-temp', 'kv-temp', (v) => parseFloat(v).toFixed(1)],
  ['k-season', 'kv-season', (v) => parseFloat(v).toFixed(1)],
  ['k-day', 'kv-day', (v) => parseFloat(v).toFixed(1)],
  ['k-plant', 'kv-plant', (v) => parseFloat(v).toFixed(2)],
  ['k-flow', 'kv-flow', (v) => parseFloat(v).toFixed(0)],
  ['k-mut', 'kv-mut', (v) => parseFloat(v).toFixed(1)],
  ['k-abio', 'kv-abio', (v) => String(parseInt(v, 10))],
  ['k-weather-inten', 'kv-weather-inten', (v) => parseFloat(v).toFixed(1)],
];
for (const [id, vid, fmt] of knobPairs) {
  const el = document.getElementById(id);
  if (!el) continue;
  el.addEventListener('input', () => {
    document.getElementById(vid).textContent = fmt(el.value);
    sendClimateKnobs();
  });
}
document.getElementById('k-ecology').addEventListener('change', sendClimateKnobs);
document.getElementById('k-repro').addEventListener('change', sendClimateKnobs);
document.getElementById('k-social').addEventListener('change', sendClimateKnobs);
if (document.getElementById('k-weather-enable')) {
  document.getElementById('k-weather-enable').addEventListener('change', sendClimateKnobs);
}
if (document.getElementById('k-weather-mode')) {
  document.getElementById('k-weather-mode').addEventListener('change', sendClimateKnobs);
}

document.getElementById('btn-cull-50').addEventListener('click', () => {
  conn.send({ cmd: 'cull_fraction', fraction: 0.5 });
});

document.getElementById('btn-reset-world').addEventListener('click', () => {
  const rawSeed = parseInt(document.getElementById('nw-seed').value, 10);
  const rawEnt = parseInt(document.getElementById('nw-entities').value, 10);
  const rawSize = parseFloat(document.getElementById('nw-size').value);
  const rawGrid = parseInt(document.getElementById('nw-grid').value, 10);
  const preset = document.getElementById('nw-preset').value || 'continent';
  const biomeTarget = document.getElementById('nw-biome') ? (document.getElementById('nw-biome').value || 'diverse') : 'diverse';
  const origin = document.getElementById('nw-origin').value || 'multi';
  const weatherMode = document.getElementById('k-weather-mode') ? document.getElementById('k-weather-mode').value : 'dynamic';
  const enableWeather = document.getElementById('k-weather-enable') ? document.getElementById('k-weather-enable').checked : true;
  const weatherIntensity = document.getElementById('k-weather-inten') ? parseFloat(document.getElementById('k-weather-inten').value) : 1.0;
  conn.send({
    cmd: 'reset_world',
    seed: Number.isFinite(rawSeed) && rawSeed >= 0 ? rawSeed : 42,
    initial_entities: Number.isFinite(rawEnt) && rawEnt >= 0 ? rawEnt : 2000,
    world_size: Number.isFinite(rawSize) && rawSize >= 256 ? rawSize : 4096,
    grid_size: Number.isFinite(rawGrid) && rawGrid >= 16 ? rawGrid : 256,
    topology: document.getElementById('nw-topo').value || 'bounded',
    preset,
    biome_target: biomeTarget,
    origin,
    weather_mode: weatherMode,
    enable_weather: enableWeather,
    weather_intensity: Number.isFinite(weatherIntensity) ? weatherIntensity : 1.0,
  });
  showToast(`Generating ${preset.replace('_', ' ')} (${biomeTarget.replace('_', ' ')})...`);
});

// --- 3D Viewport Pointer / Orbit / Pan / Touch / Wheel Interaction ---

let pointerDown = false;
let dragMode = 'none'; // 'pan' | 'orbit' | 'tool' | 'pinch'
let dragMoved = false;
let downPt = { x: 0, y: 0 };
let lastPt = { x: 0, y: 0 };
let lastBrushSent = 0;
const activePointers = new Map();
let pinchStartDist = 0;
let pinchStartCamDist = 1200;
let pinchLastMid = { x: 0, y: 0 };

async function applyToolAt(sx, sy, wp, isInitialClick) {
  if (!state.world) return;

  if (activeTool === 'select') {
    if (isInitialClick) {
      const ray = renderer.screenToRay(sx, sy);
      const maxDist = Math.max(12, Math.min(80, renderer.camera.distance * 0.032));
      conn.send({
        cmd: 'pick_entity',
        ox: ray.origin[0],
        oy: ray.origin[1],
        oz: ray.origin[2],
        dx: ray.dir[0],
        dy: ray.dir[1],
        dz: ray.dir[2],
        max_dist: maxDist,
      });
    }
    return;
  }

  if (!wp) return;

  if (activeTool === 'spawn') {
    if (!isInitialClick) return;
    const sel = document.getElementById('spawn-archetype').value;
    if (sel === 'imported') {
      if (!importedGenomeBytes) {
        showToast('Import a .ccgenome file first (Climate & World tab).');
        return;
      }
      try {
        const res = await fetch(`/api/genome/import?x=${encodeURIComponent(wp.x)}&y=${encodeURIComponent(wp.y)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: importedGenomeBytes,
        });
        const j = await res.json();
        if (j.ok) {
          renderer.selectedId = j.id;
          selectedDeceased = false;
          selectedFallbackPos = { id: j.id, x: wp.x, y: wp.y, z: wp.z };
          updateFollowUi();
          conn.send({ cmd: 'select_entity', id: j.id });
          showToast(`Spawned ${importedGenomeName} as #${j.id}`);
        } else {
          showToast(`Spawn failed: ${j.error || 'blocked'}`);
        }
      } catch (e) {
        showToast(`Spawn error: ${e.message}`);
      }
    } else {
      conn.send({ cmd: 'spawn', archetype: parseInt(sel, 10) || 0, x: wp.x, y: wp.y });
    }
    return;
  }

  const now = performance.now();
  if (!isInitialClick && now - lastBrushSent < 45) return;
  lastBrushSent = now;
  const radius = parseFloat(brushRadInput.value) || 64;
  const strength = parseFloat(brushStrInput.value) || 1.0;

  if (activeTool === 'sculpt_raise' || activeTool === 'sculpt_lower') {
    conn.send({
      cmd: 'sculpt_terrain',
      mode: activeTool === 'sculpt_raise' ? 'raise' : 'lower',
      x: wp.x,
      y: wp.y,
      radius,
      strength,
    });
    return;
  }

  conn.send({
    cmd: 'brush',
    tool: activeTool,
    x: wp.x,
    y: wp.y,
    radius,
    strength,
  });
}

glCanvas.addEventListener('contextmenu', (ev) => ev.preventDefault());

glCanvas.addEventListener('pointerdown', (ev) => {
  glCanvas.setPointerCapture(ev.pointerId);
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  activePointers.set(ev.pointerId, { x: sx, y: sy });

  if (activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    pinchStartDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    pinchStartCamDist = renderer.camera.distance;
    pinchLastMid = { x: 0.5 * (pts[0].x + pts[1].x), y: 0.5 * (pts[0].y + pts[1].y) };
    dragMode = 'pinch';
    dragMoved = true;
    pointerDown = true;
    return;
  }

  pointerDown = true;
  dragMoved = false;
  downPt = { x: sx, y: sy };
  lastPt = { x: sx, y: sy };

  const isOrbitBtn = ev.button === 2 || ev.button === 1 || ev.altKey || ev.shiftKey;
  if (isOrbitBtn || activeTool === 'orbit') {
    dragMode = 'orbit';
  } else if (activeTool === 'pan' || activeTool === 'select') {
    dragMode = 'pan';
  } else {
    dragMode = 'tool';
  }

  const wp = renderer.pickWorld(sx, sy);
  renderer.cursorWorld = wp;
  if (dragMode === 'tool') {
    applyToolAt(sx, sy, wp, true);
  }
});

glCanvas.addEventListener('pointermove', (ev) => {
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  const wp = renderer.pickWorld(sx, sy);
  renderer.cursorWorld = wp;

  if (activePointers.has(ev.pointerId)) {
    activePointers.set(ev.pointerId, { x: sx, y: sy });
  }

  if (!pointerDown) return;

  if (activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    const mid = { x: 0.5 * (pts[0].x + pts[1].x), y: 0.5 * (pts[0].y + pts[1].y) };
    if (pinchStartDist > 10 && dist > 10) {
      renderer.camera.distance = Math.max(
        32,
        Math.min(renderer.maxCamDist(state.world), pinchStartCamDist * (pinchStartDist / dist))
      );
    }
    const mdx = mid.x - pinchLastMid.x;
    const mdy = mid.y - pinchLastMid.y;
    if (isActivelyFollowing()) {
      renderer.orbitDelta(mdx, mdy);
    } else {
      renderer.panScreenDelta(mdx, mdy, state.world);
    }
    pinchLastMid = mid;
    return;
  }

  const dx = sx - lastPt.x;
  const dy = sy - lastPt.y;
  if (Math.hypot(sx - downPt.x, sy - downPt.y) > 5) dragMoved = true;

  if (dragMode === 'orbit') {
    renderer.orbitDelta(dx, dy);
  } else if (dragMode === 'pan') {
    if (isActivelyFollowing()) {
      renderer.orbitDelta(dx, dy);
    } else {
      renderer.panScreenDelta(dx, dy, state.world);
    }
  } else if (dragMode === 'tool') {
    applyToolAt(sx, sy, wp, false);
  }
  lastPt = { x: sx, y: sy };
});

function onPointerEnd(ev) {
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  activePointers.delete(ev.pointerId);

  if (ev.type === 'pointerup' && pointerDown && activeTool === 'select' && dragMode === 'pan' && !dragMoved && ev.button === 0 && activePointers.size === 0) {
    const wp = renderer.pickWorld(sx, sy);
    applyToolAt(sx, sy, wp, true);
  }
  if (activePointers.size === 1) {
    const remaining = activePointers.values().next().value;
    if (remaining) {
      lastPt = { x: remaining.x, y: remaining.y };
      downPt = { x: remaining.x, y: remaining.y };
    }
  } else if (activePointers.size === 0) {
    pointerDown = false;
    dragMode = 'none';
  }
}

glCanvas.addEventListener('pointerup', onPointerEnd);
glCanvas.addEventListener('pointercancel', onPointerEnd);
glCanvas.addEventListener('pointerleave', () => {
  if (!pointerDown) renderer.cursorWorld = null;
});

glCanvas.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  if (ev.deltaY === 0) return;
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  const wp = isActivelyFollowing() ? null : renderer.pickWorld(sx, sy);
  const factor = ev.deltaY < 0 ? 0.87 : 1.15;
  renderer.zoomBy(factor, wp, state.world);
}, { passive: false });

// Keyboard Shortcuts & Smooth 3D WASD / Q/E Snap-or-Orbit Navigation
window.addEventListener('keydown', (ev) => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.target.tagName === 'TEXTAREA')) {
    return;
  }
  if (ev.code === 'KeyQ' && !ev.repeat) {
    qHoldStartMs = performance.now();
  } else if (ev.code === 'KeyE' && !ev.repeat) {
    eHoldStartMs = performance.now();
  }
  keysHeld.add(ev.code);

  if (ev.code === 'Space') {
    ev.preventDefault();
    conn.send({ cmd: 'set_pause', paused: !state.frameMeta.paused });
  } else if (ev.key === '.') {
    conn.send({ cmd: 'step', count: 1 });
  } else if (ev.key === 'c' || ev.key === 'C') {
    setFollowMode(!followMode, { announce: true });
  } else if (ev.key === 'f' || ev.key === 'F') {
    setFollowMode(false);
    renderer.setProjectionMode('ortho');
    updateProjectionButton();
    renderer.fitWorld(state.world);
    sendCameraView(true);
  } else if (ev.key === 'v' || ev.key === 'V') {
    renderer.setTopDown(state.world);
    sendCameraView(true);
  } else if (ev.key === 'p' || ev.key === 'P') {
    const next = renderer.toggleProjection();
    updateProjectionButton();
    sendCameraView(true);
    showToast(next === 'ortho' ? 'Orthographic Isometric Camera' : 'Perspective Chase Camera');
  } else if (ev.key === 'Escape') {
    setFollowMode(false);
    renderer.selectedId = 0;
    renderer.inspectorData = null;
    selectedFallbackPos = null;
    selectedDeceased = false;
    inspector.clear();
    conn.send({ cmd: 'select_entity', id: 0 });
  }
});

window.addEventListener('keyup', (ev) => {
  const now = performance.now();
  if (ev.code === 'KeyQ' && qHoldStartMs > 0) {
    if (now - qHoldStartMs <= QE_HOLD_THRESHOLD_MS) {
      renderer.rotateSnap(-1);
      sendCameraView(true);
    }
    qHoldStartMs = 0;
  } else if (ev.code === 'KeyE' && eHoldStartMs > 0) {
    if (now - eHoldStartMs <= QE_HOLD_THRESHOLD_MS) {
      renderer.rotateSnap(1);
      sendCameraView(true);
    }
    eHoldStartMs = 0;
  }
  keysHeld.delete(ev.code);
});

window.addEventListener('blur', () => {
  keysHeld.clear();
  qHoldStartMs = 0;
  eHoldStartMs = 0;
});

// --- Main 60 FPS Render Loop ---
const hudFpsEl = document.getElementById('hud-fps');
let lastFpsDomUpdate = 0;
let lastFrameTime = performance.now();
let lastViewSendMs = 0;
let lastSentX = -1e9;
let lastSentY = -1e9;
let lastSentDist = -1e9;
let lastSentYaw = -1e9;
let lastSentPitch = -1e9;
let lastSentProj = '';
let lastSentPxPerU = -1e9;
let lastSentVminX = -1e9;
let lastSentVminY = -1e9;
let lastSentVmaxX = -1e9;
let lastSentVmaxY = -1e9;
const followPos = [0, 0, 0, 0, 0, 0, 0];

function sendCameraView(force = false, nowMs = performance.now()) {
  if (!state.world) return;
  if (!force && nowMs - lastViewSendMs < 100) return;

  const cam = renderer.camera;
  const bounds = renderer.getViewBounds(state.world);
  const moved =
    force ||
    lastSentProj !== renderer.projectionMode ||
    Math.hypot(cam.targetX - lastSentX, cam.targetY - lastSentY) > Math.max(20, cam.distance * 0.03) ||
    Math.abs(cam.distance - lastSentDist) > Math.max(20, lastSentDist * 0.04) ||
    Math.abs(cam.yaw - lastSentYaw) > 0.02 ||
    Math.abs(cam.pitch - lastSentPitch) > 0.02 ||
    Math.abs(bounds.px_per_u - lastSentPxPerU) > Math.max(0.01, lastSentPxPerU * 0.04) ||
    Math.abs(bounds.vmin_x - lastSentVminX) > 25 ||
    Math.abs(bounds.vmin_y - lastSentVminY) > 25 ||
    Math.abs(bounds.vmax_x - lastSentVmaxX) > 25 ||
    Math.abs(bounds.vmax_y - lastSentVmaxY) > 25;

  if (!moved) return;

  const aoi = Math.max(2600, Math.min(7500, cam.distance * 2.25));
  if (conn.send({
    cmd: 'set_view',
    x: Math.round(cam.targetX * 10) / 10,
    y: Math.round(cam.targetY * 10) / 10,
    z: Math.round(cam.targetZ * 10) / 10,
    dist: Math.round(cam.distance * 10) / 10,
    aoi: Math.round(aoi),
    px_per_u: Math.round(bounds.px_per_u * 10000) / 10000,
    vmin_x: Math.round(bounds.vmin_x * 10) / 10,
    vmin_y: Math.round(bounds.vmin_y * 10) / 10,
    vmax_x: Math.round(bounds.vmax_x * 10) / 10,
    vmax_y: Math.round(bounds.vmax_y * 10) / 10,
  })) {
    lastViewSendMs = nowMs;
    lastSentX = cam.targetX;
    lastSentY = cam.targetY;
    lastSentDist = cam.distance;
    lastSentYaw = cam.yaw;
    lastSentPitch = cam.pitch;
    lastSentProj = renderer.projectionMode;
    lastSentPxPerU = bounds.px_per_u;
    lastSentVminX = bounds.vmin_x;
    lastSentVminY = bounds.vmin_y;
    lastSentVmaxX = bounds.vmax_x;
    lastSentVmaxY = bounds.vmax_y;
  }
}

function syncWasmInteractiveState() {
  if (!wasmCore.ready) return;

  const showBrush = Boolean(
    renderer.cursorWorld &&
    activeTool !== 'select' &&
    activeTool !== 'pan' &&
    activeTool !== 'orbit'
  );
  if (showBrush) {
    const br = activeTool === 'spawn' ? 12 : renderer.brushRadius;
    const col = activeTool === 'cull'
      ? BRUSH_COL_CULL
      : activeTool === 'sculpt_raise'
        ? BRUSH_COL_RAISE
        : activeTool === 'sculpt_lower'
          ? BRUSH_COL_LOWER
          : BRUSH_COL_DEFAULT;
    wasmCore.setBrushState(1, renderer.cursorWorld.x, renderer.cursorWorld.y, br, col);
  } else {
    wasmCore.setBrushState(0, 0, 0, 64, BRUSH_COL_DEFAULT);
  }

  const insp = renderer.inspectorData;
  if (renderer.selectedId > 0 && insp && insp.found && insp.id === renderer.selectedId && insp.vision) {
    const vis = insp.vision;
    const hitDist = (vis.target_class > 0 && vis.distance !== undefined) ? vis.distance : 1.0;
    wasmCore.setVisionState(
      1,
      vis.max_range || 96,
      vis.half_fov || 0.85,
      hitDist,
      vis.rel_angle || 0,
      vis.rel_pitch || 0
    );
  } else {
    wasmCore.setVisionState(0, 96, 0.85, 1.0, 0, 0);
  }
}

function frameLoop(now) {
  const dtSec = Math.min(0.05, Math.max(0.001, (now - lastFrameTime) * 0.001));
  lastFrameTime = now;

  // Smooth keyboard 3D camera navigation
  let panX = 0, panY = 0;
  if (keysHeld.has('KeyA') || keysHeld.has('ArrowLeft')) panX += 1;
  if (keysHeld.has('KeyD') || keysHeld.has('ArrowRight')) panX -= 1;
  if (keysHeld.has('KeyW') || keysHeld.has('ArrowUp')) panY += 1;
  if (keysHeld.has('KeyS') || keysHeld.has('ArrowDown')) panY -= 1;
  if (panX !== 0 || panY !== 0) {
    if (isActivelyFollowing()) setFollowMode(false);
    const spd = 420 * dtSec;
    renderer.panScreenDelta(panX * spd, panY * spd, state.world);
  }
  if (keysHeld.has('KeyQ') && qHoldStartMs > 0 && (now - qHoldStartMs) > QE_HOLD_THRESHOLD_MS) {
    renderer.orbitDelta(-240 * dtSec, 0);
  }
  if (keysHeld.has('KeyE') && eHoldStartMs > 0 && (now - eHoldStartMs) > QE_HOLD_THRESHOLD_MS) {
    renderer.orbitDelta(240 * dtSec, 0);
  }
  if (keysHeld.has('KeyR')) renderer.orbitDelta(0, 180 * dtSec);
  if (keysHeld.has('KeyT')) renderer.orbitDelta(0, -180 * dtSec);

  const interpNow = performance.now();
  if (isActivelyFollowing()) {
    const pose = wasmCore.getEntityPose(renderer.selectedId, interpNow, followPos);
    let tx;
    let ty;
    let tz;
    if (pose) {
      tx = pose[0];
      ty = pose[1];
      tz = pose[2];
    } else if (selectedFallbackPos && selectedFallbackPos.id === renderer.selectedId) {
      tx = selectedFallbackPos.x;
      ty = selectedFallbackPos.y;
      tz = selectedFallbackPos.z;
    }
    if (tx !== undefined) {
      const s = 1.0 - Math.exp(-dtSec * 12.0);
      const w = state.world;
      if (w && w.topology === 0 && Math.abs(tx - renderer.camera.targetX) > w.worldWidth * 0.5) {
        renderer.camera.targetX = tx;
      } else {
        renderer.camera.targetX = lerp(renderer.camera.targetX, tx, s);
      }
      if (w && w.topology === 0 && Math.abs(ty - renderer.camera.targetY) > w.worldHeight * 0.5) {
        renderer.camera.targetY = ty;
      } else {
        renderer.camera.targetY = lerp(renderer.camera.targetY, ty, s);
      }
      renderer.camera.targetZ = lerp(renderer.camera.targetZ, tz, s);
    }
  }

  syncWasmInteractiveState();
  renderer.render(state, interpNow);
  sendCameraView(false, now);

  if (now - lastFpsDomUpdate >= 300) {
    lastFpsDomUpdate = now;
    if (hudFpsEl) {
      hudFpsEl.textContent = renderer.fps > 0 ? String(Math.round(renderer.fps)) : '--';
    }
  }

  requestAnimationFrame(frameLoop);
}

async function boot() {
  try {
    await wasmCore.init(262144);
  } catch (err) {
    showToast(`WASM core init failed: ${err && err.message ? err.message : String(err)}`);
    throw err;
  }
  conn.connect();
  requestAnimationFrame(frameLoop);
}

boot();
