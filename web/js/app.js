// Main application controller for Critter Commons 3D WebGL2 Frontend.
import { EcologyCharts } from './charts.js';
import { CreatureInspector } from './inspector.js';
import { lerp } from './math3d.js';
import { FIELD_LAYER, MAP_PRESETS, START_ORIGINS, SimConnection, WorldClientState } from './protocol.js';
import { WorldRenderer } from './renderer.js';

const state = new WorldClientState();
const glCanvas = document.getElementById('gl-canvas');
const hudCanvas = document.getElementById('hud-canvas');
const renderer = new WorldRenderer(glCanvas, hudCanvas);
const inspector = new CreatureInspector((entityId) => {
  conn.send({ cmd: 'locate_entity', id: entityId });
});

let followEntityId = 0;
let activeTool = 'select';
let importedGenomeBytes = null;
let importedGenomeName = '';
let toastTimer = null;
const keysHeld = new Set();

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 2600);
}

function setFollow(entityId) {
  followEntityId = entityId;
  const pill = document.getElementById('follow-pill');
  const btn = document.getElementById('btn-follow');
  if (followEntityId > 0) {
    document.getElementById('follow-id').textContent = String(followEntityId);
    pill.classList.remove('hidden');
    btn.textContent = 'Unfollow';
    // Bring camera to an engaging close 3D chase/orbit distance if far away
    if (renderer.camera.distance > 320) {
      renderer.camera.distance = 185;
      renderer.camera.pitch = Math.min(renderer.camera.pitch, 0.55);
    }
  } else {
    pill.classList.add('hidden');
    btn.textContent = 'Follow';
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
  document.getElementById('k-ecology').checked = w.enableEcology;
  document.getElementById('k-repro').checked = w.enableReproduction;
  const kSocial = document.getElementById('k-social');
  if (kSocial) kSocial.checked = w.enableSocial !== false;

  document.getElementById('nw-seed').value = String(w.seed);
  document.getElementById('nw-size').value = String(Math.round(w.worldWidth));
  document.getElementById('nw-grid').value = String(w.gridWidth);
  document.getElementById('nw-topo').value = w.topology === 1 ? 'bounded' : 'toroidal';

  const presetMeta = MAP_PRESETS[w.mapPreset] || MAP_PRESETS[0];
  const originMeta = START_ORIGINS[w.startOrigin] || START_ORIGINS[0];
  const selPreset = document.getElementById('nw-preset');
  if (selPreset) selPreset.value = presetMeta.key;
  const selOrigin = document.getElementById('nw-origin');
  if (selOrigin) selOrigin.value = originMeta.key;

  const badge = document.getElementById('topo-badge');
  if (badge) {
    badge.textContent = presetMeta.label.toUpperCase();
    badge.title = `${presetMeta.label} • ${originMeta.label} • ${w.topology === 1 ? 'Bounded' : 'Toroidal'}`;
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
  document.getElementById('hud-cycle').textContent = `${dayStr} • ${seasonStr} (${Math.round(meta.sunlight * 100)}%)`;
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
    const ev = state.decodeBinary(buf);
    if (!ev) return;
    if (ev.type === 'world_init') {
      syncClimateSlidersFromWorld(ev.world);
      renderer.fitWorld(ev.world);
      renderer.selectedId = 0;
      renderer.inspectorData = null;
      setFollow(0);
      inspector.clear();
      charts.reset();
      conn.send({ cmd: 'set_overlays', mask: computeOverlayMask() });
      sendCameraView(true);
    } else if (ev.type === 'frame_delta') {
      updateTopbarMeta(ev.meta);
      if (followEntityId > 0 && !state.entities.has(followEntityId)) {
        setFollow(0);
      }
    }
  },
  onJson(msg) {
    if (!msg || !msg.type) return;
    if (msg.type === 'inspector') {
      renderer.inspectorData = msg;
      if (msg.found && msg.id > 0) {
        renderer.selectedId = msg.id;
      } else if (!msg.found && msg.id === renderer.selectedId) {
        if (followEntityId === msg.id) setFollow(0);
      }
      inspector.update(msg);
    } else if (msg.type === 'picked') {
      if (msg.found) {
        renderer.selectedId = msg.id;
        switchTab('inspector');
      } else {
        renderer.selectedId = 0;
        renderer.inspectorData = null;
        setFollow(0);
        inspector.clear();
      }
    } else if (msg.type === 'located') {
      if (msg.found) {
        renderer.selectedId = msg.id;
        renderer.camera.targetX = msg.x;
        renderer.camera.targetY = msg.y;
        renderer.camera.targetZ = msg.z !== undefined ? msg.z : (state.world ? state.world.seaZ : 60);
        renderer.camera.distance = Math.min(renderer.camera.distance, 190);
        renderer.camera.pitch = Math.min(renderer.camera.pitch, 0.58);
        setFollow(msg.id);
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

document.getElementById('sel-quality').addEventListener('change', (ev) => {
  renderer.setQuality(ev.target.value);
  showToast(`Renderer quality: ${ev.target.value.toUpperCase()}`);
});

document.getElementById('btn-fit').addEventListener('click', () => {
  setFollow(0);
  renderer.fitWorld(state.world);
});

document.getElementById('btn-topdown').addEventListener('click', () => {
  renderer.setTopDown(state.world);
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
  if (followEntityId > 0) setFollow(0);
  else if (renderer.selectedId > 0) setFollow(renderer.selectedId);
});
document.getElementById('btn-unfollow').addEventListener('click', () => setFollow(0));

document.getElementById('btn-insp-mutate').addEventListener('click', () => {
  if (renderer.selectedId > 0) {
    conn.send({ cmd: 'mutate_entity', id: renderer.selectedId, intensity: 1.5 });
    showToast(`Mutated Creature #${renderer.selectedId}`);
  }
});

document.getElementById('btn-insp-kill').addEventListener('click', () => {
  if (renderer.selectedId > 0) {
    conn.send({ cmd: 'kill_entity', id: renderer.selectedId });
    setFollow(0);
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
];
for (const [id, vid, fmt] of knobPairs) {
  const el = document.getElementById(id);
  el.addEventListener('input', () => {
    document.getElementById(vid).textContent = fmt(el.value);
    sendClimateKnobs();
  });
}
document.getElementById('k-ecology').addEventListener('change', sendClimateKnobs);
document.getElementById('k-repro').addEventListener('change', sendClimateKnobs);
document.getElementById('k-social').addEventListener('change', sendClimateKnobs);

document.getElementById('btn-cull-50').addEventListener('click', () => {
  conn.send({ cmd: 'cull_fraction', fraction: 0.5 });
});

document.getElementById('btn-reset-world').addEventListener('click', () => {
  const rawSeed = parseInt(document.getElementById('nw-seed').value, 10);
  const rawEnt = parseInt(document.getElementById('nw-entities').value, 10);
  const rawSize = parseFloat(document.getElementById('nw-size').value);
  const rawGrid = parseInt(document.getElementById('nw-grid').value, 10);
  const preset = document.getElementById('nw-preset').value || 'archipelago';
  const origin = document.getElementById('nw-origin').value || 'multi';
  conn.send({
    cmd: 'reset_world',
    seed: Number.isFinite(rawSeed) && rawSeed >= 0 ? rawSeed : 42,
    initial_entities: Number.isFinite(rawEnt) && rawEnt >= 0 ? rawEnt : 800,
    world_size: Number.isFinite(rawSize) && rawSize >= 256 ? rawSize : 2048,
    grid_size: Number.isFinite(rawGrid) && rawGrid >= 16 ? rawGrid : 128,
    topology: document.getElementById('nw-topo').value || 'bounded',
    preset,
    origin,
  });
  showToast(`Generating ${preset.replace('_', ' ')} (${origin})...`);
});

// --- 3D Viewport Pointer / Orbit / Pan / Touch / Wheel Interaction ---

let pointerDown = false;
let dragMode = 'none'; // 'pan' | 'orbit' | 'tool'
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
      // Exact 3D ray picking against all articulated creatures!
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

  const wp = renderer.screenToWorld(sx, sy, state);
  renderer.cursorWorld = wp;
  if (dragMode === 'tool') {
    applyToolAt(sx, sy, wp, true);
  }
});

glCanvas.addEventListener('pointermove', (ev) => {
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  const wp = renderer.screenToWorld(sx, sy, state);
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
    if (followEntityId > 0) {
      renderer.orbitDelta(mdx, mdy);
    } else {
      renderer.panScreenDelta(mdx, mdy, state.world, state.fields);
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
    if (followEntityId > 0) {
      // Orbit smoothly around followed creature when dragging!
      renderer.orbitDelta(dx, dy);
    } else {
      renderer.panScreenDelta(dx, dy, state.world, state.fields);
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
    const wp = renderer.screenToWorld(sx, sy, state);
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
  const wp = followEntityId > 0 ? null : renderer.screenToWorld(sx, sy, state);
  const factor = ev.deltaY < 0 ? 0.87 : 1.15;
  renderer.zoomBy(factor, wp, state.world);
}, { passive: false });

// Keyboard Shortcuts & Smooth 3D WASD/QE Camera Flight
window.addEventListener('keydown', (ev) => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.target.tagName === 'TEXTAREA')) {
    return;
  }
  keysHeld.add(ev.code);
  if (ev.code === 'Space') {
    ev.preventDefault();
    conn.send({ cmd: 'set_pause', paused: !state.frameMeta.paused });
  } else if (ev.key === '.') {
    conn.send({ cmd: 'step', count: 1 });
  } else if (ev.key === 'f' || ev.key === 'F') {
    setFollow(0);
    renderer.fitWorld(state.world);
  } else if (ev.key === 'v' || ev.key === 'V') {
    renderer.setTopDown(state.world);
  } else if (ev.key === 'Escape') {
    setFollow(0);
    renderer.selectedId = 0;
    renderer.inspectorData = null;
    inspector.clear();
    conn.send({ cmd: 'select_entity', id: 0 });
  }
});

window.addEventListener('keyup', (ev) => {
  keysHeld.delete(ev.code);
});

window.addEventListener('blur', () => {
  keysHeld.clear();
});

// --- Main 60 FPS Render Loop ---
const hudFpsEl = document.getElementById('hud-fps');
let lastFpsDomUpdate = 0;
let lastFrameTime = performance.now();
let lastViewSendMs = 0;
let lastSentX = -1e9, lastSentY = -1e9, lastSentDist = -1e9;
const followPos = [0, 0, 0];

function sendCameraView(force = false, nowMs = performance.now()) {
  if (!state.world) return;
  if (!force && nowMs - lastViewSendMs < 100) return;
  const cam = renderer.camera;
  const moved =
    force ||
    Math.hypot(cam.targetX - lastSentX, cam.targetY - lastSentY) > Math.max(40, cam.distance * 0.04) ||
    Math.abs(cam.distance - lastSentDist) > Math.max(30, lastSentDist * 0.05);
  if (!moved) return;
  const aoi = Math.max(2600, Math.min(7500, cam.distance * 2.25));
  if (conn.send({
    cmd: 'set_view',
    x: Math.round(cam.targetX * 10) / 10,
    y: Math.round(cam.targetY * 10) / 10,
    z: Math.round(cam.targetZ * 10) / 10,
    dist: Math.round(cam.distance * 10) / 10,
    aoi: Math.round(aoi),
  })) {
    lastViewSendMs = nowMs;
    lastSentX = cam.targetX;
    lastSentY = cam.targetY;
    lastSentDist = cam.distance;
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
    setFollow(0);
    const spd = 420 * dtSec;
    renderer.panScreenDelta(panX * spd, panY * spd, state.world, state.fields);
  }
  if (keysHeld.has('KeyQ')) renderer.orbitDelta(-240 * dtSec, 0);
  if (keysHeld.has('KeyE')) renderer.orbitDelta(240 * dtSec, 0);
  if (keysHeld.has('KeyR')) renderer.orbitDelta(0, 180 * dtSec);
  if (keysHeld.has('KeyT')) renderer.orbitDelta(0, -180 * dtSec);

  // Smooth 3D Chase / Orbit Follow-Cam (tracks 60 FPS interpolated entity pose)
  const interpNow = performance.now();
  if (followEntityId > 0) {
    const ent = state.entities.get(followEntityId);
    if (ent) {
      renderer.getInterpolatedEntityPos(ent, state, interpNow, followPos);
      const s = 1.0 - Math.exp(-dtSec * 12.0);
      renderer.camera.targetX = lerp(renderer.camera.targetX, followPos[0], s);
      renderer.camera.targetY = lerp(renderer.camera.targetY, followPos[1], s);
      renderer.camera.targetZ = lerp(renderer.camera.targetZ, followPos[2], s);
    }
  }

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

conn.connect();
requestAnimationFrame(frameLoop);
