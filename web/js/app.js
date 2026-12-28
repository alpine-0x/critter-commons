// Main application controller for Critter Commons WebGL2 Frontend.
import { EcologyCharts } from './charts.js';
import { CreatureInspector } from './inspector.js';
import { FIELD_LAYER, SimConnection, WorldClientState } from './protocol.js';
import { WorldRenderer } from './renderer.js';

const state = new WorldClientState();
const glCanvas = document.getElementById('gl-canvas');
const hudCanvas = document.getElementById('hud-canvas');
const renderer = new WorldRenderer(glCanvas, hudCanvas);
const inspector = new CreatureInspector();

let followEntityId = 0;
let activeTool = 'select';
let importedGenomeBytes = null;
let importedGenomeName = '';
let toastTimer = null;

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
  document.getElementById('nw-seed').value = String(w.seed);
  document.getElementById('nw-size').value = String(Math.round(w.worldWidth));
  document.getElementById('nw-grid').value = String(w.gridWidth);
  document.getElementById('nw-topo').value = w.topology === 1 ? 'bounded' : 'toroidal';
  document.getElementById('topo-badge').textContent = w.topology === 1 ? 'BOUNDED' : 'TOROIDAL';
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
        renderer.camera.x = msg.x;
        renderer.camera.y = msg.y;
        wrapCameraToroidal();
        renderer.camera.zoom = Math.max(renderer.camera.zoom, 1.4);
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

document.getElementById('btn-fit').addEventListener('click', () => {
  setFollow(0);
  renderer.fitWorld(state.world);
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
brushRadInput.addEventListener('input', () => {
  renderer.brushRadius = parseFloat(brushRadInput.value) || 56;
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
  // Switch to Spawn tool for convenience
  document.querySelectorAll('.tool-btn').forEach((b) => b.classList.toggle('active', b.dataset.tool === 'spawn'));
  activeTool = 'spawn';
  renderer.activeTool = 'spawn';
  showToast(`Imported ${file.name} — click map to spawn!`);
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

document.getElementById('btn-cull-50').addEventListener('click', () => {
  conn.send({ cmd: 'cull_fraction', fraction: 0.5 });
});

document.getElementById('btn-reset-world').addEventListener('click', () => {
  const rawSeed = parseInt(document.getElementById('nw-seed').value, 10);
  const rawEnt = parseInt(document.getElementById('nw-entities').value, 10);
  const rawSize = parseFloat(document.getElementById('nw-size').value);
  const rawGrid = parseInt(document.getElementById('nw-grid').value, 10);
  conn.send({
    cmd: 'reset_world',
    seed: Number.isFinite(rawSeed) && rawSeed >= 0 ? rawSeed : 42,
    initial_entities: Number.isFinite(rawEnt) && rawEnt >= 0 ? rawEnt : 1500,
    world_size: Number.isFinite(rawSize) && rawSize >= 256 ? rawSize : 2048,
    grid_size: Number.isFinite(rawGrid) && rawGrid >= 16 ? rawGrid : 128,
    topology: document.getElementById('nw-topo').value || 'toroidal',
  });
  showToast('Generated new world.');
});

// --- Viewport Pointer / Touch / Wheel Interaction ---

let pointerDown = false;
let isPanning = false;
let dragMoved = false;
let downPt = { x: 0, y: 0 };
let lastPt = { x: 0, y: 0 };
let lastBrushSent = 0;
const activePointers = new Map();
let pinchStartDist = 0;
let pinchStartZoom = 1;
let pinchLastMid = { x: 0, y: 0 };

async function applyToolAt(wx, wy, isInitialClick) {
  if (!state.world) return;
  if (activeTool === 'select') {
    if (isInitialClick) {
      const maxDist = Math.max(18, 26 / Math.max(renderer.camera.zoom, 0.1));
      conn.send({ cmd: 'pick_entity', x: wx, y: wy, max_dist: maxDist });
    }
    return;
  }
  if (activeTool === 'spawn') {
    if (!isInitialClick) return;
    const sel = document.getElementById('spawn-archetype').value;
    if (sel === 'imported') {
      if (!importedGenomeBytes) {
        showToast('Import a .ccgenome file first (Climate & World tab).');
        return;
      }
      try {
        const res = await fetch(`/api/genome/import?x=${encodeURIComponent(wx)}&y=${encodeURIComponent(wy)}`, {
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
      conn.send({ cmd: 'spawn', archetype: parseInt(sel, 10) || 0, x: wx, y: wy });
    }
    return;
  }

  const now = performance.now();
  if (!isInitialClick && now - lastBrushSent < 45) return;
  lastBrushSent = now;
  conn.send({
    cmd: 'brush',
    tool: activeTool,
    x: wx,
    y: wy,
    radius: parseFloat(brushRadInput.value) || 56,
    strength: parseFloat(brushStrInput.value) || 1.0,
  });
}

function wrapCameraToroidal() {
  if (state.world && state.world.topology === 0) {
    const ww = state.world.worldWidth;
    const wh = state.world.worldHeight;
    if (ww > 0 && wh > 0) {
      renderer.camera.x = ((renderer.camera.x % ww) + ww) % ww;
      renderer.camera.y = ((renderer.camera.y % wh) + wh) % wh;
    }
  }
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
    pinchStartZoom = renderer.camera.zoom;
    pinchLastMid = { x: 0.5 * (pts[0].x + pts[1].x), y: 0.5 * (pts[0].y + pts[1].y) };
    isPanning = true;
    dragMoved = true;
    pointerDown = true;
    return;
  }

  pointerDown = true;
  dragMoved = false;
  downPt = { x: sx, y: sy };
  lastPt = { x: sx, y: sy };
  const rightOrMid = ev.button === 1 || ev.button === 2 || ev.shiftKey;
  isPanning = rightOrMid || activeTool === 'pan' || activeTool === 'select';

  const wp = renderer.screenToWorld(sx, sy);
  renderer.cursorWorld = wp;
  if (!isPanning) {
    applyToolAt(wp.x, wp.y, true);
  }
});

glCanvas.addEventListener('pointermove', (ev) => {
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  const wp = renderer.screenToWorld(sx, sy);
  renderer.cursorWorld = wp;

  if (activePointers.has(ev.pointerId)) {
    activePointers.set(ev.pointerId, { x: sx, y: sy });
  }

  if (!pointerDown) return;

  if (activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    const mid = { x: 0.5 * (pts[0].x + pts[1].x), y: 0.5 * (pts[0].y + pts[1].y) };
    setFollow(0);
    const before = renderer.screenToWorld(pinchLastMid.x, pinchLastMid.y);
    if (pinchStartDist > 10) {
      renderer.camera.zoom = Math.max(0.08, Math.min(20.0, pinchStartZoom * (dist / pinchStartDist)));
    }
    const after = renderer.screenToWorld(mid.x, mid.y);
    renderer.camera.x += before.x - after.x;
    renderer.camera.y += before.y - after.y;
    wrapCameraToroidal();
    renderer.cursorWorld = renderer.screenToWorld(sx, sy);
    pinchLastMid = mid;
    return;
  }

  const dx = sx - lastPt.x;
  const dy = sy - lastPt.y;
  if (Math.hypot(sx - downPt.x, sy - downPt.y) > 5) dragMoved = true;

  if (isPanning) {
    setFollow(0);
    renderer.camera.x -= dx / renderer.camera.zoom;
    renderer.camera.y -= dy / renderer.camera.zoom;
    wrapCameraToroidal();
    renderer.cursorWorld = renderer.screenToWorld(sx, sy);
  } else {
    applyToolAt(wp.x, wp.y, false);
  }
  lastPt = { x: sx, y: sy };
});

function onPointerEnd(ev) {
  const rect = glCanvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left;
  const sy = ev.clientY - rect.top;
  activePointers.delete(ev.pointerId);

  if (pointerDown && activeTool === 'select' && !dragMoved && ev.button === 0 && activePointers.size === 0) {
    const wp = renderer.screenToWorld(sx, sy);
    applyToolAt(wp.x, wp.y, true);
  }
  if (activePointers.size === 1) {
    const remaining = activePointers.values().next().value;
    if (remaining) {
      lastPt = { x: remaining.x, y: remaining.y };
      downPt = { x: remaining.x, y: remaining.y };
    }
  } else if (activePointers.size === 0) {
    pointerDown = false;
    isPanning = false;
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
  const before = renderer.screenToWorld(sx, sy);
  const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
  renderer.camera.zoom = Math.max(0.08, Math.min(20.0, renderer.camera.zoom * factor));
  const after = renderer.screenToWorld(sx, sy);
  renderer.camera.x += before.x - after.x;
  renderer.camera.y += before.y - after.y;
  wrapCameraToroidal();
  renderer.cursorWorld = renderer.screenToWorld(sx, sy);
}, { passive: false });

// Keyboard Shortcuts
window.addEventListener('keydown', (ev) => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.target.tagName === 'TEXTAREA')) {
    return;
  }
  if (ev.code === 'Space') {
    ev.preventDefault();
    conn.send({ cmd: 'set_pause', paused: !state.frameMeta.paused });
  } else if (ev.key === '.') {
    conn.send({ cmd: 'step', count: 1 });
  } else if (ev.key === 'f' || ev.key === 'F') {
    setFollow(0);
    renderer.fitWorld(state.world);
  } else if (ev.key === 'Escape') {
    setFollow(0);
    renderer.selectedId = 0;
    renderer.inspectorData = null;
    inspector.clear();
    conn.send({ cmd: 'select_entity', id: 0 });
  }
});

// --- Main Render Loop ---
function frameLoop() {
  if (followEntityId > 0) {
    const ent = state.entities.get(followEntityId);
    if (ent) {
      renderer.camera.x = ent.x;
      renderer.camera.y = ent.y;
    }
  }
  renderer.render(state);
  requestAnimationFrame(frameLoop);
}

conn.connect();
requestAnimationFrame(frameLoop);
