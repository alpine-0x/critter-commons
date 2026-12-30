import test, { afterEach, beforeEach } from 'node:test';
import assert from 'node:assert/strict';

import { EcologyCharts } from '../../web/js/charts.js';
import {
  BRAIN_HIDDEN_COUNT,
  BRAIN_INPUT_COUNT,
  BRAIN_OUTPUT_COUNT,
  BRAIN_SENSOR_COUNT,
  BRAIN_TOTAL_NODES,
  CreatureInspector,
  ORGAN_TYPE_TO_ATLAS,
  distPointToPolyline2D,
  distPointToSeg2D,
  hexToRgb,
} from '../../web/js/inspector.js';
import { CELL_NAMES } from '../../web/js/protocol.js';
import { WorldRenderer } from '../../web/js/renderer.js';
import { WASM_OVERLAY } from '../../web/js/wasm_bridge.js';

function createMockCtx2D() {
  const ops = [];
  return {
    ops,
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineJoin: 'miter',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    imageSmoothingEnabled: true,
    setTransform() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    fillRect(x, y, w, h) { ops.push({ op: 'fillRect', x, y, w, h, fill: this.fillStyle }); },
    strokeRect(x, y, w, h) { ops.push({ op: 'strokeRect', x, y, w, h }); },
    fill() { ops.push({ op: 'fill', fill: this.fillStyle }); },
    stroke() { ops.push({ op: 'stroke', stroke: this.strokeStyle, lw: this.lineWidth }); },
    setLineDash(d) { ops.push({ op: 'dash', d }); },
    fillText(txt, x, y) { ops.push({ op: 'text', txt, x, y }); },
  };
}

function createMockElement(id = '', tag = 'div') {
  const classes = new Set();
  const listeners = new Map();
  const ctx2d = tag === 'canvas' ? createMockCtx2D() : null;
  let _innerHTML = '';
  let _parsedLinks = [];
  let _parsedRows = [];
  const el = {
    id,
    tagName: tag.toUpperCase(),
    width: 320,
    height: 200,
    textContent: '',
    style: {},
    dataset: {},
    children: [],
    _ctx2d: ctx2d,
    classList: {
      add(...names) { names.forEach((n) => classes.add(n)); },
      remove(...names) { names.forEach((n) => classes.delete(n)); },
      toggle(name, force) {
        if (force === undefined) {
          if (classes.has(name)) { classes.delete(name); return false; }
          classes.add(name);
          return true;
        }
        if (force) classes.add(name);
        else classes.delete(name);
        return Boolean(force);
      },
      contains(name) { return classes.has(name); },
    },
    get innerHTML() { return _innerHTML; },
    set innerHTML(val) {
      _innerHTML = String(val);
      _parsedLinks = [..._innerHTML.matchAll(/data-eid="(\d+)"/g)].map((m) => {
        const btn = createMockElement('', 'button');
        btn.dataset.eid = m[1];
        return btn;
      });
      _parsedRows = [..._innerHTML.matchAll(/data-sid="(\d+)"/g)].map((m) => {
        const tr = createMockElement('', 'tr');
        tr.dataset.sid = m[1];
        return tr;
      });
    },
    appendChild(child) { this.children.push(child); return child; },
    getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; },
    getContext(kind) {
      if (kind === '2d') return ctx2d;
      if (kind === 'webgl2') return null;
      return null;
    },
    setPointerCapture() {},
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, ev = {}) {
      for (const fn of listeners.get(type) || []) fn(ev);
    },
    querySelectorAll(sel) {
      if (sel === '.entity-link') return _parsedLinks;
      if (sel === 'tr') return _parsedRows;
      return [];
    },
  };
  return el;
}

function installDomStub() {
  const byId = new Map();
  const canvasIds = new Set([
    'anatomy-canvas', 'brain-canvas',
    'chart-pop', 'chart-matter', 'chart-trophic', 'chart-traits',
    'chart-social', 'chart-cognition', 'chart-objects', 'chart-phylo',
  ]);
  const tabs = ['sensors', 'drives', 'hidden', 'outputs'].map((bank, idx) => {
    const t = createMockElement('', 'button');
    t.dataset.bank = bank;
    if (idx === 0) t.classList.add('active');
    return t;
  });

  const doc = {
    getElementById(id) {
      if (!byId.has(id)) {
        byId.set(id, createMockElement(id, canvasIds.has(id) ? 'canvas' : 'div'));
      }
      return byId.get(id);
    },
    querySelectorAll(sel) {
      if (sel === '.reg-tab') return tabs;
      return [];
    },
    createElement(tag) {
      return createMockElement('', tag);
    },
  };

  return { doc, byId, tabs };
}

const origDocument = globalThis.document;
let domStub = null;

beforeEach(() => {
  domStub = installDomStub();
  globalThis.document = domStub.doc;
});

afterEach(() => {
  globalThis.document = origDocument;
  domStub = null;
});

test('inspector pure helpers: ORGAN_TYPE_TO_ATLAS parity, hexToRgb, and 2D segment/polyline distances', () => {
  assert.equal(ORGAN_TYPE_TO_ATLAS.length, CELL_NAMES.length);
  for (let i = 0; i < ORGAN_TYPE_TO_ATLAS.length; ++i) {
    assert.ok(
      Number.isInteger(ORGAN_TYPE_TO_ATLAS[i]) && ORGAN_TYPE_TO_ATLAS[i] >= 0 && ORGAN_TYPE_TO_ATLAS[i] <= 10,
      `ORGAN_TYPE_TO_ATLAS[${i}] out of [0,10]: ${ORGAN_TYPE_TO_ATLAS[i]}`
    );
  }
  assert.equal(ORGAN_TYPE_TO_ATLAS[1], 6);  // Mouth -> MouthMandibles
  assert.equal(ORGAN_TYPE_TO_ATLAS[5], 1);  // Eye -> EyeGem
  assert.equal(ORGAN_TYPE_TO_ATLAS[12], 5); // Wing -> WingAirfoil
  assert.equal(ORGAN_TYPE_TO_ATLAS[17], 9); // Crest -> CrestFan

  assert.deepEqual(hexToRgb('#4cc9e8'), [0x4c, 0xc9, 0xe8]);
  assert.deepEqual(hexToRgb('00ff10'), [0x00, 0xff, 0x10]);
  assert.deepEqual(hexToRgb(null), [148, 163, 184]);
  assert.deepEqual(hexToRgb('not-hex'), [148, 163, 184]);

  // Segment distance: interior perpendicular, endpoint clamping, degenerate zero-length segment
  assert.ok(Math.abs(distPointToSeg2D(5, 3, 0, 0, 10, 0) - 3) < 1e-12);
  assert.ok(Math.abs(distPointToSeg2D(-3, 4, 0, 0, 10, 0) - 5) < 1e-12);
  assert.ok(Math.abs(distPointToSeg2D(13, 4, 0, 0, 10, 0) - 5) < 1e-12);
  assert.ok(Math.abs(distPointToSeg2D(4, 3, 1, -1, 1, -1) - 5) < 1e-12);

  // Polyline distance
  const poly = [[0, 0], [10, 0], [10, 10]];
  assert.ok(Math.abs(distPointToPolyline2D(8, 2, poly) - 2) < 1e-12);
  assert.ok(Math.abs(distPointToPolyline2D(14, 5, poly) - 4) < 1e-12);
  assert.equal(distPointToPolyline2D(0, 0, []), Infinity);
});

function makeInspectorPayload() {
  const nodes = [];
  for (let i = 0; i < BRAIN_TOTAL_NODES; ++i) {
    const prefix = i < BRAIN_SENSOR_COUNT ? 'S_' : (i < BRAIN_INPUT_COUNT ? 'D_' : (i < BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT ? 'H_' : 'O_'));
    nodes.push({ n: `${prefix}Node${i}`, v: ((i % 7) - 3) * 0.25 });
  }
  return {
    found: true,
    id: 77,
    species_id: 12,
    generation: 5,
    age_ticks: 340,
    vx: 3,
    vy: 4,
    vz: 0,
    mass: 18.4,
    biome: 3,
    water_depth: -2.5,
    altitude: 6.0,
    limb_contact: 0.75,
    shelter: 0.3,
    flags: 0,
    latch_type: 0,
    stun_ticks: 0,
    web_ticks: 0,
    wing_area: 4.5,
    wing_loading: 0.25,
    color: [0.2, 0.8, 0.4],
    energy: 45,
    max_energy: 100,
    hp: 30,
    max_hp: 50,
    oxygen: 0.9,
    hydration: 0.85,
    toxin: 1.5,
    biomass: 4.2,
    traits: {
      aquatic_terrestrial: 0.5,
      buoyancy_bias: 0.1,
      diet: 0.45,
      toxin_resistance: 0.3,
      temp_preference: 22.0,
      mutation_rate: 0.05,
      mating_preference: 0.5,
      offspring_energy_share: 0.4,
      repro_energy_ratio: 0.7,
      bilateral: true,
      pattern_type: 2,
      pattern_contrast: 0.6,
    },
    social: {
      sex: 1,
      role: 4,
      group_id: 9,
      group_size: 4,
      alpha_id: 77,
      family_id: 3,
      family_parent_id: 19,
      offspring_count: 2,
      dominance_score: 0.88,
      dominance_wins: 3,
      alarm_level: 0.15,
      pack_target_id: 88,
      courtship_display_score: 0.5,
      courtship_song_score: 0.2,
    },
    vision: {
      slots: {
        threat: { cls: 1, d: 14.2 },
        mate: { cls: 1, rel: 1, d: 8.5 },
      },
    },
    acoustics: { intensity: 0.4, is_kin: 1 },
    cells: [
      { k: 0, name: 'Core', type: 0, grown: true, jx: -2, jy: 0, jz: 0, tx: 2, ty: 0, tz: 0, length: 4, rx: 1.5, ry: 1.5, hp: 20, max_hp: 20, cpg_amp_pitch: 0, cpg_amp_yaw: 0 },
      { k: 1, name: 'Eye', type: 5, grown: true, jx: 2, jy: 0.6, jz: 0.4, tx: 3.5, ty: 0.8, tz: 0.6, length: 1.6, rx: 0.5, ry: 0.5, hp: 5, max_hp: 5, cpg_amp_pitch: 0.2, cpg_amp_yaw: 0.1, cpg_freq: 1.5, gp_ch: 0 },
      { k: 2, name: 'BioLauncher', type: 15, param: 1, grown: true, jx: 0, jy: -1, jz: 0, tx: 0, ty: -3, tz: 0.2, length: 2, rx: 0.6, ry: 0.6, hp: 6, max_hp: 8, cpg_amp_pitch: 0, cpg_amp_yaw: 0.3, cpg_freq: 2.0, gp_ch: 2 },
      { k: 3, name: 'Unbuilt', type: 3, grown: false, jx: 0, jy: 0, jz: 0, tx: 1, ty: 0, tz: 0, length: 1, rx: 0.4, ry: 0.4, hp: 0, max_hp: 5 },
    ],
    brain: {
      synapse_count: 4,
      active_hidden: 2,
      reward_mod: 0.25,
      mean_plastic_delta: 0.12,
      drives: [{ n: 'Hunger', v: 0.6 }, { n: 'Fear', v: 0.1 }],
      hidden_tau: [0.5, 2.0],
      nodes,
      synapses: [
        { en: true, s: 2, d: BRAIN_INPUT_COUNT, lw: 1.2, bw: 0.9, p: 0.15, r: 0 },
        { en: true, s: BRAIN_INPUT_COUNT, d: BRAIN_INPUT_COUNT, lw: -0.6, bw: -0.6, p: 0, r: 0 }, // self-loop
        { en: true, s: BRAIN_INPUT_COUNT, d: BRAIN_INPUT_COUNT + 1, lw: 0.7, bw: 0.7, p: 0, r: 0 }, // same col
        { en: true, s: BRAIN_INPUT_COUNT + 1, d: BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT, lw: 0.8, bw: 0.5, p: 0.2, r: 1 },
        { en: false, s: 0, d: BRAIN_INPUT_COUNT, lw: 1.0, bw: 1.0, p: 0, r: 0 }, // disabled
      ],
    },
  };
}

test('CreatureInspector updates DOM, renders 3D anatomy & brain graph, handles hover & tab switches, and clears cleanly', () => {
  const locatedIds = [];
  const insp = new CreatureInspector((id) => locatedIds.push(id));

  // Clear / missing state
  insp.update({ found: false, id: 404 });
  assert.equal(insp.lastData, null);
  assert.ok(insp.elBody.classList.contains('hidden'));
  assert.equal(insp.elEmpty.classList.contains('hidden'), false);
  assert.match(insp.elEmpty.textContent, /#404 died or despawned/);

  // Full creature update
  const payload = makeInspectorPayload();
  insp.update(payload);
  assert.equal(insp.elId.textContent, '77');
  assert.equal(insp.elSpecies.textContent, 'Sp 12');
  assert.equal(insp.elGen.textContent, 'Gen 5');
  assert.equal(insp.elSocialRoleBadge.textContent, 'Alpha');
  assert.ok(insp.elBadges.innerHTML.includes('Amphibious'));
  assert.ok(insp.elBadges.innerHTML.includes('Airborne'));
  assert.ok(insp.elBadges.innerHTML.includes('Courting 50%'));
  assert.ok(insp.elTraits.innerHTML.includes('Wing Area'));

  // Clicking social entity link invokes onLocateEntity
  const socialLinks = insp.elSocial.querySelectorAll('.entity-link');
  assert.ok(socialLinks.length >= 1);
  socialLinks[0].dispatchEvent('click');
  assert.deepEqual(locatedIds, [77]);

  // _project3D produces pure orthographic projection (persp === 1)
  const p = insp._project3D(10, 0, 5, 160, 100, 10);
  assert.equal(p.persp, 1.0);
  assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.depth));

  // _renderAnatomy3D hit targets only include grown segments (3 of 4) and are depth-sorted
  assert.equal(insp.anatomyHitTargets.length, 3);
  for (let i = 1; i < insp.anatomyHitTargets.length; ++i) {
    assert.ok(insp.anatomyHitTargets[i - 1].depth <= insp.anatomyHitTargets[i].depth);
  }
  const segCountText = insp.anatomyCtx.ops.find((o) => o.op === 'text' && /3\/4 segs/.test(o.txt));
  assert.ok(segCountText, 'expected 3/4 segs label');

  // Hovering over a segment hit target sets hoveredSegK and updates label
  const target = insp.anatomyHitTargets.find((t) => t.seg.k === 2);
  insp._onAnatomyHover({ clientX: target.bx, clientY: target.by });
  assert.equal(insp.hoveredSegK, 2);
  assert.match(insp.elCellHover.textContent, /BioLauncher#2/);
  assert.match(insp.elCellHover.textContent, /Ink\/Smoke/);

  // Hovering away resets hoveredSegK
  insp._onAnatomyHover({ clientX: -100, clientY: -100 });
  assert.equal(insp.hoveredSegK, -1);

  // Brain graph populated node & edge hit targets (4 enabled synapses, 5 visible nodes: 1 in + 2 hid + 1 out)
  assert.equal(insp.brainEdgeTargets.length, 4);
  assert.equal(insp.brainNodeTargets.length, 4); // node 2, H0, H1, O0

  const hidTarget = insp.brainNodeTargets.find((n) => n.colKind === 'hid');
  insp._onBrainHover({ clientX: hidTarget.x, clientY: hidTarget.y });
  assert.equal(insp.hoveredBrainNode, hidTarget.nodeId);
  assert.match(insp.elBrainHover.textContent, /τ=/);

  const edgeTarget = insp.brainEdgeTargets[0];
  const midPt = edgeTarget.pts[1];
  insp._onBrainHover({ clientX: midPt[0], clientY: midPt[1] });
  assert.equal(insp.hoveredBrainEdge, edgeTarget.idx);
  assert.match(insp.elBrainHover.textContent, /Hebbian/);

  // Bank tab switching slices correct register counts
  assert.equal((insp.elBrainNodes.innerHTML.match(/class="reg-row"/g) || []).length, BRAIN_SENSOR_COUNT);
  domStub.tabs[1].dispatchEvent('click'); // drives
  assert.equal(insp.activeBank, 'drives');
  assert.equal((insp.elBrainNodes.innerHTML.match(/class="reg-row"/g) || []).length, 5);
  domStub.tabs[2].dispatchEvent('click'); // hidden
  assert.equal((insp.elBrainNodes.innerHTML.match(/class="reg-row"/g) || []).length, BRAIN_HIDDEN_COUNT);
  domStub.tabs[3].dispatchEvent('click'); // outputs
  assert.equal((insp.elBrainNodes.innerHTML.match(/class="reg-row"/g) || []).length, BRAIN_OUTPUT_COUNT);

  // Empty brain renders fallback label
  insp._renderBrainGraph({ active_hidden: 0, synapses: [] });
  assert.ok(insp.brainCtx.ops.some((o) => o.op === 'text' && o.txt === '(empty CTRNN brain)'));
});

test('EcologyCharts deduplicates ticks, caps history at 240, renders all charts, and handles phylogeny clicks', () => {
  const locatedSpecies = [];
  const charts = new EcologyCharts((sid) => locatedSpecies.push(sid));

  const mkSample = (tick) => ({
    tick,
    alive: 100 + tick,
    spores: 5,
    dormant: 2,
    latched: 1,
    micro_fauna: 30,
    habitat_aerial: 4,
    total_matter: 1000,
    dissolved: 400,
    plant: 300,
    detritus: 100,
    entity_bio: 150,
    micro_bio: 30,
    world_objects_bio: 20,
    trophic: [10, 40, 20, 15, 5, 10],
    mean_diet: 0.4,
    mean_tox_res: 0.2,
    mean_cells: 6,
    mean_gp_len: 12,
    mean_mut: 0.05,
    grouped_entities: 35,
    active_groups: 6,
    alphas: 6,
    bonded_juveniles: 8,
    pack_kills: 2,
    mean_sociability: 0.5,
    mean_pack_coord: 0.4,
    mean_parental_care: 0.3,
    mean_plastic_delta: 0.15,
    mean_mate_selectivity: 0.25,
    mean_courtship_score: 0.35,
    courtship_matings: 3,
    cultural_imitations: 1,
    carcasses: 4,
    eggs: 7,
    active_acoustics: 2,
    active_effects: 1,
    symbiotic_cleanings: 5,
  });

  // Push 250 samples -> capped at 240 with oldest evicted
  for (let t = 0; t < 250; ++t) {
    charts.pushSample(mkSample(t));
  }
  assert.equal(charts.history.length, 240);
  assert.equal(charts.history[0].tick, 10);
  assert.equal(charts.history.at(-1).tick, 249);

  // Pushing duplicate latest tick replaces rather than appends
  const updated = mkSample(249);
  updated.alive = 999;
  charts.pushSample(updated);
  assert.equal(charts.history.length, 240);
  assert.equal(charts.history.at(-1).alive, 999);
  assert.ok(charts.legPop.innerHTML.includes('Alive:999'));
  assert.ok(charts.legMatter.innerHTML.includes('Σ=1000'));
  assert.ok(charts.legTrophic.innerHTML.includes('Herb:40'));
  assert.ok(charts.legSocial.innerHTML.includes('Grp:6(4%)'));
  assert.ok(charts.legCognition.innerHTML.includes('Crt:3'));
  assert.ok(charts.legObjects.innerHTML.includes('Egg:7'));

  // Empty phylogeny
  charts.renderPhylogeny();
  assert.equal(charts.elPhyloSummary.textContent, '0 clades');
  assert.equal(charts.elCladeTbody.innerHTML, '');

  // Populated phylogeny + row generation
  charts.updatePhylogeny({
    extant: 2,
    total: 3,
    tick: 500,
    clades: [
      { id: 1, parent: 0, founded: 0, alive: 50, peak: 80, gen: 12, diet: 0.25, rgb: [0.2, 0.8, 0.3] },
      { id: 2, parent: 1, founded: 150, alive: 0, extinct: 320, peak: 15, gen: 8, diet: 0.72, rgb: [0.9, 0.3, 0.3] },
      { id: 3, parent: 1, founded: 280, alive: 12, peak: 14, gen: 14, diet: 0.48, rgb: [0.3, 0.6, 0.9] },
    ],
  });
  assert.equal(charts.elPhyloSummary.textContent, '2 extant / 3 total');
  assert.ok(charts.elCladeTbody.innerHTML.includes('data-sid="3"'));
  assert.ok(charts.cPhylo._ctx2d.ops.some((o) => o.op === 'fillRect'));

  // Clicking a clade row invokes onLocateSpecies
  const cladeRows = charts.elCladeTbody.querySelectorAll('tr');
  assert.equal(cladeRows.length, 3);
  cladeRows[2].dispatchEvent('click');
  assert.deepEqual(locatedSpecies, [3]);

  // setHistory slices to last 240; reset clears
  charts.setHistory(Array.from({ length: 260 }, (_, i) => mkSample(i)));
  assert.equal(charts.history.length, 240);
  assert.equal(charts.history[0].tick, 20);
  charts.reset();
  assert.equal(charts.history.length, 0);
  assert.equal(charts.phylogeny, null);
});

test('WorldRenderer camera controls, quality/projection modes, bounds, and overlay flags work headless (gl=null)', () => {
  const glCanvas = createMockElement('gl-canvas', 'canvas');
  glCanvas.width = 960;
  glCanvas.height = 540;
  const labelsEl = createMockElement('world-labels', 'div');

  const renderer = new WorldRenderer(glCanvas, labelsEl);
  assert.equal(renderer.gl, null);
  assert.equal(renderer._herdLabelPool.length, 32);
  assert.ok(renderer._selLabelEl !== null);

  // Quality presets
  renderer.setQuality('pixel3x');
  assert.equal(renderer.quality, 'pixel3x');
  assert.equal(renderer.qualityCfg.scale, 3);
  renderer.setQuality('bogus');
  assert.equal(renderer.quality, 'pixel3x');

  // Projection mode
  assert.equal(renderer.projectionMode, 'ortho');
  assert.equal(renderer.toggleProjection(), 'persp');
  assert.equal(renderer.toggleProjection(), 'ortho');
  renderer.setProjectionMode('persp');
  assert.equal(renderer.projectionMode, 'persp');
  renderer.setProjectionMode('invalid');
  assert.equal(renderer.projectionMode, 'persp');

  // rotateSnap snaps to multiples of PI/4
  renderer.camera.yaw = 0.79;
  renderer.rotateSnap(1);
  assert.ok(Math.abs(renderer.camera.yaw - Math.PI * 0.5) < 1e-6);
  renderer.rotateSnap(-1);
  assert.ok(Math.abs(renderer.camera.yaw - Math.PI * 0.25) < 1e-6);

  // orbitDelta clamps pitch to [0.04, 1.54]
  renderer.orbitDelta(0, 10000);
  assert.equal(renderer.camera.pitch, 1.54);
  renderer.orbitDelta(0, -10000);
  assert.equal(renderer.camera.pitch, 0.04);

  const boundedWorld = { worldWidth: 2000, worldHeight: 2000, seaZ: 40, topology: 1 };
  const toroidalWorld = { worldWidth: 2000, worldHeight: 2000, seaZ: 40, topology: 0 };

  // fitWorld & setTopDown
  renderer.fitWorld(boundedWorld);
  assert.equal(renderer.camera.targetX, 1000);
  assert.equal(renderer.camera.targetY, 1000);
  assert.equal(renderer.camera.targetZ, 40);
  assert.equal(renderer.camera.distance, 2000 * 0.88);

  renderer.setTopDown(boundedWorld);
  assert.equal(renderer.camera.pitch, 1.54);

  // panScreenDelta clamps in bounded mode & wraps in toroidal mode
  renderer.setProjectionMode('ortho');
  renderer.fitWorld(boundedWorld);
  renderer.panScreenDelta(-100000, 100000, boundedWorld);
  assert.ok(renderer.camera.targetX >= 0 && renderer.camera.targetX <= 2000);
  assert.ok(renderer.camera.targetY >= 0 && renderer.camera.targetY <= 2000);

  renderer.camera.targetX = 10;
  renderer.camera.targetY = 10;
  renderer.camera.yaw = Math.PI * 0.5;
  renderer.panScreenDelta(500, 0, toroidalWorld); // pushes targetX negative -> wraps into [0, 2000)
  assert.ok(renderer.camera.targetX >= 0 && renderer.camera.targetX < 2000);

  // zoomBy clamps distance and pulls toward cursorWorld when zooming in
  renderer.camera.targetX = 500;
  renderer.camera.targetY = 500;
  renderer.camera.distance = 1000;
  renderer.zoomBy(0.5, { x: 1500, y: 1200 }, boundedWorld);
  assert.equal(renderer.camera.distance, 500);
  assert.ok(renderer.camera.targetX > 500 && renderer.camera.targetY > 500);
  renderer.zoomBy(0.001, null, boundedWorld);
  assert.equal(renderer.camera.distance, 32);
  renderer.zoomBy(10000, null, boundedWorld);
  assert.equal(renderer.camera.distance, renderer.maxCamDist(boundedWorld));

  // _updateCamera + getViewBounds in both ortho and persp
  for (const mode of ['ortho', 'persp']) {
    renderer.setProjectionMode(mode);
    renderer.fitWorld(boundedWorld);
    renderer.cssWidth = 960;
    renderer.cssHeight = 540;
    renderer.virtWidth = 480;
    renderer.virtHeight = 270;
    renderer._updateCamera(boundedWorld);
    const bounds = renderer.getViewBounds(boundedWorld);
    assert.ok(Number.isFinite(bounds.vmin_x) && Number.isFinite(bounds.vmax_x));
    assert.ok(bounds.vmin_x < bounds.vmax_x && bounds.vmin_y < bounds.vmax_y);
    assert.ok(bounds.px_per_u > 0);
  }

  // _computeOverlayFlags bitmask
  renderer.overlays = {
    biome: true,
    nutrient: true,
    temp: false,
    flow: true,
    phero: false,
    vision: true,
    social: false,
    acoustics: true,
  };
  const expectedMask =
    WASM_OVERLAY.BIOME |
    WASM_OVERLAY.NUTRIENT |
    WASM_OVERLAY.FLOW |
    WASM_OVERLAY.VISION |
    WASM_OVERLAY.ACOUSTICS;
  assert.equal(renderer._computeOverlayFlags(), expectedMask);
});
