import test, { afterEach } from 'node:test';
import assert from 'node:assert/strict';

import {
  FIELD_LAYER,
  SimConnection,
  WIRE_MSG,
  WIRE_PROTOCOL_VERSION,
  WorldClientState,
  parseWorldInitConfig,
} from '../../web/js/protocol.js';
import { WASM_INGEST, WASM_TEX_DIRTY, wasmCore } from '../../web/js/wasm_bridge.js';

function makeWorldInitPacket({
  msgType = WIRE_MSG.WORLD_INIT,
  version = WIRE_PROTOCOL_VERSION,
  topology = 1,
  cfgFlags = 0b101,
  worldEpoch = 7,
  seed = 0x0001_0002_0000_002An,
  worldWidth = 4096,
  worldHeight = 2048,
  gridWidth = 256,
  gridHeight = 128,
  seaLevel = 0.25,
  terrainHeightScale = 120,
  mapPreset = 3,
  startOrigin = 1,
  biomeTarget = 4,
  weatherModeFlags = 0x80 | 2,
  eyeVisionRange = 95.5,
  eyeHalfFov = 1.25,
  baseTemperature = 21.5,
  tempSeasonAmp = 8.0,
  tempDayAmp = 3.5,
  plantGrowthRate = 0.14,
  plantCarryingCapacity = 60.0,
  currentStrength = 12.0,
  mutationRateScale = 1.5,
  abiogenesisFloor = 40,
  maxEntities = 50000,
  dayLengthTicks = 600,
  seasonLengthTicks = 4800,
  maxFlow = 18.0,
  weatherIntensity = 1.35,
} = {}) {
  const buf = new ArrayBuffer(104);
  const dv = new DataView(buf);
  dv.setUint8(0, msgType);
  dv.setUint8(1, version);
  dv.setUint8(2, topology);
  dv.setUint8(3, cfgFlags);
  dv.setUint32(4, worldEpoch, true);
  dv.setBigUint64(8, seed, true);
  dv.setFloat32(16, worldWidth, true);
  dv.setFloat32(20, worldHeight, true);
  dv.setUint32(24, gridWidth, true);
  dv.setUint32(28, gridHeight, true);
  dv.setFloat32(32, seaLevel, true);
  dv.setFloat32(36, terrainHeightScale, true);
  dv.setUint8(40, mapPreset);
  dv.setUint8(41, startOrigin);
  dv.setUint8(42, biomeTarget);
  dv.setUint8(43, weatherModeFlags);
  dv.setFloat32(44, eyeVisionRange, true);
  dv.setFloat32(48, eyeHalfFov, true);
  dv.setFloat32(52, baseTemperature, true);
  dv.setFloat32(56, tempSeasonAmp, true);
  dv.setFloat32(60, tempDayAmp, true);
  dv.setFloat32(64, plantGrowthRate, true);
  dv.setFloat32(68, plantCarryingCapacity, true);
  dv.setFloat32(72, currentStrength, true);
  dv.setFloat32(76, mutationRateScale, true);
  dv.setUint32(80, abiogenesisFloor, true);
  dv.setUint32(84, maxEntities, true);
  dv.setUint32(88, dayLengthTicks, true);
  dv.setUint32(92, seasonLengthTicks, true);
  dv.setFloat32(96, maxFlow, true);
  dv.setFloat32(100, weatherIntensity, true);
  return buf;
}

function makePacket(msgType, version = WIRE_PROTOCOL_VERSION, byte2 = 0, byteLen = 16) {
  const buf = new ArrayBuffer(byteLen);
  const dv = new DataView(buf);
  dv.setUint8(0, msgType);
  dv.setUint8(1, version);
  if (byteLen > 2) dv.setUint8(2, byte2);
  return buf;
}

function makeMockCore(overrides = {}) {
  const baseDesc = {
    tick: 123,
    frameSeq: 9,
    worldEpoch: 7,
    aliveCount: 42,
    simFlags: 1 | 8, // paused + terrainDirty
    speedX10: 25,
    measuredTps: 59.5,
    sunlight: 0.75,
    tempOffset: -1.5,
    dayPhase: 0.3,
    seasonPhase: 0.6,
    seaLevelZ: 30,
    worldWidth: 4096,
    worldHeight: 2048,
    terrainHeightScale: 120,
    maxFlow: 22.5,
    gridWidth: 256,
    gridHeight: 128,
    overlayWidth: 128,
    overlayHeight: 64,
    topology: 1,
    mapPreset: 3,
    startOrigin: 1,
    texDirtyMask: WASM_TEX_DIRTY.HEIGHT,
    biomeTarget: 4,
    weatherKind: 2,
    weatherModeFlags: 0x80 | 3,
    cloudCover: 0.65,
    precipIntensity: 0.4,
    snowFrac: 0.1,
    fogDensity: 0.2,
    lightningFlash: 0.0,
    windVx: 3.0,
    windVy: -4.0,
    frontX: 100,
    frontY: 200,
    frontRadius: 350,
    frontKind: 2,
  };

  const calls = { ingest: [], getPose: [] };
  return {
    ready: true,
    calls,
    nextIngestResult: WASM_INGEST.FRAME_DELTA,
    desc: baseDesc,
    poseById: new Map(),
    ingestBinary(buf, nowMs) {
      calls.ingest.push({ len: buf.byteLength, nowMs });
      return this.nextIngestResult;
    },
    getFrameDesc() {
      return this.desc;
    },
    getEntityPose(id, nowMs, out) {
      calls.getPose.push({ id, nowMs });
      const p = this.poseById.get(id);
      if (!p) return null;
      for (let i = 0; i < 7; ++i) out[i] = p[i];
      return out;
    },
    ...overrides,
  };
}

test('parseWorldInitConfig rejects short buffers and decodes all v4 fields accurately', () => {
  assert.equal(parseWorldInitConfig(new DataView(new ArrayBuffer(103))), null);

  const buf = makeWorldInitPacket({
    seed: 0x0000_0005_1234_5678n,
    weatherIntensity: Number.NaN,
  });
  const cfg = parseWorldInitConfig(new DataView(buf));
  assert.ok(cfg !== null);
  assert.equal(cfg.worldEpoch, 7);
  assert.equal(cfg.seed, Number(0x0000_0005_1234_5678n));
  assert.equal(cfg.topology, 1);
  assert.equal(cfg.enableEcology, true);
  assert.equal(cfg.enableReproduction, false);
  assert.equal(cfg.enableSocial, true);
  assert.equal(cfg.worldWidth, 4096);
  assert.equal(cfg.worldHeight, 2048);
  assert.equal(cfg.gridWidth, 256);
  assert.equal(cfg.gridHeight, 128);
  assert.equal(cfg.seaLevel, 0.25);
  assert.equal(cfg.terrainHeightScale, 120);
  assert.equal(cfg.seaZ, 30);
  assert.equal(cfg.mapPreset, 3);
  assert.equal(cfg.startOrigin, 1);
  assert.equal(cfg.biomeTarget, 4);
  assert.equal(cfg.enableWeather, true);
  assert.equal(cfg.weatherMode, 2);
  assert.equal(cfg.weatherIntensity, 1.0); // NaN falls back to 1.0
  assert.ok(Math.abs(cfg.eyeVisionRange - 95.5) < 1e-4);
  assert.ok(Math.abs(cfg.eyeHalfFov - 1.25) < 1e-4);
  assert.equal(cfg.abiogenesisFloor, 40);
  assert.equal(cfg.maxEntities, 50000);
  assert.equal(cfg.dayLengthTicks, 600);
  assert.equal(cfg.seasonLengthTicks, 4800);
  assert.equal(cfg.maxFlow, 18.0);
});

test('WorldClientState defaults core to wasmCore for backwards compatibility', () => {
  const defaultState = new WorldClientState();
  assert.equal(defaultState._core, wasmCore);
});

test('WorldClientState.decodeBinary enforces version/length/ready guards and invalid ingest rejection', () => {
  const core = makeMockCore();
  const state = new WorldClientState({}, core);

  assert.equal(state.decodeBinary(null), null);
  assert.equal(state.decodeBinary(new ArrayBuffer(3)), null);

  // Wrong wire protocol version -> rejected before calling core.ingestBinary
  const wrongVer = makePacket(WIRE_MSG.FRAME_DELTA, 3, 0, 16);
  assert.equal(state.decodeBinary(wrongVer), null);
  assert.equal(core.calls.ingest.length, 0);

  // Truncated WORLD_INIT (< 104 bytes) -> rejected before ingest
  const shortInit = makePacket(WIRE_MSG.WORLD_INIT, WIRE_PROTOCOL_VERSION, 0, 100);
  assert.equal(state.decodeBinary(shortInit), null);
  assert.equal(core.calls.ingest.length, 0);

  // Core not ready -> rejected
  core.ready = false;
  assert.equal(state.decodeBinary(makePacket(WIRE_MSG.FRAME_DELTA)), null);
  core.ready = true;

  // Core rejects packet -> returns null
  core.nextIngestResult = WASM_INGEST.INVALID;
  assert.equal(state.decodeBinary(makePacket(WIRE_MSG.FRAME_DELTA)), null);
  assert.equal(core.calls.ingest.length, 1);
});

test('WorldClientState syncs world/meta/fields and fires callbacks for all 4 v4 message types', () => {
  const events = [];
  const core = makeMockCore();
  const state = new WorldClientState({
    onWorldInit: (world, desc) => events.push({ kind: 'init', world, desc }),
    onFrameDelta: (meta, desc) => events.push({ kind: 'delta', meta, desc }),
    onFieldSnapshot: (mask, desc) => events.push({ kind: 'field', mask, desc }),
    onTerrainPatch: (desc) => events.push({ kind: 'patch', desc }),
  }, core);

  // 1. WORLD_INIT
  core.nextIngestResult = WASM_INGEST.WORLD_INIT;
  const r1 = state.decodeBinary(makeWorldInitPacket(), 1000);
  assert.equal(r1.type, 'world_init');
  assert.equal(state.world.worldEpoch, 7);
  assert.equal(state.world.weatherMode, 3); // synced from desc.weatherModeFlags
  assert.equal(state.fields.width, 256);
  assert.equal(state.fields.overlayWidth, 128);
  assert.equal(state.fields.terrainDirty, true);
  assert.equal(events.length, 1);
  assert.equal(events[0].kind, 'init');

  // 2. FRAME_DELTA
  core.nextIngestResult = WASM_INGEST.FRAME_DELTA;
  core.desc.tick = 456;
  core.desc.simFlags = 2; // turbo=true, paused=false, terrainDirty=false
  core.desc.texDirtyMask = 0;
  const r2 = state.decodeBinary(makePacket(WIRE_MSG.FRAME_DELTA), 1016);
  assert.equal(r2.type, 'frame_delta');
  assert.equal(state.frameMeta.tick, 456);
  assert.equal(state.frameMeta.paused, false);
  assert.equal(state.frameMeta.turbo, true);
  assert.equal(state.frameMeta.terrainDirty, false);
  assert.equal(state.fields.terrainDirty, false);
  assert.equal(events[1].kind, 'delta');

  // 3. FIELD_SNAPSHOT
  core.nextIngestResult = WASM_INGEST.FIELD_SNAPSHOT;
  const layerMask = FIELD_LAYER.NUTRIENT | FIELD_LAYER.PHERO0;
  const r3 = state.decodeBinary(makePacket(WIRE_MSG.FIELD_SNAPSHOT, WIRE_PROTOCOL_VERSION, layerMask), 1032);
  assert.deepEqual(r3, { type: 'field_snapshot', mask: layerMask });
  assert.equal(events[2].kind, 'field');
  assert.equal(events[2].mask, layerMask);

  // 4. TERRAIN_PATCH
  core.nextIngestResult = WASM_INGEST.TERRAIN_PATCH;
  const r4 = state.decodeBinary(makePacket(WIRE_MSG.TERRAIN_PATCH), 1048);
  assert.deepEqual(r4, { type: 'terrain_patch' });
  assert.equal(events[3].kind, 'patch');
});

test('WorldClientState.entities facade and getEntityPose delegate to injected core', () => {
  const core = makeMockCore();
  core.poseById.set(99, [10, 20, 30, 1.1, 0.2, -0.1, 3.5]);
  const state = new WorldClientState({}, core);
  state.frameMeta.aliveCount = 42;

  assert.equal(state.entities.size, 42);
  assert.equal(state.entities.has(0), false);
  assert.equal(state.entities.has(-3), false);
  assert.equal(state.entities.has(99), true);
  assert.equal(state.entities.has(100), false);

  const out = [0, 0, 0, 0, 0, 0, 0];
  const p = state.entities.getPose(99, 555, out);
  assert.equal(p, out);
  assert.deepEqual(p, [10, 20, 30, 1.1, 0.2, -0.1, 3.5]);
  assert.deepEqual(state.getEntityPose(99, 777), [10, 20, 30, 1.1, 0.2, -0.1, 3.5]);
  assert.equal(state.getEntityPose(100, 777), null);
});

const origWebSocket = globalThis.WebSocket;
const origLocation = globalThis.location;
const createdConnections = [];

afterEach(() => {
  for (const c of createdConnections.splice(0)) {
    clearTimeout(c.reconnectTimer);
    c.reconnectTimer = null;
  }
  globalThis.WebSocket = origWebSocket;
  globalThis.location = origLocation;
});

function installMockWebSocket(protocol = 'http:', host = 'localhost:8080') {
  const sockets = [];
  class MockWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;

    constructor(url) {
      this.url = url;
      this.readyState = MockWebSocket.CONNECTING;
      this.binaryType = '';
      this.sent = [];
      this.closedCount = 0;
      this.onopen = null;
      this.onmessage = null;
      this.onclose = null;
      this.onerror = null;
      sockets.push(this);
    }
    send(payload) {
      this.sent.push(payload);
    }
    close() {
      this.closedCount++;
      this.readyState = MockWebSocket.CLOSED;
    }
  }
  globalThis.WebSocket = MockWebSocket;
  globalThis.location = { protocol, host };
  return { MockWebSocket, sockets };
}

test('SimConnection guards duplicate connects, dispatches binary/JSON safely, and manages send/reconnect', async () => {
  const { MockWebSocket, sockets } = installMockWebSocket('https:', 'sim.example:8443');
  const log = [];
  const conn = new SimConnection({
    onConnection: (online) => log.push({ type: 'conn', online }),
    onBinary: (buf) => log.push({ type: 'bin', len: buf.byteLength }),
    onJson: (msg) => log.push({ type: 'json', msg }),
  });
  createdConnections.push(conn);

  // Send before connect -> false
  assert.equal(conn.send({ cmd: 'pause' }), false);

  conn.connect();
  assert.equal(sockets.length, 1);
  assert.equal(sockets[0].url, 'wss://sim.example:8443/ws');
  assert.equal(sockets[0].binaryType, 'arraybuffer');

  // Guard while CONNECTING
  conn.connect();
  assert.equal(sockets.length, 1);

  // Open event
  sockets[0].readyState = MockWebSocket.OPEN;
  sockets[0].onopen();
  assert.equal(conn.connected, true);
  assert.deepEqual(log.at(-1), { type: 'conn', online: true });

  // Guard while OPEN
  conn.connect();
  assert.equal(sockets.length, 1);

  // Send while OPEN
  assert.equal(conn.send({ cmd: 'step', count: 1 }), true);
  assert.deepEqual(JSON.parse(sockets[0].sent[0]), { cmd: 'step', count: 1 });

  // Binary dispatch
  sockets[0].onmessage({ data: new ArrayBuffer(12) });
  assert.deepEqual(log.at(-1), { type: 'bin', len: 12 });

  // Valid JSON dispatch
  sockets[0].onmessage({ data: '{"type":"toast","msg":"hi"}' });
  assert.deepEqual(log.at(-1), { type: 'json', msg: { type: 'toast', msg: 'hi' } });

  // Malformed JSON is swallowed gracefully without throwing
  const countBeforeBadJson = log.length;
  sockets[0].onmessage({ data: '{bad json' });
  assert.equal(log.length, countBeforeBadJson);

  // Error closes socket
  sockets[0].onerror();
  assert.equal(sockets[0].closedCount, 1);
  assert.equal(conn.send({ cmd: 'pause' }), false);

  // Close sets connected=false and schedules reconnect timer (clean up explicitly)
  sockets[0].onclose();
  assert.equal(conn.connected, false);
  assert.deepEqual(log.at(-1), { type: 'conn', online: false });
  assert.ok(conn.reconnectTimer !== null);
  clearTimeout(conn.reconnectTimer);
  conn.reconnectTimer = null;
});
