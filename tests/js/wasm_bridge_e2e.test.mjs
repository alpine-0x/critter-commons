import { after, describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  WasmClientCore,
  WASM_INGEST,
  WASM_OVERLAY,
  WASM_QUALITY,
  WASM_TEX_DIRTY,
} from '../../web/js/wasm_bridge.js';
import {
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
} from '../../web/js/math3d.js';
import {
  FIELD_LAYER,
  WIRE_MSG,
  WIRE_PROTOCOL_VERSION,
} from '../../web/js/protocol.js';

const wasmPath = process.env.CC_CLIENT_WASM_PATH;
if (!wasmPath || !wasmPath.trim()) {
  throw new Error('CC_CLIENT_WASM_PATH environment variable must be set (refusing to skip)');
}
if (!fs.existsSync(wasmPath)) {
  throw new Error(`CC_CLIENT_WASM_PATH does not exist on disk: ${wasmPath}`);
}

const wasmBytes = fs.readFileSync(wasmPath);
const originalFetch = globalThis.fetch;

after(() => {
  globalThis.fetch = originalFetch;
});

function installWasmFetchStub(bytes = wasmBytes, status = 200) {
  globalThis.fetch = async (url) => {
    if (status !== 200) {
      return new Response(null, { status });
    }
    if (String(url).endsWith('client_core.wasm')) {
      return new Response(bytes, {
        status: 200,
        headers: { 'content-type': 'application/wasm' },
      });
    }
    return new Response(null, { status: 404 });
  };
}

function buildTopDownOrthoVp(cx, cy, halfW, halfH, eyeZ = 1200) {
  const proj = mat4Ortho(-halfW, halfW, -halfH, halfH, 1.0, 3000.0);
  const view = mat4LookAt([cx, cy, eyeZ], [cx, cy, 0.0], [0.0, 1.0, 0.0]);
  return mat4Multiply(proj, view);
}

function encodeWorldInit({
  worldEpoch = 5,
  seed = 12345n,
  topology = 1, // 1=Bounded, 0=Toroidal
  worldWidth = 1024,
  worldHeight = 1024,
  gridWidth = 128,
  gridHeight = 128,
  seaLevel = 0.4,
  terrainHeightScale = 100,
  mapPreset = 1,
  startOrigin = 0,
  biomeTarget = 7,
  weatherMode = 3,
  enableWeather = true,
  weatherIntensity = 1.25,
  maxFlow = 2.5,
  heightFn = (gx, gy) => 0.65,
  biomeFn = () => 3,
} = {}) {
  const n = gridWidth * gridHeight;
  const buf = new ArrayBuffer(104 + n * 7);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);

  dv.setUint8(0, WIRE_MSG.WORLD_INIT);
  dv.setUint8(1, WIRE_PROTOCOL_VERSION);
  dv.setUint8(2, topology);
  dv.setUint8(3, 0x07); // ecology | repro | social
  dv.setUint32(4, worldEpoch, true);
  dv.setBigUint64(8, BigInt(seed), true);
  dv.setFloat32(16, worldWidth, true);
  dv.setFloat32(20, worldHeight, true);
  dv.setUint32(24, gridWidth, true);
  dv.setUint32(28, gridHeight, true);
  dv.setFloat32(32, seaLevel, true);
  dv.setFloat32(36, terrainHeightScale, true);
  dv.setUint8(40, mapPreset);
  dv.setUint8(41, startOrigin);
  dv.setUint8(42, biomeTarget);
  dv.setUint8(43, (weatherMode & 0x7f) | (enableWeather ? 0x80 : 0));
  dv.setFloat32(44, 120.0, true);
  dv.setFloat32(48, 0.85, true);
  dv.setFloat32(52, 22.0, true);
  dv.setFloat32(56, 8.0, true);
  dv.setFloat32(60, 4.0, true);
  dv.setFloat32(64, 0.1, true);
  dv.setFloat32(68, 2.0, true);
  dv.setFloat32(72, 1.5, true);
  dv.setFloat32(76, 1.0, true);
  dv.setUint32(80, 12, true);
  dv.setUint32(84, 131072, true);
  dv.setUint32(88, 2400, true);
  dv.setUint32(92, 9600, true);
  dv.setFloat32(96, maxFlow, true);
  dv.setFloat32(100, weatherIntensity, true);

  let off = 104;
  for (let gy = 0; gy < gridHeight; ++gy) {
    for (let gx = 0; gx < gridWidth; ++gx) {
      const hNorm = Math.max(0, Math.min(1, heightFn(gx, gy)));
      dv.setUint16(off, Math.round(hNorm * 65535), true);
      off += 2;
    }
  }
  for (let gy = 0; gy < gridHeight; ++gy) {
    for (let gx = 0; gx < gridWidth; ++gx) {
      u8[off++] = biomeFn(gx, gy) & 0xff;
    }
  }
  for (let i = 0; i < n; ++i) u8[off++] = 140; // moisture
  for (let i = 0; i < n; ++i) u8[off++] = 40;  // river_flux
  for (let i = 0; i < n; ++i) u8[off++] = 10;  // flow_vx
  for (let i = 0; i < n; ++i) u8[off++] = 0;   // flow_vy

  return u8;
}

function encodeFrameDelta({
  tick = 1n,
  frameSeq = 1,
  worldEpoch = 5,
  simFlags = 0x14, // keyframe (4) | has_macro (16)
  speedX10 = 15,
  measuredTps = 60.0,
  seaLevelZ = 40.0,
  aliveCount = 0,
  removedSlots = [],
  structEntities = [], // { slot, id: BigInt, speciesId, segments: [{ parentIdx, organType, lengthQ, rxQ, ryQ }] }
  kinEntities = [],    // { slot, x, y, z, gaitPhase, r, g, b, flags, hpU8, groupId16, socialPacked }
  macroEntities = [],  // { xNorm, yNorm, zQ11, yawQ5, rgb444 }
  latches = [],
  socialLinks = [],
  microFauna = [],
  worldEffects = [],
  worldObjects = [],
} = {}) {
  let structBytes = 0;
  for (const ent of structEntities) {
    structBytes += 32 + ent.segments.length * 24;
  }
  const hasMacro = (simFlags & 0x10) !== 0;
  const totalBytes =
    76 +
    4 + removedSlots.length * 4 +
    4 + structBytes +
    4 + kinEntities.length * 40 +
    4 + (hasMacro ? macroEntities.length * 8 : 0) +
    4 + latches.length * 33 +
    4 + socialLinks.length * 33 +
    4 + microFauna.length * 8 +
    4 + worldEffects.length * 36 +
    4 + worldObjects.length * 32;

  const buf = new ArrayBuffer(totalBytes);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);

  dv.setUint8(0, WIRE_MSG.FRAME_DELTA);
  dv.setUint8(1, WIRE_PROTOCOL_VERSION);
  dv.setUint8(2, simFlags);
  dv.setUint8(3, speedX10);
  dv.setBigUint64(4, BigInt(tick), true);
  dv.setUint32(12, frameSeq, true);
  dv.setUint32(16, worldEpoch, true);
  dv.setFloat32(20, measuredTps, true);
  dv.setFloat32(24, 0.9, true);
  dv.setFloat32(28, 1.5, true);
  dv.setFloat32(32, 0.25, true);
  dv.setFloat32(36, 0.5, true);
  dv.setUint32(40, aliveCount, true);
  dv.setFloat32(44, seaLevelZ, true);

  // Weather header [48..75]
  dv.setUint8(48, 2); // Rain
  dv.setUint8(49, 0x83);
  dv.setUint8(50, 180);
  dv.setUint8(51, 0);
  dv.setFloat32(52, 6.0, true);
  dv.setFloat32(56, -3.0, true);
  dv.setFloat32(60, 0.45, true);
  dv.setFloat32(64, 0.12, true);
  dv.setUint8(68, 0);
  dv.setUint8(69, 255); // no front
  dv.setUint16(70, 0, true);
  dv.setUint16(72, 0, true);
  dv.setUint16(74, 0, true);

  let off = 76;

  // Section A: removed slots
  dv.setUint32(off, removedSlots.length, true);
  off += 4;
  for (const s of removedSlots) {
    dv.setUint32(off, s, true);
    off += 4;
  }

  // Section B: structural entities
  dv.setUint32(off, structEntities.length, true);
  off += 4;
  for (const ent of structEntities) {
    dv.setUint32(off, ent.slot, true);
    dv.setBigUint64(off + 4, BigInt(ent.id), true);
    dv.setUint32(off + 12, ent.speciesId ?? 1, true);
    dv.setFloat32(off + 16, 0, true);
    dv.setFloat32(off + 20, 0, true);
    dv.setFloat32(off + 24, 0, true);
    dv.setUint8(off + 28, ent.segments.length);
    dv.setUint8(off + 29, ent.boundRadX10 ?? 35);
    dv.setUint8(off + 30, ent.patternByte ?? 0);
    dv.setUint8(off + 31, 0);
    off += 32;
    for (const seg of ent.segments) {
      dv.setInt8(off + 0, seg.parentIdx ?? -1);
      dv.setUint8(off + 1, seg.organType ?? 0);
      dv.setInt8(off + 2, seg.side ?? 0);
      dv.setUint8(off + 3, seg.gpChannel ?? 0);
      dv.setUint8(off + 4, seg.hpU8 ?? 255);
      dv.setUint8(off + 5, 0);
      dv.setUint8(off + 6, seg.attachU ?? 255);
      dv.setUint8(off + 7, seg.lengthQ ?? 90);
      dv.setUint8(off + 8, seg.rxQ ?? 80);
      dv.setUint8(off + 9, seg.ryQ ?? 80);
      dv.setUint8(off + 10, 64);
      dv.setUint8(off + 11, 102);
      off += 24;
    }
  }

  // Section C_Near: kinematics (40 B each)
  dv.setUint32(off, kinEntities.length, true);
  off += 4;
  for (const k of kinEntities) {
    dv.setUint32(off + 0, k.slot, true);
    dv.setFloat32(off + 4, k.x, true);
    dv.setFloat32(off + 8, k.y, true);
    dv.setFloat32(off + 12, k.z, true);
    dv.setFloat32(off + 16, k.gaitPhase ?? 0, true);
    dv.setInt16(off + 20, k.yawQ ?? 0, true);
    dv.setInt16(off + 22, 0, true);
    dv.setInt16(off + 24, 0, true);
    dv.setInt8(off + 26, 30);
    dv.setInt8(off + 27, 0);
    dv.setInt8(off + 28, 0);
    dv.setInt8(off + 29, 0);
    dv.setUint8(off + 30, k.r ?? 200);
    dv.setUint8(off + 31, k.g ?? 120);
    dv.setUint8(off + 32, k.b ?? 60);
    dv.setUint8(off + 33, 0x05);
    dv.setUint8(off + 34, k.flags ?? 0x01);
    dv.setUint8(off + 35, k.hpU8 ?? 255);
    dv.setUint16(off + 36, k.groupId16 ?? 0, true);
    dv.setUint8(off + 38, k.socialPacked ?? 0);
    dv.setUint8(off + 39, 0);
    off += 40;
  }

  // Section C_Macro: 8 B each
  dv.setUint32(off, macroEntities.length, true);
  off += 4;
  if (hasMacro) {
    for (const m of macroEntities) {
      dv.setUint16(off + 0, Math.round((m.xNorm ?? 0.5) * 65535), true);
      dv.setUint16(off + 2, Math.round((m.yNorm ?? 0.5) * 65535), true);
      dv.setUint16(off + 4, ((m.zQ11 ?? 500) & 0x07ff) | (((m.yawQ5 ?? 0) & 0x1f) << 11), true);
      dv.setUint16(off + 6, m.rgb444 ?? 0x0f84, true);
      off += 8;
    }
  }

  // Section D: Latches (33 B)
  dv.setUint32(off, latches.length, true);
  off += 4;
  for (const l of latches) {
    dv.setBigUint64(off + 0, BigInt(l.id ?? 1n), true);
    dv.setFloat32(off + 8, l.ax, true);
    dv.setFloat32(off + 12, l.ay, true);
    dv.setFloat32(off + 16, l.az, true);
    dv.setFloat32(off + 20, l.bx, true);
    dv.setFloat32(off + 24, l.by, true);
    dv.setFloat32(off + 28, l.bz, true);
    dv.setUint8(off + 32, l.type ?? 1);
    off += 33;
  }

  // Section E: Social links (33 B)
  dv.setUint32(off, socialLinks.length, true);
  off += 4;
  for (const sl of socialLinks) {
    dv.setBigUint64(off + 0, BigInt(sl.id ?? 1n), true);
    dv.setFloat32(off + 8, sl.ax, true);
    dv.setFloat32(off + 12, sl.ay, true);
    dv.setFloat32(off + 16, sl.az, true);
    dv.setFloat32(off + 20, sl.bx, true);
    dv.setFloat32(off + 24, sl.by, true);
    dv.setFloat32(off + 28, sl.bz, true);
    dv.setUint8(off + 32, sl.type ?? 2);
    off += 33;
  }

  // Section F: MicroFauna (8 B)
  dv.setUint32(off, microFauna.length, true);
  off += 4;
  for (const mf of microFauna) {
    dv.setUint16(off + 0, mf.xq ?? 16000, true);
    dv.setUint16(off + 2, mf.yq ?? 16000, true);
    dv.setUint16(off + 4, mf.zq ?? 12000, true);
    dv.setInt8(off + 6, mf.yawI8 ?? 0);
    dv.setUint8(off + 7, mf.guildPhase ?? 0);
    off += 8;
  }

  // Section G: WorldEffects (36 B)
  dv.setUint32(off, worldEffects.length, true);
  off += 4;
  for (const ef of worldEffects) {
    dv.setUint8(off + 0, ef.kind ?? 5); // 5 = AcousticRing
    dv.setUint8(off + 1, ef.flags ?? 0);
    dv.setUint8(off + 2, ef.ageU8 ?? 64);
    dv.setUint8(off + 3, 255);
    dv.setUint8(off + 4, 200);
    dv.setUint8(off + 5, 80);
    dv.setUint16(off + 6, 0, true);
    dv.setFloat32(off + 8, ef.x, true);
    dv.setFloat32(off + 12, ef.y, true);
    dv.setFloat32(off + 16, ef.z, true);
    dv.setFloat32(off + 20, ef.bx ?? 0, true);
    dv.setFloat32(off + 24, ef.by ?? 0, true);
    dv.setFloat32(off + 28, ef.bz ?? 0, true);
    dv.setFloat32(off + 32, ef.radius ?? 14, true);
    off += 36;
  }

  // Section H: WorldObjects (32 B)
  dv.setUint32(off, worldObjects.length, true);
  off += 4;
  for (const wo of worldObjects) {
    dv.setUint32(off + 0, wo.id ?? 1, true);
    dv.setUint8(off + 4, wo.kind ?? 1); // 1 = Egg
    dv.setUint8(off + 5, wo.flags ?? 0);
    dv.setUint8(off + 6, 128);
    dv.setUint8(off + 7, 220);
    dv.setUint8(off + 8, 220);
    dv.setUint8(off + 9, 180);
    dv.setUint16(off + 10, 50, true);
    dv.setFloat32(off + 12, wo.x, true);
    dv.setFloat32(off + 16, wo.y, true);
    dv.setFloat32(off + 20, wo.z, true);
    dv.setFloat32(off + 24, wo.radius ?? 2.5, true);
    dv.setFloat32(off + 28, 1.0, true);
    off += 32;
  }

  assert.equal(off, totalBytes);
  return u8;
}

function encodeFieldSnapshot({
  mask = FIELD_LAYER.PLANT | FIELD_LAYER.PHERO0,
  ovW = 128,
  ovH = 128,
  tick = 42n,
  plantVal = 200,
  phero0Val = 177,
} = {}) {
  const ovN = ovW * ovH;
  let total = 20;
  for (let b = 0; b < 7; ++b) {
    if ((mask & (1 << b)) !== 0) total += ovN;
  }
  const buf = new ArrayBuffer(total);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  dv.setUint8(0, WIRE_MSG.FIELD_SNAPSHOT);
  dv.setUint8(1, WIRE_PROTOCOL_VERSION);
  dv.setUint8(2, mask);
  dv.setUint8(3, 1);
  dv.setUint32(4, ovW, true);
  dv.setUint32(8, ovH, true);
  dv.setBigUint64(12, BigInt(tick), true);

  let off = 20;
  for (let b = 0; b < 7; ++b) {
    if ((mask & (1 << b)) === 0) continue;
    const fillVal = b === 0 ? plantVal : (b === 4 ? phero0Val : b * 20);
    u8.fill(fillVal, off, off + ovN);
    off += ovN;
  }
  return u8;
}

function encodeTerrainPatch({
  gridWidth = 128,
  gridHeight = 128,
  x0 = 10,
  y0 = 10,
  rw = 4,
  rh = 4,
  heightQ16 = 60000,
  biome = 6,
  maxFlow = 3.0,
} = {}) {
  const n = rw * rh;
  const buf = new ArrayBuffer(24 + n * 7);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);

  dv.setUint8(0, WIRE_MSG.TERRAIN_PATCH);
  dv.setUint8(1, WIRE_PROTOCOL_VERSION);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, gridWidth, true);
  dv.setUint32(8, gridHeight, true);
  dv.setUint16(12, x0, true);
  dv.setUint16(14, y0, true);
  dv.setUint16(16, rw, true);
  dv.setUint16(18, rh, true);
  dv.setFloat32(20, maxFlow, true);

  let off = 24;
  for (let i = 0; i < n; ++i) {
    dv.setUint16(off, heightQ16, true);
    off += 2;
  }
  u8.fill(biome, off, off + n); off += n;
  u8.fill(100, off, off + n); off += n;
  u8.fill(12, off, off + n); off += n;
  u8.fill(5, off, off + n); off += n;
  u8.fill(0, off, off + n); off += n;
  return u8;
}

describe('WasmClientCore real wasm32 end-to-end tests', () => {
  it('fails loudly when fetch returns HTTP error', async () => {
    installWasmFetchStub(wasmBytes, 404);
    try {
      const core = new WasmClientCore();
      await assert.rejects(() => core.init(131072, '/wasm/client_core.wasm'), /HTTP 404/);
      assert.equal(core.ready, false);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('exercises ABI offsets, >32-bit tick/IDs, ingest, buildFrame, chunks, herds, textures, raycast & memory resync', async () => {
    installWasmFetchStub(wasmBytes, 200);
    try {
      const core = new WasmClientCore();
      assert.equal(await core.init(131072, '/wasm/client_core.wasm'), true);
      assert.equal(core.ready, true);
      assert.equal(core.exports.cc_wasm_get_last_error(), 0);

      // 1. WORLD_INIT (1024x1024 bounded world, 128x128 grid -> 2x2 terrain chunks)
      // Elevated slope on east side (height ~0.75 * 100 = 75) and underwater basin on west (0.20 * 100 = 20 < seaZ=40).
      const initPkt = encodeWorldInit({
        worldEpoch: 11,
        topology: 1,
        worldWidth: 1024,
        worldHeight: 1024,
        gridWidth: 128,
        gridHeight: 128,
        seaLevel: 0.4,
        terrainHeightScale: 100,
        biomeTarget: 7,
        weatherIntensity: 1.5,
        heightFn: (gx) => (gx >= 64 ? 0.75 : 0.2),
        biomeFn: (gx) => (gx >= 64 ? 4 : 0),
      });
      assert.equal(core.ingestBinary(initPkt, 10.0), WASM_INGEST.WORLD_INIT);

      let desc = core.getFrameDesc();
      assert.equal(desc.worldEpoch, 11);
      assert.equal(desc.worldWidth, 1024);
      assert.equal(desc.worldHeight, 1024);
      assert.equal(desc.terrainHeightScale, 100);
      assert.equal(desc.seaLevelZ, 40);
      assert.equal(desc.gridWidth, 128);
      assert.equal(desc.gridHeight, 128);
      assert.equal(desc.terrainChunkCols, 2);
      assert.equal(desc.terrainChunkRows, 2);
      assert.equal(desc.biomeTarget, 7);
      assert.ok(Math.abs(desc.weatherIntensity - 1.5) < 1e-4);
      assert.equal(
        desc.texDirtyMask,
        WASM_TEX_DIRTY.ECO | WASM_TEX_DIRTY.PHERO | WASM_TEX_DIRTY.HEIGHT
      );

      // Texture views & dirty mask clearing
      const hTex = core.getHeightRgba();
      assert.equal(hTex.width, 128);
      assert.equal(hTex.height, 128);
      assert.equal(hTex.data.length, 128 * 128 * 4);
      assert.equal(hTex.data[3], 255);
      core.clearTexDirty(WASM_TEX_DIRTY.ECO | WASM_TEX_DIRTY.PHERO | WASM_TEX_DIRTY.HEIGHT);
      assert.equal(core.getFrameDesc().texDirtyMask, 0);

      // sampleHeight & raycastTerrain (land hit, sea-level fallback outside bounded box, and miss upward)
      const landZ = core.sampleHeight(768, 512);
      const seaBasinZ = core.sampleHeight(128, 512);
      assert.ok(Math.abs(landZ - 75) < 0.25, `expected ~75, got ${landZ}`);
      assert.ok(Math.abs(seaBasinZ - 20) < 0.25, `expected ~20, got ${seaBasinZ}`);

      const hitLand = core.raycastTerrain(768, 512, 300, 0, 0, -1);
      assert.ok(hitLand);
      assert.equal(hitLand.hitTerrain, true);
      assert.ok(Math.abs(hitLand.z - landZ) < 0.5);

      const hitSeaFallback = core.raycastTerrain(-40, 512, 200, 0, 0, -1);
      assert.ok(hitSeaFallback);
      assert.equal(hitSeaFallback.hitTerrain, false);
      assert.ok(Math.abs(hitSeaFallback.z - 40) < 1e-3);

      const missUp = core.raycastTerrain(512, 512, 200, 0, 0, 1);
      assert.equal(missUp, null);

      // 2. FRAME_DELTA with >32-bit tick & >32-bit entity IDs, multi-organ creature, herd, macro, micro, effects, objects
      const bigTick = (5n << 32n) | 0x12345678n;
      const selIdBigInt = (3n << 32n) | 0x80000042n;
      const selIdNum = Number(selIdBigInt);
      const mateIdBigInt = (3n << 32n) | 0x80000043n;

      const delta1 = encodeFrameDelta({
        tick: bigTick,
        frameSeq: 7,
        worldEpoch: 11,
        aliveCount: 3,
        structEntities: [
          {
            slot: 2,
            id: selIdBigInt,
            segments: [
              { parentIdx: -1, organType: 0, lengthQ: 90, rxQ: 80, ryQ: 80 }, // Core
              { parentIdx: 0, organType: 5, lengthQ: 40, rxQ: 35, ryQ: 35 },  // Eye (emits stalk + gem)
              { parentIdx: 0, organType: 12, lengthQ: 85, rxQ: 90, ryQ: 25 }, // Wing
            ],
          },
          {
            slot: 5,
            id: mateIdBigInt,
            segments: [{ parentIdx: -1, organType: 0, lengthQ: 80, rxQ: 70, ryQ: 70 }],
          },
        ],
        kinEntities: [
          {
            slot: 2,
            x: 300,
            y: 300,
            z: 50,
            flags: 0x41, // alive | in_group
            groupId16: 42,
            socialPacked: 3 << 2, // social_role = 3 (Hunter)
          },
          {
            slot: 5,
            x: 340,
            y: 320,
            z: 50,
            flags: 0x41, // alive | in_group
            groupId16: 42,
            socialPacked: 4 << 2, // social_role = 4 (Alpha)
          },
        ],
        macroEntities: [{ xNorm: 0.5, yNorm: 0.5, zQ11: 400, yawQ5: 4 }],
        latches: [{ id: selIdBigInt, ax: 300, ay: 300, az: 50, bx: 310, by: 305, bz: 52, type: 2 }],
        socialLinks: [{ id: selIdBigInt, ax: 300, ay: 300, az: 50, bx: 340, by: 320, bz: 50, type: 2 }],
        microFauna: [{ xq: 20000, yq: 20000, zq: 15000 }],
        worldEffects: [{ kind: 5, x: 320, y: 310, z: 50, radius: 16 }],
        worldObjects: [{ id: 99, kind: 1, x: 315, y: 315, z: 48, radius: 2.5 }],
      });

      assert.equal(core.ingestBinary(delta1, 100.0), WASM_INGEST.FRAME_DELTA);
      desc = core.getFrameDesc();
      assert.equal(desc.tick, Number(bigTick));
      assert.equal(desc.frameSeq, 7);
      assert.equal(desc.aliveCount, 3);
      assert.equal(desc.weatherKind, 2);
      assert.equal(desc.frontKind, 255);

      const pose1 = core.getEntityPose(selIdNum, 100.0);
      assert.ok(pose1);
      assert.ok(Math.abs(pose1[0] - 300) < 1e-3);
      assert.ok(Math.abs(pose1[1] - 300) < 1e-3);
      assert.ok(Math.abs(pose1[2] - 50) < 1e-3);

      // Build frame & verify chunk visibility, herd labels, organs, macro, micro, world objects, effects & lines
      const vp = buildTopDownOrthoVp(512, 512, 700, 700, 1200);
      core.setBrushState(1, 320, 320, 24, 0xff00ff00);
      core.setVisionState(1, 80, 0.7, 0.5, 0.1, 0.0);
      desc = core.buildFrame(
        100.0,
        vp,
        [320, 320, 400],
        0.5,
        WASM_QUALITY.PIXEL_2X,
        WASM_OVERLAY.SOCIAL | WASM_OVERLAY.VISION | WASM_OVERLAY.ACOUSTICS,
        selIdNum
      );

      assert.ok(desc.organTotalCount >= 5); // Core + Eye(2) + Wing + MateCore
      assert.equal(desc.macroCount, 1);
      assert.equal(desc.microCount, 1);
      assert.equal(desc.worldObjCounts[1], 1);
      assert.equal(desc.effectCounts[1], 1);
      assert.ok(desc.lineVertCount > 0);
      assert.ok(desc.visibleChunkCount >= 1);

      const visChunks = core.getVisibleChunksU16();
      assert.ok(visChunks && visChunks.length === desc.visibleChunkCount * 4);
      const cx0 = visChunks[0];
      const cy0 = visChunks[1];
      const lod0 = visChunks[2];
      assert.equal(core.isTerrainChunkDirty(cx0, cy0), true);
      const vcnt = core.buildTerrainChunkMesh(cx0, cy0, lod0);
      assert.ok(vcnt > 0);
      assert.equal(core.isTerrainChunkDirty(cx0, cy0), false);
      const chunkVerts = core.getSliceF32(desc.terrainChunkVertPtr, vcnt * 5);
      assert.ok(chunkVerts && chunkVerts.length === vcnt * 5);
      assert.ok(Number.isFinite(chunkVerts[0]) && Number.isFinite(chunkVerts[2]));

      const herds = core.getHerdLabels();
      assert.equal(herds.length, 1);
      assert.equal(herds[0].groupId, 42);
      assert.equal(herds[0].groupSize, 2);
      assert.equal(herds[0].hasHunter, true);
      assert.ok(Math.abs(herds[0].x - 320) < 1e-2);

      // 3. Incremental delta: move selIdBigInt -> verify interpolation & remove slot 5 -> verify removed
      const delta2 = encodeFrameDelta({
        tick: bigTick + 1n,
        frameSeq: 8,
        worldEpoch: 11,
        simFlags: 0x10, // incremental (not keyframe), has_macro
        aliveCount: 2,
        removedSlots: [5],
        structEntities: [],
        kinEntities: [
          { slot: 2, x: 330, y: 310, z: 50, flags: 0x01 },
        ],
        macroEntities: [],
      });
      assert.equal(core.ingestBinary(delta2, 140.0), WASM_INGEST.FRAME_DELTA);
      assert.equal(core.getEntityPose(Number(mateIdBigInt), 140.0), null);
      const poseMid = core.getEntityPose(selIdNum, 155.0);
      assert.ok(poseMid);
      assert.ok(poseMid[0] > 300 && poseMid[0] <= 330, `expected interpolated x in (300,330], got ${poseMid[0]}`);

      // 4. FIELD_SNAPSHOT & texture readback + clearTexDirty
      const fieldPkt = encodeFieldSnapshot({
        mask: FIELD_LAYER.PLANT | FIELD_LAYER.PHERO0,
        ovW: 128,
        ovH: 128,
        plantVal: 211,
        phero0Val: 189,
      });
      assert.equal(core.ingestBinary(fieldPkt, 160.0), WASM_INGEST.FIELD_SNAPSHOT);
      assert.equal(
        core.getFrameDesc().texDirtyMask & (WASM_TEX_DIRTY.ECO | WASM_TEX_DIRTY.PHERO),
        WASM_TEX_DIRTY.ECO | WASM_TEX_DIRTY.PHERO
      );
      const eco = core.getEcoRgba();
      const phero = core.getPheroRgba();
      assert.equal(eco.data[0], 211);
      assert.equal(phero.data[0], 189);
      core.clearTexDirty(WASM_TEX_DIRTY.ECO | WASM_TEX_DIRTY.PHERO);
      assert.equal(core.getFrameDesc().texDirtyMask, 0);

      // 5. TERRAIN_PATCH updates sampleHeight & marks affected chunk dirty
      const patchPkt = encodeTerrainPatch({
        gridWidth: 128,
        gridHeight: 128,
        x0: 8,
        y0: 8,
        rw: 4,
        rh: 4,
        heightQ16: 65535,
      });
      assert.equal(core.ingestBinary(patchPkt, 170.0), WASM_INGEST.TERRAIN_PATCH);
      assert.ok((core.getFrameDesc().texDirtyMask & WASM_TEX_DIRTY.HEIGHT) !== 0);
      assert.equal(core.isTerrainChunkDirty(0, 0), true);
      const patchedZ = core.sampleHeight((9.5 / 128) * 1024, (9.5 / 128) * 1024);
      assert.ok(Math.abs(patchedZ - 100) < 0.25, `expected ~100 after patch, got ${patchedZ}`);

      // 6. Malformed packet rejection leaves valid state intact
      assert.equal(core.ingestBinary(new Uint8Array(0), 180.0), WASM_INGEST.INVALID);
      assert.equal(core.ingestBinary(new Uint8Array([1, 99, 0, 0]), 180.0), WASM_INGEST.INVALID);
      const badVer = delta2.slice();
      badVer[1] = 3;
      assert.equal(core.ingestBinary(badVer, 180.0), WASM_INGEST.INVALID);
      const truncInit = initPkt.slice(0, 50);
      assert.equal(core.ingestBinary(truncInit, 180.0), WASM_INGEST.INVALID);
      const badPatch = encodeTerrainPatch({ x0: 126, y0: 0, rw: 4, rh: 2 }); // x0+rw = 130 > 128
      assert.equal(core.ingestBinary(badPatch, 180.0), WASM_INGEST.INVALID);
      // Confirm state not poisoned
      assert.equal(core.getFrameDesc().tick, Number(bigTick + 1n));
      assert.ok(core.getEntityPose(selIdNum, 180.0) !== null);

      // 7. Linear memory growth (> 1 MiB initial packet_cap) triggers _syncMemory() view refresh
      const bufBefore = core.memory.buffer;
      const hugeMacroDelta = encodeFrameDelta({
        tick: bigTick + 2n,
        frameSeq: 9,
        worldEpoch: 11,
        simFlags: 0x10,
        aliveCount: 140000,
        macroEntities: Array.from({ length: 140000 }, (_, idx) => ({
          xNorm: (idx % 100) / 100,
          yNorm: ((idx / 100) % 100) / 100,
          zQ11: 400,
          yawQ5: 0,
        })),
      });
      assert.ok(hugeMacroDelta.byteLength > 1048576);
      assert.equal(core.ingestBinary(hugeMacroDelta, 200.0), WASM_INGEST.FRAME_DELTA);
      assert.notEqual(core.memory.buffer, bufBefore, 'expected WASM linear memory to grow');
      assert.equal(core.U8.buffer, core.memory.buffer);
      assert.equal(core.F32.buffer, core.memory.buffer);
      assert.equal(core.U32.buffer, core.memory.buffer);
      assert.equal(core.getFrameDesc().tick, Number(bigTick + 2n));
      assert.equal(core.exports.cc_wasm_get_last_error(), 0);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});
