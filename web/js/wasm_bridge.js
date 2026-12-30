// Zero-dependency ES-Module bridge for the freestanding C++20 WASM Client Core.
// Automatically refreshes cached linear-memory typed views whenever WASM memory grows.

export const WASM_INGEST = {
  INVALID: 0,
  WORLD_INIT: 1,
  FRAME_DELTA: 2,
  FIELD_SNAPSHOT: 3,
  TERRAIN_PATCH: 4,
};

export const WASM_OVERLAY = {
  BIOME: 1 << 0,
  NUTRIENT: 1 << 1,
  TEMP: 1 << 2,
  FLOW: 1 << 3,
  PHERO: 1 << 4,
  VISION: 1 << 5,
  SOCIAL: 1 << 6,
  ACOUSTICS: 1 << 7,
};

export const WASM_TEX_DIRTY = {
  ECO: 1 << 0,
  PHERO: 1 << 1,
  HEIGHT: 1 << 2,
};

export const WASM_QUALITY = {
  PIXEL_2X: 0,
  PIXEL_3X: 1,
  CRISP_1X: 2,
};

const SCRATCH_VP_BYTE_OFF = 0;    // 16 floats (64 B)
const SCRATCH_EYE_BYTE_OFF = 64;  // 3 floats (12 B)
const SCRATCH_POSE_BYTE_OFF = 80; // 7 floats (28 B)
const SCRATCH_HIT_BYTE_OFF = 112; // 4 floats (16 B)
const SCRATCH_W_BYTE_OFF = 128;   // 1 u32 (4 B)
const SCRATCH_H_BYTE_OFF = 132;   // 1 u32 (4 B)

async function instantiateClientCoreWasm(wasmUrl) {
  const imports = {};
  if (typeof WebAssembly.instantiateStreaming === 'function') {
    try {
      const resp = fetch(wasmUrl);
      return await WebAssembly.instantiateStreaming(resp, imports);
    } catch (_) {
      // Fall back to ArrayBuffer instantiation if streaming fails (e.g. MIME/cache edge cases)
    }
  }
  const res = await fetch(wasmUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${wasmUrl}: HTTP ${res.status}`);
  }
  const bytes = await res.arrayBuffer();
  return await WebAssembly.instantiate(bytes, imports);
}

export class WasmClientCore {
  constructor() {
    this.instance = null;
    this.exports = null;
    this.memory = null;
    this._lastBuf = null;
    this.U8 = null;
    this.U16 = null;
    this.I32 = null;
    this.U32 = null;
    this.F32 = null;
    this._scratchPtr = 0;
    this._descPtr = 0;
    this._ready = false;

    // Reusable zero-GC frame descriptor object populated by getFrameDesc()
    this._desc = {
      tick: 0,
      frameSeq: 0,
      worldEpoch: 0,
      aliveCount: 0,
      simFlags: 0,
      speedX10: 10,
      measuredTps: 0,
      sunlight: 1,
      tempOffset: 0,
      dayPhase: 0,
      seasonPhase: 0,
      seaLevelZ: 0,
      worldWidth: 0,
      worldHeight: 0,
      terrainHeightScale: 0,
      maxFlow: 1,
      gridWidth: 0,
      gridHeight: 0,
      overlayWidth: 0,
      overlayHeight: 0,
      topology: 0,
      mapPreset: 0,
      startOrigin: 0,
      texDirtyMask: 0,
      terrainChunkCols: 0,
      terrainChunkRows: 0,
      visibleChunkCount: 0,
      visibleChunksPtr: 0,
      terrainChunkVertPtr: 0,
      organInstPtr: 0,
      organTotalCount: 0,
      organOffsets: new Uint32Array(11),
      organCounts: new Uint32Array(11),
      macroInstPtr: 0,
      macroCount: 0,
      shadowInstPtr: 0,
      shadowCount: 0,
      microInstPtr: 0,
      microCount: 0,
      floraInstPtr: 0,
      floraOffsets: new Uint32Array(4),
      floraCounts: new Uint32Array(4),
      worldObjInstPtr: 0,
      worldObjOffsets: new Uint32Array(3),
      worldObjCounts: new Uint32Array(3),
      effectInstPtr: 0,
      effectOffsets: new Uint32Array(2),
      effectCounts: new Uint32Array(2),
      lineVertPtr: 0,
      lineVertCount: 0,
      herdLabelsPtr: 0,
      herdLabelCount: 0,
      biomeTarget: 0,
      weatherKind: 0,
      weatherModeFlags: 0x80,
      weatherIntensity: 1.0,
      cloudCover: 0.08,
      precipIntensity: 0.0,
      snowFrac: 0.0,
      fogDensity: 0.0,
      lightningFlash: 0.0,
      windVx: 0.0,
      windVy: 0.0,
      frontX: 0.0,
      frontY: 0.0,
      frontRadius: 0.0,
      frontKind: 255,
    };
    this._herdPool = [];
  }

  get ready() {
    return this._ready;
  }

  _syncMemory() {
    const buf = this.memory.buffer;
    if (this._lastBuf !== buf) {
      this._lastBuf = buf;
      this.U8 = new Uint8Array(buf);
      this.U16 = new Uint16Array(buf);
      this.I32 = new Int32Array(buf);
      this.U32 = new Uint32Array(buf);
      this.F32 = new Float32Array(buf);
    }
  }

  async init(maxEntities = 131072, wasmUrl = '/wasm/client_core.wasm') {
    if (!this.instance) {
      const instantiated = await instantiateClientCoreWasm(wasmUrl);
      this.instance = instantiated.instance;
      this.exports = this.instance.exports;
      this.memory = this.exports.memory;
      this._syncMemory();
    }
    const ok = this.exports.cc_wasm_init(maxEntities >>> 0);
    this._syncMemory();
    if (!ok) {
      throw new Error('cc_wasm_init failed to allocate linear arena');
    }
    this._scratchPtr = this.exports.cc_wasm_scratch_ptr() >>> 0;
    this._descPtr = this.exports.cc_wasm_get_frame_desc() >>> 0;
    this._ready = true;
    return true;
  }

  ingestBinary(arrayBuffer, nowMs = performance.now()) {
    if (!this._ready) return WASM_INGEST.INVALID;
    const src = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
    const len = src.byteLength >>> 0;
    if (len === 0) return WASM_INGEST.INVALID;
    const dstPtr = this.exports.cc_wasm_packet_buf_ptr(len) >>> 0;
    this._syncMemory();
    if (!dstPtr) return WASM_INGEST.INVALID;
    this.U8.set(src, dstPtr);
    const res = this.exports.cc_wasm_ingest_packet(len, nowMs);
    this._syncMemory();
    return res;
  }

  setBrushState(active, wx, wy, radius, rgbaPacked) {
    if (!this._ready) return;
    this.exports.cc_wasm_set_brush_state(active ? 1 : 0, wx, wy, radius, rgbaPacked >>> 0);
  }

  setVisionState(active, maxRange, halfFov, hitDist = 1.0, hitRelAngle = 0.0, hitRelPitch = 0.0) {
    if (!this._ready) return;
    this.exports.cc_wasm_set_vision_state(
      active ? 1 : 0,
      maxRange,
      halfFov,
      hitDist,
      hitRelAngle,
      hitRelPitch
    );
  }

  buildFrame(nowMs, viewProj16, camEye3, pxPerUnit, qualityMode, overlayFlags, selectedId = 0) {
    if (!this._ready) return null;
    this._syncMemory();
    const vpPtr = (this._scratchPtr + SCRATCH_VP_BYTE_OFF) >>> 0;
    const eyePtr = (this._scratchPtr + SCRATCH_EYE_BYTE_OFF) >>> 0;
    this.F32.set(viewProj16, vpPtr >>> 2);
    const eyeOff = eyePtr >>> 2;
    this.F32[eyeOff] = camEye3[0];
    this.F32[eyeOff + 1] = camEye3[1];
    this.F32[eyeOff + 2] = camEye3[2];

    const idNum = Number(selectedId) || 0;
    const idLo = idNum > 0 ? (idNum >>> 0) : 0;
    const idHi = idNum > 0 ? (Math.floor(idNum / 4294967296) >>> 0) : 0;

    this.exports.cc_wasm_build_frame(
      nowMs,
      vpPtr,
      eyePtr,
      pxPerUnit,
      qualityMode >>> 0,
      overlayFlags >>> 0,
      idLo,
      idHi
    );
    this._syncMemory();
    return this.getFrameDesc();
  }

  getFrameDesc() {
    if (!this._ready) return null;
    this._syncMemory();
    const b32 = this._descPtr >>> 2;
    const u32 = this.U32;
    const f32 = this.F32;
    const d = this._desc;

    d.tick = u32[b32] + u32[b32 + 1] * 4294967296;
    d.frameSeq = u32[b32 + 2];
    d.worldEpoch = u32[b32 + 3];
    d.aliveCount = u32[b32 + 4];
    d.simFlags = u32[b32 + 5];
    d.speedX10 = u32[b32 + 6];
    d.measuredTps = f32[b32 + 7];
    d.sunlight = f32[b32 + 8];
    d.tempOffset = f32[b32 + 9];
    d.dayPhase = f32[b32 + 10];
    d.seasonPhase = f32[b32 + 11];
    d.seaLevelZ = f32[b32 + 12];
    d.worldWidth = f32[b32 + 13];
    d.worldHeight = f32[b32 + 14];
    d.terrainHeightScale = f32[b32 + 15];
    d.maxFlow = f32[b32 + 16];
    d.gridWidth = u32[b32 + 17];
    d.gridHeight = u32[b32 + 18];
    d.overlayWidth = u32[b32 + 19];
    d.overlayHeight = u32[b32 + 20];
    d.topology = u32[b32 + 21];
    d.mapPreset = u32[b32 + 22];
    d.startOrigin = u32[b32 + 23];
    d.texDirtyMask = u32[b32 + 24];
    d.terrainChunkCols = u32[b32 + 25];
    d.terrainChunkRows = u32[b32 + 26];
    d.visibleChunkCount = u32[b32 + 27];
    d.visibleChunksPtr = u32[b32 + 28];
    d.terrainChunkVertPtr = u32[b32 + 29];
    d.organInstPtr = u32[b32 + 30];
    d.organTotalCount = u32[b32 + 31];
    for (let i = 0; i < 11; ++i) {
      d.organOffsets[i] = u32[b32 + 32 + i];
      d.organCounts[i] = u32[b32 + 43 + i];
    }
    d.macroInstPtr = u32[b32 + 54];
    d.macroCount = u32[b32 + 55];
    d.shadowInstPtr = u32[b32 + 56];
    d.shadowCount = u32[b32 + 57];
    d.microInstPtr = u32[b32 + 58];
    d.microCount = u32[b32 + 59];
    d.floraInstPtr = u32[b32 + 60];
    for (let i = 0; i < 4; ++i) {
      d.floraOffsets[i] = u32[b32 + 61 + i];
      d.floraCounts[i] = u32[b32 + 65 + i];
    }
    d.worldObjInstPtr = u32[b32 + 69];
    for (let i = 0; i < 3; ++i) {
      d.worldObjOffsets[i] = u32[b32 + 70 + i];
      d.worldObjCounts[i] = u32[b32 + 73 + i];
    }
    d.effectInstPtr = u32[b32 + 76];
    for (let i = 0; i < 2; ++i) {
      d.effectOffsets[i] = u32[b32 + 77 + i];
      d.effectCounts[i] = u32[b32 + 79 + i];
    }
    d.lineVertPtr = u32[b32 + 81];
    d.lineVertCount = u32[b32 + 82];
    d.herdLabelsPtr = u32[b32 + 83];
    d.herdLabelCount = u32[b32 + 84];
    d.biomeTarget = u32[b32 + 85];
    d.weatherKind = u32[b32 + 86];
    d.weatherModeFlags = u32[b32 + 87];
    d.weatherIntensity = f32[b32 + 88];
    d.cloudCover = f32[b32 + 89];
    d.precipIntensity = f32[b32 + 90];
    d.snowFrac = f32[b32 + 91];
    d.fogDensity = f32[b32 + 92];
    d.lightningFlash = f32[b32 + 93];
    d.windVx = f32[b32 + 94];
    d.windVy = f32[b32 + 95];
    d.frontX = f32[b32 + 96];
    d.frontY = f32[b32 + 97];
    d.frontRadius = f32[b32 + 98];
    d.frontKind = u32[b32 + 99];
    return d;
  }

  isTerrainChunkDirty(cx, cy) {
    if (!this._ready) return false;
    return this.exports.cc_wasm_is_terrain_chunk_dirty(cx >>> 0, cy >>> 0) !== 0;
  }

  buildTerrainChunkMesh(cx, cy, lod) {
    if (!this._ready) return 0;
    const vcnt = this.exports.cc_wasm_build_terrain_chunk_mesh(cx >>> 0, cy >>> 0, lod >>> 0) >>> 0;
    this._syncMemory();
    return vcnt;
  }

  _readTexRgba(fn) {
    if (!this._ready) return null;
    const wPtr = (this._scratchPtr + SCRATCH_W_BYTE_OFF) >>> 0;
    const hPtr = (this._scratchPtr + SCRATCH_H_BYTE_OFF) >>> 0;
    const ptr = fn(wPtr, hPtr) >>> 0;
    this._syncMemory();
    const width = this.U32[wPtr >>> 2];
    const height = this.U32[hPtr >>> 2];
    if (!ptr || width === 0 || height === 0) return null;
    const byteLen = width * height * 4;
    return {
      width,
      height,
      data: this.U8.subarray(ptr, ptr + byteLen),
    };
  }

  getEcoRgba() {
    return this._readTexRgba((w, h) => this.exports.cc_wasm_get_eco_rgba_ptr(w, h));
  }

  getPheroRgba() {
    return this._readTexRgba((w, h) => this.exports.cc_wasm_get_phero_rgba_ptr(w, h));
  }

  getHeightRgba() {
    return this._readTexRgba((w, h) => this.exports.cc_wasm_get_height_rgba_ptr(w, h));
  }

  clearTexDirty(mask) {
    if (!this._ready) return;
    this.exports.cc_wasm_clear_tex_dirty(mask >>> 0);
  }

  getVisibleChunksU16() {
    const d = this.getFrameDesc();
    if (!d || d.visibleChunkCount === 0 || !d.visibleChunksPtr) return null;
    const off16 = d.visibleChunksPtr >>> 1;
    return this.U16.subarray(off16, off16 + d.visibleChunkCount * 4);
  }

  getHerdLabels() {
    const d = this.getFrameDesc();
    if (!d || d.herdLabelCount === 0 || !d.herdLabelsPtr) return [];
    const cnt = d.herdLabelCount;
    const base32 = d.herdLabelsPtr >>> 2;
    const f32 = this.F32;
    const u32 = this.U32;
    while (this._herdPool.length < cnt) {
      this._herdPool.push({ x: 0, y: 0, z: 0, groupId: 0, groupSize: 0, hasHunter: false });
    }
    for (let i = 0; i < cnt; ++i) {
      const o = base32 + i * 6;
      const item = this._herdPool[i];
      item.x = f32[o];
      item.y = f32[o + 1];
      item.z = f32[o + 2];
      item.groupId = u32[o + 3];
      item.groupSize = u32[o + 4];
      item.hasHunter = u32[o + 5] !== 0;
    }
    return this._herdPool.slice(0, cnt);
  }

  getSliceF32(ptr, floatCount) {
    if (!this._ready || !ptr || floatCount <= 0) return null;
    this._syncMemory();
    const off = ptr >>> 2;
    return this.F32.subarray(off, off + floatCount);
  }

  getSliceU32(ptr, u32Count) {
    if (!this._ready || !ptr || u32Count <= 0) return null;
    this._syncMemory();
    const off = ptr >>> 2;
    return this.U32.subarray(off, off + u32Count);
  }

  getSliceU8(ptr, byteCount) {
    if (!this._ready || !ptr || byteCount <= 0) return null;
    this._syncMemory();
    const off = ptr >>> 0;
    return this.U8.subarray(off, off + byteCount);
  }

  sampleHeight(wx, wy) {
    if (!this._ready) return 0;
    return this.exports.cc_wasm_sample_height(wx, wy);
  }

  raycastTerrain(ox, oy, oz, dx, dy, dz) {
    if (!this._ready) return null;
    const hitPtr = (this._scratchPtr + SCRATCH_HIT_BYTE_OFF) >>> 0;
    const ok = this.exports.cc_wasm_raycast_terrain(ox, oy, oz, dx, dy, dz, hitPtr);
    this._syncMemory();
    if (!ok) return null;
    const o = hitPtr >>> 2;
    return {
      x: this.F32[o],
      y: this.F32[o + 1],
      z: this.F32[o + 2],
      hitTerrain: this.F32[o + 3] > 0.5,
    };
  }

  getEntityPose(id, nowMs = performance.now(), out = [0, 0, 0, 0, 0, 0, 0]) {
    if (!this._ready) return null;
    const idNum = Number(id) || 0;
    if (idNum <= 0) return null;
    const idLo = idNum >>> 0;
    const idHi = Math.floor(idNum / 4294967296) >>> 0;
    const posePtr = (this._scratchPtr + SCRATCH_POSE_BYTE_OFF) >>> 0;
    const ok = this.exports.cc_wasm_get_entity_pose(idLo, idHi, nowMs, posePtr);
    this._syncMemory();
    if (!ok) return null;
    const o = posePtr >>> 2;
    out[0] = this.F32[o];
    out[1] = this.F32[o + 1];
    out[2] = this.F32[o + 2];
    out[3] = this.F32[o + 3];
    out[4] = this.F32[o + 4];
    out[5] = this.F32[o + 5];
    out[6] = this.F32[o + 6];
    return out;
  }
}

export const wasmCore = new WasmClientCore();
