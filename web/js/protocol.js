// Binary WebSocket protocol decoder & connection manager for Critter Commons.

export const WIRE_MSG = {
  WORLD_INIT: 0x01,
  FRAME_DELTA: 0x02,
  FIELD_SNAPSHOT: 0x03,
};

export const FIELD_LAYER = {
  PLANT: 1 << 0,
  NUTRIENT: 1 << 1,
  DETRITUS: 1 << 2,
  TEMPERATURE: 1 << 3,
  PHERO0: 1 << 4,
  PHERO1: 1 << 5,
  PHERO2: 1 << 6,
  TERRAIN: 1 << 7,
};

export const CELL_NAMES = [
  'Core', 'Mouth', 'Spike', 'Armor', 'Muscle', 'Eye',
  'Photosynthesizer', 'Fat', 'Venom', 'Pheromone', 'Grip', 'SporeSac',
];

export const CELL_COLORS = [
  '#f59e0b', // 0 Core
  '#38bdf8', // 1 Mouth
  '#f43f5e', // 2 Spike
  '#94a3b8', // 3 Armor
  '#fb923c', // 4 Muscle
  '#f8fafc', // 5 Eye
  '#22c55e', // 6 Photosynthesizer
  '#fde047', // 7 Fat
  '#c084fc', // 8 Venom
  '#2dd4bf', // 9 Pheromone
  '#e879f9', // 10 Grip
  '#a3e635', // 11 SporeSac
];

export class WorldClientState {
  constructor() {
    this.world = null;
    this.entities = new Map(); // id (number) -> { id, speciesId, cellRadius, cells[], x, y, angle, r, g, b, glow, flags, hp }
    this.latches = [];         // { id, ax, ay, bx, by, type }
    this.fields = {
      width: 0,
      height: 0,
      rock: null,
      elevation: null,
      flowVx: null,
      flowVy: null,
      maxFlow: 1,
      plant: null,
      nutrient: null,
      detritus: null,
      temperature: null,
      phero0: null,
      phero1: null,
      phero2: null,
      dirtyMask: 0,
      terrainDirty: false,
    };
    this.frameMeta = {
      tick: 0,
      frameSeq: 0,
      worldEpoch: 0,
      paused: false,
      turbo: false,
      speedX10: 10,
      tps: 0,
      sunlight: 1,
      tempOffset: 0,
      dayPhase: 0,
      seasonPhase: 0,
      aliveCount: 0,
    };
  }

  decodeBinary(buffer) {
    const dv = new DataView(buffer);
    const bytes = new Uint8Array(buffer);
    if (dv.byteLength < 4) return null;

    const msgType = dv.getUint8(0);
    const version = dv.getUint8(1);
    if (version !== 1) return null;

    if (msgType === WIRE_MSG.WORLD_INIT) {
      return this._decodeWorldInit(dv, bytes);
    }
    if (msgType === WIRE_MSG.FRAME_DELTA) {
      return this._decodeFrameDelta(dv);
    }
    if (msgType === WIRE_MSG.FIELD_SNAPSHOT) {
      return this._decodeFieldSnapshot(dv, bytes);
    }
    return null;
  }

  _decodeWorldInit(dv, bytes) {
    if (dv.byteLength < 92) return null;
    const topology = dv.getUint8(2);
    const cfgFlags = dv.getUint8(3);
    const worldEpoch = dv.getUint32(4, true);
    const seed = Number(dv.getBigUint64(8, true));
    const worldWidth = dv.getFloat32(16, true);
    const worldHeight = dv.getFloat32(20, true);
    const gridWidth = dv.getUint32(24, true);
    const gridHeight = dv.getUint32(28, true);
    const hexCellRadius = dv.getFloat32(32, true);
    const eyeVisionRange = dv.getFloat32(36, true);
    const eyeHalfFov = dv.getFloat32(40, true);
    const baseTemperature = dv.getFloat32(44, true);
    const tempSeasonAmp = dv.getFloat32(48, true);
    const tempDayAmp = dv.getFloat32(52, true);
    const plantGrowthRate = dv.getFloat32(56, true);
    const plantCarryingCapacity = dv.getFloat32(60, true);
    const currentStrength = dv.getFloat32(64, true);
    const mutationRateScale = dv.getFloat32(68, true);
    const abiogenesisFloor = dv.getUint32(72, true);
    const maxEntities = dv.getUint32(76, true);
    const dayLengthTicks = dv.getUint32(80, true);
    const seasonLengthTicks = dv.getUint32(84, true);
    const maxFlow = dv.getFloat32(88, true);

    const n = gridWidth * gridHeight;
    if (dv.byteLength < 92 + n * 4) return null;

    this.world = {
      worldEpoch,
      seed,
      topology,
      enableEcology: (cfgFlags & 1) !== 0,
      enableReproduction: (cfgFlags & 2) !== 0,
      worldWidth,
      worldHeight,
      gridWidth,
      gridHeight,
      hexCellRadius,
      eyeVisionRange,
      eyeHalfFov,
      baseTemperature,
      tempSeasonAmp,
      tempDayAmp,
      plantGrowthRate,
      plantCarryingCapacity,
      currentStrength,
      mutationRateScale,
      abiogenesisFloor,
      maxEntities,
      dayLengthTicks,
      seasonLengthTicks,
    };

    this.entities.clear();
    this.latches = [];

    const f = this.fields;
    f.width = gridWidth;
    f.height = gridHeight;
    f.maxFlow = maxFlow;
    f.rock = new Uint8Array(bytes.subarray(92, 92 + n));
    f.elevation = new Uint8Array(bytes.subarray(92 + n, 92 + 2 * n));
    f.flowVx = new Int8Array(bytes.buffer.slice(bytes.byteOffset + 92 + 2 * n, bytes.byteOffset + 92 + 3 * n));
    f.flowVy = new Int8Array(bytes.buffer.slice(bytes.byteOffset + 92 + 3 * n, bytes.byteOffset + 92 + 4 * n));
    f.plant = new Uint8Array(n);
    f.nutrient = new Uint8Array(n);
    f.detritus = new Uint8Array(n);
    f.temperature = new Uint8Array(n);
    f.phero0 = new Uint8Array(n);
    f.phero1 = new Uint8Array(n);
    f.phero2 = new Uint8Array(n);
    f.dirtyMask = 0xFF;
    f.terrainDirty = true;

    return { type: 'world_init', world: this.world };
  }

  _decodeFrameDelta(dv) {
    if (dv.byteLength < 48 || !this.world) return null;
    const simFlags = dv.getUint8(2);
    const speedX10 = dv.getUint8(3);
    const isKeyframe = (simFlags & 4) !== 0;

    let off = 4;
    const tick = Number(dv.getBigUint64(off, true)); off += 8;
    const frameSeq = dv.getUint32(off, true); off += 4;
    const worldEpoch = dv.getUint32(off, true); off += 4;
    const tps = dv.getFloat32(off, true); off += 4;
    const sunlight = dv.getFloat32(off, true); off += 4;
    const tempOffset = dv.getFloat32(off, true); off += 4;
    const dayPhase = dv.getFloat32(off, true); off += 4;
    const seasonPhase = dv.getFloat32(off, true); off += 4;
    const aliveCount = dv.getUint32(off, true); off += 4;

    if (isKeyframe || worldEpoch !== this.frameMeta.worldEpoch) {
      this.entities.clear();
    }

    this.frameMeta = {
      tick,
      frameSeq,
      worldEpoch,
      paused: (simFlags & 1) !== 0,
      turbo: (simFlags & 2) !== 0,
      speedX10,
      tps,
      sunlight,
      tempOffset,
      dayPhase,
      seasonPhase,
      aliveCount,
    };

    // Section A: Removed entity IDs
    const removedCount = dv.getUint32(off, true); off += 4;
    for (let i = 0; i < removedCount; ++i) {
      const rid = Number(dv.getBigUint64(off, true)); off += 8;
      this.entities.delete(rid);
    }

    // Section B: Added / Structurally Changed Entities
    const structCount = dv.getUint32(off, true); off += 4;
    for (let i = 0; i < structCount; ++i) {
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const speciesId = dv.getUint32(off, true); off += 4;
      const grownCount = dv.getUint8(off); off += 1;
      const cellRadX10 = dv.getUint8(off); off += 1;
      off += 2; // padding

      const cells = new Array(grownCount);
      for (let c = 0; c < grownCount; ++c) {
        const lx = dv.getInt16(off, true) / 32.0; off += 2;
        const ly = dv.getInt16(off, true) / 32.0; off += 2;
        const cellType = dv.getUint8(off); off += 1;
        const ori = dv.getUint8(off); off += 1;
        const hp = dv.getUint8(off) / 255.0; off += 1;
        const param = dv.getUint8(off); off += 1;
        cells[c] = { lx, ly, type: cellType, ori, hp, param };
      }

      let ent = this.entities.get(id);
      if (!ent) {
        ent = {
          id, speciesId, cellRadius: cellRadX10 / 10.0, cells,
          x: 0, y: 0, angle: 0, r: 0.4, g: 0.8, b: 0.5, glow: 0, flags: 1, hp: 1,
        };
        this.entities.set(id, ent);
      } else {
        ent.speciesId = speciesId;
        ent.cellRadius = cellRadX10 / 10.0;
        ent.cells = cells;
      }
    }

    // Section C: Kinematic & Visual Updates
    const kinCount = dv.getUint32(off, true); off += 4;
    const invAngle = Math.PI / 32767.0;
    for (let i = 0; i < kinCount; ++i) {
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const x = dv.getFloat32(off, true); off += 4;
      const y = dv.getFloat32(off, true); off += 4;
      const angle = dv.getInt16(off, true) * invAngle; off += 2;
      const r = dv.getUint8(off) / 255.0; off += 1;
      const g = dv.getUint8(off) / 255.0; off += 1;
      const b = dv.getUint8(off) / 255.0; off += 1;
      const glow = dv.getUint8(off) / 255.0; off += 1;
      const flags = dv.getUint8(off); off += 1;
      const hp = dv.getUint8(off) / 255.0; off += 1;

      const ent = this.entities.get(id);
      if (ent) {
        ent.x = x;
        ent.y = y;
        ent.angle = angle;
        ent.r = r;
        ent.g = g;
        ent.b = b;
        ent.glow = glow;
        ent.flags = flags;
        ent.hp = hp;
      }
    }

    // Section D: Active Latch Tethers
    const latchCount = dv.getUint32(off, true); off += 4;
    this.latches = new Array(latchCount);
    for (let i = 0; i < latchCount; ++i) {
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const ax = dv.getFloat32(off, true); off += 4;
      const ay = dv.getFloat32(off, true); off += 4;
      const bx = dv.getFloat32(off, true); off += 4;
      const by = dv.getFloat32(off, true); off += 4;
      const type = dv.getUint8(off); off += 1;
      this.latches[i] = { id, ax, ay, bx, by, type };
    }

    return { type: 'frame_delta', meta: this.frameMeta };
  }

  _decodeFieldSnapshot(dv, bytes) {
    if (dv.byteLength < 20) return null;
    const mask = dv.getUint8(2);
    const gw = dv.getUint32(4, true);
    const gh = dv.getUint32(8, true);
    const n = gw * gh;
    const f = this.fields;
    if (f.width !== gw || f.height !== gh) return null;

    let off = 20;
    const copyLayer = (bit, prop) => {
      if ((mask & bit) !== 0 && off + n <= bytes.byteLength) {
        f[prop] = new Uint8Array(bytes.subarray(off, off + n));
        f.dirtyMask |= bit;
        off += n;
      }
    };

    copyLayer(FIELD_LAYER.PLANT, 'plant');
    copyLayer(FIELD_LAYER.NUTRIENT, 'nutrient');
    copyLayer(FIELD_LAYER.DETRITUS, 'detritus');
    copyLayer(FIELD_LAYER.TEMPERATURE, 'temperature');
    copyLayer(FIELD_LAYER.PHERO0, 'phero0');
    copyLayer(FIELD_LAYER.PHERO1, 'phero1');
    copyLayer(FIELD_LAYER.PHERO2, 'phero2');

    if ((mask & FIELD_LAYER.TERRAIN) !== 0 && off + 4 + 4 * n <= bytes.byteLength) {
      f.maxFlow = dv.getFloat32(off, true); off += 4;
      f.rock = new Uint8Array(bytes.subarray(off, off + n)); off += n;
      f.elevation = new Uint8Array(bytes.subarray(off, off + n)); off += n;
      f.flowVx = new Int8Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + n)); off += n;
      f.flowVy = new Int8Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + n)); off += n;
      f.terrainDirty = true;
      f.dirtyMask |= FIELD_LAYER.TERRAIN;
    }

    return { type: 'field_snapshot', mask };
  }
}

export class SimConnection {
  constructor(handlers) {
    this.handlers = handlers;
    this.ws = null;
    this.reconnectTimer = null;
    this.connected = false;
  }

  connect() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws`;
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    ws.onopen = () => {
      this.connected = true;
      if (this.handlers.onConnection) this.handlers.onConnection(true);
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        if (this.handlers.onBinary) this.handlers.onBinary(ev.data);
      } else if (typeof ev.data === 'string') {
        try {
          const msg = JSON.parse(ev.data);
          if (this.handlers.onJson) this.handlers.onJson(msg);
        } catch (_) {
          // Ignore malformed JSON
        }
      }
    };

    ws.onclose = () => {
      this.connected = false;
      if (this.handlers.onConnection) this.handlers.onConnection(false);
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = setTimeout(() => this.connect(), 1000);
    };

    ws.onerror = () => {
      try { ws.close(); } catch (_) {}
    };
  }

  send(cmdObj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(cmdObj));
      return true;
    }
    return false;
  }
}
