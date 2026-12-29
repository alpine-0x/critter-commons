// Binary WebSocket protocol v1 decoder & connection manager for Critter Commons 3D.

export const WIRE_PROTOCOL_VERSION = 1;

export const SEX_NAMES = ['Hermaphrodite', 'Male', 'Female'];
export const SOCIAL_ROLE_NAMES = ['Solitary', 'Follower', 'Juvenile', 'Hunter', 'Alpha'];
export const SOCIAL_LINK_TYPE = {
  FAMILY_BOND: 1,
  PACK_HUNT: 2,
  DOMINANCE_SPAR: 3,
  PARENTAL_FEED: 4,
};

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

export const BIOME_NAMES = [
  'Deep Sea', 'Shallows Reef', 'Beach / Marsh', 'Meadow', 'Forest', 'Desert', 'Alpine',
];

export const MAP_PRESETS = [
  { id: 0, key: 'archipelago', label: 'Archipelago' },
  { id: 1, key: 'river_delta', label: 'River Delta' },
  { id: 2, key: 'volcanic_atoll', label: 'Volcanic Atoll' },
  { id: 3, key: 'alpine_lakes', label: 'Alpine Lakes' },
  { id: 4, key: 'canyon_oasis', label: 'Canyon Oasis' },
];

export const START_ORIGINS = [
  { id: 0, key: 'multi', label: 'Multi-Habitat' },
  { id: 1, key: 'aquatic', label: 'Aquatic Origin' },
];

export const CELL_NAMES = [
  'Core', 'Mouth', 'Spike', 'Armor', 'Muscle', 'Eye',
  'Photosynthesizer', 'Fat', 'Venom', 'Pheromone', 'Grip', 'SporeSac', 'Wing',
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
  '#7dd3fc', // 12 Wing
];

function decodeUint16LE(dv, offset, count) {
  const arr = new Uint16Array(count);
  for (let i = 0; i < count; ++i) {
    arr[i] = dv.getUint16(offset + i * 2, true);
  }
  return arr;
}

export class WorldClientState {
  constructor() {
    this.world = null;
    this.entities = new Map();
    this.latches = [];
    this.socialLinks = [];
    this.microFauna = {
      count: 0,
      capacity: 0,
      x: new Float32Array(0),
      y: new Float32Array(0),
      z: new Float32Array(0),
      yaw: new Float32Array(0),
      guild: new Uint8Array(0),
      phase: new Float32Array(0),
    };
    this.fields = {
      width: 0,
      height: 0,
      heightU16: null,
      biome: null,
      moisture: null,
      riverFlux: null,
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
    this.lastDeltaMs = performance.now();
    this.deltaIntervalMs = 33.3;
  }

  decodeBinary(buffer) {
    const dv = new DataView(buffer);
    const bytes = new Uint8Array(buffer);
    if (dv.byteLength < 4) return null;

    const msgType = dv.getUint8(0);
    const version = dv.getUint8(1);
    if (version !== WIRE_PROTOCOL_VERSION) return null;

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
    if (dv.byteLength < 104) return null;
    const topology = dv.getUint8(2);
    const cfgFlags = dv.getUint8(3);
    const worldEpoch = dv.getUint32(4, true);
    const seed = Number(dv.getBigUint64(8, true));
    const worldWidth = dv.getFloat32(16, true);
    const worldHeight = dv.getFloat32(20, true);
    const gridWidth = dv.getUint32(24, true);
    const gridHeight = dv.getUint32(28, true);
    const seaLevel = dv.getFloat32(32, true);
    const terrainHeightScale = dv.getFloat32(36, true);
    const mapPreset = dv.getUint8(40);
    const startOrigin = dv.getUint8(41);
    const eyeVisionRange = dv.getFloat32(44, true);
    const eyeHalfFov = dv.getFloat32(48, true);
    const baseTemperature = dv.getFloat32(52, true);
    const tempSeasonAmp = dv.getFloat32(56, true);
    const tempDayAmp = dv.getFloat32(60, true);
    const plantGrowthRate = dv.getFloat32(64, true);
    const plantCarryingCapacity = dv.getFloat32(68, true);
    const currentStrength = dv.getFloat32(72, true);
    const mutationRateScale = dv.getFloat32(76, true);
    const abiogenesisFloor = dv.getUint32(80, true);
    const maxEntities = dv.getUint32(84, true);
    const dayLengthTicks = dv.getUint32(88, true);
    const seasonLengthTicks = dv.getUint32(92, true);
    const maxFlow = dv.getFloat32(96, true);

    const n = gridWidth * gridHeight;
    if (dv.byteLength < 104 + n * 7) return null;

    this.world = {
      worldEpoch,
      seed,
      topology,
      enableEcology: (cfgFlags & 1) !== 0,
      enableReproduction: (cfgFlags & 2) !== 0,
      enableSocial: (cfgFlags & 4) !== 0,
      worldWidth,
      worldHeight,
      gridWidth,
      gridHeight,
      seaLevel,
      terrainHeightScale,
      seaZ: seaLevel * terrainHeightScale,
      mapPreset,
      startOrigin,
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
    this.socialLinks = [];
    this.microFauna.count = 0;

    const f = this.fields;
    f.width = gridWidth;
    f.height = gridHeight;
    f.maxFlow = maxFlow;
    let off = 104;
    f.heightU16 = decodeUint16LE(dv, off, n); off += n * 2;
    f.biome = new Uint8Array(bytes.subarray(off, off + n)); off += n;
    f.moisture = new Uint8Array(bytes.subarray(off, off + n)); off += n;
    f.riverFlux = new Uint8Array(bytes.subarray(off, off + n)); off += n;
    f.flowVx = new Int8Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + n)); off += n;
    f.flowVy = new Int8Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + n)); off += n;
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
    if (dv.byteLength < 68 || !this.world) return null;

    // Fast structural bounds pre-validation so a truncated frame never mutates client state
    {
      let probe = 44;
      const remCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + remCnt * 8 + 4 > dv.byteLength) return null;
      probe += remCnt * 8;
      const stCnt = dv.getUint32(probe, true); probe += 4;
      for (let i = 0; i < stCnt; ++i) {
        if (probe + 28 > dv.byteLength) return null;
        const gCnt = dv.getUint8(probe + 24);
        probe += 28 + gCnt * 24;
        if (probe > dv.byteLength) return null;
      }
      if (probe + 4 > dv.byteLength) return null;
      const kCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + kCnt * 48 + 4 > dv.byteLength) return null;
      probe += kCnt * 48;
      const lCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + lCnt * 33 + 4 > dv.byteLength) return null;
      probe += lCnt * 33;
      const slCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + slCnt * 33 + 4 > dv.byteLength) return null;
      probe += slCnt * 33;
      const mfCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + mfCnt * 8 > dv.byteLength) return null;
    }

    const now = performance.now();
    const dtMs = now - this.lastDeltaMs;
    if (dtMs > 5 && dtMs < 250) {
      this.deltaIntervalMs = this.deltaIntervalMs * 0.7 + dtMs * 0.3;
    }
    this.lastDeltaMs = now;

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

    // Snapshot previous poses for smooth 60 FPS interpolation
    for (const ent of this.entities.values()) {
      ent.px = ent.x;
      ent.py = ent.y;
      ent.pz = ent.z;
      ent.pyaw = ent.yaw;
      ent.ppitch = ent.pitch;
      ent.proll = ent.roll;
      ent.pGaitPhase = ent.gaitPhase;
    }

    // Section A: Removed entity IDs
    if (off + 4 > dv.byteLength) return null;
    const removedCount = dv.getUint32(off, true); off += 4;
    if (off + removedCount * 8 > dv.byteLength) return null;
    for (let i = 0; i < removedCount; ++i) {
      const rid = Number(dv.getBigUint64(off, true)); off += 8;
      this.entities.delete(rid);
    }

    // Section B: Added / Structurally Changed Entities (28 bytes + 24 bytes/segment)
    if (off + 4 > dv.byteLength) return null;
    const structCount = dv.getUint32(off, true); off += 4;
    const invAngle = Math.PI / 32767.0;
    const invLen = 14.0 / 255.0;
    const invRad = 5.5 / 255.0;
    const invFreq = 4.0 / 255.0;
    const invWater = 2.5 / 255.0;
    const invAmp = 1.25 / 127.0;

    for (let i = 0; i < structCount; ++i) {
      if (off + 28 > dv.byteLength) return null;
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const speciesId = dv.getUint32(off, true); off += 4;
      const comX = dv.getFloat32(off, true); off += 4;
      const comY = dv.getFloat32(off, true); off += 4;
      const comZ = dv.getFloat32(off, true); off += 4;
      const grownCount = dv.getUint8(off); off += 1;
      const boundRadX10 = dv.getUint8(off); off += 1;
      off += 2; // reserved
      if (off + grownCount * 24 > dv.byteLength) return null;

      const segments = new Array(grownCount);
      for (let s = 0; s < grownCount; ++s) {
        const parentIdx = dv.getInt8(off); off += 1;
        const type = dv.getUint8(off); off += 1;
        const side = dv.getInt8(off); off += 1;
        const gpChannel = dv.getUint8(off); off += 1;
        const hp = dv.getUint8(off) / 255.0; off += 1;
        const param = dv.getUint8(off); off += 1;
        const attachU = dv.getUint8(off) / 255.0; off += 1;
        const length = dv.getUint8(off) * invLen; off += 1;
        const rx = dv.getUint8(off) * invRad; off += 1;
        const ry = dv.getUint8(off) * invRad; off += 1;
        const cpgFreq = dv.getUint8(off) * invFreq; off += 1;
        const cpgWaterScale = dv.getUint8(off) * invWater; off += 1;
        const attachYaw = dv.getInt16(off, true) * invAngle; off += 2;
        const attachPitch = dv.getInt16(off, true) * invAngle; off += 2;
        const restYaw = dv.getInt16(off, true) * invAngle; off += 2;
        const restPitch = dv.getInt16(off, true) * invAngle; off += 2;
        const cpgAmpPitch = dv.getInt8(off) * invAmp; off += 1;
        const cpgAmpYaw = dv.getInt8(off) * invAmp; off += 1;
        const cpgPhase = dv.getInt16(off, true) * invAngle; off += 2;

        segments[s] = {
          parentIdx, type, side, gpChannel, hp, param,
          attachU, length, rx, ry,
          cpgFreq, cpgWaterScale,
          attachYaw, attachPitch, restYaw, restPitch,
          cpgAmpPitch, cpgAmpYaw, cpgPhase,
        };
      }

      let ent = this.entities.get(id);
      if (!ent) {
        ent = {
          id, speciesId,
          comX, comY, comZ,
          boundingRadius: boundRadX10 / 10.0,
          segments,
          x: 0, y: 0, z: 0, px: 0, py: 0, pz: 0,
          yaw: 0, pitch: 0, roll: 0, pyaw: 0, ppitch: 0, proll: 0,
          gaitPhase: 0, pGaitPhase: 0,
          gaitDrive: 0, turn: 0, pitchJump: 0, limbAction: 0,
          r: 0.4, g: 0.8, b: 0.5, glow: 0, flags: 1, hp: 1,
          groupId: 0, sex: 0, socialRole: 0, alarmed: false, sparring: false, feeding: false,
          dominance: 0, groupSize: 0,
          hasPrev: false,
        };
        this.entities.set(id, ent);
      } else {
        ent.speciesId = speciesId;
        ent.comX = comX;
        ent.comY = comY;
        ent.comZ = comZ;
        ent.boundingRadius = boundRadX10 / 10.0;
        ent.segments = segments;
      }
    }

    // Section C: 3D Kinematic, Visual & Social Updates (48 bytes each)
    if (off + 4 > dv.byteLength) return null;
    const kinCount = dv.getUint32(off, true); off += 4;
    if (off + kinCount * 48 > dv.byteLength) return null;
    const invAct = 1.0 / 127.0;
    for (let i = 0; i < kinCount; ++i) {
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const x = dv.getFloat32(off, true); off += 4;
      const y = dv.getFloat32(off, true); off += 4;
      const z = dv.getFloat32(off, true); off += 4;
      const gaitPhase = dv.getFloat32(off, true); off += 4;
      const yaw = dv.getInt16(off, true) * invAngle; off += 2;
      const pitch = dv.getInt16(off, true) * invAngle; off += 2;
      const roll = dv.getInt16(off, true) * invAngle; off += 2;
      const gaitDrive = dv.getInt8(off) * invAct; off += 1;
      const turn = dv.getInt8(off) * invAct; off += 1;
      const pitchJump = dv.getInt8(off) * invAct; off += 1;
      const limbAction = dv.getInt8(off) * invAct; off += 1;
      const r = dv.getUint8(off) / 255.0; off += 1;
      const g = dv.getUint8(off) / 255.0; off += 1;
      const b = dv.getUint8(off) / 255.0; off += 1;
      const glow = dv.getUint8(off) / 255.0; off += 1;
      const flags = dv.getUint8(off); off += 1;
      const hp = dv.getUint8(off) / 255.0; off += 1;
      const groupId = dv.getUint32(off, true); off += 4;
      const socialPacked = dv.getUint8(off); off += 1;
      const dominance = (dv.getUint8(off) / 255.0) * 18.0; off += 1;
      const groupSize = dv.getUint16(off, true); off += 2;

      const ent = this.entities.get(id);
      if (ent) {
        if (!ent.hasPrev) {
          ent.px = x; ent.py = y; ent.pz = z;
          ent.pyaw = yaw; ent.ppitch = pitch; ent.proll = roll;
          ent.pGaitPhase = gaitPhase;
          ent.hasPrev = true;
        }
        ent.x = x;
        ent.y = y;
        ent.z = z;
        ent.gaitPhase = gaitPhase;
        ent.yaw = yaw;
        ent.pitch = pitch;
        ent.roll = roll;
        ent.gaitDrive = gaitDrive;
        ent.turn = turn;
        ent.pitchJump = pitchJump;
        ent.limbAction = limbAction;
        ent.r = r;
        ent.g = g;
        ent.b = b;
        ent.glow = glow;
        ent.flags = flags;
        ent.hp = hp;
        ent.groupId = groupId;
        ent.sex = socialPacked & 3;
        ent.socialRole = (socialPacked >> 2) & 7;
        ent.alarmed = (socialPacked & 32) !== 0;
        ent.sparring = (socialPacked & 64) !== 0;
        ent.feeding = (socialPacked & 128) !== 0;
        ent.dominance = dominance;
        ent.groupSize = groupSize;
      }
    }

    // Section D: Active 3D Latch Tethers (33 bytes each)
    if (off + 4 > dv.byteLength) return null;
    const latchCount = dv.getUint32(off, true); off += 4;
    if (off + latchCount * 33 > dv.byteLength) return null;
    this.latches = new Array(latchCount);
    for (let i = 0; i < latchCount; ++i) {
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const ax = dv.getFloat32(off, true); off += 4;
      const ay = dv.getFloat32(off, true); off += 4;
      const az = dv.getFloat32(off, true); off += 4;
      const bx = dv.getFloat32(off, true); off += 4;
      const by = dv.getFloat32(off, true); off += 4;
      const bz = dv.getFloat32(off, true); off += 4;
      const type = dv.getUint8(off); off += 1;
      this.latches[i] = { id, ax, ay, az, bx, by, bz, type };
    }

    // Section E: Active 3D Social Links (33 bytes each)
    if (off + 4 > dv.byteLength) return null;
    const socialLinkCount = dv.getUint32(off, true); off += 4;
    if (off + socialLinkCount * 33 > dv.byteLength) return null;
    this.socialLinks = new Array(socialLinkCount);
    for (let i = 0; i < socialLinkCount; ++i) {
      const srcId = Number(dv.getBigUint64(off, true)); off += 8;
      const ax = dv.getFloat32(off, true); off += 4;
      const ay = dv.getFloat32(off, true); off += 4;
      const az = dv.getFloat32(off, true); off += 4;
      const bx = dv.getFloat32(off, true); off += 4;
      const by = dv.getFloat32(off, true); off += 4;
      const bz = dv.getFloat32(off, true); off += 4;
      const type = dv.getUint8(off); off += 1;
      this.socialLinks[i] = { srcId, ax, ay, az, bx, by, bz, type };
    }

    // Section F: Lightweight Micro-Fauna Swarms (8 bytes each, zero per-frame object alloc)
    if (off + 4 > dv.byteLength) return null;
    const microCount = dv.getUint32(off, true); off += 4;
    if (off + microCount * 8 > dv.byteLength) return null;
    const mf = this.microFauna;
    if (microCount > mf.capacity) {
      const cap = Math.max(microCount, 256);
      mf.capacity = cap;
      mf.x = new Float32Array(cap);
      mf.y = new Float32Array(cap);
      mf.z = new Float32Array(cap);
      mf.yaw = new Float32Array(cap);
      mf.guild = new Uint8Array(cap);
      mf.phase = new Float32Array(cap);
    }
    mf.count = microCount;
    const wW = this.world.worldWidth;
    const wH = this.world.worldHeight;
    const maxZWire = Math.max(this.world.seaZ, this.world.terrainHeightScale) +
      Math.max(64.0, 0.75 * this.world.terrainHeightScale);
    const invU16 = 1.0 / 65535.0;
    const invYaw8 = Math.PI / 127.0;
    const invPh6 = (2.0 * Math.PI) / 63.0;
    for (let i = 0; i < microCount; ++i) {
      mf.x[i] = dv.getUint16(off, true) * invU16 * wW; off += 2;
      mf.y[i] = dv.getUint16(off, true) * invU16 * wH; off += 2;
      mf.z[i] = dv.getUint16(off, true) * invU16 * maxZWire; off += 2;
      mf.yaw[i] = dv.getInt8(off) * invYaw8; off += 1;
      const gp = dv.getUint8(off); off += 1;
      mf.guild[i] = gp & 3;
      mf.phase[i] = ((gp >> 2) & 63) * invPh6 - Math.PI;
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

    if ((mask & FIELD_LAYER.TERRAIN) !== 0 && off + 4 + 7 * n <= bytes.byteLength) {
      f.maxFlow = dv.getFloat32(off, true); off += 4;
      f.heightU16 = decodeUint16LE(dv, off, n); off += n * 2;
      f.biome = new Uint8Array(bytes.subarray(off, off + n)); off += n;
      f.moisture = new Uint8Array(bytes.subarray(off, off + n)); off += n;
      f.riverFlux = new Uint8Array(bytes.subarray(off, off + n)); off += n;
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
