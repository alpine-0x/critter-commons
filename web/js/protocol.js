// Binary WebSocket protocol v3 decoder & connection manager for Critter Commons 3D.

export const WIRE_PROTOCOL_VERSION = 3;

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
  TERRAIN_PATCH: 0x04,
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
  'VocalSac', 'Ear', 'BioLauncher', 'Electrogen', 'Crest',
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
  '#f472b6', // 13 VocalSac
  '#fbbf24', // 14 Ear
  '#a855f7', // 15 BioLauncher
  '#22d3ee', // 16 Electrogen
  '#fb7185', // 17 Crest
];

export const SKIN_PATTERN_NAMES = [
  'Solid', 'Countershaded', 'Warning Stripes', 'Camo Spots', 'Biolum Bands',
];

export const WORLD_EFFECT_KIND = {
  SILK_PROJECTILE: 0,
  WEB_ANCHOR: 1,
  INK_CLOUD: 2,
  VENOM_GLOBULE: 3,
  ELECTRIC_PULSE: 4,
  ACOUSTIC_RING: 5,
};

export const WORLD_OBJECT_KIND = {
  CARCASS: 0,
  EGG: 1,
  FOOD_CACHE: 2,
};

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
    this.slotTable = [];
    this.activeSlots = [];
    this.idToSlot = new Map();
    // Compatibility view for O(1) ID lookups in UI selection & follow handlers
    this.entities = {
      has: (id) => this.idToSlot.has(id),
      get: (id) => this.getEntityById(id),
      clear: () => this._clearEntities(),
      get size() { return this._owner.activeSlots.length; },
      _owner: this,
    };
    this.macroEntities = {
      count: 0,
      capacity: 0,
      dirty: false,
      data: new Float32Array(0), // 8 floats/instance: x, y, z, radius, yaw, pitch, rgPacked, bFlagsPacked
    };
    this.latches = [];
    this.socialLinks = [];
    this.worldEffects = [];
    this.worldObjects = [];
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
      overlayWidth: 0,
      overlayHeight: 0,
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
      terrainDirtyRect: null,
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

  getEntityById(id) {
    const s = this.idToSlot.get(id);
    return s !== undefined ? (this.slotTable[s] || null) : null;
  }

  _clearEntities() {
    for (let i = 0; i < this.activeSlots.length; ++i) {
      this.slotTable[this.activeSlots[i]] = null;
    }
    this.activeSlots.length = 0;
    this.idToSlot.clear();
  }

  _removeSlot(slot) {
    if (slot >= this.slotTable.length) return;
    const ent = this.slotTable[slot];
    if (!ent) return;
    this.slotTable[slot] = null;
    this.idToSlot.delete(ent.id);
    const idx = ent._activeIdx;
    const lastIdx = this.activeSlots.length - 1;
    if (idx >= 0 && idx <= lastIdx) {
      if (idx !== lastIdx) {
        const movedSlot = this.activeSlots[lastIdx];
        this.activeSlots[idx] = movedSlot;
        const movedEnt = this.slotTable[movedSlot];
        if (movedEnt) movedEnt._activeIdx = idx;
      }
      this.activeSlots.pop();
    }
    ent._activeIdx = -1;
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
    if (msgType === WIRE_MSG.TERRAIN_PATCH) {
      return this._decodeTerrainPatch(dv, bytes);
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

    this._clearEntities();
    this.macroEntities.count = 0;
    this.macroEntities.dirty = true;
    this.latches = [];
    this.socialLinks = [];
    this.worldEffects = [];
    this.worldObjects = [];
    this.microFauna.count = 0;

    const f = this.fields;
    f.width = gridWidth;
    f.height = gridHeight;
    f.overlayWidth = gridWidth;
    f.overlayHeight = gridHeight;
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
    f.terrainDirtyRect = null;

    return { type: 'world_init', world: this.world };
  }

  _decodeFrameDelta(dv) {
    if (dv.byteLength < 84 || !this.world) return null;

    // Fast structural bounds pre-validation so a truncated frame never mutates client state
    {
      let probe = 48;
      const remCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + remCnt * 4 + 4 > dv.byteLength) return null;
      probe += remCnt * 4;
      const stCnt = dv.getUint32(probe, true); probe += 4;
      for (let i = 0; i < stCnt; ++i) {
        if (probe + 32 > dv.byteLength) return null;
        const gCnt = dv.getUint8(probe + 28);
        probe += 32 + gCnt * 24;
        if (probe > dv.byteLength) return null;
      }
      if (probe + 4 > dv.byteLength) return null;
      const kCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + kCnt * 48 + 4 > dv.byteLength) return null;
      probe += kCnt * 48;
      const macroCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + macroCnt * 12 + 4 > dv.byteLength) return null;
      probe += macroCnt * 12;
      const lCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + lCnt * 33 + 4 > dv.byteLength) return null;
      probe += lCnt * 33;
      const slCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + slCnt * 33 + 4 > dv.byteLength) return null;
      probe += slCnt * 33;
      const mfCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + mfCnt * 8 + 4 > dv.byteLength) return null;
      probe += mfCnt * 8;
      const efCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + efCnt * 36 + 4 > dv.byteLength) return null;
      probe += efCnt * 36;
      const woCnt = dv.getUint32(probe, true); probe += 4;
      if (probe + woCnt * 32 > dv.byteLength) return null;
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
    const hasMacro = (simFlags & 16) !== 0;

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
    const seaZ = dv.getFloat32(off, true); off += 4;

    if (Number.isFinite(seaZ)) {
      this.world.seaZ = seaZ;
    }

    if (isKeyframe || worldEpoch !== this.frameMeta.worldEpoch) {
      this._clearEntities();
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
      seaZ: this.world.seaZ,
    };

    // Snapshot previous poses for smooth 60 FPS interpolation over active near-AOI slots
    const activeSlots = this.activeSlots;
    const slotTable = this.slotTable;
    for (let i = 0; i < activeSlots.length; ++i) {
      const ent = slotTable[activeSlots[i]];
      if (!ent) continue;
      ent.px = ent.x;
      ent.py = ent.y;
      ent.pz = ent.z;
      ent.pyaw = ent.yaw;
      ent.ppitch = ent.pitch;
      ent.proll = ent.roll;
      ent.pGaitPhase = ent.gaitPhase;
    }

    // Section A: Removed Near-AOI Slots (4 bytes each)
    const removedCount = dv.getUint32(off, true); off += 4;
    for (let i = 0; i < removedCount; ++i) {
      const rslot = dv.getUint32(off, true); off += 4;
      this._removeSlot(rslot);
    }

    // Section B: Added / Structurally Changed Entities (32 bytes + 24 bytes/segment)
    const structCount = dv.getUint32(off, true); off += 4;
    const invAngle = Math.PI / 32767.0;
    const invLen = 14.0 / 255.0;
    const invRad = 5.5 / 255.0;
    const invFreq = 4.0 / 255.0;
    const invWater = 2.5 / 255.0;
    const invAmp = 1.25 / 127.0;

    for (let i = 0; i < structCount; ++i) {
      const slot = dv.getUint32(off, true); off += 4;
      const id = Number(dv.getBigUint64(off, true)); off += 8;
      const speciesId = dv.getUint32(off, true); off += 4;
      const comX = dv.getFloat32(off, true); off += 4;
      const comY = dv.getFloat32(off, true); off += 4;
      const comZ = dv.getFloat32(off, true); off += 4;
      const grownCount = dv.getUint8(off); off += 1;
      const boundRadX10 = dv.getUint8(off); off += 1;
      const patternByte = dv.getUint8(off); off += 1;
      off += 1; // reserved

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

      let ent = slot < slotTable.length ? slotTable[slot] : null;
      if (!ent || ent.id !== id) {
        if (ent) this._removeSlot(slot);
        ent = {
          slot, id, speciesId,
          comX, comY, comZ,
          boundingRadius: boundRadX10 / 10.0,
          patternByte,
          segments,
          x: 0, y: 0, z: 0, px: 0, py: 0, pz: 0,
          yaw: 0, pitch: 0, roll: 0, pyaw: 0, ppitch: 0, proll: 0,
          gaitPhase: 0, pGaitPhase: 0,
          gaitDrive: 0, turn: 0, pitchJump: 0, limbAction: 0,
          ingest: 0, display: 0, vocal: 0, effectFlags: 0,
          r: 0.4, g: 0.8, b: 0.5, glow: 0, flags: 1, hp: 1,
          groupId: 0, sex: 0, socialRole: 0, alarmed: false, sparring: false, feeding: false,
          dominance: 0, groupSize: 0,
          hasPrev: false,
          _activeIdx: activeSlots.length,
        };
        slotTable[slot] = ent;
        activeSlots.push(slot);
        this.idToSlot.set(id, slot);
      } else {
        ent.speciesId = speciesId;
        ent.comX = comX;
        ent.comY = comY;
        ent.comZ = comZ;
        ent.boundingRadius = boundRadX10 / 10.0;
        ent.patternByte = patternByte;
        ent.segments = segments;
      }
    }

    // Section C_Near: Slot-Addressed 3D Kinematic, Visual & Social Updates (48 bytes each, O(1) slotTable lookup)
    const kinCount = dv.getUint32(off, true); off += 4;
    const invAct = 1.0 / 127.0;
    for (let i = 0; i < kinCount; ++i) {
      const slot = dv.getUint32(off, true); off += 4;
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
      const ingest = dv.getUint8(off) / 255.0; off += 1;
      const display = dv.getUint8(off) / 255.0; off += 1;
      const vocal = dv.getUint8(off) / 255.0; off += 1;
      const effectFlags = dv.getUint8(off); off += 1;

      const ent = slot < slotTable.length ? slotTable[slot] : null;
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
        ent.ingest = ingest;
        ent.display = display;
        ent.vocal = vocal;
        ent.effectFlags = effectFlags;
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

    // Section C_Macro: Continental Macro-Impostor Tier (12 bytes each, zero JS object allocs)
    const macroCount = dv.getUint32(off, true); off += 4;
    const wW = this.world.worldWidth;
    const wH = this.world.worldHeight;
    const maxZWire = Math.max(this.world.seaZ, this.world.terrainHeightScale) +
      Math.max(64.0, 0.75 * this.world.terrainHeightScale);
    const invU16 = 1.0 / 65535.0;
    const invYaw8 = Math.PI / 127.0;

    if (hasMacro) {
      const mac = this.macroEntities;
      if (macroCount > mac.capacity) {
        const cap = Math.max(macroCount, 1024);
        mac.capacity = cap;
        mac.data = new Float32Array(cap * 8);
      }
      const md = mac.data;
      for (let i = 0; i < macroCount; ++i) {
        const o = i * 8;
        md[o]     = dv.getUint16(off, true) * invU16 * wW; off += 2;
        md[o + 1] = dv.getUint16(off, true) * invU16 * wH; off += 2;
        md[o + 2] = dv.getUint16(off, true) * invU16 * maxZWire; off += 2;
        md[o + 4] = dv.getInt8(off) * invYaw8; off += 1;
        md[o + 5] = dv.getInt8(off) * invYaw8; off += 1;
        const r8 = dv.getUint8(off); off += 1;
        const g8 = dv.getUint8(off); off += 1;
        const b8 = dv.getUint8(off); off += 1;
        const rf = dv.getUint8(off); off += 1;
        md[o + 3] = Math.max(1.2, (rf & 63) * 0.4);
        md[o + 6] = r8 + g8 * 256.0;
        md[o + 7] = b8 + ((rf >> 6) & 3) * 256.0;
      }
      mac.count = macroCount;
      mac.dirty = true;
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

    // Section G: Active Transient World Effects (36 bytes each)
    if (off + 4 > dv.byteLength) return null;
    const effectCount = dv.getUint32(off, true); off += 4;
    if (off + effectCount * 36 > dv.byteLength) return null;
    this.worldEffects = new Array(effectCount);
    for (let i = 0; i < effectCount; ++i) {
      const kind = dv.getUint8(off); off += 1;
      const eFlags = dv.getUint8(off); off += 1;
      const ageFrac = dv.getUint8(off) / 255.0; off += 1;
      const r = dv.getUint8(off) / 255.0; off += 1;
      const g = dv.getUint8(off) / 255.0; off += 1;
      const b = dv.getUint8(off) / 255.0; off += 1;
      off += 2; // reserved
      const x = dv.getFloat32(off, true); off += 4;
      const y = dv.getFloat32(off, true); off += 4;
      const z = dv.getFloat32(off, true); off += 4;
      const bx = dv.getFloat32(off, true); off += 4;
      const by = dv.getFloat32(off, true); off += 4;
      const bz = dv.getFloat32(off, true); off += 4;
      const radius = dv.getFloat32(off, true); off += 4;
      this.worldEffects[i] = { kind, flags: eFlags, ageFrac, r, g, b, x, y, z, bx, by, bz, radius };
    }

    // Section H: Interactive World Objects (32 bytes each: Carcasses, Eggs, FoodCaches)
    if (off + 4 > dv.byteLength) return null;
    const objCount = dv.getUint32(off, true); off += 4;
    if (off + objCount * 32 > dv.byteLength) return null;
    this.worldObjects = new Array(objCount);
    for (let i = 0; i < objCount; ++i) {
      const id = dv.getUint32(off, true); off += 4;
      const kind = dv.getUint8(off); off += 1;
      const oFlags = dv.getUint8(off); off += 1;
      const progress = dv.getUint8(off) / 255.0; off += 1;
      const r = dv.getUint8(off) / 255.0; off += 1;
      const g = dv.getUint8(off) / 255.0; off += 1;
      const b = dv.getUint8(off) / 255.0; off += 1;
      const biomass = dv.getUint16(off, true) / 100.0; off += 2;
      const x = dv.getFloat32(off, true); off += 4;
      const y = dv.getFloat32(off, true); off += 4;
      const z = dv.getFloat32(off, true); off += 4;
      const radius = dv.getFloat32(off, true); off += 4;
      const aux = dv.getFloat32(off, true); off += 4;
      this.worldObjects[i] = { id, kind, flags: oFlags, progress, r, g, b, biomass, x, y, z, radius, aux };
    }

    return { type: 'frame_delta', meta: this.frameMeta };
  }

  _decodeFieldSnapshot(dv, bytes) {
    if (dv.byteLength < 20) return null;
    const mask = dv.getUint8(2);
    const ovW = dv.getUint32(4, true);
    const ovH = dv.getUint32(8, true);
    const ovN = ovW * ovH;
    const f = this.fields;
    if (f.width === 0 || f.height === 0 || ovW === 0 || ovH === 0) return null;

    if ((mask & 0x7F) !== 0) {
      f.overlayWidth = ovW;
      f.overlayHeight = ovH;
    }

    let off = 20;
    const copyLayer = (bit, prop) => {
      if ((mask & bit) !== 0 && off + ovN <= bytes.byteLength) {
        f[prop] = new Uint8Array(bytes.subarray(off, off + ovN));
        f.dirtyMask |= bit;
        off += ovN;
      }
    };

    copyLayer(FIELD_LAYER.PLANT, 'plant');
    copyLayer(FIELD_LAYER.NUTRIENT, 'nutrient');
    copyLayer(FIELD_LAYER.DETRITUS, 'detritus');
    copyLayer(FIELD_LAYER.TEMPERATURE, 'temperature');
    copyLayer(FIELD_LAYER.PHERO0, 'phero0');
    copyLayer(FIELD_LAYER.PHERO1, 'phero1');
    copyLayer(FIELD_LAYER.PHERO2, 'phero2');

    const fullN = f.width * f.height;
    if ((mask & FIELD_LAYER.TERRAIN) !== 0 && off + 4 + 7 * fullN <= bytes.byteLength) {
      f.maxFlow = dv.getFloat32(off, true); off += 4;
      f.heightU16 = decodeUint16LE(dv, off, fullN); off += fullN * 2;
      f.biome = new Uint8Array(bytes.subarray(off, off + fullN)); off += fullN;
      f.moisture = new Uint8Array(bytes.subarray(off, off + fullN)); off += fullN;
      f.riverFlux = new Uint8Array(bytes.subarray(off, off + fullN)); off += fullN;
      f.flowVx = new Int8Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + fullN)); off += fullN;
      f.flowVy = new Int8Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + fullN)); off += fullN;
      f.terrainDirty = true;
      f.terrainDirtyRect = null;
      f.dirtyMask |= FIELD_LAYER.TERRAIN;
    }

    return { type: 'field_snapshot', mask };
  }

  _decodeTerrainPatch(dv, bytes) {
    if (dv.byteLength < 24) return null;
    const f = this.fields;
    const gw = dv.getUint32(4, true);
    const gh = dv.getUint32(8, true);
    if (f.width !== gw || f.height !== gh || !f.heightU16) return null;

    const x0 = dv.getUint16(12, true);
    const y0 = dv.getUint16(14, true);
    const rw = dv.getUint16(16, true);
    const rh = dv.getUint16(18, true);
    const maxFlow = dv.getFloat32(20, true);
    const patchN = rw * rh;
    if (rw === 0 || rh === 0 || x0 + rw > gw || y0 + rh > gh) return null;
    if (dv.byteLength < 24 + patchN * 7) return null;

    f.maxFlow = maxFlow;
    let off = 24;
    for (let py = 0; py < rh; ++py) {
      const dstRow = (y0 + py) * gw + x0;
      for (let px = 0; px < rw; ++px) {
        f.heightU16[dstRow + px] = dv.getUint16(off, true);
        off += 2;
      }
    }
    for (let py = 0; py < rh; ++py) {
      f.biome.set(bytes.subarray(off, off + rw), (y0 + py) * gw + x0);
      off += rw;
    }
    for (let py = 0; py < rh; ++py) {
      f.moisture.set(bytes.subarray(off, off + rw), (y0 + py) * gw + x0);
      off += rw;
    }
    for (let py = 0; py < rh; ++py) {
      f.riverFlux.set(bytes.subarray(off, off + rw), (y0 + py) * gw + x0);
      off += rw;
    }
    for (let py = 0; py < rh; ++py) {
      const dstRow = (y0 + py) * gw + x0;
      for (let px = 0; px < rw; ++px) {
        f.flowVx[dstRow + px] = dv.getInt8(off++);
      }
    }
    for (let py = 0; py < rh; ++py) {
      const dstRow = (y0 + py) * gw + x0;
      for (let px = 0; px < rw; ++px) {
        f.flowVy[dstRow + px] = dv.getInt8(off++);
      }
    }

    const x1 = x0 + rw - 1;
    const y1 = y0 + rh - 1;
    if (!f.terrainDirty) {
      f.terrainDirtyRect = { x0, y0, x1, y1 };
      f.terrainDirty = true;
    } else if (f.terrainDirtyRect) {
      f.terrainDirtyRect.x0 = Math.min(f.terrainDirtyRect.x0, x0);
      f.terrainDirtyRect.y0 = Math.min(f.terrainDirtyRect.y0, y0);
      f.terrainDirtyRect.x1 = Math.max(f.terrainDirtyRect.x1, x1);
      f.terrainDirtyRect.y1 = Math.max(f.terrainDirtyRect.y1, y1);
    }
    f.dirtyMask |= FIELD_LAYER.TERRAIN;
    return { type: 'terrain_patch' };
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
