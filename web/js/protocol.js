// Binary WebSocket protocol v4 WASM-backed client state & connection manager for Critter Commons 3D.
import { WASM_INGEST, WASM_TEX_DIRTY, wasmCore } from './wasm_bridge.js';

export const WIRE_PROTOCOL_VERSION = 4;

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
  'Swamp', 'Savanna', 'Tundra', 'Volcanic',
];

export const MAP_PRESETS = [
  { id: 0, key: 'archipelago', label: 'Archipelago' },
  { id: 1, key: 'river_delta', label: 'River Delta' },
  { id: 2, key: 'volcanic_atoll', label: 'Volcanic Atoll' },
  { id: 3, key: 'alpine_lakes', label: 'Alpine Lakes' },
  { id: 4, key: 'canyon_oasis', label: 'Canyon Oasis' },
  { id: 5, key: 'continent', label: 'Continent' },
];

export const BIOME_TARGETS = [
  { id: 0, key: 'diverse', label: 'Diverse (All Biomes)' },
  { id: 1, key: 'deep_sea', label: 'Deep Sea' },
  { id: 2, key: 'shallows_reef', label: 'Shallows Reef' },
  { id: 3, key: 'beach_marsh', label: 'Beach / Marsh' },
  { id: 4, key: 'meadow', label: 'Meadow' },
  { id: 5, key: 'forest', label: 'Forest' },
  { id: 6, key: 'desert', label: 'Desert' },
  { id: 7, key: 'alpine', label: 'Alpine' },
  { id: 8, key: 'swamp', label: 'Swamp' },
  { id: 9, key: 'savanna', label: 'Savanna' },
  { id: 10, key: 'tundra', label: 'Tundra' },
  { id: 11, key: 'volcanic', label: 'Volcanic' },
];

export const WEATHER_NAMES = [
  'Clear', 'Overcast / Fog', 'Rain', 'Thunderstorm', 'Heatwave', 'Blizzard',
];

export const WEATHER_MODES = [
  { id: 0, key: 'dynamic', label: 'Dynamic Fronts' },
  { id: 1, key: 'clear', label: 'Clear Skies' },
  { id: 2, key: 'fog', label: 'Overcast / Fog' },
  { id: 3, key: 'rain', label: 'Rain' },
  { id: 4, key: 'storm', label: 'Thunderstorm' },
  { id: 5, key: 'drought', label: 'Heatwave / Drought' },
  { id: 6, key: 'snow', label: 'Snow / Blizzard' },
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

// Shared v4 wire quantization constants (decoded inside WASM core; kept in parity with wire_format.hpp)
export const WIRE_QUANT = (() => {
  const invLen = 14.0 / 255.0;
  const invRad = 5.5 / 255.0;
  const invFreq = 4.0 / 255.0;
  const invWater = 2.5 / 255.0;
  const invAmp = 1.25 / 127.0;
  return { invLen, invRad, invFreq, invWater, invAmp };
})();

export function parseWorldInitConfig(dv) {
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
  const biomeTarget = dv.getUint8(42);
  const weatherModeFlags = dv.getUint8(43);
  const enableWeather = (weatherModeFlags & 0x80) !== 0;
  const weatherMode = weatherModeFlags & 0x7F;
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
  const weatherIntensity = dv.getFloat32(100, true);

  return {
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
    biomeTarget,
    enableWeather,
    weatherMode,
    weatherIntensity: Number.isFinite(weatherIntensity) ? weatherIntensity : 1.0,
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
    maxFlow,
  };
}

export class WorldClientState {
  constructor(callbacks = {}, core = wasmCore) {
    this._core = core;
    this.onWorldInit = callbacks.onWorldInit || null;
    this.onFrameDelta = callbacks.onFrameDelta || null;
    this.onFieldSnapshot = callbacks.onFieldSnapshot || null;
    this.onTerrainPatch = callbacks.onTerrainPatch || null;

    this.world = null;
    this.fields = {
      width: 0,
      height: 0,
      overlayWidth: 0,
      overlayHeight: 0,
      maxFlow: 1,
      texDirtyMask: 0,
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
      seaZ: 0,
      terrainDirty: false,
      weatherKind: 0,
      weatherMode: 0,
      enableWeather: true,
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
    this._poseTmp = [0, 0, 0, 0, 0, 0, 0];

    // Zero-alloc facade backed by WASM linear memory NearSlotPool
    this.entities = {
      has: (id) => {
        const n = Number(id) || 0;
        return n > 0 && this._core.getEntityPose(n, performance.now(), this._poseTmp) !== null;
      },
      getPose: (id, nowMs = performance.now(), out = [0, 0, 0, 0, 0, 0, 0]) =>
        this._core.getEntityPose(id, nowMs, out),
      clear: () => {},
      get size() {
        return this._owner.frameMeta.aliveCount || 0;
      },
      _owner: this,
    };
  }

  getEntityPose(id, nowMs = performance.now(), out = [0, 0, 0, 0, 0, 0, 0]) {
    return this._core.getEntityPose(id, nowMs, out);
  }

  _syncMetaFromWasm(desc) {
    if (!desc) return;
    const simFlags = desc.simFlags >>> 0;
    this.frameMeta.tick = desc.tick;
    this.frameMeta.frameSeq = desc.frameSeq;
    this.frameMeta.worldEpoch = desc.worldEpoch;
    this.frameMeta.paused = (simFlags & 1) !== 0;
    this.frameMeta.turbo = (simFlags & 2) !== 0;
    this.frameMeta.speedX10 = desc.speedX10;
    this.frameMeta.tps = desc.measuredTps;
    this.frameMeta.sunlight = desc.sunlight;
    this.frameMeta.tempOffset = desc.tempOffset;
    this.frameMeta.dayPhase = desc.dayPhase;
    this.frameMeta.seasonPhase = desc.seasonPhase;
    this.frameMeta.aliveCount = desc.aliveCount;
    this.frameMeta.seaZ = desc.seaLevelZ;
    this.frameMeta.terrainDirty = (simFlags & 8) !== 0;
    this.frameMeta.weatherKind = desc.weatherKind || 0;
    const wmFlags = desc.weatherModeFlags >>> 0;
    this.frameMeta.enableWeather = (wmFlags & 0x80) !== 0;
    this.frameMeta.weatherMode = wmFlags & 0x7F;
    this.frameMeta.cloudCover = desc.cloudCover || 0;
    this.frameMeta.precipIntensity = desc.precipIntensity || 0;
    this.frameMeta.snowFrac = desc.snowFrac || 0;
    this.frameMeta.fogDensity = desc.fogDensity || 0;
    this.frameMeta.lightningFlash = desc.lightningFlash || 0;
    this.frameMeta.windVx = desc.windVx || 0;
    this.frameMeta.windVy = desc.windVy || 0;
    this.frameMeta.frontX = desc.frontX || 0;
    this.frameMeta.frontY = desc.frontY || 0;
    this.frameMeta.frontRadius = desc.frontRadius || 0;
    this.frameMeta.frontKind = desc.frontKind !== undefined ? desc.frontKind : 255;

    this.fields.width = desc.gridWidth;
    this.fields.height = desc.gridHeight;
    this.fields.overlayWidth = desc.overlayWidth;
    this.fields.overlayHeight = desc.overlayHeight;
    this.fields.maxFlow = desc.maxFlow;
    this.fields.texDirtyMask = desc.texDirtyMask;
    this.fields.terrainDirty = (desc.texDirtyMask & WASM_TEX_DIRTY.HEIGHT) !== 0;

    if (this.world) {
      this.world.worldEpoch = desc.worldEpoch;
      this.world.seaZ = desc.seaLevelZ;
      this.world.worldWidth = desc.worldWidth;
      this.world.worldHeight = desc.worldHeight;
      this.world.gridWidth = desc.gridWidth;
      this.world.gridHeight = desc.gridHeight;
      this.world.terrainHeightScale = desc.terrainHeightScale;
      this.world.topology = desc.topology;
      this.world.mapPreset = desc.mapPreset;
      this.world.startOrigin = desc.startOrigin;
      this.world.biomeTarget = desc.biomeTarget;
      this.world.enableWeather = this.frameMeta.enableWeather;
      this.world.weatherMode = this.frameMeta.weatherMode;
    }
  }

  decodeBinary(buffer, nowMs = performance.now()) {
    if (!buffer || buffer.byteLength < 4 || !this._core.ready) return null;
    const dv = new DataView(buffer);
    const msgType = dv.getUint8(0);
    const version = dv.getUint8(1);
    if (version !== WIRE_PROTOCOL_VERSION) return null;

    let worldCfg = null;
    if (msgType === WIRE_MSG.WORLD_INIT) {
      worldCfg = parseWorldInitConfig(dv);
      if (!worldCfg) return null;
    }

    const res = this._core.ingestBinary(buffer, nowMs);
    if (res === WASM_INGEST.INVALID) return null;

    const desc = this._core.getFrameDesc();
    if (res === WASM_INGEST.WORLD_INIT) {
      this.world = worldCfg;
      this._syncMetaFromWasm(desc);
      if (this.onWorldInit) this.onWorldInit(this.world, desc);
      return { type: 'world_init', world: this.world };
    }

    this._syncMetaFromWasm(desc);

    if (res === WASM_INGEST.FRAME_DELTA) {
      if (this.onFrameDelta) this.onFrameDelta(this.frameMeta, desc);
      return { type: 'frame_delta', meta: this.frameMeta };
    }
    if (res === WASM_INGEST.FIELD_SNAPSHOT) {
      const mask = dv.getUint8(2);
      if (this.onFieldSnapshot) this.onFieldSnapshot(mask, desc);
      return { type: 'field_snapshot', mask };
    }
    if (res === WASM_INGEST.TERRAIN_PATCH) {
      if (this.onTerrainPatch) this.onTerrainPatch(desc);
      return { type: 'terrain_patch' };
    }
    return null;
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
