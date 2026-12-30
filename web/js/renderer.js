// Zero-Dependency Isometric Pixel-3D WebGL2 Diorama Renderer for Critter Commons 3D.
// Driven directly by WASM Client Core packed VBO buffers (7 scene passes + POST_FS ink/cel/Bayer pass).

import {
  clamp,
  lerp,
  mat4Create,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  mat4Perspective,
  projectWorldToScreen,
  snapOrthoTargetSubTexel,
  unprojectScreenRay,
} from './math3d.js';
import {
  buildOrganMeshAtlas,
  createCarcassMesh,
  createEffectRingMesh,
  createEffectSphereMesh,
  createEggMesh,
  createFoodCacheMesh,
  createKelpMesh,
  createMacroChevronMesh,
  createMicroSwarmMesh,
  createRockMesh,
  createShadowDiscMesh,
  createShrubMesh,
  createTreeMesh,
} from './meshes3d.js';
import {
  WASM_OVERLAY,
  WASM_QUALITY,
  WASM_TEX_DIRTY,
  wasmCore,
} from './wasm_bridge.js';

const QUALITY_PRESETS = {
  pixel2x: { code: WASM_QUALITY.PIXEL_2X, scale: 2, dprCap: 1.0, dither: 1.0, waterGrid: 64, waterDetail: 0.8 },
  pixel3x: { code: WASM_QUALITY.PIXEL_3X, scale: 3, dprCap: 1.0, dither: 1.0, waterGrid: 48, waterDetail: 0.6 },
  crisp1x: { code: WASM_QUALITY.CRISP_1X, scale: 1, dprCap: 1.0, dither: 0.0, waterGrid: 96, waterDetail: 1.0 },
};

const MAX_HERD_DOM_LABELS = 32;

// ============================================================================
// GLSL ES 3.00 Shaders (Isometric Pixel-3D Diorama)
// ============================================================================

const TERRAIN_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in uint a_uvPacked;
layout(location = 2) in uint a_metaPacked;

uniform mat4 u_viewProj;

out vec3 v_worldPos;
out vec2 v_uv;
out vec4 v_meta; // biomeNorm, moisture, riverFlux, slope
flat out uint v_biome;

void main() {
  v_worldPos = a_pos;
  float u = float(a_uvPacked & 0xFFFFu) / 65535.0;
  float v = float((a_uvPacked >> 16u) & 0xFFFFu) / 65535.0;
  v_uv = vec2(u, v);

  uint biomeId = a_metaPacked & 0xFFu;
  float biome = float(biomeId) / 10.0;
  float moist = float((a_metaPacked >> 8u) & 0xFFu) / 255.0;
  float river = float((a_metaPacked >> 16u) & 0xFFu) / 255.0;
  float slope = float((a_metaPacked >> 24u) & 0xFFu) / 255.0;
  v_meta = vec4(biome, moist, river, slope);
  v_biome = biomeId;

  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}
`;

const TERRAIN_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec2 v_uv;
in vec4 v_meta;
flat in uint v_biome;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform float u_heightScale;
uniform float u_time;
uniform vec4 u_ovFlags;     // biomeOn, nutrientOn, tempOn, pheroOn
uniform vec2 u_fogStartEnd;
uniform vec4 u_weather;     // cloudCover, precip, snowFrac, drought
uniform vec4 u_windFront;   // windX, windY, frontX, frontY
uniform float u_frontRad;
uniform sampler2D u_ecoTex;   // r=plant, g=nutrient, b=detritus, a=temp
uniform sampler2D u_pheroTex; // r=ph0, g=ph1, b=ph2

out vec4 outColor;

float hash2(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash2(i), hash2(i + vec2(1.0, 0.0)), f.x),
    mix(hash2(i + vec2(0.0, 1.0)), hash2(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

void main() {
  // Crisp per-triangle flat facet normal for diorama terraces
  vec3 fn = cross(dFdx(v_worldPos), dFdy(v_worldPos));
  float fnLen = length(fn);
  vec3 N = fnLen > 1e-5 ? (fn / fnLen) : vec3(0.0, 0.0, 1.0);
  if (N.z < 0.0) N = -N;

  float elev = v_worldPos.z;
  float relH = (elev - u_seaZ) / max(u_heightScale - u_seaZ, 1.0);
  float waterDepth = u_seaZ - elev;
  float moisture = v_meta.y;
  float river = v_meta.z;
  float slope = clamp(max(v_meta.w, 1.0 - N.z), 0.0, 1.0);

  vec4 eco = texture(u_ecoTex, v_uv);
  vec4 phero = texture(u_pheroTex, v_uv);
  float plant = eco.r;
  float nutrient = eco.g;
  float detritus = eco.b;
  float tempN = eco.a;

  // Pixel-quantized world-space micro-grain
  vec2 qxy = floor(v_worldPos.xy * 0.25) * 0.25;
  float nMacro = vnoise(qxy * 0.045);
  float nMicro = vnoise(qxy * 0.18);

  vec3 deepBed    = mix(vec3(0.05, 0.14, 0.21), vec3(0.08, 0.20, 0.26), step(0.5, nMacro));
  vec3 reefSand   = mix(vec3(0.40, 0.43, 0.32), vec3(0.52, 0.50, 0.38), step(0.5, nMicro));
  vec3 wetSand    = vec3(0.46, 0.40, 0.28);
  vec3 drySand    = vec3(0.76, 0.68, 0.48);
  vec3 desertCol  = mix(vec3(0.74, 0.55, 0.34), vec3(0.82, 0.64, 0.42), step(0.55, nMacro));
  vec3 grassDry   = vec3(0.40, 0.47, 0.23);
  vec3 grassLush  = mix(vec3(0.20, 0.48, 0.19), vec3(0.28, 0.58, 0.24), step(0.5, nMicro));
  vec3 forestCol  = mix(vec3(0.12, 0.30, 0.14), vec3(0.18, 0.37, 0.17), step(0.5, nMacro));
  vec3 cliffRock  = mix(vec3(0.25, 0.27, 0.30), vec3(0.39, 0.39, 0.38), step(0.48, nMicro));
  vec3 alpineSnow = vec3(0.86, 0.90, 0.94);
  vec3 swampCol   = mix(vec3(0.14, 0.24, 0.14), vec3(0.22, 0.34, 0.17), step(0.46, nMicro));
  vec3 savannaCol = mix(vec3(0.66, 0.54, 0.24), vec3(0.56, 0.44, 0.20), step(0.52, nMacro));
  vec3 tundraCol  = mix(vec3(0.44, 0.48, 0.49), vec3(0.58, 0.62, 0.64), step(0.56, nMicro));
  vec3 volcanicCol = mix(vec3(0.14, 0.13, 0.14), vec3(0.24, 0.21, 0.21), step(0.52, nMicro));

  vec3 albedo;
  float emberGlow = 0.0;
  if (waterDepth > 0.0) {
    float shallowT = 1.0 - smoothstep(2.0, 26.0, waterDepth);
    albedo = mix(deepBed, reefSand, step(0.45, shallowT));
    albedo = mix(albedo, vec3(0.11, 0.40, 0.24), clamp(plant * 0.7 * shallowT, 0.0, 0.6));
  } else {
    float beachT = smoothstep(0.0, 0.075, relH);
    vec3 meadow = mix(grassDry, grassLush, step(0.32, plant));
    vec3 biomeLand = mix(desertCol, meadow, smoothstep(0.18, 0.40, moisture));
    biomeLand = mix(biomeLand, forestCol, smoothstep(0.54, 0.76, moisture) * (0.45 + 0.55 * plant));
    vec3 shore = mix(wetSand, drySand, step(0.02, relH));
    albedo = mix(shore, biomeLand, beachT);

    // Authoritative 11-biome Pixel-3D surface palettes
    if (v_biome == 7u) {
      // Swamp: dark peat, olive moss & duckweed flats
      albedo = mix(swampCol, vec3(0.18, 0.38, 0.19), clamp(plant * 0.55, 0.0, 0.55));
    } else if (v_biome == 8u) {
      // Savanna: warm ochre grassland & terracotta soil
      albedo = mix(savannaCol, vec3(0.44, 0.50, 0.20), clamp(plant * 0.45, 0.0, 0.45));
    } else if (v_biome == 9u) {
      // Tundra: permafrost slate, lichen amber & frost patches
      vec3 lichen = vec3(0.50, 0.44, 0.30);
      albedo = mix(tundraCol, lichen, step(0.66, nMacro) * 0.45);
      albedo = mix(albedo, alpineSnow, step(0.76, nMicro) * 0.42);
    } else if (v_biome == 10u) {
      // Volcanic: charcoal basalt, dark ash & subtle geothermal ember fissures
      albedo = volcanicCol;
      float crack = smoothstep(0.78, 0.94, vnoise(qxy * 0.11 + vec2(3.1, 7.4)));
      emberGlow = crack * smoothstep(0.14, 0.52, slope) * (0.65 + 0.35 * sin(u_time * 2.2 + nMacro * 6.28));
    } else if (v_biome == 6u) {
      float alpineT = smoothstep(0.42, 0.70, relH);
      albedo = mix(albedo, cliffRock * 1.08, max(0.55, alpineT * 0.85));
      if (relH > 0.62 && slope < 0.36) {
        albedo = mix(albedo, alpineSnow, 0.88);
      }
    } else {
      float alpineT = smoothstep(0.52, 0.74, relH);
      albedo = mix(albedo, cliffRock * 1.05, alpineT * 0.8);
      if (relH > 0.72 && slope < 0.32) {
        albedo = mix(albedo, alpineSnow, 0.88);
      }
    }
  }

  // Steep terrace cliff faces (preserve volcanic dark basalt on volcanic slopes)
  if (slope > 0.24) {
    vec3 slopeCol = (v_biome == 10u) ? (volcanicCol * 0.85) : cliffRock;
    albedo = mix(albedo, slopeCol, clamp((slope - 0.24) * 2.5, 0.0, 0.92));
  }

  // Weather surface effects: rain wetness darkening & blizzard snow dusting
  if (waterDepth <= 0.0 && u_ovFlags.x > 0.5) {
    float rainWet = u_weather.y * (1.0 - u_weather.z);
    albedo *= (1.0 - 0.18 * rainWet);
    float snowCov = u_weather.y * u_weather.z * (1.0 - clamp(slope * 1.8, 0.0, 0.85));
    if (snowCov > 0.06) {
      float frostMask = step(1.0 - snowCov * 0.95, nMicro * 0.65 + nMacro * 0.35);
      albedo = mix(albedo, alpineSnow, frostMask * clamp(snowCov * 1.15, 0.0, 0.82));
    }
  }

  // River bed & stream channel
  if (waterDepth <= 0.5 && river > 0.10) {
    float rivT = smoothstep(0.10, 0.44, river);
    vec3 rivCol = mix(vec3(0.10, 0.36, 0.50), vec3(0.22, 0.60, 0.72), 0.5 + 0.5 * sin(u_time * 2.8 + v_worldPos.x * 0.14));
    albedo = mix(albedo, rivCol, rivT * 0.82);
  }

  albedo = mix(albedo, vec3(0.48, 0.34, 0.18), clamp(detritus * 0.48, 0.0, 0.42));

  // Subtle stepped terrace contour lines
  float stepZ = max(2.0, u_heightScale / 56.0);
  float terraceFrac = fract(max(elev - u_seaZ, 0.0) / stepZ);
  float contour = (elev > u_seaZ && terraceFrac < 0.07) ? 0.10 : 0.0;
  albedo *= (1.0 - contour);

  // Neutral topographic contour mode when Biomes toggle is off
  if (u_ovFlags.x < 0.5) {
    float elevBand = floor(clamp(elev / max(u_heightScale, 1.0), 0.0, 1.0) * 14.0) / 14.0;
    albedo = mix(vec3(0.16, 0.21, 0.26), vec3(0.36, 0.43, 0.50), elevBand);
    albedo += vec3(0.09) * step(0.92, abs(sin(elev * 0.65)));
  }

  // Ecology overlays
  if (u_ovFlags.y > 0.5) {
    albedo = mix(albedo, vec3(0.08, 0.84, 0.96), clamp(nutrient * 0.72, 0.0, 0.72));
  }
  if (u_ovFlags.z > 0.5) {
    vec3 coldC = vec3(0.12, 0.42, 0.95);
    vec3 midC  = vec3(0.20, 0.84, 0.45);
    vec3 hotC  = vec3(0.96, 0.26, 0.16);
    vec3 tCol = tempN < 0.5 ? mix(coldC, midC, tempN * 2.0) : mix(midC, hotC, (tempN - 0.5) * 2.0);
    albedo = mix(albedo, tCol, 0.55);
  }
  if (u_ovFlags.w > 0.5) {
    vec3 pCol = vec3(phero.r, phero.g, phero.b);
    float pMag = clamp(max(pCol.r, max(pCol.g, pCol.b)) * 1.4, 0.0, 0.85);
    albedo = mix(albedo, pCol * 1.35, pMag);
  }

  // 3-Band Cel Lighting + Drifting Cloud & Synoptic Front Shadows
  float ndl = dot(N, u_sunDir);
  float cel = ndl > 0.36 ? 1.08 : (ndl > -0.04 ? 0.84 : 0.58);
  vec2 cloudDrift = v_worldPos.xy * 0.0024 - u_windFront.xy * (u_time * 0.0018);
  float cloudPatch = vnoise(cloudDrift) * 0.65 + vnoise(cloudDrift * 2.1 + vec2(4.2, 1.9)) * 0.35;
  float cloudShad = smoothstep(0.85 - u_weather.x * 0.78, 0.98 - u_weather.x * 0.45, cloudPatch) * u_weather.x * 0.38;
  float frontShad = 0.0;
  if (u_frontRad > 10.0) {
    float fd = length(v_worldPos.xy - u_windFront.zw) / u_frontRad;
    frontShad = (1.0 - smoothstep(0.25, 1.05, fd)) * u_weather.x * 0.22;
  }
  float sunVisW = clamp(1.0 - cloudShad - frontShad, 0.45, 1.0);
  vec3 hemi = mix(vec3(0.16, 0.19, 0.22), u_skyColor * 0.78, N.z * 0.5 + 0.5);
  vec3 lit = albedo * (hemi + u_sunColor * (cel * 0.86 * sunVisW));
  if (emberGlow > 0.01 && u_ovFlags.x > 0.5) {
    lit += vec3(0.95, 0.32, 0.06) * (emberGlow * 0.75);
  }

  if (waterDepth > 0.0) {
    float depthAbs = 1.0 - exp(-waterDepth * 0.022);
    lit = mix(lit, vec3(0.03, 0.12, 0.20) * (0.4 + 0.6 * max(u_sunDir.z, 0.1)), depthAbs * 0.62);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  vec3 finalCol = mix(lit, u_horizonColor, fogT * fogT * 0.85);

  outColor = vec4(finalCol, 1.0 / 255.0);
}
`;

const WATER_VS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;

uniform mat4 u_viewProj;
uniform float u_seaZ;
uniform float u_heightScale;
uniform float u_time;
uniform float u_detail;
uniform float u_windSpeed;
uniform sampler2D u_heightTex;

out vec3 v_worldPos;
out vec2 v_uv;

float decodeTerrH(vec4 h) {
  float hi = floor(h.r * 255.0 + 0.5);
  float lo = floor(h.g * 255.0 + 0.5);
  return (hi * 256.0 + lo) / 65535.0;
}

float sampleTerrZ(vec2 uv) {
  ivec2 sz = textureSize(u_heightTex, 0);
  ivec2 maxIdx = max(sz - ivec2(1), ivec2(0));
  vec2 cUv = clamp(uv, 0.0, 1.0);
  vec2 f = cUv * vec2(sz) - 0.5;
  vec2 f0 = floor(f);
  vec2 t = f - f0;
  ivec2 p0 = clamp(ivec2(f0), ivec2(0), maxIdx);
  ivec2 p1 = clamp(ivec2(f0) + ivec2(1), ivec2(0), maxIdx);

  float h00 = decodeTerrH(texelFetch(u_heightTex, ivec2(p0.x, p0.y), 0));
  float h10 = decodeTerrH(texelFetch(u_heightTex, ivec2(p1.x, p0.y), 0));
  float h01 = decodeTerrH(texelFetch(u_heightTex, ivec2(p0.x, p1.y), 0));
  float h11 = decodeTerrH(texelFetch(u_heightTex, ivec2(p1.x, p1.y), 0));

  return mix(mix(h00, h10, t.x), mix(h01, h11, t.x), t.y) * u_heightScale;
}

void main() {
  float tz = sampleTerrZ(a_uv);
  float depth = max(0.0, u_seaZ - tz);
  float atten = smoothstep(0.0, 6.0, depth);
  float chop = 1.0 + clamp(u_windSpeed * 0.045, 0.0, 1.6);
  float w1 = sin(a_pos.x * 0.045 + u_time * (1.45 * chop) + a_pos.y * 0.021);
  float w2 = cos(a_pos.y * 0.058 - u_time * (1.15 * chop) + a_pos.x * 0.017);
  float wave = (w1 * 0.55 + w2 * 0.45) * 0.45 * chop * atten * u_detail;

  vec3 wp = vec3(a_pos.x, a_pos.y, u_seaZ + wave);
  v_worldPos = wp;
  v_uv = a_uv;
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const WATER_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

in vec3 v_worldPos;
in vec2 v_uv;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform float u_heightScale;
uniform float u_time;
uniform float u_detail;
uniform vec2 u_fogStartEnd;
uniform sampler2D u_heightTex;

out vec4 outColor;

float bayer4(vec2 p) {
  int x = int(mod(p.x, 4.0));
  int y = int(mod(p.y, 4.0));
  int idx = y * 4 + x;
  const float m[16] = float[16](
     0.5/16.0,  8.5/16.0,  2.5/16.0, 10.5/16.0,
    12.5/16.0,  4.5/16.0, 14.5/16.0,  6.5/16.0,
     3.5/16.0, 11.5/16.0,  1.5/16.0,  9.5/16.0,
    15.5/16.0,  7.5/16.0, 13.5/16.0,  5.5/16.0
  );
  return m[idx];
}

float decodeTerrH(vec4 h) {
  float hi = floor(h.r * 255.0 + 0.5);
  float lo = floor(h.g * 255.0 + 0.5);
  return (hi * 256.0 + lo) / 65535.0;
}

float sampleTerrZ(vec2 uv) {
  ivec2 sz = textureSize(u_heightTex, 0);
  ivec2 maxIdx = max(sz - ivec2(1), ivec2(0));
  vec2 cUv = clamp(uv, 0.0, 1.0);
  vec2 f = cUv * vec2(sz) - 0.5;
  vec2 f0 = floor(f);
  vec2 t = f - f0;
  ivec2 p0 = clamp(ivec2(f0), ivec2(0), maxIdx);
  ivec2 p1 = clamp(ivec2(f0) + ivec2(1), ivec2(0), maxIdx);

  float h00 = decodeTerrH(texelFetch(u_heightTex, ivec2(p0.x, p0.y), 0));
  float h10 = decodeTerrH(texelFetch(u_heightTex, ivec2(p1.x, p0.y), 0));
  float h01 = decodeTerrH(texelFetch(u_heightTex, ivec2(p0.x, p1.y), 0));
  float h11 = decodeTerrH(texelFetch(u_heightTex, ivec2(p1.x, p1.y), 0));

  return mix(mix(h00, h10, t.x), mix(h01, h11, t.x), t.y) * u_heightScale;
}

void main() {
  float tz = sampleTerrZ(v_uv);
  float depth = u_seaZ - tz;
  float outEdge = max(max(-v_uv.x, v_uv.x - 1.0), max(-v_uv.y, v_uv.y - 1.0));
  if (depth < -0.20 || (outEdge > 0.0 && depth <= 0.0)) discard;

  vec2 p = v_worldPos.xy;
  float t = u_time;
  float dth = bayer4(gl_FragCoord.xy);

  // Stepped turquoise -> mid teal -> abyssal sapphire depth bands with Bayer dither transitions
  float sunLight = 0.45 + 0.55 * max(u_sunDir.z, 0.15);
  vec3 shallowCol = vec3(0.11, 0.62, 0.64) * sunLight;
  vec3 midCol     = vec3(0.05, 0.36, 0.48) * sunLight;
  vec3 deepCol    = vec3(0.02, 0.13, 0.25) * sunLight;

  float depthT = 1.0 - exp(-max(depth, 0.0) * 0.052);
  vec3 waterBody = depthT < 0.45
    ? mix(shallowCol, midCol, step(dth, smoothstep(0.16, 0.45, depthT)))
    : mix(midCol, deepCol, step(dth, smoothstep(0.45, 0.82, depthT)));

  // Animated pixel wave glints
  float glintWave = sin(p.x * 0.14 + t * 1.9 + p.y * 0.09) * cos(p.y * 0.16 - t * 1.5);
  float glint = step(0.68, glintWave + dth * 0.18) * u_detail;
  vec3 col = waterBody + u_sunColor * glint * 0.18;

  // Pixel shoreline foam band
  float inBounds = 1.0 - smoothstep(0.0, 0.015, outEdge);
  float foamBand = (1.0 - smoothstep(0.15, 3.4, max(depth, 0.0))) * smoothstep(-0.2, 0.25, depth) * inBounds;
  float foamWave = 0.55 + 0.45 * sin(depth * 4.0 - t * 3.4 + sin(p.x * 0.12 + p.y * 0.12) * 2.2);
  float foam = step(dth, foamBand * foamWave * 1.15);
  col = mix(col, vec3(0.90, 0.96, 0.98) * (0.58 + 0.42 * max(u_sunDir.z, 0.2)), foam * 0.85);

  float alpha = clamp(mix(0.32, 0.82, depthT) + foam * 0.45, 0.22, 0.92);
  alpha *= mix(1.0, smoothstep(0.0, 1.5, depth), 1.0 - inBounds);

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  col = mix(col, u_horizonColor, fogT * fogT * 0.80);

  outColor = vec4(col, alpha);
}
`;

// Unified 11-Organ Atlas Shader (48 B / instance: loc 3..6)
const CREATURE_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

layout(location = 3) in vec4 a_instPosLen; // jx, jy, jz, length
layout(location = 4) in vec4 a_instQuat;   // qx, qy, qz, qw
layout(location = 5) in vec2 a_instRad;    // rx, ry
layout(location = 6) in uvec2 a_instMeta;  // .x = rgba8888 (rgb, hp8), .y = packed flags/pat/anim/status/glow4/slotTag6

uniform mat4 u_viewProj;
uniform float u_time;
uniform int u_meshKind; // 0..10 Organ Atlas ID

out vec3 v_worldPos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec2 v_hpGlow;
flat out uint v_metaY;

vec3 qrot(vec4 q, vec3 v) {
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

void main() {
  uint mx = a_instMeta.x;
  uint my = a_instMeta.y;
  float r8 = float(mx & 0xFFu) / 255.0;
  float g8 = float((mx >> 8u) & 0xFFu) / 255.0;
  float b8 = float((mx >> 16u) & 0xFFu) / 255.0;
  float hpFrac = float((mx >> 24u) & 0xFFu) / 255.0;
  float glow = float((my >> 22u) & 0x0Fu) / 15.0;
  float anim = float((my >> 15u) & 0x1Fu) / 31.0;

  vec3 pos = a_pos;
  vec3 norm = a_normal;

  if (u_meshKind == 6) {
    // MouthMandibles: upper (uv.y < 0.5) & lower (uv.y >= 0.5) hinge at x=0.05
    float sideSign = a_uv.y < 0.5 ? 1.0 : -1.0;
    float snapWave = 0.55 + 0.45 * sin(u_time * 11.0 + a_instPosLen.x * 0.2);
    float jawAng = sideSign * (0.04 + 0.46 * anim * snapWave);
    float ca = cos(jawAng), sa = sin(jawAng);
    float px = pos.x - 0.05;
    pos.x = 0.05 + px * ca - pos.z * sa;
    pos.z = px * sa + pos.z * ca;
    norm = vec3(norm.x * ca - norm.z * sa, norm.y, norm.x * sa + norm.z * ca);
  } else if (u_meshKind == 7) {
    // GripPincers: left (uv.y < 0.5) & right (uv.y >= 0.5) claws clamp at x=0.16
    float clawSign = a_uv.y < 0.5 ? 1.0 : -1.0;
    float yawAng = clawSign * (0.28 * (1.0 - anim) - 0.26 * anim);
    float ca = cos(yawAng), sa = sin(yawAng);
    float px = pos.x - 0.16;
    pos.x = 0.16 + px * ca - pos.y * sa;
    pos.y = px * sa + pos.y * ca;
    norm = vec3(norm.x * ca - norm.y * sa, norm.x * sa + norm.y * ca, norm.z);
  } else if (u_meshKind == 8) {
    // OrganSac: radial breathing & vocal inflation
    float breath = 0.06 * sin(u_time * 3.8 + a_instPosLen.y * 0.3);
    float inflate = 1.0 + (breath + 0.58 * anim) * sin(clamp(a_uv.x, 0.0, 1.0) * 3.14159);
    pos.yz *= inflate;
  } else if (u_meshKind == 9) {
    // CrestFan: folds sleekly at rest, flares open via display actuator
    pos.y *= (0.28 + 1.02 * anim);
    pos.z = pos.z * (0.45 + 0.80 * anim) + anim * 0.28 * a_uv.x;
  } else if (u_meshKind == 10) {
    // BioTechOrgan: high-frequency charge vibration when firing
    if (anim > 0.3) {
      pos.yz *= (1.0 + 0.12 * anim * sin(u_time * 36.0 + a_uv.x * 18.0));
    }
  }

  vec3 scale = vec3(max(a_instPosLen.w, 0.1), max(a_instRad.x, 0.1), max(a_instRad.y, 0.1));
  vec3 worldP = a_instPosLen.xyz + qrot(a_instQuat, pos * scale);
  vec3 worldN = normalize(qrot(a_instQuat, norm / max(scale, vec3(0.05))));

  v_worldPos = worldP;
  v_normal = worldN;
  v_uv = a_uv;
  v_color = vec3(r8, g8, b8);
  v_hpGlow = vec2(hpFrac, glow);
  v_metaY = my;

  gl_Position = u_viewProj * vec4(worldP, 1.0);
}
`;

const CREATURE_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;
in vec2 v_hpGlow;
flat in uint v_metaY;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform float u_time;
uniform int u_meshKind;
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  // Crisp flat facet normal via screen-space derivatives
  vec3 fn = cross(dFdx(v_worldPos), dFdy(v_worldPos));
  float fnLen = length(fn);
  vec3 N = fnLen > 1e-5 ? (fn / fnLen) : normalize(v_normal);
  vec3 V = normalize(u_camPos - v_worldPos);
  if (dot(N, V) < 0.0) N = -N;

  float hpFrac = v_hpGlow.x;
  float glow = v_hpGlow.y;
  uint my = v_metaY;
  uint flags = my & 0x3Fu;
  bool isSelected = ((my >> 6u) & 1u) != 0u;
  uint patByte = (my >> 7u) & 0xFFu;
  uint pType = patByte & 7u;
  float pScale = float((patByte >> 3u) & 3u) / 3.0;
  float pContrast = float((patByte >> 5u) & 7u) / 7.0;
  float anim = float((my >> 15u) & 0x1Fu) / 31.0;
  bool isDormant = (flags & 2u) != 0u;
  bool isSpore = (flags & 8u) != 0u;
  bool isStunned = ((my >> 20u) & 1u) != 0u;
  bool isWebbed = ((my >> 21u) & 1u) != 0u;
  uint slotTag6 = (my >> 26u) & 0x3Fu;

  vec3 base = v_color;
  vec3 extraEmit = vec3(0.0);

  if (u_meshKind == 0) {
    float belly = smoothstep(-0.5, 0.4, N.z);
    if (pType == 1u) {
      vec3 darkTop = base * (0.68 - 0.22 * pContrast);
      vec3 lightBelly = mix(base * 1.15, vec3(0.92, 0.94, 0.90), 0.45 * pContrast);
      base = mix(lightBelly, darkTop, belly);
    } else {
      base = mix(base * 0.78, base * 1.10, belly);
    }
    if (pType == 2u && pContrast > 0.05) {
      float freq = 3.0 + pScale * 5.0;
      float band = step(0.0, sin((v_uv.x * freq + v_uv.y * 0.65) * 6.28318));
      base = mix(base, mix(base * 0.16, min(vec3(1.0), base * 1.28 + vec3(0.10, 0.06, 0.0)), band), pContrast * 0.88);
    } else if (pType == 3u && pContrast > 0.05) {
      float freq = 5.0 + pScale * 7.0;
      float s1 = sin(v_uv.x * freq * 3.14159) * cos(v_uv.y * freq * 6.28318);
      float spot = step(0.28, s1);
      base = mix(base, base * 0.48 + vec3(0.05, 0.06, 0.03), spot * pContrast * 0.82);
    } else if (pType == 4u && pContrast > 0.05) {
      float freq = 2.5 + pScale * 4.0;
      float v0 = 0.5 + 0.5 * sin(v_uv.x * freq * 6.28318 - u_time * 2.2);
      float vein = step(0.65, v0);
      vec3 bioCol = mix(base * 1.5, vec3(0.20, 0.92, 1.0), 0.55);
      extraEmit += bioCol * vein * pContrast * 0.85;
    }
  } else if (u_meshKind == 1) {
    // EyeGem: sclera + pupil at forward pole
    float pupil = 1.0 - step(0.25, v_uv.x);
    float iris = (1.0 - step(0.42, v_uv.x)) * (1.0 - pupil);
    base = mix(vec3(0.95, 0.96, 0.94), vec3(0.18, 0.48, 0.65), iris);
    base = mix(base, vec3(0.03, 0.04, 0.06), pupil);
  } else if (u_meshKind == 2) {
    base = mix(base * 0.85, vec3(0.98, 0.94, 0.86), smoothstep(0.25, 0.85, v_uv.x));
  } else if (u_meshKind == 4) {
    float vein = 1.0 - smoothstep(0.0, 0.16, abs(v_uv.y - 0.5));
    base = mix(base, base * 1.35 + vec3(0.06, 0.14, 0.04), vein * 0.45);
  } else if (u_meshKind == 5) {
    float spar = 1.0 - smoothstep(0.0, 0.24, v_uv.y);
    base = mix(base * 1.12, base * 0.80 + vec3(0.10, 0.12, 0.16), spar * 0.45);
  } else if (u_meshKind == 6) {
    base = mix(base * 0.88, vec3(0.96, 0.92, 0.82), smoothstep(0.45, 0.95, v_uv.x));
  } else if (u_meshKind == 7) {
    base = mix(base * 0.68, base * 1.15 + vec3(0.12, 0.06, 0.12), smoothstep(0.40, 0.95, v_uv.x));
  } else if (u_meshKind == 8) {
    float pulse = 0.5 + 0.5 * sin(u_time * 5.0 + v_uv.x * 6.28318);
    extraEmit += base * (0.20 + 0.55 * anim) * (0.7 + 0.3 * pulse);
  } else if (u_meshKind == 9) {
    float edge = smoothstep(0.55, 0.98, v_uv.x);
    vec3 iridesc = mix(base, vec3(1.0, 0.78, 0.35), edge * 0.55);
    base = mix(base * 0.85, iridesc * 1.22, 0.55);
    extraEmit += iridesc * edge * (0.22 + 0.85 * anim + 0.55 * glow);
  } else if (u_meshKind == 10) {
    float muzzle = smoothstep(0.72, 0.98, v_uv.x);
    vec3 techCol = mix(base * 0.75, vec3(0.18, 0.92, 1.0), muzzle * (0.35 + 0.55 * anim));
    base = techCol;
    extraEmit += techCol * muzzle * (0.25 + 0.75 * anim);
  }

  if (hpFrac < 0.75) {
    float dmg = clamp((0.75 - hpFrac) / 0.75, 0.0, 1.0);
    base = mix(base, vec3(0.75, 0.12, 0.14), dmg * 0.55);
  }
  if (isDormant) {
    float lum = dot(base, vec3(0.299, 0.587, 0.114));
    base = mix(base, vec3(lum * 0.72), 0.62);
  }
  if (isSpore) glow = max(glow, 0.45);
  if (isWebbed) base = mix(base, vec3(0.92, 0.96, 1.0), 0.45);
  if (isStunned) {
    float arc = step(0.65, sin(v_uv.x * 32.0 + u_time * 28.0));
    extraEmit += vec3(0.35, 0.95, 1.0) * (0.35 + 1.15 * arc);
  }

  // 3-Band Cel Shading
  float ndl = dot(N, u_sunDir);
  float cel = ndl > 0.35 ? 1.15 : (ndl > -0.15 ? 0.86 : 0.56);
  vec3 hemi = mix(vec3(0.18, 0.21, 0.24), u_skyColor * 0.85, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (cel * 0.88)) + base * glow * 1.1 + extraEmit;

  if (isSelected) {
    float rim = pow(max(1e-4, 1.0 - max(dot(N, V), 0.0)), 2.4);
    lit += vec3(0.28, 0.80, 1.0) * (0.30 + 0.55 * rim);
  }

  if (v_worldPos.z < u_seaZ) {
    float absT = 1.0 - exp(-(u_seaZ - v_worldPos.z) * 0.020);
    lit = mix(lit, vec3(0.04, 0.19, 0.28), absT * 0.40);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT * 0.75);

  float tagAlpha = float(128u + max(slotTag6, 1u)) / 255.0;
  outColor = vec4(lit, tagAlpha);
}
`;

// Macro Pixel-Chevron Shader (16 B / instance: loc 3 vec3 pos, loc 4 uint packed)
const MACRO_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;

layout(location = 3) in vec3 a_macPos;
layout(location = 4) in uint a_macPacked;

uniform mat4 u_viewProj;
uniform vec2 u_virtRes;
uniform float u_projY;

out vec3 v_worldPos;
out vec3 v_normal;
out vec3 v_color;
flat out uint v_flags;
flat out uint v_instTag;

void main() {
  uint p = a_macPacked;
  float yaw = (float(p & 31u) / 31.0) * 6.2831853 - 3.14159265;
  vec3 col = vec3(
    float((p >> 5u) & 15u),
    float((p >> 9u) & 15u),
    float((p >> 13u) & 15u)
  ) / 15.0;
  float rad = 1.5 + float((p >> 17u) & 7u) * 2.0;
  uint dorm = (p >> 20u) & 1u;
  uint spore = (p >> 21u) & 1u;

  // Enforce >= 1.35 virtual-pixel screen-size clamp so 100k+ continental creatures remain crisp
  vec4 clipC = u_viewProj * vec4(a_macPos, 1.0);
  float virtPxPerU = 0.5 * u_virtRes.y * abs(u_projY) / max(abs(clipC.w), 1e-4);
  float effRad = max(rad, 1.35 / max(virtPxPerU, 1e-5));

  vec3 lp = vec3(a_pos.x * effRad * 1.45, a_pos.y * effRad * 0.95, a_pos.z * effRad * 0.95);
  float cy = cos(yaw), sy = sin(yaw);
  vec3 wp = a_macPos + vec3(lp.x * cy - lp.y * sy, lp.x * sy + lp.y * cy, lp.z);
  vec3 wn = normalize(vec3(a_normal.x * cy - a_normal.y * sy, a_normal.x * sy + a_normal.y * cy, a_normal.z));

  v_worldPos = wp;
  v_normal = wn;
  v_color = col;
  v_flags = dorm | (spore << 1u);
  v_instTag = 192u + (uint(gl_InstanceID) & 31u);
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const MACRO_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec3 v_color;
flat in uint v_flags;
flat in uint v_instTag;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 N = normalize(v_normal);
  vec3 base = v_color;
  if ((v_flags & 1u) != 0u) {
    float lum = dot(base, vec3(0.299, 0.587, 0.114));
    base = mix(base, vec3(lum * 0.72), 0.62);
  }
  float glow = ((v_flags & 2u) != 0u) ? 0.45 : 0.0;
  float ndl = dot(N, u_sunDir);
  float cel = ndl > 0.32 ? 1.14 : (ndl > -0.15 ? 0.86 : 0.58);
  vec3 hemi = mix(vec3(0.18, 0.21, 0.24), u_skyColor * 0.86, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (cel * 0.88)) + base * glow;

  if (v_worldPos.z < u_seaZ) {
    float absT = 1.0 - exp(-(u_seaZ - v_worldPos.z) * 0.020);
    lit = mix(lit, vec3(0.04, 0.19, 0.28), absT * 0.40);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT * 0.75);
  outColor = vec4(lit, float(v_instTag) / 255.0);
}
`;

// Bayer-Dithered Ground Contact Shadow Disc
const SHADOW_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;

layout(location = 3) in vec4 a_shPosRad; // x, y, z, radius
layout(location = 4) in vec4 a_shMeta;   // alpha, yaw, elong, 0

uniform mat4 u_viewProj;

out vec2 v_uv;
out float v_alpha;

void main() {
  float c = cos(a_shMeta.y);
  float s = sin(a_shMeta.y);
  vec2 p = vec2(a_pos.x * a_shMeta.z, a_pos.y) * a_shPosRad.w;
  vec2 rotP = vec2(p.x * c - p.y * s, p.x * s + p.y * c);
  vec3 wp = vec3(a_shPosRad.x + rotP.x, a_shPosRad.y + rotP.y, a_shPosRad.z);
  v_uv = a_uv;
  v_alpha = a_shMeta.x;
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const SHADOW_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in float v_alpha;
out vec4 outColor;

float bayer4(vec2 p) {
  int x = int(mod(p.x, 4.0));
  int y = int(mod(p.y, 4.0));
  int idx = y * 4 + x;
  const float m[16] = float[16](
     0.5/16.0,  8.5/16.0,  2.5/16.0, 10.5/16.0,
    12.5/16.0,  4.5/16.0, 14.5/16.0,  6.5/16.0,
     3.5/16.0, 11.5/16.0,  1.5/16.0,  9.5/16.0,
    15.5/16.0,  7.5/16.0, 13.5/16.0,  5.5/16.0
  );
  return m[idx];
}

void main() {
  float r2 = dot(v_uv, v_uv);
  if (r2 > 1.0) discard;
  float a = (1.0 - r2) * v_alpha * 1.45;
  if (a < bayer4(gl_FragCoord.xy)) discard;
  outColor = vec4(0.035, 0.055, 0.070, 1.0);
}
`;

const FLORA_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

layout(location = 3) in vec4 a_flPosScale;  // x, y, z, scale
layout(location = 4) in vec4 a_flColorMeta; // r, g, b, yaw

uniform mat4 u_viewProj;
uniform float u_time;
uniform float u_swayAmp;
uniform float u_swayFreq;
uniform vec2 u_windVec;

out vec3 v_worldPos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
flat out uint v_instTag;

void main() {
  float yaw = a_flColorMeta.w;
  float c = cos(yaw);
  float s = sin(yaw);

  vec3 lp = a_pos;
  float phase = a_flPosScale.x * 0.05 + a_flPosScale.y * 0.04 + yaw;
  float bend = lp.z * lp.z * u_swayAmp;
  lp.x += sin(u_time * u_swayFreq + phase) * bend;
  lp.y += cos(u_time * (u_swayFreq * 0.83) + phase * 1.3) * bend * 0.75;

  vec3 rotP = vec3(lp.x * c - lp.y * s, lp.x * s + lp.y * c, lp.z) * a_flPosScale.w;
  vec3 rotN = normalize(vec3(a_normal.x * c - a_normal.y * s, a_normal.x * s + a_normal.y * c, a_normal.z));

  // Directional wind lean on terrestrial canopy/shrubs
  float windLean = lp.z * lp.z * u_swayAmp * a_flPosScale.w * 0.14;
  rotP.xy += u_windVec * windLean;

  v_worldPos = a_flPosScale.xyz + rotP;
  v_normal = rotN;
  v_uv = a_uv;
  v_color = a_flColorMeta.rgb;
  v_instTag = 16u + (uint(gl_InstanceID) & 31u);
  gl_Position = u_viewProj * vec4(v_worldPos, 1.0);
}
`;

const FLORA_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;
flat in uint v_instTag;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform int u_floraKind;
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 fn = cross(dFdx(v_worldPos), dFdy(v_worldPos));
  float fnLen = length(fn);
  vec3 N = fnLen > 1e-5 ? (fn / fnLen) : normalize(v_normal);
  if (!gl_FrontFacing) N = -N;

  vec3 base = v_color;
  if (u_floraKind == 0) {
    vec3 bark = vec3(0.28, 0.20, 0.14);
    float canopyT = smoothstep(0.24, 0.34, v_uv.x);
    base = mix(bark, base * (0.78 + 0.36 * v_uv.x), canopyT);
  } else if (u_floraKind == 1 || u_floraKind == 2) {
    base *= (0.65 + 0.48 * v_uv.x);
  }

  float ndl = dot(N, u_sunDir);
  float cel = ndl > 0.32 ? 1.12 : (ndl > -0.10 ? 0.85 : 0.56);
  vec3 hemi = mix(vec3(0.14, 0.17, 0.19), u_skyColor * 0.78, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (cel * 0.88));

  if (v_worldPos.z < u_seaZ) {
    float absT = 1.0 - exp(-(u_seaZ - v_worldPos.z) * 0.022);
    lit = mix(lit, vec3(0.03, 0.16, 0.24), absT * 0.48);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT * 0.78);
  outColor = vec4(lit, float(v_instTag) / 255.0);
}
`;

const MICRO_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

layout(location = 3) in vec4 a_mPosYaw;   // x, y, z, yaw
layout(location = 4) in vec4 a_mMeta;     // guild, phase, scale, 0

uniform mat4 u_viewProj;
uniform float u_time;

out vec3 v_worldPos;
out vec3 v_normal;
out float v_guild;
out float v_wingMask;

void main() {
  float guild = a_mMeta.x;
  float ph = a_mMeta.y;
  float sc = a_mMeta.z;
  vec3 lp = a_pos;
  if (guild < 0.5) {
    lp.z += sin(u_time * 32.0 + ph) * 0.65 * a_uv.y;
  } else if (guild < 1.5) {
    lp.y *= mix(1.0, 0.30, a_uv.y);
    lp.z *= 0.72;
  } else {
    lp.z += sin(u_time * 7.0 + ph) * 0.28 * a_uv.y;
    lp.y *= 0.65;
  }
  lp *= sc;

  float c = cos(a_mPosYaw.w);
  float s = sin(a_mPosYaw.w);
  vec3 rotP = vec3(lp.x * c - lp.y * s, lp.x * s + lp.y * c, lp.z);
  vec3 rotN = normalize(vec3(a_normal.x * c - a_normal.y * s, a_normal.x * s + a_normal.y * c, a_normal.z));
  vec3 wp = a_mPosYaw.xyz + rotP;

  v_worldPos = wp;
  v_normal = rotN;
  v_guild = guild;
  v_wingMask = a_uv.y;
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const MICRO_FS = `#version 300 es
precision highp float;

in vec3 v_worldPos;
in vec3 v_normal;
in float v_guild;
in float v_wingMask;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 N = normalize(v_normal);
  if (!gl_FrontFacing) N = -N;
  vec3 base;
  float glow = 0.0;
  if (v_guild < 0.5) {
    base = mix(vec3(0.95, 0.78, 0.22), vec3(0.88, 0.95, 1.0), smoothstep(0.3, 0.9, v_wingMask));
    glow = 0.22;
  } else if (v_guild < 1.5) {
    base = vec3(0.68, 0.42, 0.20);
  } else {
    base = mix(vec3(0.24, 0.88, 0.92), vec3(0.75, 0.98, 1.0), v_wingMask);
    glow = 0.42;
  }

  float ndl = dot(N, u_sunDir);
  float cel = ndl > 0.30 ? 1.12 : (ndl > -0.10 ? 0.86 : 0.60);
  vec3 hemi = mix(vec3(0.22, 0.25, 0.28), u_skyColor * 0.9, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (cel * 0.90)) + base * glow;

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT * 0.75);
  outColor = vec4(lit, 224.0 / 255.0);
}
`;

const WORLD_OBJ_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;

layout(location = 3) in vec4 a_objPosRad;   // xyz = world pos, w = radius
layout(location = 4) in vec4 a_objColMeta;  // rgb = tint, w = (kind*8 + flags) + progress

uniform mat4 u_viewProj;
uniform float u_time;

out vec3 v_worldPos;
out vec3 v_normal;
out vec3 v_color;
out float v_progress;
flat out int v_kind;
flat out int v_flags;
flat out uint v_instTag;

void main() {
  int packedMeta = int(floor(a_objColMeta.w));
  int kind = packedMeta / 8;
  int flags = packedMeta - kind * 8;
  float prog = fract(a_objColMeta.w);

  float yaw = ((flags & 1) != 0)
    ? 0.0
    : fract(a_objPosRad.x * 0.037 + a_objPosRad.y * 0.053) * 6.2831853;
  float cy = cos(yaw), sy = sin(yaw);

  float pulse = 1.0;
  if (kind == 1) {
    float freq = 2.4 + prog * 4.5 + (((flags & 2) != 0) ? 1.5 : 0.0);
    pulse = 1.0 + sin(u_time * freq + yaw) * (0.045 + 0.055 * prog);
  }

  vec3 lp = a_pos * (a_objPosRad.w * pulse);
  vec3 wp = a_objPosRad.xyz + vec3(lp.x * cy - lp.y * sy, lp.x * sy + lp.y * cy, lp.z);
  vec3 wn = normalize(vec3(a_normal.x * cy - a_normal.y * sy, a_normal.x * sy + a_normal.y * cy, a_normal.z));

  v_worldPos = wp;
  v_normal = wn;
  v_color = a_objColMeta.rgb;
  v_progress = prog;
  v_kind = kind;
  v_flags = flags;
  v_instTag = 228u + (uint(gl_InstanceID) & 15u);
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const WORLD_OBJ_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec3 v_color;
in float v_progress;
flat in int v_kind;
flat in int v_flags;
flat in uint v_instTag;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform float u_time;
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 fn = cross(dFdx(v_worldPos), dFdy(v_worldPos));
  float fnLen = length(fn);
  vec3 N = fnLen > 1e-5 ? (fn / fnLen) : normalize(v_normal);
  vec3 V = normalize(u_camPos - v_worldPos);
  if (dot(N, V) < 0.0) N = -N;

  float ndl = dot(N, u_sunDir);
  float cel = ndl > 0.34 ? 1.14 : (ndl > -0.10 ? 0.86 : 0.58);
  vec3 hemi = mix(vec3(0.18, 0.20, 0.22), u_skyColor * 0.90, N.z * 0.5 + 0.5);

  vec3 base = v_color;
  vec3 emissive = vec3(0.0);

  if (v_kind == 0) {
    float fresh = clamp(v_progress, 0.15, 1.0);
    base = mix(vec3(0.28, 0.23, 0.19), base, 0.45 + 0.55 * fresh);
  } else if (v_kind == 1) {
    float pulse = 0.55 + 0.45 * sin(u_time * (3.0 + v_progress * 5.0));
    float broodBoost = ((v_flags & 2) != 0) ? 0.38 : 0.0;
    vec3 glowCol = mix(vec3(1.0, 0.78, 0.32), vec3(1.0, 0.94, 0.65), v_progress);
    emissive = glowCol * ((0.15 + 0.55 * v_progress) * pulse + broodBoost * 0.65);
  } else {
    float spot = 0.86 + 0.14 * step(0.0, sin(v_worldPos.x * 1.9 + v_worldPos.y * 2.1));
    base *= spot;
  }

  vec3 lit = base * (hemi + u_sunColor * (cel * 0.90)) + emissive;
  if (v_worldPos.z < u_seaZ) {
    float absT = 1.0 - exp(-(u_seaZ - v_worldPos.z) * 0.020);
    lit = mix(lit, vec3(0.04, 0.19, 0.28), absT * 0.44);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT * 0.75);
  outColor = vec4(lit, float(v_instTag) / 255.0);
}
`;

const EFFECT_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;

layout(location = 3) in vec4 a_efPosRad;   // cx, cy, cz, radius
layout(location = 4) in vec4 a_efColAlpha; // r, g, b, alphaKindPacked

uniform mat4 u_viewProj;
uniform float u_time;

out vec3 v_worldPos;
out vec3 v_normal;
out vec3 v_color;
out float v_alpha;
flat out int v_kind;

void main() {
  float rad = max(a_efPosRad.w, 0.5);
  int efKind = int(floor(a_efColAlpha.w));
  float alpha = fract(a_efColAlpha.w);
  vec3 p = a_pos;
  if (efKind == 2) {
    float billow = 1.0 + 0.14 * sin(a_pos.x * 5.0 + u_time * 2.2) * cos(a_pos.y * 5.0 - u_time * 1.7);
    p *= billow;
  }
  vec3 wp = a_efPosRad.xyz + p * rad;
  v_worldPos = wp;
  v_normal = normalize(a_normal);
  v_color = a_efColAlpha.rgb;
  v_alpha = alpha;
  v_kind = efKind;
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const EFFECT_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec3 v_color;
in float v_alpha;
flat in int v_kind;

uniform vec3 u_camPos;
uniform vec3 u_horizonColor;
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 N = normalize(v_normal);
  vec3 V = normalize(u_camPos - v_worldPos);
  float ndv = abs(dot(N, V));
  vec3 col = v_color;
  float a = v_alpha;

  if (v_kind == 2) {
    float softEdge = pow(max(1e-4, ndv), 0.65);
    col = mix(col * 0.55, col * 1.25 + vec3(0.06, 0.05, 0.12), 1.0 - softEdge);
    a *= (0.28 + 0.62 * softEdge);
  } else if (v_kind == 4 || v_kind == 5) {
    col *= (0.65 + 0.55 * (1.0 - ndv)) * 1.35;
  } else {
    col *= (0.85 + 0.65 * (1.0 - ndv));
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  col = mix(col, u_horizonColor, fogT * fogT);
  outColor = vec4(col, clamp(a * (1.0 - fogT * 0.8), 0.0, 0.92));
}
`;

// In-world depth-tested GL_LINES shader (16 B/vert: vec3 pos, uint rgba)
const LINE_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in uint a_rgba;

uniform mat4 u_viewProj;

out vec4 v_color;

void main() {
  v_color = vec4(
    float(a_rgba & 0xFFu),
    float((a_rgba >> 8u) & 0xFFu),
    float((a_rgba >> 16u) & 0xFFu),
    float((a_rgba >> 24u) & 0xFFu)
  ) / 255.0;
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}
`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 v_color;
out vec4 outColor;
void main() {
  outColor = v_color;
}
`;

// Fullscreen Virtual-Pixel Post-Process Pass:
// 5-tap cross depth + ID silhouette ink outlines (#090e12), cel quantization & 4x4 Bayer dithering
const POST_VS = `#version 300 es
out vec2 v_uv;
void main() {
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  v_uv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

const POST_FS = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 v_uv;

uniform sampler2D u_colorTex;
uniform sampler2D u_depthTex;
uniform vec2 u_virtSize;
uniform float u_dither;
uniform float u_isOrtho;

out vec4 outColor;

float bayer4(vec2 p) {
  int x = int(mod(p.x, 4.0));
  int y = int(mod(p.y, 4.0));
  int idx = y * 4 + x;
  const float m[16] = float[16](
     0.5/16.0,  8.5/16.0,  2.5/16.0, 10.5/16.0,
    12.5/16.0,  4.5/16.0, 14.5/16.0,  6.5/16.0,
     3.5/16.0, 11.5/16.0,  1.5/16.0,  9.5/16.0,
    15.5/16.0,  7.5/16.0, 13.5/16.0,  5.5/16.0
  );
  return m[idx];
}

void main() {
  ivec2 maxP = max(ivec2(u_virtSize) - ivec2(1), ivec2(0));
  ivec2 p = clamp(ivec2(floor(v_uv * u_virtSize)), ivec2(0), maxP);

  vec4 cC = texelFetch(u_colorTex, p, 0);
  vec4 cL = texelFetch(u_colorTex, clamp(p + ivec2(-1,  0), ivec2(0), maxP), 0);
  vec4 cR = texelFetch(u_colorTex, clamp(p + ivec2( 1,  0), ivec2(0), maxP), 0);
  vec4 cD = texelFetch(u_colorTex, clamp(p + ivec2( 0, -1), ivec2(0), maxP), 0);
  vec4 cU = texelFetch(u_colorTex, clamp(p + ivec2( 0,  1), ivec2(0), maxP), 0);

  float dC = texelFetch(u_depthTex, p, 0).r;
  float dL = texelFetch(u_depthTex, clamp(p + ivec2(-1,  0), ivec2(0), maxP), 0).r;
  float dR = texelFetch(u_depthTex, clamp(p + ivec2( 1,  0), ivec2(0), maxP), 0).r;
  float dD = texelFetch(u_depthTex, clamp(p + ivec2( 0, -1), ivec2(0), maxP), 0).r;
  float dU = texelFetch(u_depthTex, clamp(p + ivec2( 0,  1), ivec2(0), maxP), 0).r;

  int tagC = int(floor(cC.a * 255.0 + 0.5));
  int tagL = int(floor(cL.a * 255.0 + 0.5));
  int tagR = int(floor(cR.a * 255.0 + 0.5));
  int tagD = int(floor(cD.a * 255.0 + 0.5));
  int tagU = int(floor(cU.a * 255.0 + 0.5));

  // Crisp 1-virtual-pixel silhouette ink outline (#090e12) on nearer edge of tag or depth jump
  float dThresh = mix(0.0022 * max(1.0 - dC, 0.08), 0.0032, u_isOrtho);
  bool ink = false;
  if (tagC > 0) {
    if ((tagL != tagC && (tagL == 0 || dC < dL - 0.0001 || (abs(dC - dL) <= 0.00035 && tagC > tagL))) ||
        (tagR != tagC && (tagR == 0 || dC < dR - 0.0001 || (abs(dC - dR) <= 0.00035 && tagC > tagR))) ||
        (tagD != tagC && (tagD == 0 || dC < dD - 0.0001 || (abs(dC - dD) <= 0.00035 && tagC > tagD))) ||
        (tagU != tagC && (tagU == 0 || dC < dU - 0.0001 || (abs(dC - dU) <= 0.00035 && tagC > tagU)))) {
      ink = true;
    }
    if ((dL - dC) > dThresh || (dR - dC) > dThresh || (dD - dC) > dThresh || (dU - dC) > dThresh) {
      ink = true;
    }
  }

  vec3 col = cC.rgb;
  if (u_dither > 0.5 && tagC > 0) {
    float b = (bayer4(vec2(p)) - 0.5) * (1.0 / 26.0);
    col = clamp(floor((col + b) * 24.0 + 0.5) / 24.0, 0.0, 1.0);
  }
  if (ink) {
    col = mix(col, vec3(0.0353, 0.0549, 0.0706), 0.88);
  }

  outColor = vec4(col, 1.0);
}
`;

// ============================================================================
// WebGL2 Helpers
// ============================================================================

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`Shader compile error: ${log}`);
  }
  return s;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(p);
    gl.deleteProgram(p);
    throw new Error(`Program link error: ${log}`);
  }
  return p;
}

function createInstancedMeshVao(gl, mesh, maxInstCap, bytesPerInst, setupAttribs) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

  const normBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

  if (mesh.uvs) {
    const uvBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
  }

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

  const instBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, maxInstCap * bytesPerInst, gl.DYNAMIC_DRAW);
  setupAttribs(gl, bytesPerInst);

  gl.bindVertexArray(null);
  return {
    vao,
    instBuf,
    indexCount: mesh.indices.length,
    capacity: maxInstCap,
    bytesPerInst,
  };
}

// ============================================================================
// WorldRenderer (Isometric Pixel-3D + WASM Client Core)
// ============================================================================

export class WorldRenderer {
  constructor(glCanvas, worldLabelsEl = null) {
    this.glCanvas = glCanvas;
    this.worldLabelsEl = worldLabelsEl;

    this.gl = glCanvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: true,
      powerPreference: 'high-performance',
    });

    this.quality = 'pixel2x';
    this.qualityCfg = QUALITY_PRESETS.pixel2x;

    // Dual-Mode Camera (Orthographic Isometric default + Perspective Chase)
    this.projectionMode = 'ortho';
    this.camera = {
      targetX: 2048,
      targetY: 2048,
      targetZ: 68,
      yaw: 0.785398,    // 45 deg isometric azimuth
      pitch: 0.61548,   // ~35.264 deg canonical isometric elevation
      distance: 2600,
      fov: (45 * Math.PI) / 180,
      eye: [2048, 2048, 1500],
    };

    this.viewMat = mat4Create();
    this.projMat = mat4Create();
    this.viewProj = mat4Create();
    this.invViewProj = mat4Create();
    this.cssWidth = 800;
    this.cssHeight = 600;
    this.virtWidth = 400;
    this.virtHeight = 300;
    this._pxPerU = 0.6;

    this.overlays = {
      biome: true,
      nutrient: false,
      temp: false,
      flow: false,
      phero: false,
      vision: true,
      social: true,
      acoustics: false,
    };

    this.selectedId = 0;
    this.inspectorData = null;
    this.activeTool = 'select';
    this.brushRadius = 64;
    this.cursorWorld = null;
    this.lastDrawCalls = 0;
    this.fps = 0;
    this._fpsFrames = 0;
    this._fpsLastMs = performance.now();
    this._startMs = performance.now();

    // Terrain chunk GPU mesh cache
    this.terrainChunks = new Map();
    this._terrainWorldEpoch = -1;
    this._terrainGridW = 0;
    this._terrainGridH = 0;

    // Water GPU mesh cache
    this.waterVao = null;
    this.waterVbo = null;
    this.waterIbo = null;
    this.waterIndexCount = 0;
    this.waterBuiltGrid = 0;
    this.waterBuiltSize = 0;
    this.waterBuiltH = 0;
    this.waterBuiltTopology = -1;

    // Virtual-pixel FBO
    this.pixelFbo = null;
    this.pixelColorTex = null;
    this.pixelDepthTex = null;
    this._fboW = 0;
    this._fboH = 0;

    // Scratch arrays (zero per-frame GC)
    this._snappedTarget = [0, 0, 0];
    this._tmpTarget = [0, 0, 0];
    this._tmpEye = [0, 0, 0];
    this._tmpUp = [0, 0, 1];
    this._selPose = [0, 0, 0, 0, 0, 0, 0];
    this._projOut = { x: 0, y: 0, ndcZ: 0, visible: false };
    this._boundsOut = { vmin_x: 0, vmin_y: 0, vmax_x: 0, vmax_y: 0, px_per_u: 0.5 };

    // Pooled DOM labels
    this._selLabelEl = null;
    this._selLabelText = '';
    this._herdLabelPool = [];
    this._initLabelPool();

    if (this.gl) {
      this._initGL();
    }
  }

  _initLabelPool() {
    if (!this.worldLabelsEl) return;
    this.worldLabelsEl.textContent = '';

    const sel = document.createElement('div');
    sel.className = 'world-label hidden';
    this.worldLabelsEl.appendChild(sel);
    this._selLabelEl = sel;

    for (let i = 0; i < MAX_HERD_DOM_LABELS; ++i) {
      const el = document.createElement('div');
      el.className = 'herd-label hidden';
      this.worldLabelsEl.appendChild(el);
      this._herdLabelPool.push({ el, text: '' });
    }
  }

  _initGL() {
    const gl = this.gl;
    this.terrainProg = linkProgram(gl, TERRAIN_VS, TERRAIN_FS);
    this.waterProg = linkProgram(gl, WATER_VS, WATER_FS);
    this.creatureProg = linkProgram(gl, CREATURE_VS, CREATURE_FS);
    this.shadowProg = linkProgram(gl, SHADOW_VS, SHADOW_FS);
    this.floraProg = linkProgram(gl, FLORA_VS, FLORA_FS);
    this.microProg = linkProgram(gl, MICRO_VS, MICRO_FS);
    this.macroProg = linkProgram(gl, MACRO_VS, MACRO_FS);
    this.effectProg = linkProgram(gl, EFFECT_VS, EFFECT_FS);
    this.worldObjProg = linkProgram(gl, WORLD_OBJ_VS, WORLD_OBJ_FS);
    this.lineProg = linkProgram(gl, LINE_VS, LINE_FS);
    this.postProg = linkProgram(gl, POST_VS, POST_FS);

    this.uTerrain = this._getUniforms(this.terrainProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_heightScale', 'u_time', 'u_ovFlags', 'u_fogStartEnd',
      'u_weather', 'u_windFront', 'u_frontRad', 'u_ecoTex', 'u_pheroTex',
    ]);
    this.uWater = this._getUniforms(this.waterProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_heightScale', 'u_time', 'u_detail', 'u_windSpeed', 'u_fogStartEnd', 'u_heightTex',
    ]);
    this.uCreature = this._getUniforms(this.creatureProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_time', 'u_meshKind', 'u_fogStartEnd',
    ]);
    this.uShadow = this._getUniforms(this.shadowProg, ['u_viewProj']);
    this.uFlora = this._getUniforms(this.floraProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_time', 'u_swayAmp', 'u_swayFreq', 'u_windVec', 'u_floraKind', 'u_fogStartEnd',
    ]);
    this.uMicro = this._getUniforms(this.microProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_time', 'u_fogStartEnd',
    ]);
    this.uMacro = this._getUniforms(this.macroProg, [
      'u_viewProj', 'u_virtRes', 'u_projY', 'u_camPos', 'u_sunDir', 'u_sunColor',
      'u_skyColor', 'u_horizonColor', 'u_seaZ', 'u_fogStartEnd',
    ]);
    this.uEffect = this._getUniforms(this.effectProg, [
      'u_viewProj', 'u_camPos', 'u_horizonColor', 'u_time', 'u_fogStartEnd',
    ]);
    this.uWorldObj = this._getUniforms(this.worldObjProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_time', 'u_fogStartEnd',
    ]);
    this.uLine = this._getUniforms(this.lineProg, ['u_viewProj']);
    this.uPost = this._getUniforms(this.postProg, [
      'u_colorTex', 'u_depthTex', 'u_virtSize', 'u_dither', 'u_isOrtho',
    ]);

    // Unified 11-organ atlas VAO + single 48 B/inst buffer
    const atlas = buildOrganMeshAtlas();
    this.organAtlasRanges = atlas.ranges;
    this.organAtlasVao = gl.createVertexArray();
    gl.bindVertexArray(this.organAtlasVao);

    const aPosBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, aPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, atlas.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const aNormBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, aNormBuf);
    gl.bufferData(gl.ARRAY_BUFFER, atlas.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const aUvBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, aUvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, atlas.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

    const aIdxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, aIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, atlas.indices, gl.STATIC_DRAW);

    this.organInstCap = 65536;
    this.organInstBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.organInstBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.organInstCap * 48, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribDivisor(5, 1);
    gl.enableVertexAttribArray(6);
    gl.vertexAttribDivisor(6, 1);
    this._bindOrganInstPointers(0);
    gl.bindVertexArray(null);

    // Macro pixel-chevron VAO (16 B/inst)
    this.macroMesh = createInstancedMeshVao(gl, createMacroChevronMesh(), 131072, 16, (g, stride) => {
      g.enableVertexAttribArray(3);
      g.vertexAttribPointer(3, 3, g.FLOAT, false, stride, 0);
      g.vertexAttribDivisor(3, 1);
      g.enableVertexAttribArray(4);
      g.vertexAttribIPointer(4, 1, g.UNSIGNED_INT, stride, 12);
      g.vertexAttribDivisor(4, 1);
    });

    const setupVec4Pair = (g, stride) => {
      g.enableVertexAttribArray(3);
      g.vertexAttribPointer(3, 4, g.FLOAT, false, stride, 0);
      g.vertexAttribDivisor(3, 1);
      g.enableVertexAttribArray(4);
      g.vertexAttribPointer(4, 4, g.FLOAT, false, stride, 16);
      g.vertexAttribDivisor(4, 1);
    };

    this.floraMeshes = [
      createInstancedMeshVao(gl, createTreeMesh(), 16384, 32, setupVec4Pair),
      createInstancedMeshVao(gl, createShrubMesh(), 24576, 32, setupVec4Pair),
      createInstancedMeshVao(gl, createKelpMesh(), 16384, 32, setupVec4Pair),
      createInstancedMeshVao(gl, createRockMesh(), 16384, 32, setupVec4Pair),
    ];
    this.shadowMesh = createInstancedMeshVao(gl, createShadowDiscMesh(), 12288, 32, setupVec4Pair);
    this.microMesh = createInstancedMeshVao(gl, createMicroSwarmMesh(), 16384, 32, setupVec4Pair);
    this.worldObjMeshes = [
      createInstancedMeshVao(gl, createCarcassMesh(), 2048, 32, setupVec4Pair),
      createInstancedMeshVao(gl, createEggMesh(), 2048, 32, setupVec4Pair),
      createInstancedMeshVao(gl, createFoodCacheMesh(), 2048, 32, setupVec4Pair),
    ];
    this.effectMeshes = [
      createInstancedMeshVao(gl, createEffectSphereMesh(), 512, 32, setupVec4Pair),
      createInstancedMeshVao(gl, createEffectRingMesh(10), 512, 32, setupVec4Pair),
    ];

    // Line pass VAO (16 B/vert: vec3 pos, uint rgba)
    this.lineCap = 65536;
    this.lineVao = gl.createVertexArray();
    this.lineVbo = gl.createBuffer();
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.lineCap * 16, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 16, 12);
    gl.bindVertexArray(null);

    // Fullscreen triangle VAO for POST_FS
    this.postVao = gl.createVertexArray();

    // Dynamic RGBA8 textures fed directly from WASM
    this.ecoTex = this._createDataTex(gl.LINEAR);
    this.pheroTex = this._createDataTex(gl.LINEAR);
    this.heightTex = this._createDataTex(gl.NEAREST);
    this._ecoTexW = 0; this._ecoTexH = 0;
    this._pheroTexW = 0; this._pheroTexH = 0;
    this._heightTexW = 0; this._heightTexH = 0;
  }

  _bindOrganInstPointers(byteOffset) {
    const gl = this.gl;
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 48, byteOffset);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 48, byteOffset + 16);
    gl.vertexAttribPointer(5, 2, gl.FLOAT, false, 48, byteOffset + 32);
    gl.vertexAttribIPointer(6, 2, gl.UNSIGNED_INT, 48, byteOffset + 40);
  }

  _getUniforms(prog, names) {
    const gl = this.gl;
    const map = {};
    for (const n of names) map[n] = gl.getUniformLocation(prog, n);
    return map;
  }

  _createDataTex(filter) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
    return t;
  }

  _ensurePixelFbo(virtW, virtH) {
    const gl = this.gl;
    if (this.pixelFbo && this._fboW === virtW && this._fboH === virtH) return;

    if (!this.pixelFbo) {
      this.pixelFbo = gl.createFramebuffer();
      this.pixelColorTex = gl.createTexture();
      this.pixelDepthTex = gl.createTexture();
    }

    gl.bindTexture(gl.TEXTURE_2D, this.pixelColorTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, virtW, virtH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindTexture(gl.TEXTURE_2D, this.pixelDepthTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, virtW, virtH, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pixelFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pixelColorTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.pixelDepthTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this._fboW = virtW;
    this._fboH = virtH;
  }

  setQuality(mode) {
    if (QUALITY_PRESETS[mode]) {
      this.quality = mode;
      this.qualityCfg = QUALITY_PRESETS[mode];
    }
  }

  setProjectionMode(mode) {
    if (mode === 'ortho' || mode === 'persp') {
      this.projectionMode = mode;
    }
  }

  toggleProjection() {
    this.projectionMode = this.projectionMode === 'ortho' ? 'persp' : 'ortho';
    return this.projectionMode;
  }

  rotateSnap(dir = 1) {
    const step = Math.PI * 0.25;
    const snapped = Math.round(this.camera.yaw / step) * step;
    this.camera.yaw = snapped + (dir >= 0 ? step : -step);
  }

  fitWorld(world) {
    if (!world) return;
    this.camera.targetX = world.worldWidth * 0.5;
    this.camera.targetY = world.worldHeight * 0.5;
    this.camera.targetZ = world.seaZ;
    this.camera.yaw = 0.785398;
    this.camera.pitch = 0.61548;
    this.camera.distance = Math.max(world.worldWidth, world.worldHeight) * 0.88;
  }

  setTopDown(world) {
    if (world) {
      this.camera.targetX = clamp(this.camera.targetX, 0, world.worldWidth);
      this.camera.targetY = clamp(this.camera.targetY, 0, world.worldHeight);
    }
    this.camera.pitch = 1.54;
    this.camera.yaw = Math.PI * 0.5;
  }

  panScreenDelta(dx, dy, world) {
    const scale = this.projectionMode === 'ortho'
      ? ((2.0 * this.camera.distance * Math.tan(this.camera.fov * 0.5)) / Math.max(this.cssHeight, 1))
      : (this.camera.distance * 0.00145);
    const cy = Math.cos(this.camera.yaw);
    const sy = Math.sin(this.camera.yaw);
    this.camera.targetX += (-dx * sy + dy * cy) * scale;
    this.camera.targetY += ( dx * cy + dy * sy) * scale;
    if (world) {
      if (world.topology === 0) {
        this.camera.targetX = ((this.camera.targetX % world.worldWidth) + world.worldWidth) % world.worldWidth;
        this.camera.targetY = ((this.camera.targetY % world.worldHeight) + world.worldHeight) % world.worldHeight;
      } else {
        this.camera.targetX = clamp(this.camera.targetX, 0, world.worldWidth);
        this.camera.targetY = clamp(this.camera.targetY, 0, world.worldHeight);
      }
      const tz = wasmCore.ready
        ? wasmCore.sampleHeight(this.camera.targetX, this.camera.targetY)
        : world.seaZ;
      this.camera.targetZ = lerp(this.camera.targetZ, Math.max(tz, world.seaZ * 0.72), 0.25);
    }
  }

  orbitDelta(dx, dy) {
    this.camera.yaw -= dx * 0.0055;
    this.camera.pitch = clamp(this.camera.pitch + dy * 0.0052, 0.04, 1.54);
  }

  maxCamDist(world) {
    if (!world) return 28000;
    return Math.max(3400, Math.max(world.worldWidth, world.worldHeight) * 1.65);
  }

  zoomBy(factor, cursorWorld = null, world = null) {
    const nextDist = clamp(this.camera.distance * factor, 32, this.maxCamDist(world));
    if (cursorWorld && factor < 1.0 && world) {
      const pull = (1.0 - nextDist / this.camera.distance) * 0.35;
      this.camera.targetX = lerp(this.camera.targetX, clamp(cursorWorld.x, 0, world.worldWidth), pull);
      this.camera.targetY = lerp(this.camera.targetY, clamp(cursorWorld.y, 0, world.worldHeight), pull);
    }
    this.camera.distance = nextDist;
  }

  _updateCamera(world) {
    const cam = this.camera;
    const cp = Math.cos(cam.pitch);
    const sp = Math.sin(cam.pitch);
    const cy = Math.cos(cam.yaw);
    const sy = Math.sin(cam.yaw);

    const aspect = this.cssWidth / Math.max(this.cssHeight, 1);
    const halfH = cam.distance * Math.tan(cam.fov * 0.5);
    const halfW = halfH * aspect;
    this._pxPerU = this.cssHeight / Math.max(2.0 * halfH, 1e-3);

    let ex = cam.targetX - cp * cy * cam.distance;
    let ey = cam.targetY - cp * sy * cam.distance;
    let ez = cam.targetZ + sp * cam.distance;

    if (this.projectionMode === 'persp' && world && wasmCore.ready) {
      const overWorld = world.topology === 0 ||
        (ex >= 0 && ex <= world.worldWidth && ey >= 0 && ey <= world.worldHeight);
      if (overWorld) {
        const terrAtEye = wasmCore.sampleHeight(ex, ey);
        if (ez < terrAtEye + 2.5) ez = terrAtEye + 2.5;
      }
    }

    cam.eye[0] = ex;
    cam.eye[1] = ey;
    cam.eye[2] = ez;

    this._tmpTarget[0] = cam.targetX;
    this._tmpTarget[1] = cam.targetY;
    this._tmpTarget[2] = cam.targetZ;
    this._tmpUp[0] = 0; this._tmpUp[1] = 0; this._tmpUp[2] = 1;

    if (this.projectionMode === 'ortho') {
      mat4LookAt(cam.eye, this._tmpTarget, this._tmpUp, this.viewMat);
      const texelWorldW = (2.0 * halfW) / Math.max(this.virtWidth, 1);
      const texelWorldH = (2.0 * halfH) / Math.max(this.virtHeight, 1);
      snapOrthoTargetSubTexel(
        cam.targetX,
        cam.targetY,
        cam.targetZ,
        this.viewMat,
        texelWorldW,
        texelWorldH,
        this._snappedTarget
      );
      const dx = this._snappedTarget[0] - cam.targetX;
      const dy = this._snappedTarget[1] - cam.targetY;
      const dz = this._snappedTarget[2] - cam.targetZ;
      this._tmpEye[0] = ex + dx;
      this._tmpEye[1] = ey + dy;
      this._tmpEye[2] = ez + dz;
      mat4LookAt(this._tmpEye, this._snappedTarget, this._tmpUp, this.viewMat);

      const spanWorld = world ? Math.max(world.worldWidth, world.worldHeight) : 4096;
      const near = -Math.max(4000.0, spanWorld * 1.5);
      const far = Math.max(8000.0, cam.distance * 4.5 + spanWorld * 2.5);
      mat4Ortho(-halfW, halfW, -halfH, halfH, near, far, this.projMat);
    } else {
      const near = Math.max(1.0, cam.distance * 0.004);
      const far = Math.max(6000.0, cam.distance * 4.5 + (world ? world.worldWidth * 2.0 : 4000));
      mat4Perspective(cam.fov, aspect, near, far, this.projMat);
      mat4LookAt(cam.eye, this._tmpTarget, this._tmpUp, this.viewMat);
    }

    mat4Multiply(this.projMat, this.viewMat, this.viewProj);
    mat4Invert(this.viewProj, this.invViewProj);
  }

  screenToRay(sx, sy) {
    return unprojectScreenRay(sx, sy, this.cssWidth, this.cssHeight, this.invViewProj);
  }

  pickWorld(cssX, cssY) {
    if (!wasmCore.ready) return null;
    const ray = this.screenToRay(cssX, cssY);
    return wasmCore.raycastTerrain(
      ray.origin[0], ray.origin[1], ray.origin[2],
      ray.dir[0], ray.dir[1], ray.dir[2]
    );
  }

  screenToWorld(sx, sy, _state = null) {
    return this.pickWorld(sx, sy);
  }

  getViewBounds(world = null) {
    const seaZ = world ? world.seaZ : 0;
    const corners = [
      [0, 0],
      [this.cssWidth, 0],
      [this.cssWidth, this.cssHeight],
      [0, this.cssHeight],
    ];
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    let validCorners = 0;

    const isPersp = this.projectionMode === 'persp';
    const tForward = Math.min(24000, Math.max(this.camera.distance * 4.5, 2500));
    const camFwdX = Math.cos(this.camera.yaw);
    const camFwdY = Math.sin(this.camera.yaw);

    const includePt = (hx, hy) => {
      if (Number.isFinite(hx) && Number.isFinite(hy)) {
        if (hx < minX) minX = hx;
        if (hy < minY) minY = hy;
        if (hx > maxX) maxX = hx;
        if (hy > maxY) maxY = hy;
        return true;
      }
      return false;
    };

    for (let i = 0; i < 4; ++i) {
      const ray = this.screenToRay(corners[i][0], corners[i][1]);
      const dz = ray.dir[2];
      let hit = false;
      if (Math.abs(dz) > 0.04) {
        const t = (seaZ - ray.origin[2]) / dz;
        if (isPersp ? (t > 0 && t < 32000) : (t > -12000 && t < 32000)) {
          if (includePt(ray.origin[0] + ray.dir[0] * t, ray.origin[1] + ray.dir[1] * t)) {
            validCorners++;
            hit = true;
          }
        }
      }
      if (!hit && isPersp) {
        const hLen = Math.hypot(ray.dir[0], ray.dir[1]);
        const fx = hLen > 1e-4 ? (ray.dir[0] / hLen) : camFwdX;
        const fy = hLen > 1e-4 ? (ray.dir[1] / hLen) : camFwdY;
        if (includePt(ray.origin[0] + fx * tForward, ray.origin[1] + fy * tForward)) {
          validCorners++;
        }
      }
    }

    if (isPersp && Number.isFinite(this.camera.targetX) && Number.isFinite(this.camera.targetY)) {
      if (includePt(this.camera.targetX, this.camera.targetY)) {
        validCorners++;
      }
    }

    if (validCorners < 2 || !Number.isFinite(minX)) {
      const r = Math.max(400, this.camera.distance * 1.4);
      minX = this.camera.targetX - r;
      maxX = this.camera.targetX + r;
      minY = this.camera.targetY - r;
      maxY = this.camera.targetY + r;
    } else {
      const spanX = Math.max(128, maxX - minX);
      const spanY = Math.max(128, maxY - minY);
      const padX = Math.min(2400, Math.max(80, spanX * 0.14));
      const padY = Math.min(2400, Math.max(80, spanY * 0.14));
      minX -= padX;
      maxX += padX;
      minY -= padY;
      maxY += padY;
    }

    this._boundsOut.vmin_x = minX;
    this._boundsOut.vmin_y = minY;
    this._boundsOut.vmax_x = maxX;
    this._boundsOut.vmax_y = maxY;
    this._boundsOut.px_per_u = this._pxPerU;
    return this._boundsOut;
  }

  _computeOverlayFlags() {
    let f = 0;
    if (this.overlays.biome) f |= WASM_OVERLAY.BIOME;
    if (this.overlays.nutrient) f |= WASM_OVERLAY.NUTRIENT;
    if (this.overlays.temp) f |= WASM_OVERLAY.TEMP;
    if (this.overlays.flow) f |= WASM_OVERLAY.FLOW;
    if (this.overlays.phero) f |= WASM_OVERLAY.PHERO;
    if (this.overlays.vision) f |= WASM_OVERLAY.VISION;
    if (this.overlays.social) f |= WASM_OVERLAY.SOCIAL;
    if (this.overlays.acoustics) f |= WASM_OVERLAY.ACOUSTICS;
    return f;
  }

  _uploadDirtyWasmTextures(desc) {
    const gl = this.gl;
    const mask = desc.texDirtyMask;
    if (mask === 0) return;

    if ((mask & WASM_TEX_DIRTY.ECO) !== 0) {
      const tex = wasmCore.getEcoRgba();
      if (tex) {
        gl.bindTexture(gl.TEXTURE_2D, this.ecoTex);
        if (this._ecoTexW === tex.width && this._ecoTexH === tex.height) {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, tex.width, tex.height, gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
        } else {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, tex.width, tex.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
          this._ecoTexW = tex.width;
          this._ecoTexH = tex.height;
        }
      }
    }

    if ((mask & WASM_TEX_DIRTY.PHERO) !== 0) {
      const tex = wasmCore.getPheroRgba();
      if (tex) {
        gl.bindTexture(gl.TEXTURE_2D, this.pheroTex);
        if (this._pheroTexW === tex.width && this._pheroTexH === tex.height) {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, tex.width, tex.height, gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
        } else {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, tex.width, tex.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
          this._pheroTexW = tex.width;
          this._pheroTexH = tex.height;
        }
      }
    }

    if ((mask & WASM_TEX_DIRTY.HEIGHT) !== 0) {
      const tex = wasmCore.getHeightRgba();
      if (tex) {
        gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
        if (this._heightTexW === tex.width && this._heightTexH === tex.height) {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, tex.width, tex.height, gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
        } else {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, tex.width, tex.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
          this._heightTexW = tex.width;
          this._heightTexH = tex.height;
        }
      }
    }

    wasmCore.clearTexDirty(mask);
  }

  _clearTerrainChunks() {
    const gl = this.gl;
    for (const c of this.terrainChunks.values()) {
      if (c.vao) gl.deleteVertexArray(c.vao);
      if (c.vbo) gl.deleteBuffer(c.vbo);
    }
    this.terrainChunks.clear();
  }

  _getOrBuildTerrainChunk(cx, cy, lod, dirty, desc) {
    const gl = this.gl;
    const key = (cy << 12) | cx;
    let chunk = this.terrainChunks.get(key);
    const needBuild = !chunk || chunk.lod !== lod || dirty !== 0 || wasmCore.isTerrainChunkDirty(cx, cy);
    if (!needBuild) return chunk;

    const vertCount = wasmCore.buildTerrainChunkMesh(cx, cy, lod);
    if (!chunk) {
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 20, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 20, 16);
      gl.bindVertexArray(null);
      chunk = { vao, vbo, vertCount: 0, capVerts: 0, lod };
      this.terrainChunks.set(key, chunk);
    }

    chunk.lod = lod;
    chunk.vertCount = vertCount;
    if (vertCount > 0) {
      const slice = wasmCore.getSliceF32(desc.terrainChunkVertPtr, vertCount * 5);
      if (slice) {
        gl.bindBuffer(gl.ARRAY_BUFFER, chunk.vbo);
        if (vertCount > chunk.capVerts) {
          gl.bufferData(gl.ARRAY_BUFFER, slice, gl.DYNAMIC_DRAW);
          chunk.capVerts = vertCount;
        } else {
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, slice);
        }
      }
    }
    return chunk;
  }

  _rebuildWaterMesh(world) {
    const gl = this.gl;
    const grid = this.qualityCfg.waterGrid;
    const ww = world.worldWidth;
    const wh = world.worldHeight;
    if (
      this.waterBuiltGrid === grid &&
      Math.abs(this.waterBuiltSize - ww) < 1 &&
      Math.abs(this.waterBuiltH - wh) < 1 &&
      this.waterBuiltTopology === world.topology
    ) {
      return;
    }

    const pad = world.topology === 1 ? ww * 0.65 : 0.0;
    const x0 = -pad, x1 = ww + pad;
    const y0 = -pad, y1 = wh + pad;

    const verts = new Float32Array((grid + 1) * (grid + 1) * 5);
    let vp = 0;
    for (let j = 0; j <= grid; ++j) {
      const ty = j / grid;
      const wy = lerp(y0, y1, ty);
      const v = wy / wh;
      for (let i = 0; i <= grid; ++i) {
        const tx = i / grid;
        const wx = lerp(x0, x1, tx);
        const u = wx / ww;
        verts[vp++] = wx;
        verts[vp++] = wy;
        verts[vp++] = 0;
        verts[vp++] = u;
        verts[vp++] = v;
      }
    }

    const indices = new Uint32Array(grid * grid * 6);
    let ip = 0;
    const row = grid + 1;
    for (let j = 0; j < grid; ++j) {
      for (let i = 0; i < grid; ++i) {
        const a = j * row + i;
        const b = a + 1;
        const c = a + row;
        const d = c + 1;
        indices[ip++] = a; indices[ip++] = b; indices[ip++] = d;
        indices[ip++] = a; indices[ip++] = d; indices[ip++] = c;
      }
    }

    if (!this.waterVao) {
      this.waterVao = gl.createVertexArray();
      this.waterVbo = gl.createBuffer();
      this.waterIbo = gl.createBuffer();
      gl.bindVertexArray(this.waterVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.waterVbo);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.waterIbo);
      gl.bindVertexArray(null);
    }

    gl.bindVertexArray(this.waterVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.waterVbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.waterIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    this.waterIndexCount = indices.length;
    this.waterBuiltGrid = grid;
    this.waterBuiltSize = ww;
    this.waterBuiltH = wh;
    this.waterBuiltTopology = world.topology;
  }

  _drawInstancedSlice(meshObj, ptrBytes, instOffset, instCount, floatsPerInst) {
    if (instCount <= 0 || !ptrBytes) return 0;
    const gl = this.gl;
    const count = Math.min(instCount, meshObj.capacity);
    const slice = wasmCore.getSliceF32(ptrBytes + instOffset * floatsPerInst * 4, count * floatsPerInst);
    if (!slice) return 0;
    gl.bindBuffer(gl.ARRAY_BUFFER, meshObj.instBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, slice);
    gl.bindVertexArray(meshObj.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, meshObj.indexCount, gl.UNSIGNED_SHORT, 0, count);
    return 1;
  }

  _updateWorldLabels(desc, nowMs) {
    if (!this.worldLabelsEl) return;
    const w = this.cssWidth;
    const h = this.cssHeight;
    const p = this._projOut;

    // 1. Selected Creature Label
    if (this._selLabelEl) {
      if (this.selectedId > 0) {
        const pose = wasmCore.getEntityPose(this.selectedId, nowMs, this._selPose);
        if (pose) {
          const zOff = Math.max(6.0, pose[6] * 1.45) * 0.9 + 5.0;
          projectWorldToScreen(pose[0], pose[1], pose[2] + zOff, this.viewProj, w, h, p);
          if (p.visible && p.x >= -40 && p.x <= w + 40 && p.y >= 10 && p.y <= h + 40) {
            const spId = (this.inspectorData && this.inspectorData.id === this.selectedId)
              ? this.inspectorData.species_id
              : null;
            const txt = spId !== null ? `#${this.selectedId} Sp${spId}` : `#${this.selectedId}`;
            if (this._selLabelText !== txt) {
              this._selLabelEl.textContent = txt;
              this._selLabelText = txt;
            }
            this._selLabelEl.style.left = `${Math.round(p.x)}px`;
            this._selLabelEl.style.top = `${Math.round(p.y)}px`;
            this._selLabelEl.classList.remove('hidden');
          } else {
            this._selLabelEl.classList.add('hidden');
          }
        } else {
          this._selLabelEl.classList.add('hidden');
        }
      } else {
        this._selLabelEl.classList.add('hidden');
      }
    }

    // 2. Pooled Herd/Pack DOM Labels (up to 32)
    let used = 0;
    if (this.overlays.social && (this._pxPerU >= 0.30 || this.camera.distance < 1350) && desc && desc.herdLabelCount > 0) {
      const herds = wasmCore.getHerdLabels();
      for (let i = 0; i < herds.length && used < MAX_HERD_DOM_LABELS; ++i) {
        const hl = herds[i];
        projectWorldToScreen(hl.x, hl.y, hl.z, this.viewProj, w, h, p);
        if (!p.visible || p.x < 20 || p.x > w - 20 || p.y < 16 || p.y > h - 16) continue;
        const slot = this._herdLabelPool[used++];
        const txt = `${hl.hasHunter ? 'Pack' : 'Herd'} #${hl.groupId} (${hl.groupSize})`;
        if (slot.text !== txt) {
          slot.el.textContent = txt;
          slot.text = txt;
        }
        slot.el.style.left = `${Math.round(p.x)}px`;
        slot.el.style.top = `${Math.round(p.y)}px`;
        slot.el.classList.remove('hidden');
      }
    }
    for (let i = used; i < this._herdLabelPool.length; ++i) {
      this._herdLabelPool[i].el.classList.add('hidden');
    }
  }

  render(state, nowMs = performance.now()) {
    const now = nowMs;
    this._fpsFrames++;
    if (now - this._fpsLastMs >= 250) {
      this.fps = (this._fpsFrames * 1000) / (now - this._fpsLastMs);
      this._fpsFrames = 0;
      this._fpsLastMs = now;
    }

    const rect = this.glCanvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.floor(rect.width));
    const cssH = Math.max(1, Math.floor(rect.height));
    this.cssWidth = cssW;
    this.cssHeight = cssH;

    const dpr = Math.min(window.devicePixelRatio || 1, this.qualityCfg.dprCap);
    const pxW = Math.max(1, Math.floor(cssW * dpr));
    const pxH = Math.max(1, Math.floor(cssH * dpr));
    if (this.glCanvas.width !== pxW || this.glCanvas.height !== pxH) {
      this.glCanvas.width = pxW;
      this.glCanvas.height = pxH;
    }

    const virtW = Math.max(1, Math.floor(cssW / this.qualityCfg.scale));
    const virtH = Math.max(1, Math.floor(cssH / this.qualityCfg.scale));
    this.virtWidth = virtW;
    this.virtHeight = virtH;

    const gl = this.gl;
    if (!gl) return;
    this._ensurePixelFbo(virtW, virtH);

    const world = state.world;
    const meta = state.frameMeta;

    // Day/night dynamic lighting & sky palette
    const dayAngle = (meta.dayPhase || 0) * Math.PI * 2;
    const sunElev = Math.sin(dayAngle);
    const sunVis = clamp(sunElev * 1.4 + 0.25, 0.0, 1.0);
    const sunDirRaw = [Math.cos(dayAngle) * 0.72, 0.42, Math.max(0.18, sunElev * 0.85 + 0.20)];
    const sdLen = Math.hypot(sunDirRaw[0], sunDirRaw[1], sunDirRaw[2]) || 1;
    const sunDir = [sunDirRaw[0] / sdLen, sunDirRaw[1] / sdLen, sunDirRaw[2] / sdLen];

    const sunsetT = Math.exp(-Math.pow((sunElev - 0.05) * 4.5, 2));
    const sunColor = [
      lerp(0.24, 1.05, sunVis) + sunsetT * 0.28,
      lerp(0.32, 0.96, sunVis) + sunsetT * 0.04,
      lerp(0.50, 0.86, sunVis) - sunsetT * 0.14,
    ];
    const skyColor = [
      lerp(0.06, 0.44, sunVis) + sunsetT * 0.18,
      lerp(0.10, 0.68, sunVis) + sunsetT * 0.06,
      lerp(0.20, 0.94, sunVis),
    ];
    const horizonColor = [
      lerp(0.04, 0.56, sunVis) + sunsetT * 0.24,
      lerp(0.07, 0.73, sunVis) + sunsetT * 0.08,
      lerp(0.14, 0.88, sunVis) - sunsetT * 0.08,
    ];

    // Weather-driven atmospheric modulation (overcast, storms, heat haze, snow mist & lightning)
    const wCloud = clamp(meta.cloudCover || 0, 0, 1);
    const wPrecip = clamp(meta.precipIntensity || 0, 0, 1);
    const wSnow = clamp(meta.snowFrac || 0, 0, 1);
    const wFog = clamp(meta.fogDensity || 0, 0, 1);
    const wFlash = clamp(meta.lightningFlash || 0, 0, 1);
    const wDrought = (meta.weatherKind === 4) ? 0.85 : 0.0;
    const wVx = meta.windVx || 0;
    const wVy = meta.windVy || 0;
    const wSpd = Math.hypot(wVx, wVy);

    // Dim direct sun under clouds/storms; brighten momentarily on lightning bolts
    const sunDim = clamp(1.0 - 0.52 * wCloud - 0.18 * wPrecip, 0.28, 1.0);
    sunColor[0] = clamp(sunColor[0] * sunDim + wDrought * 0.18 + wFlash * 0.72, 0, 1.5);
    sunColor[1] = clamp(sunColor[1] * sunDim + wDrought * 0.06 + wFlash * 0.78, 0, 1.5);
    sunColor[2] = clamp(sunColor[2] * sunDim - wDrought * 0.12 + wFlash * 0.95, 0, 1.5);

    const stormSlate = [lerp(0.14, 0.36, sunVis), lerp(0.18, 0.42, sunVis), lerp(0.24, 0.50, sunVis)];
    const snowMist = [lerp(0.28, 0.78, sunVis), lerp(0.32, 0.83, sunVis), lerp(0.38, 0.90, sunVis)];
    const heatHaze = [lerp(0.22, 0.84, sunVis), lerp(0.18, 0.68, sunVis), lerp(0.12, 0.44, sunVis)];
    const overcastMix = clamp(wCloud * 0.65 + wFog * 0.35, 0, 0.85);
    const snowMix = clamp(wSnow * wPrecip * 0.85, 0, 0.85);

    for (let c = 0; c < 3; ++c) {
      skyColor[c] = lerp(skyColor[c], stormSlate[c], overcastMix);
      horizonColor[c] = lerp(horizonColor[c], stormSlate[c] * 1.08, overcastMix);
      if (snowMix > 0.01) {
        skyColor[c] = lerp(skyColor[c], snowMist[c], snowMix);
        horizonColor[c] = lerp(horizonColor[c], snowMist[c], snowMix);
      }
      if (wDrought > 0.01) {
        skyColor[c] = lerp(skyColor[c], heatHaze[c], 0.35 * wDrought);
        horizonColor[c] = lerp(horizonColor[c], heatHaze[c], 0.48 * wDrought);
      }
      if (wFlash > 0.01) {
        skyColor[c] = clamp(skyColor[c] + wFlash * 0.42, 0, 1);
        horizonColor[c] = clamp(horizonColor[c] + wFlash * 0.38, 0, 1);
      }
    }

    if (!world || !wasmCore.ready) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, pxW, pxH);
      gl.colorMask(true, true, true, true);
      gl.clearColor(horizonColor[0], horizonColor[1], horizonColor[2], 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      this._updateWorldLabels(null, now);
      return;
    }

    this._updateCamera(world);

    const overlayFlags = this._computeOverlayFlags();
    const desc = wasmCore.buildFrame(
      now,
      this.viewProj,
      this.camera.eye,
      this._pxPerU,
      this.qualityCfg.code,
      overlayFlags,
      this.selectedId
    );

    if (!desc) return;

    if (this._terrainWorldEpoch !== desc.worldEpoch ||
        this._terrainGridW !== desc.gridWidth ||
        this._terrainGridH !== desc.gridHeight) {
      this._clearTerrainChunks();
      this._terrainWorldEpoch = desc.worldEpoch;
      this._terrainGridW = desc.gridWidth;
      this._terrainGridH = desc.gridHeight;
    }

    this._uploadDirtyWasmTextures(desc);
    this._rebuildWaterMesh(world);

    const timeSec = (now - this._startMs) * 0.001;
    const fogPull = clamp(1.0 - 0.52 * wFog - 0.16 * wPrecip, 0.35, 1.0);
    const fogStart = Math.max(320, this.camera.distance * 1.15 * fogPull);
    const fogEnd = Math.max(fogStart + 600, (this.camera.distance * 3.1 + desc.worldWidth * 0.85) * fogPull);
    let drawCalls = 0;

    // Bind offscreen virtual-pixel FBO for 7 scene passes
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pixelFbo);
    gl.viewport(0, 0, virtW, virtH);
    gl.colorMask(true, true, true, true);
    gl.clearColor(horizonColor[0], horizonColor[1], horizonColor[2], 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    // ------------------------------------------------------------------------
    // PASS 1: Chunked 64x64 Terraced Terrain
    // ------------------------------------------------------------------------
    const visChunks = wasmCore.getVisibleChunksU16();
    if (visChunks && desc.visibleChunkCount > 0) {
      gl.useProgram(this.terrainProg);
      gl.uniformMatrix4fv(this.uTerrain.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uTerrain.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uTerrain.u_sunDir, sunDir);
      gl.uniform3fv(this.uTerrain.u_sunColor, sunColor);
      gl.uniform3fv(this.uTerrain.u_skyColor, skyColor);
      gl.uniform3fv(this.uTerrain.u_horizonColor, horizonColor);
      gl.uniform1f(this.uTerrain.u_seaZ, desc.seaLevelZ);
      gl.uniform1f(this.uTerrain.u_heightScale, desc.terrainHeightScale);
      gl.uniform1f(this.uTerrain.u_time, timeSec);
      gl.uniform4f(
        this.uTerrain.u_ovFlags,
        this.overlays.biome ? 1 : 0,
        this.overlays.nutrient ? 1 : 0,
        this.overlays.temp ? 1 : 0,
        this.overlays.phero ? 1 : 0
      );
      gl.uniform2f(this.uTerrain.u_fogStartEnd, fogStart, fogEnd);
      gl.uniform4f(this.uTerrain.u_weather, wCloud, wPrecip, wSnow, wDrought);
      gl.uniform4f(this.uTerrain.u_windFront, wVx, wVy, desc.frontX || 0, desc.frontY || 0);
      gl.uniform1f(this.uTerrain.u_frontRad, desc.frontKind !== 255 ? (desc.frontRadius || 0) : 0.0);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.ecoTex);
      gl.uniform1i(this.uTerrain.u_ecoTex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.pheroTex);
      gl.uniform1i(this.uTerrain.u_pheroTex, 1);

      for (let i = 0; i < desc.visibleChunkCount; ++i) {
        const o = i * 4;
        const cx = visChunks[o];
        const cy = visChunks[o + 1];
        const lod = visChunks[o + 2];
        const dirty = visChunks[o + 3];
        const chunk = this._getOrBuildTerrainChunk(cx, cy, lod, dirty, desc);
        if (chunk && chunk.vertCount > 0) {
          gl.bindVertexArray(chunk.vao);
          gl.drawArrays(gl.TRIANGLES, 0, chunk.vertCount);
          drawCalls++;
        }
      }
    }

    // ------------------------------------------------------------------------
    // PASS 2: Faceted Flora & Boulders
    // ------------------------------------------------------------------------
    if (this.overlays.biome && desc.floraInstPtr) {
      let hasAnyFlora = false;
      for (let k = 0; k < 4; ++k) {
        if (desc.floraCounts[k] > 0) { hasAnyFlora = true; break; }
      }
      if (hasAnyFlora) {
        gl.useProgram(this.floraProg);
        gl.uniformMatrix4fv(this.uFlora.u_viewProj, false, this.viewProj);
        gl.uniform3fv(this.uFlora.u_camPos, this.camera.eye);
        gl.uniform3fv(this.uFlora.u_sunDir, sunDir);
        gl.uniform3fv(this.uFlora.u_sunColor, sunColor);
        gl.uniform3fv(this.uFlora.u_skyColor, skyColor);
        gl.uniform3fv(this.uFlora.u_horizonColor, horizonColor);
        gl.uniform1f(this.uFlora.u_seaZ, desc.seaLevelZ);
        gl.uniform1f(this.uFlora.u_time, timeSec);
        gl.uniform2f(this.uFlora.u_fogStartEnd, fogStart, fogEnd);

        const windAmpScale = 1.0 + clamp(wSpd * 0.055, 0.0, 2.2);
        const windFreqScale = 1.0 + clamp(wSpd * 0.025, 0.0, 1.1);
        const floraConfigs = [
          { swayAmp: 0.045 * windAmpScale, swayFreq: 1.4 * windFreqScale, cull: true, useWind: true },
          { swayAmp: 0.085 * windAmpScale, swayFreq: 2.1 * windFreqScale, cull: false, useWind: true },
          { swayAmp: 0.160, swayFreq: 1.8, cull: false, useWind: false },
          { swayAmp: 0.000, swayFreq: 0.0, cull: true, useWind: false },
        ];
        const wNorm = wSpd > 0.1 ? Math.min(wSpd / 18.0, 2.2) : 0.0;
        const windDirX = wSpd > 0.1 ? (wVx / wSpd) * wNorm : 0.0;
        const windDirY = wSpd > 0.1 ? (wVy / wSpd) * wNorm : 0.0;
        for (let k = 0; k < 4; ++k) {
          const cnt = desc.floraCounts[k];
          if (cnt === 0) continue;
          const cfg = floraConfigs[k];
          if (cfg.cull) gl.enable(gl.CULL_FACE);
          else gl.disable(gl.CULL_FACE);
          gl.uniform1i(this.uFlora.u_floraKind, k);
          gl.uniform1f(this.uFlora.u_swayAmp, cfg.swayAmp);
          gl.uniform1f(this.uFlora.u_swayFreq, cfg.swayFreq);
          gl.uniform2f(this.uFlora.u_windVec, cfg.useWind ? windDirX : 0.0, cfg.useWind ? windDirY : 0.0);
          drawCalls += this._drawInstancedSlice(this.floraMeshes[k], desc.floraInstPtr, desc.floraOffsets[k], cnt, 8);
        }
        gl.enable(gl.CULL_FACE);
      }
    }

    // ------------------------------------------------------------------------
    // PASS 3: Bayer-Dithered Contact Shadows
    // ------------------------------------------------------------------------
    if (desc.shadowCount > 0 && desc.shadowInstPtr) {
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.colorMask(true, true, true, false);
      gl.useProgram(this.shadowProg);
      gl.uniformMatrix4fv(this.uShadow.u_viewProj, false, this.viewProj);
      drawCalls += this._drawInstancedSlice(this.shadowMesh, desc.shadowInstPtr, 0, desc.shadowCount, 8);
      gl.colorMask(true, true, true, true);
      gl.depthMask(true);
      gl.enable(gl.CULL_FACE);
    }

    // ------------------------------------------------------------------------
    // PASS 4: Single-Upload Articulated Creatures (11-Organ Atlas)
    // ------------------------------------------------------------------------
    if (desc.organTotalCount > 0 && desc.organInstPtr) {
      const totalOrgans = Math.min(desc.organTotalCount, this.organInstCap);
      const organSlice = wasmCore.getSliceF32(desc.organInstPtr, totalOrgans * 12);
      if (organSlice) {
        gl.bindVertexArray(this.organAtlasVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.organInstBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, organSlice);

        gl.useProgram(this.creatureProg);
        gl.uniformMatrix4fv(this.uCreature.u_viewProj, false, this.viewProj);
        gl.uniform3fv(this.uCreature.u_camPos, this.camera.eye);
        gl.uniform3fv(this.uCreature.u_sunDir, sunDir);
        gl.uniform3fv(this.uCreature.u_sunColor, sunColor);
        gl.uniform3fv(this.uCreature.u_skyColor, skyColor);
        gl.uniform3fv(this.uCreature.u_horizonColor, horizonColor);
        gl.uniform1f(this.uCreature.u_seaZ, desc.seaLevelZ);
        gl.uniform1f(this.uCreature.u_time, timeSec);
        gl.uniform2f(this.uCreature.u_fogStartEnd, fogStart, fogEnd);

        for (let m = 0; m < 11; ++m) {
          const cnt = desc.organCounts[m];
          if (cnt === 0) continue;
          const off = desc.organOffsets[m];
          if (off >= totalOrgans) continue;
          const drawCnt = Math.min(cnt, totalOrgans - off);
          const range = this.organAtlasRanges[m];
          const twoSided = (m === 4 || m === 5 || m === 9);
          if (twoSided) gl.disable(gl.CULL_FACE);
          else gl.enable(gl.CULL_FACE);
          this._bindOrganInstPointers(off * 48);
          gl.uniform1i(this.uCreature.u_meshKind, m);
          gl.drawElementsInstanced(gl.TRIANGLES, range.indexCount, gl.UNSIGNED_SHORT, range.indexOffset * 2, drawCnt);
          drawCalls++;
        }
        gl.enable(gl.CULL_FACE);
      }
    }

    // ------------------------------------------------------------------------
    // PASS 5: 100k+ Macro Pixel-Chevrons, Micro-Fauna & World Objects
    // ------------------------------------------------------------------------
    if (desc.macroCount > 0 && desc.macroInstPtr) {
      gl.enable(gl.CULL_FACE);
      gl.useProgram(this.macroProg);
      gl.uniformMatrix4fv(this.uMacro.u_viewProj, false, this.viewProj);
      gl.uniform2f(this.uMacro.u_virtRes, virtW, virtH);
      gl.uniform1f(this.uMacro.u_projY, this.projMat[5]);
      gl.uniform3fv(this.uMacro.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uMacro.u_sunDir, sunDir);
      gl.uniform3fv(this.uMacro.u_sunColor, sunColor);
      gl.uniform3fv(this.uMacro.u_skyColor, skyColor);
      gl.uniform3fv(this.uMacro.u_horizonColor, horizonColor);
      gl.uniform1f(this.uMacro.u_seaZ, desc.seaLevelZ);
      gl.uniform2f(this.uMacro.u_fogStartEnd, fogStart, fogEnd);
      drawCalls += this._drawInstancedSlice(this.macroMesh, desc.macroInstPtr, 0, desc.macroCount, 4);
    }

    if (desc.microCount > 0 && desc.microInstPtr) {
      gl.disable(gl.CULL_FACE);
      gl.useProgram(this.microProg);
      gl.uniformMatrix4fv(this.uMicro.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uMicro.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uMicro.u_sunDir, sunDir);
      gl.uniform3fv(this.uMicro.u_sunColor, sunColor);
      gl.uniform3fv(this.uMicro.u_skyColor, skyColor);
      gl.uniform3fv(this.uMicro.u_horizonColor, horizonColor);
      gl.uniform1f(this.uMicro.u_time, timeSec);
      gl.uniform2f(this.uMicro.u_fogStartEnd, fogStart, fogEnd);
      drawCalls += this._drawInstancedSlice(this.microMesh, desc.microInstPtr, 0, desc.microCount, 8);
      gl.enable(gl.CULL_FACE);
    }

    if (desc.worldObjInstPtr &&
        (desc.worldObjCounts[0] > 0 || desc.worldObjCounts[1] > 0 || desc.worldObjCounts[2] > 0)) {
      gl.useProgram(this.worldObjProg);
      gl.uniformMatrix4fv(this.uWorldObj.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uWorldObj.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uWorldObj.u_sunDir, sunDir);
      gl.uniform3fv(this.uWorldObj.u_sunColor, sunColor);
      gl.uniform3fv(this.uWorldObj.u_skyColor, skyColor);
      gl.uniform3fv(this.uWorldObj.u_horizonColor, horizonColor);
      gl.uniform1f(this.uWorldObj.u_seaZ, desc.seaLevelZ);
      gl.uniform1f(this.uWorldObj.u_time, timeSec);
      gl.uniform2f(this.uWorldObj.u_fogStartEnd, fogStart, fogEnd);
      for (let k = 0; k < 3; ++k) {
        if (desc.worldObjCounts[k] > 0) {
          drawCalls += this._drawInstancedSlice(
            this.worldObjMeshes[k], desc.worldObjInstPtr, desc.worldObjOffsets[k], desc.worldObjCounts[k], 8
          );
        }
      }
    }

    // ------------------------------------------------------------------------
    // PASS 6: Stylized Cel/Bayer Water & Translucent World Effects
    // (preserve pixelColorTex.a ID tags via colorMask(true, true, true, false))
    // ------------------------------------------------------------------------
    if (this.waterVao && this.waterIndexCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.colorMask(true, true, true, false);

      gl.useProgram(this.waterProg);
      gl.uniformMatrix4fv(this.uWater.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uWater.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uWater.u_sunDir, sunDir);
      gl.uniform3fv(this.uWater.u_sunColor, sunColor);
      gl.uniform3fv(this.uWater.u_skyColor, skyColor);
      gl.uniform3fv(this.uWater.u_horizonColor, horizonColor);
      gl.uniform1f(this.uWater.u_seaZ, desc.seaLevelZ);
      gl.uniform1f(this.uWater.u_heightScale, desc.terrainHeightScale);
      gl.uniform1f(this.uWater.u_time, timeSec);
      gl.uniform1f(this.uWater.u_detail, this.qualityCfg.waterDetail);
      gl.uniform1f(this.uWater.u_windSpeed, wSpd);
      gl.uniform2f(this.uWater.u_fogStartEnd, fogStart, fogEnd);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
      gl.uniform1i(this.uWater.u_heightTex, 0);

      gl.bindVertexArray(this.waterVao);
      gl.drawElements(gl.TRIANGLES, this.waterIndexCount, gl.UNSIGNED_INT, 0);
      drawCalls++;

      gl.colorMask(true, true, true, true);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
    }

    if (desc.effectInstPtr && (desc.effectCounts[0] > 0 || desc.effectCounts[1] > 0)) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.colorMask(true, true, true, false);

      gl.useProgram(this.effectProg);
      gl.uniformMatrix4fv(this.uEffect.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uEffect.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uEffect.u_horizonColor, horizonColor);
      gl.uniform1f(this.uEffect.u_time, timeSec);
      gl.uniform2f(this.uEffect.u_fogStartEnd, fogStart, fogEnd);

      for (let k = 0; k < 2; ++k) {
        if (desc.effectCounts[k] > 0) {
          drawCalls += this._drawInstancedSlice(
            this.effectMeshes[k], desc.effectInstPtr, desc.effectOffsets[k], desc.effectCounts[k], 8
          );
        }
      }

      gl.colorMask(true, true, true, true);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
    }

    // ------------------------------------------------------------------------
    // PASS 7: In-World Depth-Tested Line/Marker Pass (GL_LINES)
    // ------------------------------------------------------------------------
    if (desc.lineVertCount > 0 && desc.lineVertPtr) {
      const lCnt = Math.min(desc.lineVertCount, this.lineCap);
      const lSlice = wasmCore.getSliceF32(desc.lineVertPtr, lCnt * 4);
      if (lSlice) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.colorMask(true, true, true, false);

        gl.useProgram(this.lineProg);
        gl.uniformMatrix4fv(this.uLine.u_viewProj, false, this.viewProj);
        gl.bindVertexArray(this.lineVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, lSlice);
        gl.drawArrays(gl.LINES, 0, lCnt);
        drawCalls++;

        gl.colorMask(true, true, true, true);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }
    }

    // ------------------------------------------------------------------------
    // PASS 8: Fullscreen POST_FS (1px Ink Outlines + Cel + 4x4 Bayer Dither)
    // ------------------------------------------------------------------------
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, pxW, pxH);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);

    gl.useProgram(this.postProg);
    gl.uniform2f(this.uPost.u_virtSize, virtW, virtH);
    gl.uniform1f(this.uPost.u_dither, this.qualityCfg.dither);
    gl.uniform1f(this.uPost.u_isOrtho, this.projectionMode === 'ortho' ? 1.0 : 0.0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.pixelColorTex);
    gl.uniform1i(this.uPost.u_colorTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.pixelDepthTex);
    gl.uniform1i(this.uPost.u_depthTex, 1);

    gl.bindVertexArray(this.postVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    drawCalls++;

    gl.bindVertexArray(null);
    this.lastDrawCalls = drawCalls;

    this._updateWorldLabels(desc, now);
  }
}
