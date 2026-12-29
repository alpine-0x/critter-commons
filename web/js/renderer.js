// Zero-Dependency Instanced 3D WebGL2 Renderer for Critter Commons 3D (~11-14 Draw Calls/Frame).
// Features: Eroded multi-biome heightfield + translucent Fresnel water + deterministic 60 FPS FK
// articulated creatures with organ meshes + grazing-reactive flora + Quality selector + 3D HUD overlay.

import {
  clamp,
  evaluateCreatureFK,
  fkScratch,
  lerp,
  lerpAngle,
  mat4Create,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  projectWorldToScreen,
  quatForward,
  quatFromEulerYXZ,
  quatMul,
  quatRotateVec,
  raycastHeightfield,
  sampleHeightBilinear,
  unprojectScreenRay,
} from './math3d.js';
import {
  createArmorPlateMesh,
  createCarcassMesh,
  createCrestFrillMesh,
  createEarFinMesh,
  createEffectRingMesh,
  createEggMesh,
  createElectrogenMesh,
  createEyeMesh,
  createFinFrondMesh,
  createFoodCacheMesh,
  createKelpMesh,
  createMicroSwarmMesh,
  createMouthJawMesh,
  createNozzleMesh,
  createPincerGripMesh,
  createRockMesh,
  createSacBulbMesh,
  createShadowDiscMesh,
  createShrubMesh,
  createSphere,
  createSpikeMesh,
  createTaperedCapsule,
  createTreeMesh,
  createWingMesh,
} from './meshes3d.js';
import { FIELD_LAYER, WORLD_EFFECT_KIND, WORLD_OBJECT_KIND } from './protocol.js';

const QUALITY_PRESETS = {
  high:     { dprCap: 2.0, floraDensity: 1.00, waterGrid: 96, waterDetail: 1.0, showJoints: true,  showShadows: true,  floraDist: 2600 },
  balanced: { dprCap: 1.5, floraDensity: 0.62, waterGrid: 64, waterDetail: 0.8, showJoints: true,  showShadows: true,  floraDist: 1950 },
  fast:     { dprCap: 1.0, floraDensity: 0.28, waterGrid: 32, waterDetail: 0.4, showJoints: false, showShadows: false, floraDist: 1350 },
};

// Organ role color accents blended subtly onto creature base RGB
const ORGAN_TINT = [
  [1.00, 0.96, 0.88, 0.12], // 0 Core
  [0.35, 0.82, 0.98, 0.24], // 1 Mouth
  [0.95, 0.88, 0.80, 0.45], // 2 Spike
  [0.62, 0.70, 0.78, 0.45], // 3 Armor
  [1.00, 0.65, 0.35, 0.16], // 4 Muscle
  [0.96, 0.98, 1.00, 0.75], // 5 Eye
  [0.18, 0.86, 0.38, 0.52], // 6 Photosynthesizer
  [0.98, 0.88, 0.35, 0.26], // 7 Fat
  [0.78, 0.35, 0.96, 0.44], // 8 Venom
  [0.20, 0.88, 0.78, 0.34], // 9 Pheromone
  [0.90, 0.48, 0.92, 0.34], // 10 Grip
  [0.68, 0.94, 0.24, 0.42], // 11 SporeSac
  [0.78, 0.90, 0.98, 0.28], // 12 Wing
  [0.96, 0.45, 0.72, 0.42], // 13 VocalSac
  [0.98, 0.76, 0.20, 0.30], // 14 Ear
  [0.66, 0.34, 0.96, 0.46], // 15 BioLauncher
  [0.14, 0.88, 0.96, 0.50], // 16 Electrogen
  [0.98, 0.44, 0.54, 0.44], // 17 Crest
];

// ============================================================================
// GLSL ES 3.00 Shaders
// ============================================================================

const TERRAIN_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_meta; // biomeNorm, moisture, riverFlux, slope

uniform mat4 u_viewProj;

out vec3 v_worldPos;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_meta;

void main() {
  v_worldPos = a_pos;
  v_normal = a_normal;
  v_uv = a_uv;
  v_meta = a_meta;
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}
`;

const TERRAIN_FS = `#version 300 es
precision highp float;

in vec3 v_worldPos;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_meta;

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
  float a = hash2(i);
  float b = hash2(i + vec2(1.0, 0.0));
  float c = hash2(i + vec2(0.0, 1.0));
  float d = hash2(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2(vec2 p) {
  float v = 0.55 * vnoise(p);
  v += 0.30 * vnoise(p * 2.13 + vec2(17.1, 31.7));
  v += 0.15 * vnoise(p * 4.47 + vec2(5.4, 9.2));
  return v;
}

void main() {
  vec3 N = normalize(v_normal);
  float elev = v_worldPos.z;
  float relH = (elev - u_seaZ) / max(u_heightScale - u_seaZ, 1.0);
  float waterDepth = u_seaZ - elev;
  float moisture = v_meta.y;
  float river = v_meta.z;
  float slope = clamp(1.0 - N.z, 0.0, 1.0);

  vec4 eco = texture(u_ecoTex, v_uv);
  vec4 phero = texture(u_pheroTex, v_uv);
  float plant = eco.r;
  float nutrient = eco.g;
  float detritus = eco.b;
  float tempN = eco.a;

  // World-space multi-scale procedural detail (zero tile repetition)
  float nMacro = fbm2(v_worldPos.xy * 0.011);
  float nMicro = fbm2(v_worldPos.xy * 0.065);
  float strata = sin(elev * 0.52 + nMacro * 5.0) * 0.5 + 0.5;

  // Procedural multi-biome splatting
  vec3 deepBed    = mix(vec3(0.05, 0.14, 0.21), vec3(0.09, 0.21, 0.27), nMacro);
  vec3 reefSand   = mix(vec3(0.42, 0.44, 0.34), vec3(0.56, 0.54, 0.40), nMicro);
  vec3 wetSand    = mix(vec3(0.45, 0.39, 0.28), vec3(0.58, 0.51, 0.36), nMicro);
  vec3 drySand    = mix(vec3(0.76, 0.68, 0.49), vec3(0.84, 0.75, 0.56), nMacro);
  vec3 desertCol  = mix(vec3(0.76, 0.57, 0.35), vec3(0.84, 0.66, 0.43), nMacro * 0.7 + nMicro * 0.3);
  vec3 grassDry   = mix(vec3(0.38, 0.45, 0.23), vec3(0.48, 0.52, 0.28), nMacro);
  vec3 grassLush  = mix(vec3(0.18, 0.46, 0.17), vec3(0.28, 0.58, 0.22), nMicro);
  vec3 forestCol  = mix(vec3(0.12, 0.30, 0.13), vec3(0.19, 0.38, 0.16), nMacro);
  vec3 cliffRock  = mix(vec3(0.27, 0.28, 0.31), vec3(0.45, 0.44, 0.42), strata * 0.65 + nMicro * 0.35);
  vec3 alpineSnow = mix(vec3(0.82, 0.87, 0.92), vec3(0.94, 0.96, 0.99), nMicro);

  vec3 albedo;
  if (waterDepth > 0.0) {
    float shallowT = 1.0 - smoothstep(2.0, 26.0, waterDepth);
    albedo = mix(deepBed, reefSand, shallowT);
    // Underwater algae / seagrass lushness
    albedo = mix(albedo, vec3(0.10, 0.39, 0.24), clamp(plant * 0.72 * shallowT, 0.0, 0.65));
  } else {
    float beachT = smoothstep(0.0, 0.085, relH);
    float drySoil = mix(0.22, 0.88, clamp(plant * 1.15, 0.0, 1.0));
    vec3 meadow = mix(grassDry, grassLush, drySoil);
    vec3 biomeLand = mix(desertCol, meadow, smoothstep(0.16, 0.42, moisture));
    biomeLand = mix(biomeLand, forestCol, smoothstep(0.54, 0.78, moisture) * (0.45 + 0.55 * plant));
    vec3 shore = mix(wetSand, drySand, smoothstep(0.0, 0.04, relH));
    albedo = mix(shore, biomeLand, beachT);

    // Alpine elevation rock & snow
    float alpineT = smoothstep(0.52, 0.74, relH);
    albedo = mix(albedo, cliffRock * 1.05, alpineT * 0.8);
    float snowT = smoothstep(0.68, 0.86, relH) * (1.0 - smoothstep(0.18, 0.50, slope));
    albedo = mix(albedo, alpineSnow, snowT);
  }

  // Steep slope cliff rock splatting (eroded ridges, canyon walls, volcanic caldera)
  float rockBlend = smoothstep(0.14, 0.38, slope);
  albedo = mix(albedo, cliffRock, rockBlend * 0.90);

  // River bed & flowing water sparkle on land
  if (waterDepth <= 0.5 && river > 0.08) {
    float rivT = smoothstep(0.10, 0.46, river);
    vec3 rivCol = mix(vec3(0.10, 0.35, 0.48), vec3(0.20, 0.56, 0.68), 0.5 + 0.5 * sin(u_time * 3.0 + v_worldPos.x * 0.15 + v_worldPos.y * 0.15));
    albedo = mix(albedo, rivCol, rivT * 0.82);
  }

  // Organic detritus flecks on substrate
  albedo = mix(albedo, vec3(0.48, 0.34, 0.18), clamp(detritus * 0.52, 0.0, 0.45));

  // If Biomes toggle is off, show clean neutral topographic contour shading
  if (u_ovFlags.x < 0.5) {
    float contour = smoothstep(0.90, 0.98, abs(sin(elev * 0.65)));
    albedo = mix(vec3(0.18, 0.22, 0.27), vec3(0.32, 0.38, 0.45), clamp(elev / max(u_heightScale, 1.0), 0.0, 1.0));
    albedo += vec3(0.08) * contour;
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

  // Directional Sun + Hemisphere Sky/Ground Lighting
  float ndl = max(dot(N, u_sunDir), 0.0);
  vec3 hemi = mix(vec3(0.14, 0.16, 0.18), u_skyColor * 0.75, N.z * 0.5 + 0.5);
  vec3 lit = albedo * (hemi + u_sunColor * (ndl * 0.98));

  // Subtle animated underwater sun caustics on shallow seabed
  if (waterDepth > 0.0) {
    float c1 = sin(v_worldPos.x * 0.19 + u_time * 1.7 + sin(v_worldPos.y * 0.14 - u_time * 1.2));
    float c2 = cos(v_worldPos.y * 0.21 - u_time * 1.4 + cos(v_worldPos.x * 0.16 + u_time * 1.1));
    float caustic = pow(max(1e-4, (c1 + c2) * 0.5), 3.0) * (1.0 - smoothstep(1.0, 28.0, waterDepth)) * max(u_sunDir.z, 0.15);
    lit += u_sunColor * caustic * 0.26;
    // Deep water absorption tint
    float depthAbs = 1.0 - exp(-waterDepth * 0.022);
    lit = mix(lit, vec3(0.03, 0.12, 0.20) * (0.4 + 0.6 * max(u_sunDir.z, 0.1)), depthAbs * 0.62);
  }

  // Distance atmospheric horizon fog (blends cleanly into sky)
  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  fogT = fogT * fogT;
  vec3 finalCol = mix(lit, u_horizonColor, fogT);

  outColor = vec4(finalCol, 1.0);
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
uniform sampler2D u_heightTex;

out vec3 v_worldPos;
out vec2 v_uv;
out float v_waveH;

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

  float hx0 = mix(h00, h10, t.x);
  float hx1 = mix(h01, h11, t.x);
  return mix(hx0, hx1, t.y) * u_heightScale;
}

void main() {
  float tz = sampleTerrZ(a_uv);
  float depth = max(0.0, u_seaZ - tz);
  float atten = smoothstep(0.0, 6.0, depth);
  float w1 = sin(a_pos.x * 0.045 + u_time * 1.45 + a_pos.y * 0.021);
  float w2 = cos(a_pos.y * 0.058 - u_time * 1.15 + a_pos.x * 0.017);
  float wave = (w1 * 0.55 + w2 * 0.45) * 0.55 * atten * u_detail;

  vec3 wp = vec3(a_pos.x, a_pos.y, u_seaZ + wave);
  v_worldPos = wp;
  v_uv = a_uv;
  v_waveH = wave;
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const WATER_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

in vec3 v_worldPos;
in vec2 v_uv;
in float v_waveH;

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

  float hx0 = mix(h00, h10, t.x);
  float hx1 = mix(h01, h11, t.x);
  return mix(hx0, hx1, t.y) * u_heightScale;
}

void main() {
  float tz = sampleTerrZ(v_uv);
  float depth = u_seaZ - tz;
  float outEdge = max(max(-v_uv.x, v_uv.x - 1.0), max(-v_uv.y, v_uv.y - 1.0));
  if (depth < -0.25 || (outEdge > 0.0 && depth <= 0.0)) discard;

  // Multi-frequency animated ripple normal
  vec2 p = v_worldPos.xy;
  float t = u_time;
  float r1 = cos(p.x * 0.14 + t * 1.8 + p.y * 0.09);
  float r2 = sin(p.y * 0.17 - t * 1.5 + p.x * 0.11);
  float r3 = cos((p.x - p.y) * 0.27 + t * 2.3) * u_detail;
  vec3 N = normalize(vec3((r1 + r3 * 0.5) * 0.09, (r2 - r3 * 0.5) * 0.09, 1.0));
  if (!gl_FrontFacing) N = -N;

  vec3 toCam = u_camPos - v_worldPos;
  float toCamLen = length(toCam);
  vec3 V = toCamLen > 1e-5 ? (toCam / toCamLen) : vec3(0.0, 0.0, 1.0);
  float ndv = max(dot(N, V), 0.0);
  float fresnel = 0.04 + 0.96 * pow(max(1e-4, 1.0 - ndv), 4.0);

  // Depth-based turquoise -> deep sapphire tint
  vec3 shallowCol = vec3(0.08, 0.54, 0.58) * (0.45 + 0.55 * max(u_sunDir.z, 0.15));
  vec3 deepCol    = vec3(0.02, 0.13, 0.25) * (0.35 + 0.65 * max(u_sunDir.z, 0.15));
  float depthT = 1.0 - exp(-max(depth, 0.0) * 0.055);
  vec3 waterBody = mix(shallowCol, deepCol, depthT);

  // Sky reflection + crisp solar specular glints
  vec3 skyRefl = mix(u_horizonColor, u_skyColor * 1.15, clamp(fresnel * 1.2, 0.0, 1.0));
  vec3 col = mix(waterBody, skyRefl, clamp(fresnel * 0.72, 0.0, 0.82));

  vec3 hRaw = u_sunDir + V;
  float hLen = length(hRaw);
  float spec = 0.0;
  if (hLen > 1e-4) {
    vec3 H = hRaw / hLen;
    spec = pow(max(1e-4, dot(N, H)), 96.0) * (0.75 + 0.4 * u_detail);
  }
  col += u_sunColor * spec * (gl_FrontFacing ? 1.35 : 0.45);

  // Animated shoreline foam band where water meets beaches/islands (fade cleanly past world border)
  float outBlend = smoothstep(0.0, 0.015, outEdge);
  float inBounds = 1.0 - outBlend;
  float foamBand = (1.0 - smoothstep(0.15, 3.6, max(depth, 0.0))) * smoothstep(-0.2, 0.25, depth) * inBounds;
  float foamRipple = 0.55 + 0.45 * sin(depth * 3.8 - t * 3.2 + sin(p.x * 0.12 + p.y * 0.12) * 2.5);
  float foam = foamBand * smoothstep(0.32, 0.82, foamRipple);
  col = mix(col, vec3(0.92, 0.97, 1.0) * (0.55 + 0.45 * max(u_sunDir.z, 0.2)), foam * 0.78);

  float alpha = clamp(mix(0.28, 0.86, depthT) + fresnel * 0.22 + foam * 0.45, 0.12, 0.94);
  // Feather shallow side-edges of extended apron without affecting interior or deep ocean horizons
  alpha *= mix(1.0, smoothstep(0.0, 1.5, depth), outBlend);

  // Distance fog into horizon
  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  fogT = fogT * fogT;
  col = mix(col, u_horizonColor, fogT);
  alpha = mix(alpha, 1.0, fogT * 0.85);

  outColor = vec4(col, alpha);
}
`;

const CREATURE_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

layout(location = 3) in vec4 a_instPosLen; // jx, jy, jz, length
layout(location = 4) in vec4 a_instQuat;   // qx, qy, qz, qw
layout(location = 5) in vec4 a_instRadHP;  // rx, ry, hpFrac, glow
layout(location = 6) in vec4 a_instColor;  // r, g, b, flagsPatternAnimPacked

uniform mat4 u_viewProj;
uniform float u_time;
uniform int u_meshKind;

out vec3 v_worldPos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec2 v_hpGlow; // hpFrac, glow
flat out int v_packed;

vec3 qrot(vec4 q, vec3 v) {
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

void main() {
  int packed = int(a_instColor.a + 0.5);
  float anim = float((packed >> 15) & 31) / 31.0;

  vec3 pos = a_pos;
  vec3 norm = a_normal;

  // Bespoke shader-driven organ animations in unit local space before scaling
  if (u_meshKind == 7) {
    // Mouth mandible pair: upper (uv.y < 0.5) & lower (uv.y >= 0.5) hinge open & snap
    float sideSign = a_uv.y < 0.5 ? 1.0 : -1.0;
    float snapWave = 0.55 + 0.45 * sin(u_time * 11.0 + a_instPosLen.x * 0.2);
    float jawAng = sideSign * (0.04 + 0.46 * anim * snapWave);
    float ca = cos(jawAng), sa = sin(jawAng);
    float px = pos.x - 0.05;
    pos.x = 0.05 + px * ca - pos.z * sa;
    pos.z = px * sa + pos.z * ca;
    norm = vec3(norm.x * ca - norm.z * sa, norm.y, norm.x * sa + norm.z * ca);
  } else if (u_meshKind == 8) {
    // Grip pincers: left (uv.y < 0.4) & right (uv.y > 0.6) claws clamp shut when latched/acting
    if (a_uv.y < 0.4 || a_uv.y > 0.6) {
      float clawSign = a_uv.y < 0.5 ? 1.0 : -1.0;
      float yawAng = clawSign * (0.28 * (1.0 - anim) - 0.26 * anim);
      float ca = cos(yawAng), sa = sin(yawAng);
      float px = pos.x - 0.16;
      pos.x = 0.16 + px * ca - pos.y * sa;
      pos.y = px * sa + pos.y * ca;
      norm = vec3(norm.x * ca - norm.y * sa, norm.x * sa + norm.y * ca, norm.z);
    }
  } else if (u_meshKind == 9) {
    // Organ sac bulb (Venom / SporeSac / Pheromone / VocalSac): radial breathing & vocal inflation
    float breath = 0.06 * sin(u_time * 3.8 + a_instPosLen.y * 0.3);
    float inflate = 1.0 + (breath + 0.58 * anim) * sin(clamp(a_uv.x, 0.0, 1.0) * 3.14159);
    pos.yz *= inflate;
  } else if (u_meshKind == 10) {
    // Ornamental Crest frill: folds sleekly at rest, flares open dramatically via display actuator
    float flareY = 0.28 + 1.02 * anim;
    float flareZ = 0.45 + 0.80 * anim;
    pos.y *= flareY;
    pos.z = pos.z * flareZ + anim * 0.28 * a_uv.x;
  } else if (u_meshKind == 12) {
    // Electrogen capacitor ribs: high-frequency charge buzz when firing
    if (anim > 0.3) {
      pos.yz *= (1.0 + 0.12 * anim * sin(u_time * 36.0 + a_uv.x * 18.0));
    }
  }

  vec3 scale = vec3(max(a_instPosLen.w, 0.1), max(a_instRadHP.x, 0.1), max(a_instRadHP.y, 0.1));
  vec3 localP = pos * scale;
  vec3 worldP = a_instPosLen.xyz + qrot(a_instQuat, localP);

  vec3 scaledN = norm / max(scale, vec3(0.05));
  vec3 worldN = normalize(qrot(a_instQuat, scaledN));

  v_worldPos = worldP;
  v_normal = worldN;
  v_uv = a_uv;
  v_color = a_instColor.rgb;
  v_hpGlow = vec2(a_instRadHP.z, a_instRadHP.w);
  v_packed = packed;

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
flat in int v_packed;

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform float u_time;
uniform int u_meshKind; // 0=body,1=joint,2=eye,3=spike,4=armor,5=frond,6=wing,7=mouth,8=grip,9=sac,10=crest,11=nozzle,12=electro,13=ear
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 N = normalize(v_normal);
  if (!gl_FrontFacing) N = -N;
  vec3 toCam = u_camPos - v_worldPos;
  float toCamLen = length(toCam);
  vec3 V = toCamLen > 1e-5 ? (toCam / toCamLen) : vec3(0.0, 0.0, 1.0);

  float hpFrac = v_hpGlow.x;
  float glow = v_hpGlow.y;
  int packed = v_packed;
  int flags = packed & 127;
  int patByte = (packed >> 7) & 255;
  int pType = patByte & 7;
  float pScale = float((patByte >> 3) & 3) / 3.0;
  float pContrast = float((patByte >> 5) & 7) / 7.0;
  float anim = float((packed >> 15) & 31) / 31.0;
  bool isDormant = (flags & 2) != 0;
  bool isSpore = (flags & 8) != 0;
  bool isSelected = (flags & 64) != 0;
  bool isStunned = (packed & (1 << 20)) != 0;
  bool isWebbed = (packed & (1 << 21)) != 0;

  vec3 base = v_color;
  vec3 extraEmit = vec3(0.0);

  // Organic per-mesh surface detail & genome-driven skin patterns
  float specPow = 24.0;
  float specStr = 0.25;

  if (u_meshKind == 0 || u_meshKind == 1) {
    // Subtle dorsal/ventral shading + procedural genome skin pattern
    float belly = smoothstep(-0.6, 0.5, N.z);
    if (pType == 1) {
      // Countershaded: pale underside, deeper dorsal ridge
      vec3 darkTop = base * (0.68 - 0.22 * pContrast);
      vec3 lightBelly = mix(base * 1.15, vec3(0.92, 0.94, 0.90), 0.45 * pContrast);
      base = mix(lightBelly, darkTop, belly);
    } else {
      base = mix(base * 0.76, base * 1.10, belly);
    }
    if (pType == 2 && pContrast > 0.05) {
      // Warning Stripes: crisp aposematic alternating dark/vivid bands
      float freq = 3.0 + pScale * 5.0;
      float wave = sin((v_uv.x * freq + v_uv.y * 0.65) * 6.28318);
      float band = smoothstep(-0.18, 0.18, wave);
      vec3 darkBand = base * 0.14;
      vec3 vividBand = min(vec3(1.0), base * 1.28 + vec3(0.10, 0.06, 0.0));
      base = mix(base, mix(darkBand, vividBand, band), pContrast * 0.88);
    } else if (pType == 3 && pContrast > 0.05) {
      // Camo Spots: organic mottled amphibian/leopard patches
      float freq = 5.0 + pScale * 7.0;
      float s1 = sin(v_uv.x * freq * 3.14159) * cos(v_uv.y * freq * 6.28318);
      float s2 = sin((v_uv.x * 1.3 + v_uv.y * 1.7) * freq * 4.2);
      float spot = smoothstep(0.18, 0.52, 0.55 * s1 + 0.45 * s2);
      base = mix(base, base * 0.48 + vec3(0.05, 0.06, 0.03), spot * pContrast * 0.82);
    } else if (pType == 4 && pContrast > 0.05) {
      // Bioluminescent Bands: velvety dark skin with pulsing glowing veins
      float freq = 2.5 + pScale * 4.0;
      float v0 = 0.5 + 0.5 * sin(v_uv.x * freq * 6.28318 - u_time * 2.2);
      float v2 = v0 * v0;
      float vein = v2 * v2;
      float pulse = 0.65 + 0.35 * sin(u_time * 4.2 + v_uv.x * 6.28318);
      base = mix(base, base * 0.52, 0.45 * pContrast);
      vec3 bioCol = mix(base * 1.5, vec3(0.20, 0.92, 1.0), 0.55);
      extraEmit += bioCol * vein * pContrast * pulse * 0.95;
    }
    base *= 0.93 + 0.12 * sin(v_uv.x * 3.14159);
  } else if (u_meshKind == 2) {
    // Eye: crisp sclera + dark glossy pupil at forward pole (v_uv.x near 0)
    float pupil = 1.0 - smoothstep(0.18, 0.32, v_uv.x);
    float iris = (1.0 - smoothstep(0.30, 0.46, v_uv.x)) * (1.0 - pupil);
    base = mix(vec3(0.95, 0.96, 0.94), vec3(0.18, 0.48, 0.65), iris);
    base = mix(base, vec3(0.03, 0.04, 0.06), pupil);
    specPow = 80.0;
    specStr = 0.85;
  } else if (u_meshKind == 3) {
    // Spike/Claw: keratin bone-to-crimson tip gradient
    base = mix(base * 0.85, vec3(0.98, 0.94, 0.86), smoothstep(0.25, 0.85, v_uv.x));
    specPow = 48.0;
    specStr = 0.55;
  } else if (u_meshKind == 4) {
    // Armor carapace: metallic chitinous bevel sheen
    specPow = 64.0;
    specStr = 0.65;
  } else if (u_meshKind == 5) {
    // Solar Frond / Fin: luminous leaf midrib & translucent tip
    float vein = 1.0 - smoothstep(0.0, 0.16, abs(v_uv.y - 0.5));
    base = mix(base, base * 1.35 + vec3(0.06, 0.14, 0.04), vein * 0.45);
    specStr = 0.20;
  } else if (u_meshKind == 6) {
    // Wing: aerodynamic feather/membrane ribbing + bright leading spar
    float spar = 1.0 - smoothstep(0.0, 0.24, v_uv.y);
    float feather = 0.5 + 0.5 * sin(v_uv.x * 28.0);
    base = mix(base * 1.12, base * 0.80 + vec3(0.10, 0.12, 0.16), spar * 0.45);
    base *= 0.92 + 0.12 * feather * v_uv.y;
    specPow = 36.0;
    specStr = 0.32;
  } else if (u_meshKind == 7) {
    // Mouth Jaws: chitinous jaw base transitioning to pale ivory tooth/beak edge
    base = mix(base * 0.88, vec3(0.96, 0.92, 0.82), smoothstep(0.45, 0.95, v_uv.x));
    specPow = 52.0;
    specStr = 0.58;
  } else if (u_meshKind == 8) {
    // Grip Pincers: dark armored chitin claws with bright gripping tips
    base = mix(base * 0.68, base * 1.15 + vec3(0.12, 0.06, 0.12), smoothstep(0.40, 0.95, v_uv.x));
    specPow = 56.0;
    specStr = 0.62;
  } else if (u_meshKind == 9) {
    // Translucent Pulsing Organ Sac (Venom / SporeSac / Pheromone / VocalSac)
    float fresBase = 1.0 - max(dot(N, V), 0.0);
    float fres = fresBase * fresBase;
    float pulse = 0.5 + 0.5 * sin(u_time * 5.0 + v_uv.x * 6.28318);
    base = mix(base * 0.95, base * 1.38 + vec3(0.15), fres * 0.55 + anim * 0.35);
    extraEmit += base * (0.22 + 0.65 * anim) * (0.7 + 0.3 * pulse);
    specPow = 72.0;
    specStr = 0.72;
  } else if (u_meshKind == 10) {
    // Ornamental Crest Frill: scalloped iridescent display fan + bioluminescent rim
    float rib = 0.5 + 0.5 * sin(v_uv.y * 50.265);
    float edge = smoothstep(0.55, 0.98, v_uv.x);
    vec3 iridesc = mix(base, vec3(1.0, 0.78, 0.35), edge * 0.55);
    base = mix(base * 0.82, iridesc * 1.25, 0.45 + 0.55 * rib);
    extraEmit += iridesc * edge * (0.25 + 0.95 * anim + 0.65 * glow);
    specPow = 42.0;
    specStr = 0.45;
  } else if (u_meshKind == 11) {
    // BioLauncher Nozzle: armored dark siphon barrel with glowing muzzle rim
    float muzzle = smoothstep(0.75, 0.98, v_uv.x);
    base = mix(base * 0.72, vec3(0.55, 0.95, 0.45), muzzle * (0.35 + 0.55 * anim));
    extraEmit += base * muzzle * (0.25 + 0.65 * anim);
    specPow = 48.0;
    specStr = 0.52;
  } else if (u_meshKind == 12) {
    // Electrogen Capacitor Plates: metallic slate ridges + pulsing electric cyan veins
    float rg = 0.5 + 0.5 * sin(v_uv.x * 22.0 - u_time * 8.0);
    float ribGlow = rg * rg * rg;
    vec3 elecCol = vec3(0.18, 0.92, 1.0);
    base = mix(base * 0.65, elecCol, ribGlow * (0.35 + 0.55 * anim));
    extraEmit += elecCol * ribGlow * (0.30 + 1.20 * anim);
    specPow = 70.0;
    specStr = 0.75;
  } else if (u_meshKind == 13) {
    // Ear Pinna / Lateral-line fin: delicate warm translucent dish
    float rimThin = smoothstep(0.35, 0.95, v_uv.x);
    base = mix(base * 0.92, base * 1.22 + vec3(0.08, 0.05, 0.02), rimThin * 0.45);
    specPow = 28.0;
    specStr = 0.30;
  }

  // Damage & Dormancy / Spore visual indicators
  if (hpFrac < 0.75) {
    float dmg = clamp((0.75 - hpFrac) / 0.75, 0.0, 1.0);
    base = mix(base, vec3(0.75, 0.12, 0.14), dmg * 0.55);
  }
  if (isDormant) {
    float lum = dot(base, vec3(0.299, 0.587, 0.114));
    base = mix(base, vec3(lum * 0.72), 0.62);
  }
  if (isSpore) {
    glow = max(glow, 0.45);
  }
  if (isWebbed) {
    float webStrand = smoothstep(0.45, 0.85, sin((v_uv.x * 18.0 + v_uv.y * 12.0)) * cos((v_uv.x * 11.0 - v_uv.y * 16.0)));
    base = mix(base, vec3(0.92, 0.96, 1.0), 0.32 + 0.45 * webStrand);
  }
  if (isStunned) {
    float a0 = max(0.0, sin(v_uv.x * 34.0 + u_time * 28.0) * cos(v_uv.y * 26.0 - u_time * 22.0));
    float arc = a0 * a0 * a0;
    extraEmit += vec3(0.35, 0.95, 1.0) * (0.35 + 1.45 * arc);
  }

  // Soft organic wrap lighting + hemisphere bounce + specular + rim
  float ndl = clamp((dot(N, u_sunDir) + 0.25) / 1.25, 0.0, 1.0);
  vec3 hemi = mix(vec3(0.16, 0.19, 0.22), u_skyColor * 0.85, N.z * 0.5 + 0.5);
  vec3 hRaw = u_sunDir + V;
  float hLen = length(hRaw);
  float spec = 0.0;
  if (hLen > 1e-4) {
    vec3 H = hRaw / hLen;
    spec = pow(max(1e-4, dot(N, H)), specPow) * specStr;
  }
  float rim = pow(max(1e-4, 1.0 - max(dot(N, V), 0.0)), 3.0);

  vec3 lit = base * (hemi + u_sunColor * (ndl * 0.95)) + u_sunColor * spec;
  lit += base * rim * 0.25;
  lit += base * glow * 1.15 + extraEmit;

  if (isSelected) {
    lit += vec3(0.22, 0.75, 1.0) * (0.35 + 0.55 * rim);
  }

  // Subtle underwater absorption if submerged
  if (v_worldPos.z < u_seaZ) {
    float sub = u_seaZ - v_worldPos.z;
    float absT = 1.0 - exp(-sub * 0.020);
    lit = mix(lit, vec3(0.04, 0.19, 0.28), absT * 0.42);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT);

  outColor = vec4(lit, 1.0);
}
`;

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
void main() {
  float r2 = dot(v_uv, v_uv);
  if (r2 > 1.0) discard;
  float a = exp(-r2 * 3.2) * (1.0 - r2) * v_alpha;
  outColor = vec4(0.02, 0.04, 0.07, a);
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
  // Guild 0 = Flying Insect (rapid wing flutter), Guild 1 = Ground Beetle (compact shell), Guild 2 = Zooplankton (gentle shimmer)
  if (guild < 0.5) {
    float flap = sin(u_time * 32.0 + ph) * 0.65 * a_uv.y;
    lp.z += flap;
  } else if (guild < 1.5) {
    lp.y *= mix(1.0, 0.30, a_uv.y);
    lp.z *= 0.72;
  } else {
    float sw = sin(u_time * 7.0 + ph) * 0.28 * a_uv.y;
    lp.z += sw;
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
    // Flying Insect: amber-gold body + iridescent translucent pale wings
    base = mix(vec3(0.95, 0.78, 0.22), vec3(0.88, 0.95, 1.0), smoothstep(0.3, 0.9, v_wingMask));
    glow = 0.22;
  } else if (v_guild < 1.5) {
    // Ground Beetle: warm bronze-copper carapace
    base = vec3(0.68, 0.42, 0.20);
  } else {
    // Zooplankton: luminous cyan-aquamarine krill
    base = mix(vec3(0.24, 0.88, 0.92), vec3(0.75, 0.98, 1.0), v_wingMask);
    glow = 0.42;
  }

  float ndl = clamp((dot(N, u_sunDir) + 0.35) / 1.35, 0.0, 1.0);
  vec3 hemi = mix(vec3(0.22, 0.25, 0.28), u_skyColor * 0.9, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (ndl * 0.95)) + base * glow;

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT);
  outColor = vec4(lit, 1.0);
}
`;

// Translucent 3D World Effect Shader (Ink clouds, Silk/Venom projectiles, Acoustic/Electric wave rings)
const EFFECT_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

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
    // Organic billowing displacement on ink clouds
    float billow = 1.0 + 0.14 * sin(a_pos.x * 5.0 + u_time * 2.2) * cos(a_pos.y * 5.0 - u_time * 1.7)
                       + 0.10 * sin(a_pos.z * 6.0 + u_time * 2.8);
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
  vec3 toCam = u_camPos - v_worldPos;
  float toCamLen = length(toCam);
  vec3 V = toCamLen > 1e-5 ? (toCam / toCamLen) : vec3(0.0, 0.0, 1.0);
  float ndv = abs(dot(N, V));
  vec3 col = v_color;
  float a = v_alpha;

  if (v_kind == 2) {
    // Ink/Smoke cloud: dense smoky core with soft billowing rim
    float softEdge = pow(max(1e-4, ndv), 0.65);
    col = mix(col * 0.55, col * 1.25 + vec3(0.06, 0.05, 0.12), 1.0 - softEdge);
    a *= (0.28 + 0.62 * softEdge);
  } else if (v_kind == 4 || v_kind == 5) {
    // Luminous AcousticRing or ElectricPulse shockwave ring
    float glow = 0.65 + 0.55 * (1.0 - ndv);
    col *= glow * 1.35;
  } else {
    // SilkProjectile / VenomGlobule glowing bio-bolt
    col = col * (0.85 + 0.65 * (1.0 - ndv));
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  col = mix(col, u_horizonColor, fogT * fogT);
  outColor = vec4(col, clamp(a * (1.0 - fogT * 0.8), 0.0, 0.92));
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

out vec3 v_worldPos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;

void main() {
  float yaw = a_flColorMeta.w;
  float c = cos(yaw);
  float s = sin(yaw);

  vec3 lp = a_pos;
  // Wind / underwater current sway increases quadratically from base to tip
  float phase = a_flPosScale.x * 0.05 + a_flPosScale.y * 0.04 + yaw;
  float bend = lp.z * lp.z * u_swayAmp;
  lp.x += sin(u_time * u_swayFreq + phase) * bend;
  lp.y += cos(u_time * (u_swayFreq * 0.83) + phase * 1.3) * bend * 0.75;

  vec3 rotP = vec3(lp.x * c - lp.y * s, lp.x * s + lp.y * c, lp.z) * a_flPosScale.w;
  vec3 rotN = normalize(vec3(a_normal.x * c - a_normal.y * s, a_normal.x * s + a_normal.y * c, a_normal.z));

  v_worldPos = a_flPosScale.xyz + rotP;
  v_normal = rotN;
  v_uv = a_uv;
  v_color = a_flColorMeta.rgb;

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

uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_seaZ;
uniform int u_floraKind; // 0=tree, 1=shrub, 2=kelp, 3=rock
uniform vec2 u_fogStartEnd;

out vec4 outColor;

void main() {
  vec3 N = normalize(v_normal);
  if (!gl_FrontFacing) N = -N;
  vec3 base = v_color;

  if (u_floraKind == 0) {
    // Tree: bark trunk (uv.x < 0.3) vs lush foliage canopy
    vec3 bark = vec3(0.28, 0.20, 0.14);
    float canopyT = smoothstep(0.24, 0.34, v_uv.x);
    base = mix(bark, base * (0.78 + 0.36 * v_uv.x), canopyT);
  } else if (u_floraKind == 1 || u_floraKind == 2) {
    // Shrub / Kelp: darker root to sunlit tip
    base *= (0.62 + 0.52 * v_uv.x);
  }

  float ndl = clamp((dot(N, u_sunDir) + 0.25) / 1.25, 0.0, 1.0);
  vec3 hemi = mix(vec3(0.14, 0.17, 0.19), u_skyColor * 0.78, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (ndl * 0.92));

  if (v_worldPos.z < u_seaZ) {
    float sub = u_seaZ - v_worldPos.z;
    float absT = 1.0 - exp(-sub * 0.022);
    lit = mix(lit, vec3(0.03, 0.16, 0.24), absT * 0.50);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT);

  outColor = vec4(lit, 1.0);
}
`;

const MACRO_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;

layout(location = 3) in vec4 a_macPosRad;  // cx, cy, cz, radius
layout(location = 4) in vec4 a_macRotCol;  // yaw, pitch, rgPacked, bFlagsPacked

uniform mat4 u_viewProj;

out vec3 v_worldPos;
out vec3 v_normal;
out vec3 v_color;
flat out int v_flags;

void main() {
  float rad = max(a_macPosRad.w, 1.0);
  float len = rad * 1.65;
  float rxy = rad * 0.62;
  // Center unit [0..1] capsule around CoM (-0.5..+0.5 along forward axis)
  vec3 lp = vec3((a_pos.x - 0.5) * len, a_pos.y * rxy, a_pos.z * rxy);

  float cy = cos(a_macRotCol.x), sy = sin(a_macRotCol.x);
  float cp = cos(a_macRotCol.y), sp = sin(a_macRotCol.y);

  // Pitch around local Y (Z-up right-handed), then Yaw around Z
  vec3 pp = vec3(lp.x * cp + lp.z * sp, lp.y, -lp.x * sp + lp.z * cp);
  vec3 wp = a_macPosRad.xyz + vec3(pp.x * cy - pp.y * sy, pp.x * sy + pp.y * cy, pp.z);

  vec3 pn = vec3(a_normal.x * cp + a_normal.z * sp, a_normal.y, -a_normal.x * sp + a_normal.z * cp);
  vec3 wn = normalize(vec3(pn.x * cy - pn.y * sy, pn.x * sy + pn.y * cy, pn.z));

  float rg = a_macRotCol.z;
  float g8 = floor(rg / 256.0);
  float r8 = rg - g8 * 256.0;
  float bf = a_macRotCol.w;
  float fl = floor(bf / 256.0);
  float b8 = bf - fl * 256.0;

  v_worldPos = wp;
  v_normal = wn;
  v_color = vec3(r8, g8, b8) * (1.0 / 255.0);
  v_flags = int(fl + 0.5);
  gl_Position = u_viewProj * vec4(wp, 1.0);
}
`;

const MACRO_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec3 v_color;
flat in int v_flags;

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
  if ((v_flags & 1) != 0) {
    float lum = dot(base, vec3(0.299, 0.587, 0.114));
    base = mix(base, vec3(lum * 0.72), 0.62);
  }
  float glow = ((v_flags & 2) != 0) ? 0.45 : 0.0;
  float ndl = clamp((dot(N, u_sunDir) + 0.30) / 1.30, 0.0, 1.0);
  vec3 hemi = mix(vec3(0.18, 0.21, 0.24), u_skyColor * 0.88, N.z * 0.5 + 0.5);
  vec3 lit = base * (hemi + u_sunColor * (ndl * 0.95)) + base * glow;

  if (v_worldPos.z < u_seaZ) {
    float sub = u_seaZ - v_worldPos.z;
    float absT = 1.0 - exp(-sub * 0.020);
    lit = mix(lit, vec3(0.04, 0.19, 0.28), absT * 0.42);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT);
  outColor = vec4(lit, 1.0);
}
`;

// Interactive World Objects Shader (Carcasses, softly pulsing Eggs with incubation glow, Nest/FoodCache mounds)
const WORLD_OBJ_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

layout(location = 3) in vec4 a_objPosRad;   // xyz = world pos, w = radius
layout(location = 4) in vec4 a_objColMeta;  // rgb = tint, w = (kind*8 + flags) + progress [0..0.99]

uniform mat4 u_viewProj;
uniform float u_time;

out vec3 v_worldPos;
out vec3 v_normal;
out vec3 v_color;
out float v_progress;
flat out int v_kind;
flat out int v_flags;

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
    // Eggs pulse softly; faster and stronger as incubation nears hatching or when brooded!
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
  vec3 N = normalize(v_normal);
  vec3 V = normalize(u_camPos - v_worldPos);
  float ndl = clamp((dot(N, u_sunDir) + 0.30) / 1.30, 0.0, 1.0);
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 1e-4), 2.5);
  vec3 hemi = mix(vec3(0.18, 0.20, 0.22), u_skyColor * 0.90, N.z * 0.5 + 0.5);

  vec3 base = v_color;
  vec3 emissive = vec3(0.0);

  if (v_kind == 0) {
    // Carcass: desaturated organic meat/bone tone fading darker as it decays
    float fresh = clamp(v_progress, 0.15, 1.0);
    base = mix(vec3(0.28, 0.23, 0.19), base, 0.45 + 0.55 * fresh);
  } else if (v_kind == 1) {
    // Egg: pearlescent shell tinted by species + warm golden incubation glow & brooding rim
    float spec = pow(max(dot(reflect(-u_sunDir, N), V), 1e-4), 24.0);
    base += vec3(0.25) * spec;
    float pulse = 0.55 + 0.45 * sin(u_time * (3.0 + v_progress * 5.0));
    float broodBoost = ((v_flags & 2) != 0) ? 0.38 : 0.0;
    vec3 glowCol = mix(vec3(1.0, 0.78, 0.32), vec3(1.0, 0.94, 0.65), v_progress);
    emissive = glowCol * ((0.15 + 0.55 * v_progress) * pulse + broodBoost * (0.4 + 0.6 * fresnel));
  } else {
    // FoodCache: warm mottled nest mound
    float spot = 0.85 + 0.15 * sin(v_worldPos.x * 1.9 + v_worldPos.y * 2.1);
    base *= spot;
  }

  vec3 lit = base * (hemi + u_sunColor * (ndl * 0.95)) + emissive;

  if (v_worldPos.z < u_seaZ) {
    float sub = u_seaZ - v_worldPos.z;
    float absT = 1.0 - exp(-sub * 0.020);
    lit = mix(lit, vec3(0.04, 0.19, 0.28), absT * 0.45);
  }

  float camDist = length(v_worldPos - u_camPos);
  float fogT = clamp((camDist - u_fogStartEnd.x) / max(u_fogStartEnd.y - u_fogStartEnd.x, 1.0), 0.0, 1.0);
  lit = mix(lit, u_horizonColor, fogT * fogT);
  outColor = vec4(lit, 1.0);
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

function createInstancedBucket(gl, mesh, initialCap, floatsPerInstance, attribSpecs) {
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

  const uvBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.uvs, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

  const instBuf = gl.createBuffer();
  const data = new Float32Array(initialCap * floatsPerInstance);
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);

  const stride = floatsPerInstance * 4;
  for (const spec of attribSpecs) {
    gl.enableVertexAttribArray(spec.loc);
    gl.vertexAttribPointer(spec.loc, spec.size, gl.FLOAT, false, stride, spec.offset * 4);
    gl.vertexAttribDivisor(spec.loc, 1);
  }

  gl.bindVertexArray(null);
  return {
    vao,
    instBuf,
    indexCount: mesh.indices.length,
    floatsPerInstance,
    capacity: initialCap,
    count: 0,
    data,
  };
}

function ensureBucketCapacity(gl, bucket, needed) {
  if (needed <= bucket.capacity) return;
  let cap = bucket.capacity;
  while (cap < needed) cap *= 2;
  const next = new Float32Array(cap * bucket.floatsPerInstance);
  next.set(bucket.data.subarray(0, bucket.count * bucket.floatsPerInstance));
  bucket.data = next;
  bucket.capacity = cap;
  gl.bindBuffer(gl.ARRAY_BUFFER, bucket.instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bucket.data.byteLength, gl.DYNAMIC_DRAW);
}

function pushCreatureInstance(gl, bucket, jx, jy, jz, len, q, rx, ry, hp, glow, r, g, b, flags) {
  const idx = bucket.count;
  if (idx >= bucket.capacity) ensureBucketCapacity(gl, bucket, idx + 256);
  const o = idx * 16;
  const d = bucket.data;
  d[o]      = jx;
  d[o + 1]  = jy;
  d[o + 2]  = jz;
  d[o + 3]  = len;
  // Shader quaternion order: (qx, qy, qz, qw); JS math3d order: [w, x, y, z]
  d[o + 4]  = q[1];
  d[o + 5]  = q[2];
  d[o + 6]  = q[3];
  d[o + 7]  = q[0];
  d[o + 8]  = rx;
  d[o + 9]  = ry;
  d[o + 10] = hp;
  d[o + 11] = glow;
  d[o + 12] = r;
  d[o + 13] = g;
  d[o + 14] = b;
  d[o + 15] = flags;
  bucket.count = idx + 1;
}

function pushShadowInstance(gl, bucket, x, y, z, radius, alpha, yaw, elong) {
  const idx = bucket.count;
  if (idx >= bucket.capacity) ensureBucketCapacity(gl, bucket, idx + 256);
  const o = idx * 8;
  const d = bucket.data;
  d[o] = x; d[o + 1] = y; d[o + 2] = z; d[o + 3] = radius;
  d[o + 4] = alpha; d[o + 5] = yaw; d[o + 6] = elong; d[o + 7] = 0;
  bucket.count = idx + 1;
}

function pushFloraInstance(gl, bucket, x, y, z, scale, r, g, b, yaw) {
  const idx = bucket.count;
  if (idx >= bucket.capacity) ensureBucketCapacity(gl, bucket, idx + 256);
  const o = idx * 8;
  const d = bucket.data;
  d[o] = x; d[o + 1] = y; d[o + 2] = z; d[o + 3] = scale;
  d[o + 4] = r; d[o + 5] = g; d[o + 6] = b; d[o + 7] = yaw;
  bucket.count = idx + 1;
}

function hashSeed(a, b, seed) {
  let h = (a * 374761393 + b * 668265263 + (seed | 0) * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296.0;
}

// ============================================================================
// WorldRenderer 3D
// ============================================================================

export class WorldRenderer {
  constructor(glCanvas, hudCanvas) {
    this.glCanvas = glCanvas;
    this.hudCanvas = hudCanvas;
    this.hudCtx = hudCanvas.getContext('2d');

    this.gl = glCanvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      depth: true,
      powerPreference: 'high-performance',
    });

    this.quality = 'balanced';
    this.qualityCfg = QUALITY_PRESETS.balanced;

    // 3D Orbit / RTS Camera (Z-up)
    this.camera = {
      targetX: 1024,
      targetY: 1024,
      targetZ: 68,
      yaw: 0.78,      // azimuth radians
      pitch: 0.62,    // elevation from horizon [0.04 .. 1.54]
      distance: 1500, // distance from target [32 .. 3400]
      fov: (45 * Math.PI) / 180,
      eye: [1024, 1024, 900],
    };

    this.viewMat = mat4Create();
    this.projMat = mat4Create();
    this.viewProj = mat4Create();
    this.invViewProj = mat4Create();
    this.cssWidth = 800;
    this.cssHeight = 600;

    this.overlays = {
      biome: true,
      nutrient: false,
      temp: false,
      flow: false,
      phero: false,
      vision: true,
      social: true,
    };

    this.selectedId = 0;
    this.inspectorData = null;
    this.activeTool = 'select';
    this.brushRadius = 56;
    this.cursorWorld = null;
    this.lastDrawCalls = 0;
    this.fps = 0;
    this._fpsFrames = 0;
    this._fpsLastMs = performance.now();
    this._startMs = performance.now();

    // Dynamic terrain/water/flora caches
    this.terrainVao = null;
    this.terrainVbo = null;
    this.terrainIbo = null;
    this.terrainIndexCount = 0;
    this.terrainGridW = 0;
    this.terrainGridH = 0;
    this._terrainVerts = null;

    this.waterVao = null;
    this.waterVbo = null;
    this.waterIbo = null;
    this.waterIndexCount = 0;
    this.waterBuiltGrid = 0;
    this.waterBuiltSize = 0;
    this.waterBuiltH = 0;
    this.waterBuiltTopology = -1;
    this._scratchFwd = [1, 0, 0];
    this._scratchQRoll = [Math.SQRT1_2, Math.SQRT1_2, 0, 0];
    this._scratchQFin = [1, 0, 0, 0];
    this._scratchQVis = [1, 0, 0, 0];
    this._scratchQLod2 = [1, 0, 0, 0];
    this._scratchVisDir = [1, 0, 0];
    this._scratchSelPose = [0, 0, 0, 0, 0, 0];
    this._scratchPosBuf = [0, 0, 0, 0, 0, 0];
    this._frustumPlanes = new Float32Array(24); // 6 planes * (nx, ny, nz, d)

    this.floraSites = []; // Precomputed deterministic biome flora sites
    this.floraChunks = [];
    this.floraChunkCols = 0;
    this.floraChunkRows = 0;
    this.floraChunkSize = 256.0;

    if (this.gl) {
      this._initGL();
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

    this.uTerrain = this._getUniforms(this.terrainProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_heightScale', 'u_time', 'u_ovFlags', 'u_fogStartEnd', 'u_ecoTex', 'u_pheroTex',
    ]);
    this.uWater = this._getUniforms(this.waterProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_heightScale', 'u_time', 'u_detail', 'u_fogStartEnd', 'u_heightTex',
    ]);
    this.uCreature = this._getUniforms(this.creatureProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_time', 'u_meshKind', 'u_fogStartEnd',
    ]);
    this.uShadow = this._getUniforms(this.shadowProg, ['u_viewProj']);
    this.uFlora = this._getUniforms(this.floraProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_time', 'u_swayAmp', 'u_swayFreq', 'u_floraKind', 'u_fogStartEnd',
    ]);
    this.uMicro = this._getUniforms(this.microProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_time', 'u_fogStartEnd',
    ]);
    this.uMacro = this._getUniforms(this.macroProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_fogStartEnd',
    ]);
    this.uEffect = this._getUniforms(this.effectProg, [
      'u_viewProj', 'u_camPos', 'u_horizonColor', 'u_time', 'u_fogStartEnd',
    ]);
    this.uWorldObj = this._getUniforms(this.worldObjProg, [
      'u_viewProj', 'u_camPos', 'u_sunDir', 'u_sunColor', 'u_skyColor', 'u_horizonColor',
      'u_seaZ', 'u_time', 'u_fogStartEnd',
    ]);

    const creatureAttribs = [
      { loc: 3, size: 4, offset: 0 },
      { loc: 4, size: 4, offset: 4 },
      { loc: 5, size: 4, offset: 8 },
      { loc: 6, size: 4, offset: 12 },
    ];
    this.buckets = {
      body:   createInstancedBucket(gl, createTaperedCapsule(12, 8), 8192, 16, creatureAttribs),
      joint:  createInstancedBucket(gl, createSphere(8, 5, 0.0),     8192, 16, creatureAttribs),
      eye:    createInstancedBucket(gl, createEyeMesh(),             2048, 16, creatureAttribs),
      spike:  createInstancedBucket(gl, createSpikeMesh(8, 5),       2048, 16, creatureAttribs),
      armor:  createInstancedBucket(gl, createArmorPlateMesh(),      2048, 16, creatureAttribs),
      frond:        createInstancedBucket(gl, createFinFrondMesh(),        2048, 16, creatureAttribs),
      wing:         createInstancedBucket(gl, createWingMesh(),            2048, 16, creatureAttribs),
      mouth:        createInstancedBucket(gl, createMouthJawMesh(),        2048, 16, creatureAttribs),
      grip:         createInstancedBucket(gl, createPincerGripMesh(),      1024, 16, creatureAttribs),
      sac:          createInstancedBucket(gl, createSacBulbMesh(),         2048, 16, creatureAttribs),
      crest:        createInstancedBucket(gl, createCrestFrillMesh(),      1024, 16, creatureAttribs),
      nozzle:       createInstancedBucket(gl, createNozzleMesh(),          1024, 16, creatureAttribs),
      electro:      createInstancedBucket(gl, createElectrogenMesh(),      1024, 16, creatureAttribs),
      ear:          createInstancedBucket(gl, createEarFinMesh(),          2048, 16, creatureAttribs),
      effectSphere: createInstancedBucket(gl, createSphere(12, 8, 0.0),    512, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      effectRing:   createInstancedBucket(gl, createEffectRingMesh(24, 6), 512, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      objCarcass:   createInstancedBucket(gl, createCarcassMesh(),         512, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      objEgg:       createInstancedBucket(gl, createEggMesh(),             512, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      objCache:     createInstancedBucket(gl, createFoodCacheMesh(),       512, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      micro:  createInstancedBucket(gl, createMicroSwarmMesh(),      2048, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      shadow: createInstancedBucket(gl, createShadowDiscMesh(),      2048, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      tree:   createInstancedBucket(gl, createTreeMesh(),            2048, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      shrub:  createInstancedBucket(gl, createShrubMesh(),           3072, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      kelp:   createInstancedBucket(gl, createKelpMesh(),            2048, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      rock:   createInstancedBucket(gl, createRockMesh(),            1536, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
      macro:  createInstancedBucket(gl, createTaperedCapsule(5, 3),  4096, 8, [
        { loc: 3, size: 4, offset: 0 },
        { loc: 4, size: 4, offset: 4 },
      ]),
    };

    // Dynamic RGBA8 textures for ecology, pheromones, and 16-bit packed heightfield
    this.ecoTex = this._createDataTex(gl.LINEAR);
    this.pheroTex = this._createDataTex(gl.LINEAR);
    this.heightTex = this._createDataTex(gl.NEAREST);
    this._texW = 0;
    this._texH = 0;
    this._ovBufW = 0;
    this._ovBufH = 0;
    this._heightTexW = 0;
    this._heightTexH = 0;
    this._ecoTexW = 0;
    this._ecoTexH = 0;
    this._pheroTexW = 0;
    this._pheroTexH = 0;
    this._rgbaBuf = null;
    this._ovRgbaBuf = null;
  }

  _getUniforms(prog, names) {
    const gl = this.gl;
    const map = {};
    for (const n of names) map[n] = gl.getUniformLocation(prog, n);
    return map;
  }

  _createDataTex(filter = this.gl.LINEAR) {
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

  setQuality(mode) {
    if (QUALITY_PRESETS[mode]) {
      this.quality = mode;
      this.qualityCfg = QUALITY_PRESETS[mode];
    }
  }

  fitWorld(world) {
    if (!world) return;
    this.camera.targetX = world.worldWidth * 0.5;
    this.camera.targetY = world.worldHeight * 0.5;
    this.camera.targetZ = world.seaZ;
    this.camera.yaw = 0.76;
    this.camera.pitch = 0.62;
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

  panScreenDelta(dx, dy, world, fields) {
    const scale = this.camera.distance * 0.00145;
    const cy = Math.cos(this.camera.yaw);
    const sy = Math.sin(this.camera.yaw);
    // Right vector in XY plane is (sy, -cy); Forward in XY plane is (cy, sy)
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
      const tz = sampleHeightBilinear(this.camera.targetX, this.camera.targetY, world, fields);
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

  _updateCamera(world, fields) {
    const cam = this.camera;
    const cp = Math.cos(cam.pitch);
    const sp = Math.sin(cam.pitch);
    const cy = Math.cos(cam.yaw);
    const sy = Math.sin(cam.yaw);

    let ex = cam.targetX - cp * cy * cam.distance;
    let ey = cam.targetY - cp * sy * cam.distance;
    let ez = cam.targetZ + sp * cam.distance;

    // Prevent camera from clipping below terrain surface when over world (still permits underwater diving!)
    if (world && fields && fields.heightU16) {
      const overWorld = world.topology === 0 ||
        (ex >= 0 && ex <= world.worldWidth && ey >= 0 && ey <= world.worldHeight);
      if (overWorld) {
        const terrAtEye = sampleHeightBilinear(ex, ey, world, fields);
        if (ez < terrAtEye + 2.5) ez = terrAtEye + 2.5;
      }
    }

    cam.eye[0] = ex;
    cam.eye[1] = ey;
    cam.eye[2] = ez;

    const aspect = this.cssWidth / Math.max(this.cssHeight, 1);
    const near = Math.max(1.0, cam.distance * 0.004);
    const far = Math.max(6000.0, cam.distance * 4.5 + (world ? world.worldWidth * 2.0 : 4000));
    mat4Perspective(cam.fov, aspect, near, far, this.projMat);
    mat4LookAt(cam.eye, [cam.targetX, cam.targetY, cam.targetZ], [0, 0, 1], this.viewMat);
    mat4Multiply(this.projMat, this.viewMat, this.viewProj);
    mat4Invert(this.viewProj, this.invViewProj);
    this._extractFrustumPlanes();
  }

  _extractFrustumPlanes() {
    const m = this.viewProj;
    const p = this._frustumPlanes;
    const setPlane = (off, a, b, c, d) => {
      const invL = 1.0 / (Math.hypot(a, b, c) || 1.0);
      p[off]     = a * invL;
      p[off + 1] = b * invL;
      p[off + 2] = c * invL;
      p[off + 3] = d * invL;
    };
    setPlane(0,  m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]); // Left
    setPlane(4,  m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]); // Right
    setPlane(8,  m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]); // Bottom
    setPlane(12, m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]); // Top
    setPlane(16, m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]); // Near
    setPlane(20, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]); // Far
  }

  _inFrustum(x, y, z, r) {
    const p = this._frustumPlanes;
    for (let o = 0; o < 24; o += 4) {
      if (p[o] * x + p[o + 1] * y + p[o + 2] * z + p[o + 3] < -r) {
        return false;
      }
    }
    return true;
  }

  screenToRay(sx, sy) {
    return unprojectScreenRay(sx, sy, this.cssWidth, this.cssHeight, this.invViewProj);
  }

  screenToWorld(sx, sy, state) {
    const ray = this.screenToRay(sx, sy);
    if (!state || !state.world || !state.fields || !state.fields.heightU16) return null;
    return raycastHeightfield(ray.origin, ray.dir, state.world, state.fields);
  }

  // ==========================================================================
  // Terrain, Water & Flora GPU Rebuild
  // ==========================================================================

  _rebuildTerrainMesh(world, fields) {
    const gl = this.gl;
    const gw = fields.width;
    const gh = fields.height;
    const ww = world.worldWidth;
    const wh = world.worldHeight;
    const hScale = world.terrainHeightScale / 65535.0;
    const hArr = fields.heightU16;
    const biomes = fields.biome;
    const moist = fields.moisture;
    const rflux = fields.riverFlux;

    // 12 floats per vertex: pos(3), normal(3), uv(2), meta(4)
    const vertCount = gw * gh * 12;
    const sameGrid = (this.terrainGridW === gw && this.terrainGridH === gh && this.terrainVao !== null);
    if (!this._terrainVerts || this._terrainVerts.length !== vertCount) {
      this._terrainVerts = new Float32Array(vertCount);
    }
    const verts = this._terrainVerts;
    const cw = ww / gw;
    const ch = wh / gh;

    const hAt = (gx, gy) => {
      const cx = gx < 0 ? 0 : (gx >= gw ? gw - 1 : gx);
      const cy = gy < 0 ? 0 : (gy >= gh ? gh - 1 : gy);
      return hArr[cy * gw + cx] * hScale;
    };

    for (let gy = 0; gy < gh; ++gy) {
      const wy = gy === 0 ? 0.0 : (gy === gh - 1 ? wh : (gy + 0.5) * ch);
      for (let gx = 0; gx < gw; ++gx) {
        const wx = gx === 0 ? 0.0 : (gx === gw - 1 ? ww : (gx + 0.5) * cw);
        const idx = gy * gw + gx;
        const wz = hArr[idx] * hScale;

        const dzdx = (hAt(gx + 1, gy) - hAt(gx - 1, gy)) / (2.0 * cw);
        const dzdy = (hAt(gx, gy + 1) - hAt(gx, gy - 1)) / (2.0 * ch);
        let nx = -dzdx, ny = -dzdy, nz = 1.0;
        const nLen = Math.hypot(nx, ny, nz) || 1.0;
        nx /= nLen; ny /= nLen; nz /= nLen;

        const o = idx * 12;
        verts[o]      = wx;
        verts[o + 1]  = wy;
        verts[o + 2]  = wz;
        verts[o + 3]  = nx;
        verts[o + 4]  = ny;
        verts[o + 5]  = nz;
        verts[o + 6]  = (gx + 0.5) / gw;
        verts[o + 7]  = (gy + 0.5) / gh;
        verts[o + 8]  = biomes[idx] / 6.0;
        verts[o + 9]  = moist[idx] / 255.0;
        verts[o + 10] = rflux[idx] / 255.0;
        verts[o + 11] = clamp(1.0 - nz, 0.0, 1.0);
      }
    }

    if (!this.terrainVao) {
      this.terrainVao = gl.createVertexArray();
      this.terrainVbo = gl.createBuffer();
      this.terrainIbo = gl.createBuffer();
      gl.bindVertexArray(this.terrainVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.terrainVbo);
      const stride = 12 * 4;
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 24);
      gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 32);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.terrainIbo);
      gl.bindVertexArray(null);
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, this.terrainVbo);
    if (sameGrid) {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, verts);
    } else {
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
    }

    if (!sameGrid) {
      const cellsX = gw - 1;
      const cellsY = gh - 1;
      const indices = new Uint32Array(cellsX * cellsY * 6);
      let p = 0;
      for (let gy = 0; gy < cellsY; ++gy) {
        for (let gx = 0; gx < cellsX; ++gx) {
          const a = gy * gw + gx;
          const b = a + 1;
          const c = a + gw;
          const d = c + 1;
          indices[p++] = a; indices[p++] = b; indices[p++] = d;
          indices[p++] = a; indices[p++] = d; indices[p++] = c;
        }
      }
      gl.bindVertexArray(this.terrainVao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.terrainIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      this.terrainIndexCount = indices.length;
      this.terrainGridW = gw;
      this.terrainGridH = gh;
    }

    // Upload packed 16-bit heightfield texture for water depth/shoreline foam
    this._uploadHeightTex(fields);
    // Rebuild deterministic living flora scatter sites for this heightfield
    this._rebuildFloraSites(world, fields);
  }

  _patchTerrainMesh(world, fields, rect) {
    const gl = this.gl;
    const gw = fields.width;
    const gh = fields.height;
    if (!this.terrainVao || !this._terrainVerts || this.terrainGridW !== gw || this.terrainGridH !== gh) {
      this._rebuildTerrainMesh(world, fields);
      return;
    }

    const ww = world.worldWidth;
    const wh = world.worldHeight;
    const hScale = world.terrainHeightScale / 65535.0;
    const hArr = fields.heightU16;
    const biomes = fields.biome;
    const moist = fields.moisture;
    const rflux = fields.riverFlux;
    const verts = this._terrainVerts;
    const cw = ww / gw;
    const ch = wh / gh;

    const y0 = Math.max(0, rect.y0 - 1);
    const y1 = Math.min(gh - 1, rect.y1 + 1);
    const x0 = Math.max(0, rect.x0 - 1);
    const x1 = Math.min(gw - 1, rect.x1 + 1);

    const hAt = (gx, gy) => {
      const cx = gx < 0 ? 0 : (gx >= gw ? gw - 1 : gx);
      const cy = gy < 0 ? 0 : (gy >= gh ? gh - 1 : gy);
      return hArr[cy * gw + cx] * hScale;
    };

    for (let gy = y0; gy <= y1; ++gy) {
      const wy = gy === 0 ? 0.0 : (gy === gh - 1 ? wh : (gy + 0.5) * ch);
      for (let gx = x0; gx <= x1; ++gx) {
        const wx = gx === 0 ? 0.0 : (gx === gw - 1 ? ww : (gx + 0.5) * cw);
        const idx = gy * gw + gx;
        const wz = hArr[idx] * hScale;

        const dzdx = (hAt(gx + 1, gy) - hAt(gx - 1, gy)) / (2.0 * cw);
        const dzdy = (hAt(gx, gy + 1) - hAt(gx, gy - 1)) / (2.0 * ch);
        let nx = -dzdx, ny = -dzdy, nz = 1.0;
        const nLen = Math.hypot(nx, ny, nz) || 1.0;
        nx /= nLen; ny /= nLen; nz /= nLen;

        const o = idx * 12;
        verts[o]      = wx;
        verts[o + 1]  = wy;
        verts[o + 2]  = wz;
        verts[o + 3]  = nx;
        verts[o + 4]  = ny;
        verts[o + 5]  = nz;
        verts[o + 6]  = (gx + 0.5) / gw;
        verts[o + 7]  = (gy + 0.5) / gh;
        verts[o + 8]  = biomes[idx] / 6.0;
        verts[o + 9]  = moist[idx] / 255.0;
        verts[o + 10] = rflux[idx] / 255.0;
        verts[o + 11] = clamp(1.0 - nz, 0.0, 1.0);
      }
    }

    const floatBegin = y0 * gw * 12;
    const floatEnd = (y1 + 1) * gw * 12;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.terrainVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, floatBegin * 4, verts.subarray(floatBegin, floatEnd));

    // Partial row-band update for heightTex
    if (this._heightTexW === gw && this._heightTexH === gh && this._rgbaBuf) {
      const rowCount = y1 - y0 + 1;
      const cellBegin = y0 * gw;
      const cellEnd = (y1 + 1) * gw;
      const buf = this._rgbaBuf;
      for (let i = cellBegin; i < cellEnd; ++i) {
        const v = hArr[i];
        const o = i * 4;
        buf[o] = (v >> 8) & 255;
        buf[o + 1] = v & 255;
        buf[o + 2] = biomes[i];
        buf[o + 3] = 255;
      }
      gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
      gl.texSubImage2D(
        gl.TEXTURE_2D, 0, 0, y0, gw, rowCount, gl.RGBA, gl.UNSIGNED_BYTE,
        buf.subarray(cellBegin * 4, cellEnd * 4)
      );
    } else {
      this._uploadHeightTex(fields);
    }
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

    // Extend water plane subtly beyond bounded world edges for seamless ocean horizon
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

  _rebuildFloraSites(world, fields) {
    const sites = [];
    const gw = fields.width;
    const gh = fields.height;
    const ww = world.worldWidth;
    const wh = world.worldHeight;
    const cw = ww / gw;
    const ch = wh / gh;
    const seaZ = world.seaLevel * world.terrainHeightScale;
    const seed = world.seed | 0;

    // Sample biome cells with adaptive continental cap (~220x220 samples max) and partition into 256u chunks
    const step = Math.max(1, Math.floor(gw / (gw > 256 ? 220 : 64)));
    for (let gy = 1; gy < gh - 1; gy += step) {
      for (let gx = 1; gx < gw - 1; gx += step) {
        const idx = gy * gw + gx;
        const biome = fields.biome[idx];
        const r0 = hashSeed(gx, gy, seed + 11);
        const r1 = hashSeed(gx, gy, seed + 37);
        const r2 = hashSeed(gx, gy, seed + 73);
        const r3 = hashSeed(gx, gy, seed + 131);

        const wx = (gx + 0.15 + r1 * 0.7) * cw;
        const wy = (gy + 0.15 + r2 * 0.7) * ch;
        const wz = sampleHeightBilinear(wx, wy, world, fields);
        const depth = seaZ - wz;
        const yaw = r3 * Math.PI * 2;

        // Estimate local slope from height neighbors
        const hScale = world.terrainHeightScale / 65535.0;
        const slx = Math.abs(fields.heightU16[idx + 1] - fields.heightU16[idx - 1]) * hScale / (2 * cw);
        const sly = Math.abs(fields.heightU16[idx + gw] - fields.heightU16[idx - gw]) * hScale / (2 * ch);
        const slope = Math.hypot(slx, sly);

        if (biome === 4 && depth < -1.0 && slope < 0.75) {
          if (r0 < 0.72) {
            sites.push({ kind: 'tree', gx, gy, x: wx, y: wy, z: wz - 0.3, baseScale: 13 + r3 * 12, r: 0.16 + r1 * 0.10, g: 0.42 + r2 * 0.16, b: 0.15 + r1 * 0.06, yaw, prio: r0 });
          } else {
            sites.push({ kind: 'shrub', gx, gy, x: wx, y: wy, z: wz - 0.2, baseScale: 6 + r3 * 5, r: 0.20, g: 0.50 + r2 * 0.12, b: 0.18, yaw, prio: r0 });
          }
        } else if (biome === 3 && depth < -0.5 && slope < 0.65) {
          if (r0 < 0.14) {
            sites.push({ kind: 'tree', gx, gy, x: wx, y: wy, z: wz - 0.3, baseScale: 11 + r3 * 9, r: 0.24 + r1 * 0.08, g: 0.52 + r2 * 0.14, b: 0.18, yaw, prio: r0 });
          } else if (r0 < 0.72) {
            sites.push({ kind: 'shrub', gx, gy, x: wx, y: wy, z: wz - 0.15, baseScale: 5.5 + r3 * 4.5, r: 0.26 + r1 * 0.10, g: 0.58 + r2 * 0.16, b: 0.18, yaw, prio: r0 });
          }
        } else if (biome === 2 && depth < 1.5 && slope < 0.6) {
          if (r0 < 0.34 && depth < 0.2) {
            sites.push({ kind: 'shrub', gx, gy, x: wx, y: wy, z: wz - 0.1, baseScale: 5.0 + r3 * 5.0, r: 0.38, g: 0.54 + r2 * 0.1, b: 0.22, yaw, prio: r0 });
          } else if (r0 > 0.88) {
            sites.push({ kind: 'rock', gx, gy, x: wx, y: wy, z: wz - 0.4, baseScale: 3.5 + r3 * 5.0, r: 0.44, g: 0.43, b: 0.41, yaw, prio: r0 * 0.5 });
          }
        } else if ((biome === 1 || biome === 0) && depth > 3.0 && depth < 42.0) {
          if (r0 < 0.55) {
            const maxKelpH = Math.max(4.0, Math.min(depth * 0.85, 22.0));
            sites.push({ kind: 'kelp', gx, gy, x: wx, y: wy, z: wz - 0.2, baseScale: Math.min(maxKelpH, 9 + r3 * 12), r: 0.12 + r1 * 0.08, g: 0.52 + r2 * 0.18, b: 0.28 + r1 * 0.12, yaw, prio: r0 });
          } else if (r0 > 0.86 && depth < 24.0) {
            sites.push({ kind: 'rock', gx, gy, x: wx, y: wy, z: wz - 0.5, baseScale: 4.0 + r3 * 6.0, r: 0.36 + r1 * 0.12, g: 0.40 + r2 * 0.10, b: 0.38, yaw, prio: r0 * 0.5 });
          }
        } else if ((biome === 5 || biome === 6) && depth < -1.0) {
          if (r0 < 0.22) {
            const isAlpine = biome === 6;
            sites.push({ kind: 'rock', gx, gy, x: wx, y: wy, z: wz - 0.4, baseScale: 4.5 + r3 * 6.5, r: isAlpine ? 0.48 : 0.62, g: isAlpine ? 0.50 : 0.48, b: isAlpine ? 0.54 : 0.34, yaw, prio: r0 });
          } else if (biome === 5 && r0 > 0.86) {
            sites.push({ kind: 'shrub', gx, gy, x: wx, y: wy, z: wz - 0.1, baseScale: 4.0 + r3 * 3.5, r: 0.46, g: 0.50, b: 0.24, yaw, prio: r0 });
          }
        }
      }
    }
    this.floraSites = sites;

    const cSize = 256.0;
    this.floraChunkSize = cSize;
    const cols = Math.max(1, Math.ceil(ww / cSize));
    const rows = Math.max(1, Math.ceil(wh / cSize));
    this.floraChunkCols = cols;
    this.floraChunkRows = rows;
    const chunks = Array.from({ length: cols * rows }, () => []);
    for (let i = 0; i < sites.length; ++i) {
      const s = sites[i];
      const cx = clamp(Math.floor(s.x / cSize), 0, cols - 1);
      const cy = clamp(Math.floor(s.y / cSize), 0, rows - 1);
      chunks[cy * cols + cx].push(s);
    }
    this.floraChunks = chunks;
  }

  _uploadHeightTex(fields) {
    const gl = this.gl;
    const gw = fields.width, gh = fields.height;
    const n = gw * gh;
    if (this._texW !== gw || this._texH !== gh || !this._rgbaBuf) {
      this._texW = gw;
      this._texH = gh;
      this._rgbaBuf = new Uint8Array(n * 4);
    }
    const buf = this._rgbaBuf;
    const h16 = fields.heightU16;
    for (let i = 0; i < n; ++i) {
      const v = h16[i];
      const o = i * 4;
      buf[o] = (v >> 8) & 255;
      buf[o + 1] = v & 255;
      buf[o + 2] = fields.biome[i];
      buf[o + 3] = 255;
    }
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    if (this._heightTexW === gw && this._heightTexH === gh) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gw, gh, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gw, gh, 0, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      this._heightTexW = gw;
      this._heightTexH = gh;
    }
  }

  _uploadDynamicFieldTextures(fields) {
    const gl = this.gl;
    const ow = fields.overlayWidth || fields.width;
    const oh = fields.overlayHeight || fields.height;
    const n = ow * oh;
    if (n === 0) return;
    if (this._ovBufW !== ow || this._ovBufH !== oh || !this._ovRgbaBuf) {
      this._ovBufW = ow;
      this._ovBufH = oh;
      this._ovRgbaBuf = new Uint8Array(n * 4);
    }
    const buf = this._ovRgbaBuf;

    if ((fields.dirtyMask & (FIELD_LAYER.PLANT | FIELD_LAYER.NUTRIENT | FIELD_LAYER.DETRITUS | FIELD_LAYER.TEMPERATURE)) !== 0) {
      const pl = fields.plant, nu = fields.nutrient, de = fields.detritus, te = fields.temperature;
      for (let i = 0; i < n; ++i) {
        const o = i * 4;
        buf[o]     = pl ? pl[i] : 0;
        buf[o + 1] = nu ? nu[i] : 0;
        buf[o + 2] = de ? de[i] : 0;
        buf[o + 3] = te ? te[i] : 128;
      }
      gl.bindTexture(gl.TEXTURE_2D, this.ecoTex);
      if (this._ecoTexW === ow && this._ecoTexH === oh) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ow, oh, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, ow, oh, 0, gl.RGBA, gl.UNSIGNED_BYTE, buf);
        this._ecoTexW = ow;
        this._ecoTexH = oh;
      }
    }

    if ((fields.dirtyMask & (FIELD_LAYER.PHERO0 | FIELD_LAYER.PHERO1 | FIELD_LAYER.PHERO2)) !== 0) {
      const p0 = fields.phero0, p1 = fields.phero1, p2 = fields.phero2;
      for (let i = 0; i < n; ++i) {
        const o = i * 4;
        buf[o]     = p0 ? p0[i] : 0;
        buf[o + 1] = p1 ? p1[i] : 0;
        buf[o + 2] = p2 ? p2[i] : 0;
        buf[o + 3] = 255;
      }
      gl.bindTexture(gl.TEXTURE_2D, this.pheroTex);
      if (this._pheroTexW === ow && this._pheroTexH === oh) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ow, oh, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, ow, oh, 0, gl.RGBA, gl.UNSIGNED_BYTE, buf);
        this._pheroTexW = ow;
        this._pheroTexH = oh;
      }
    }

    fields.dirtyMask = 0;
  }

  // ==========================================================================
  // Main Frame Render Loop
  // ==========================================================================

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
    const hudDpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const hudPxW = Math.max(1, Math.floor(cssW * hudDpr));
    const hudPxH = Math.max(1, Math.floor(cssH * hudDpr));
    if (this.hudCanvas.width !== hudPxW || this.hudCanvas.height !== hudPxH) {
      this.hudCanvas.width = hudPxW;
      this.hudCanvas.height = hudPxH;
    }

    const gl = this.gl;
    if (!gl) return;

    const world = state.world;
    const fields = state.fields;
    const meta = state.frameMeta;

    // Day/night dynamic lighting & sky palette
    const dayAngle = (meta.dayPhase || 0) * Math.PI * 2;
    const sunElev = Math.sin(dayAngle); // +1 noon, 0 dawn/dusk, -1 midnight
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

    gl.viewport(0, 0, pxW, pxH);
    gl.clearColor(horizonColor[0], horizonColor[1], horizonColor[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (!world || !fields || !fields.heightU16) {
      this._renderHud(state, hudDpr, now);
      return;
    }

    if (fields.terrainDirty) {
      if (fields.terrainDirtyRect && this.terrainVao && this.terrainGridW === fields.width && this.terrainGridH === fields.height) {
        this._patchTerrainMesh(world, fields, fields.terrainDirtyRect);
      } else {
        this._rebuildTerrainMesh(world, fields);
      }
      fields.terrainDirty = false;
      fields.terrainDirtyRect = null;
    }
    if (fields.dirtyMask !== 0) {
      this._uploadDynamicFieldTextures(fields);
    }
    this._rebuildWaterMesh(world);
    this._updateCamera(world, fields);

    const timeSec = (now - this._startMs) * 0.001;
    const fogStart = Math.max(900, this.camera.distance * 1.15);
    const fogEnd = Math.max(2800, this.camera.distance * 3.1 + world.worldWidth * 0.85);
    let drawCalls = 0;

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    // ------------------------------------------------------------------------
    // PASS 1: Continuous Eroded Multi-Biome 3D Terrain (1 Draw Call)
    // ------------------------------------------------------------------------
    if (this.terrainVao && this.terrainIndexCount > 0) {
      gl.useProgram(this.terrainProg);
      gl.uniformMatrix4fv(this.uTerrain.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uTerrain.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uTerrain.u_sunDir, sunDir);
      gl.uniform3fv(this.uTerrain.u_sunColor, sunColor);
      gl.uniform3fv(this.uTerrain.u_skyColor, skyColor);
      gl.uniform3fv(this.uTerrain.u_horizonColor, horizonColor);
      gl.uniform1f(this.uTerrain.u_seaZ, world.seaZ);
      gl.uniform1f(this.uTerrain.u_heightScale, world.terrainHeightScale);
      gl.uniform1f(this.uTerrain.u_time, timeSec);
      gl.uniform4f(
        this.uTerrain.u_ovFlags,
        this.overlays.biome ? 1 : 0,
        this.overlays.nutrient ? 1 : 0,
        this.overlays.temp ? 1 : 0,
        this.overlays.phero ? 1 : 0
      );
      gl.uniform2f(this.uTerrain.u_fogStartEnd, fogStart, fogEnd);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.ecoTex);
      gl.uniform1i(this.uTerrain.u_ecoTex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.pheroTex);
      gl.uniform1i(this.uTerrain.u_pheroTex, 1);

      gl.bindVertexArray(this.terrainVao);
      gl.drawElements(gl.TRIANGLES, this.terrainIndexCount, gl.UNSIGNED_INT, 0);
      drawCalls++;
    }

    // ------------------------------------------------------------------------
    // PASS 2: Instanced Living Flora & Boulders (~3-4 Draw Calls)
    // ------------------------------------------------------------------------
    this._populateFloraBuckets(world, fields);
    gl.useProgram(this.floraProg);
    gl.uniformMatrix4fv(this.uFlora.u_viewProj, false, this.viewProj);
    gl.uniform3fv(this.uFlora.u_camPos, this.camera.eye);
    gl.uniform3fv(this.uFlora.u_sunDir, sunDir);
    gl.uniform3fv(this.uFlora.u_sunColor, sunColor);
    gl.uniform3fv(this.uFlora.u_skyColor, skyColor);
    gl.uniform3fv(this.uFlora.u_horizonColor, horizonColor);
    gl.uniform1f(this.uFlora.u_seaZ, world.seaZ);
    gl.uniform1f(this.uFlora.u_time, timeSec);
    gl.uniform2f(this.uFlora.u_fogStartEnd, fogStart, fogEnd);

    const floraPasses = [
      { bucket: this.buckets.tree,  kind: 0, swayAmp: 0.045, swayFreq: 1.4, cull: true },
      { bucket: this.buckets.shrub, kind: 1, swayAmp: 0.085, swayFreq: 2.1, cull: false },
      { bucket: this.buckets.kelp,  kind: 2, swayAmp: 0.160, swayFreq: 1.8, cull: false },
      { bucket: this.buckets.rock,  kind: 3, swayAmp: 0.000, swayFreq: 0.0, cull: true },
    ];
    for (const fp of floraPasses) {
      if (fp.bucket.count === 0) continue;
      if (fp.cull) gl.enable(gl.CULL_FACE);
      else gl.disable(gl.CULL_FACE);
      gl.uniform1i(this.uFlora.u_floraKind, fp.kind);
      gl.uniform1f(this.uFlora.u_swayAmp, fp.swayAmp);
      gl.uniform1f(this.uFlora.u_swayFreq, fp.swayFreq);
      drawCalls += this._drawInstancedBucket(fp.bucket);
    }
    gl.enable(gl.CULL_FACE);

    // ------------------------------------------------------------------------
    // PASS 3: Populate & Draw Articulated 3D Creatures + Contact Shadows
    // ------------------------------------------------------------------------
    this._populateCreatureBuckets(state, now);

    // 3a. Soft Ground Contact Shadow Decals (1 Draw Call)
    if (this.qualityCfg.showShadows && this.buckets.shadow.count > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(this.shadowProg);
      gl.uniformMatrix4fv(this.uShadow.u_viewProj, false, this.viewProj);
      drawCalls += this._drawInstancedBucket(this.buckets.shadow);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
    }

    // 3b. Organic Tapered Segments, Joints, Eyes, Spikes, Armor, Fronds (~4-6 Draw Calls)
    gl.useProgram(this.creatureProg);
    gl.uniformMatrix4fv(this.uCreature.u_viewProj, false, this.viewProj);
    gl.uniform3fv(this.uCreature.u_camPos, this.camera.eye);
    gl.uniform3fv(this.uCreature.u_sunDir, sunDir);
    gl.uniform3fv(this.uCreature.u_sunColor, sunColor);
    gl.uniform3fv(this.uCreature.u_skyColor, skyColor);
    gl.uniform3fv(this.uCreature.u_horizonColor, horizonColor);
    gl.uniform1f(this.uCreature.u_seaZ, world.seaZ);
    gl.uniform1f(this.uCreature.u_time, timeSec);
    gl.uniform2f(this.uCreature.u_fogStartEnd, fogStart, fogEnd);

    const creaturePasses = [
      { bucket: this.buckets.body,    kind: 0,  cull: true },
      { bucket: this.buckets.joint,   kind: 1,  cull: true },
      { bucket: this.buckets.eye,     kind: 2,  cull: true },
      { bucket: this.buckets.spike,   kind: 3,  cull: true },
      { bucket: this.buckets.armor,   kind: 4,  cull: true },
      { bucket: this.buckets.frond,   kind: 5,  cull: false },
      { bucket: this.buckets.wing,    kind: 6,  cull: false },
      { bucket: this.buckets.mouth,   kind: 7,  cull: true },
      { bucket: this.buckets.grip,    kind: 8,  cull: true },
      { bucket: this.buckets.sac,     kind: 9,  cull: true },
      { bucket: this.buckets.crest,   kind: 10, cull: false },
      { bucket: this.buckets.nozzle,  kind: 11, cull: false },
      { bucket: this.buckets.electro, kind: 12, cull: true },
      { bucket: this.buckets.ear,     kind: 13, cull: false },
    ];
    for (const cp of creaturePasses) {
      if (cp.bucket.count === 0) continue;
      if (cp.cull) gl.enable(gl.CULL_FACE);
      else gl.disable(gl.CULL_FACE);
      gl.uniform1i(this.uCreature.u_meshKind, cp.kind);
      drawCalls += this._drawInstancedBucket(cp.bucket);
    }
    gl.enable(gl.CULL_FACE);

    // 3b-Macro. Continental Macro-Impostor Tier (LOD 3: up to 131k+ distant organisms in 1 Draw Call, zero per-frame JS loop)
    drawCalls += this._drawMacroBucket(state, world, sunDir, sunColor, skyColor, horizonColor, fogStart, fogEnd);

    // 3c. Lightweight Micro-Fauna Swarms (1 Instanced Draw Call)
    this._populateMicroBucket(state);
    if (this.buckets.micro.count > 0) {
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
      drawCalls += this._drawInstancedBucket(this.buckets.micro);
      gl.enable(gl.CULL_FACE);
    }

    // 3d. Interactive World Objects (Carcasses, Incubating Eggs, Food/Nest Caches)
    this._populateWorldObjectBuckets(state);
    if (this.buckets.objCarcass.count > 0 || this.buckets.objEgg.count > 0 || this.buckets.objCache.count > 0) {
      gl.useProgram(this.worldObjProg);
      gl.uniformMatrix4fv(this.uWorldObj.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uWorldObj.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uWorldObj.u_sunDir, sunDir);
      gl.uniform3fv(this.uWorldObj.u_sunColor, sunColor);
      gl.uniform3fv(this.uWorldObj.u_skyColor, skyColor);
      gl.uniform3fv(this.uWorldObj.u_horizonColor, horizonColor);
      gl.uniform1f(this.uWorldObj.u_seaZ, world.seaZ);
      gl.uniform1f(this.uWorldObj.u_time, timeSec);
      gl.uniform2f(this.uWorldObj.u_fogStartEnd, fogStart, fogEnd);

      drawCalls += this._drawInstancedBucket(this.buckets.objCarcass);
      drawCalls += this._drawInstancedBucket(this.buckets.objEgg);
      drawCalls += this._drawInstancedBucket(this.buckets.objCache);
    }

    // ------------------------------------------------------------------------
    // PASS 4: Translucent Animated Water Surface (1 Draw Call)
    // ------------------------------------------------------------------------
    if (this.waterVao && this.waterIndexCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE); // Visible from above AND looking up from underwater!

      gl.useProgram(this.waterProg);
      gl.uniformMatrix4fv(this.uWater.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uWater.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uWater.u_sunDir, sunDir);
      gl.uniform3fv(this.uWater.u_sunColor, sunColor);
      gl.uniform3fv(this.uWater.u_skyColor, skyColor);
      gl.uniform3fv(this.uWater.u_horizonColor, horizonColor);
      gl.uniform1f(this.uWater.u_seaZ, world.seaZ);
      gl.uniform1f(this.uWater.u_heightScale, world.terrainHeightScale);
      gl.uniform1f(this.uWater.u_time, timeSec);
      gl.uniform1f(this.uWater.u_detail, this.qualityCfg.waterDetail);
      gl.uniform2f(this.uWater.u_fogStartEnd, fogStart, fogEnd);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
      gl.uniform1i(this.uWater.u_heightTex, 0);

      gl.bindVertexArray(this.waterVao);
      gl.drawElements(gl.TRIANGLES, this.waterIndexCount, gl.UNSIGNED_INT, 0);
      drawCalls++;

      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
    }

    // ------------------------------------------------------------------------
    // PASS 5: Translucent 3D World Effects (Ink clouds, Projectiles, Vocal/Shock Rings)
    // ------------------------------------------------------------------------
    this._populateEffectBuckets(state);
    if (this.buckets.effectSphere.count > 0 || this.buckets.effectRing.count > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);

      gl.useProgram(this.effectProg);
      gl.uniformMatrix4fv(this.uEffect.u_viewProj, false, this.viewProj);
      gl.uniform3fv(this.uEffect.u_camPos, this.camera.eye);
      gl.uniform3fv(this.uEffect.u_horizonColor, horizonColor);
      gl.uniform1f(this.uEffect.u_time, timeSec);
      gl.uniform2f(this.uEffect.u_fogStartEnd, fogStart, fogEnd);

      drawCalls += this._drawInstancedBucket(this.buckets.effectSphere);
      drawCalls += this._drawInstancedBucket(this.buckets.effectRing);

      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
    }

    gl.bindVertexArray(null);
    this.lastDrawCalls = drawCalls;

    // 3D Projected HUD Overlay (Latch Tethers, Vision Cones, Terrain Brush Ring, Flow Vectors)
    this._renderHud(state, hudDpr, now);
  }

  _drawInstancedBucket(bucket) {
    if (bucket.count === 0) return 0;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, bucket.instBuf);
    gl.bufferSubData(
      gl.ARRAY_BUFFER,
      0,
      bucket.data.subarray(0, bucket.count * bucket.floatsPerInstance)
    );
    gl.bindVertexArray(bucket.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, bucket.indexCount, gl.UNSIGNED_SHORT, 0, bucket.count);
    return 1;
  }

  _drawMacroBucket(state, world, sunDir, sunColor, skyColor, horizonColor, fogStart, fogEnd) {
    const mac = state.macroEntities;
    if (!mac || mac.count === 0) return 0;
    const gl = this.gl;
    const bMacro = this.buckets.macro;

    if (mac.dirty || bMacro.count !== mac.count) {
      if (mac.count > bMacro.capacity) {
        let cap = bMacro.capacity;
        while (cap < mac.count) cap *= 2;
        bMacro.capacity = cap;
        gl.bindBuffer(gl.ARRAY_BUFFER, bMacro.instBuf);
        gl.bufferData(gl.ARRAY_BUFFER, cap * bMacro.floatsPerInstance * 4, gl.DYNAMIC_DRAW);
      } else {
        gl.bindBuffer(gl.ARRAY_BUFFER, bMacro.instBuf);
      }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, mac.data.subarray(0, mac.count * 8));
      bMacro.count = mac.count;
      mac.dirty = false;
    }

    gl.enable(gl.CULL_FACE);
    gl.useProgram(this.macroProg);
    gl.uniformMatrix4fv(this.uMacro.u_viewProj, false, this.viewProj);
    gl.uniform3fv(this.uMacro.u_camPos, this.camera.eye);
    gl.uniform3fv(this.uMacro.u_sunDir, sunDir);
    gl.uniform3fv(this.uMacro.u_sunColor, sunColor);
    gl.uniform3fv(this.uMacro.u_skyColor, skyColor);
    gl.uniform3fv(this.uMacro.u_horizonColor, horizonColor);
    gl.uniform1f(this.uMacro.u_seaZ, world.seaZ);
    gl.uniform2f(this.uMacro.u_fogStartEnd, fogStart, fogEnd);
    gl.bindVertexArray(bMacro.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, bMacro.indexCount, gl.UNSIGNED_SHORT, 0, bMacro.count);
    return 1;
  }

  _populateFloraBuckets(world, fields) {
    const gl = this.gl;
    this.buckets.tree.count = 0;
    this.buckets.shrub.count = 0;
    this.buckets.kelp.count = 0;
    this.buckets.rock.count = 0;

    if (!this.overlays.biome || !this.floraChunks || this.floraChunks.length === 0) return;

    const plantArr = fields.plant;
    const gw = fields.width;
    const gh = fields.height;
    const ow = fields.overlayWidth || gw;
    const oh = fields.overlayHeight || gh;
    const density = this.qualityCfg.floraDensity;
    const fDist = this.qualityCfg.floraDist;
    const maxDistSq = fDist * fDist;
    const ex = this.camera.eye[0], ey = this.camera.eye[1];

    const cSize = this.floraChunkSize;
    const cols = this.floraChunkCols;
    const rows = this.floraChunkRows;
    const cx0 = clamp(Math.floor((ex - fDist) / cSize), 0, cols - 1);
    const cx1 = clamp(Math.floor((ex + fDist) / cSize), 0, cols - 1);
    const cy0 = clamp(Math.floor((ey - fDist) / cSize), 0, rows - 1);
    const cy1 = clamp(Math.floor((ey + fDist) / cSize), 0, rows - 1);
    const chunkRad = Math.hypot(cSize * 0.5, cSize * 0.5, world.terrainHeightScale * 0.6) + 28.0;
    const midZ = world.terrainHeightScale * 0.45;

    for (let cy = cy0; cy <= cy1; ++cy) {
      const chunkCy = (cy + 0.5) * cSize;
      for (let cx = cx0; cx <= cx1; ++cx) {
        const chunk = this.floraChunks[cy * cols + cx];
        if (chunk.length === 0) continue;
        const chunkCx = (cx + 0.5) * cSize;
        if (!this._inFrustum(chunkCx, chunkCy, midZ, chunkRad)) continue;

        for (let i = 0; i < chunk.length; ++i) {
          const s = chunk[i];
          if (s.prio > density) continue;
          const dx = s.x - ex;
          const dy = s.y - ey;
          if (dx * dx + dy * dy > maxDistSq) continue;

          let scale = s.baseScale;
          if (s.kind !== 'rock' && plantArr) {
            const ox = Math.min(ow - 1, ((s.gx * ow) / gw) | 0);
            const oy = Math.min(oh - 1, ((s.gy * oh) / gh) | 0);
            const pNorm = plantArr[oy * ow + ox] / 255.0;
            if (pNorm < 0.035) continue;
            scale *= (0.35 + 0.95 * Math.sqrt(pNorm));
          }
          pushFloraInstance(gl, this.buckets[s.kind], s.x, s.y, s.z, scale, s.r, s.g, s.b, s.yaw);
        }
      }
    }
  }

  _computeEntityInterpT(ent, state, nowMs) {
    const interpT = (state.frameMeta && state.frameMeta.paused)
      ? 1.0
      : clamp((nowMs - state.lastDeltaMs) / Math.max(state.deltaIntervalMs || 33.3, 16.0), 0.0, 1.15);
    if (!ent.hasPrev) return 1.0;
    const dx = ent.x - ent.px;
    const dy = ent.y - ent.py;
    const dz = ent.z - ent.pz;
    const jumpSq = dx * dx + dy * dy + dz * dz;
    return jumpSq < 25000 ? interpT : 1.0;
  }

  _computeEntityGaitPhase(ent, t) {
    const cur = ent.gaitPhase || 0;
    if (t === 1.0 || !Number.isFinite(ent.pGaitPhase)) return cur;
    const phaseDiff = cur - ent.pGaitPhase;
    if (Math.abs(phaseDiff) > 50.0) return cur;
    return ent.pGaitPhase + phaseDiff * t;
  }

  getInterpolatedEntityPos(ent, state, nowMs = performance.now(), out = [0, 0, 0]) {
    if (!ent) return null;
    const t = this._computeEntityInterpT(ent, state, nowMs);
    if (t === 1.0) {
      out[0] = ent.x;
      out[1] = ent.y;
      out[2] = ent.z;
    } else {
      out[0] = lerp(ent.px, ent.x, t);
      out[1] = lerp(ent.py, ent.y, t);
      out[2] = lerp(ent.pz, ent.z, t);
    }
    return out;
  }

  getInterpolatedEntityPose(ent, state, nowMs = performance.now(), out = [0, 0, 0, 0, 0, 0]) {
    if (!ent) return null;
    const t = this._computeEntityInterpT(ent, state, nowMs);
    if (t === 1.0) {
      out[0] = ent.x;
      out[1] = ent.y;
      out[2] = ent.z;
      out[3] = ent.yaw || 0;
      out[4] = ent.pitch || 0;
      out[5] = ent.roll || 0;
    } else {
      out[0] = lerp(ent.px, ent.x, t);
      out[1] = lerp(ent.py, ent.y, t);
      out[2] = lerp(ent.pz, ent.z, t);
      out[3] = lerpAngle(ent.pyaw || 0, ent.yaw || 0, t);
      out[4] = lerpAngle(ent.ppitch || 0, ent.pitch || 0, t);
      out[5] = lerpAngle(ent.proll || 0, ent.roll || 0, t);
    }
    return out;
  }

  _populateCreatureBuckets(state, nowMs) {
    const gl = this.gl;
    const bBody = this.buckets.body;
    const bJoint = this.buckets.joint;
    const bEye = this.buckets.eye;
    const bSpike = this.buckets.spike;
    const bArmor = this.buckets.armor;
    const bFrond = this.buckets.frond;
    const bWing = this.buckets.wing;
    const bMouth = this.buckets.mouth;
    const bGrip = this.buckets.grip;
    const bSac = this.buckets.sac;
    const bCrest = this.buckets.crest;
    const bNozzle = this.buckets.nozzle;
    const bElectro = this.buckets.electro;
    const bEar = this.buckets.ear;
    const bShadow = this.buckets.shadow;

    bBody.count = 0;
    bJoint.count = 0;
    bEye.count = 0;
    bSpike.count = 0;
    bArmor.count = 0;
    bFrond.count = 0;
    bWing.count = 0;
    bMouth.count = 0;
    bGrip.count = 0;
    bSac.count = 0;
    bCrest.count = 0;
    bNozzle.count = 0;
    bElectro.count = 0;
    bEar.count = 0;
    bShadow.count = 0;

    const world = state.world;
    const fields = state.fields;
    const seaZ = world.seaZ;
    const showJoints = this.qualityCfg.showJoints;
    const showShadows = this.qualityCfg.showShadows;
    const posBuf = this._scratchPosBuf;
    const camX = this.camera.eye[0];
    const camY = this.camera.eye[1];
    const camZ = this.camera.eye[2];
    const lod0DistSq = 950 * 950;
    const lod1DistSq = 2200 * 2200;

    const activeSlots = state.activeSlots;
    const slotTable = state.slotTable;

    for (let si = 0; si < activeSlots.length; ++si) {
      const ent = slotTable[activeSlots[si]];
      if (!ent) continue;
      const segs = ent.segments;
      if (!segs || segs.length === 0) continue;

      // Smoothly interpolate torso 3D pose & unwrapped gait phase between snapshots
      const t = this._computeEntityInterpT(ent, state, nowMs);
      let x, y, z, yaw, pitch, roll;
      if (t === 1.0) {
        x = ent.x;
        y = ent.y;
        z = ent.z;
        yaw = ent.yaw || 0;
        pitch = ent.pitch || 0;
        roll = ent.roll || 0;
      } else {
        x = lerp(ent.px, ent.x, t);
        y = lerp(ent.py, ent.y, t);
        z = lerp(ent.pz, ent.z, t);
        yaw = lerpAngle(ent.pyaw || 0, ent.yaw || 0, t);
        pitch = lerpAngle(ent.ppitch || 0, ent.pitch || 0, t);
        roll = lerpAngle(ent.proll || 0, ent.roll || 0, t);
      }

      const isSelected = ent.id === this.selectedId;
      if (!isSelected && !this._inFrustum(x, y, z, Math.max(ent.boundingRadius * 1.6, 8.0))) {
        continue;
      }

      const dxCam = x - camX;
      const dyCam = y - camY;
      const dzCam = z - camZ;
      const camDistSq = dxCam * dxCam + dyCam * dyCam + dzCam * dzCam;
      const baseFlags = (ent.flags & 63) | (isSelected ? 64 : 0);
      const patByte = (ent.patternByte || 0) & 255;
      const efFlags = ent.effectFlags || 0;
      const statusBits = (efFlags & 3) << 20;
      const flagsPackedBase = baseFlags | (patByte << 7) | statusBits;
      const isAlpha = ent.socialRole === 4;
      const alphaScale = isAlpha ? 1.06 : 1.0;

      // LOD 2 (>= 2200u): Single oriented Core capsule with zero JS 24-segment FK
      if (!isSelected && camDistSq >= lod1DistSq) {
        const coreSeg = segs[0];
        const qCore = quatFromEulerYXZ(yaw, pitch, roll, this._scratchQLod2);
        const fwd = quatForward(qCore, this._scratchFwd);
        const sLen = Math.max(coreSeg.length, ent.boundingRadius * 1.35) * alphaScale;
        const sRx = Math.max(coreSeg.rx, ent.boundingRadius * 0.48) * alphaScale;
        const sRy = Math.max(coreSeg.ry, ent.boundingRadius * 0.48) * alphaScale;
        pushCreatureInstance(
          gl, bBody,
          x - fwd[0] * (sLen * 0.5), y - fwd[1] * (sLen * 0.5), z - fwd[2] * (sLen * 0.5),
          sLen, qCore, sRx, sRy, ent.hp, ent.glow, ent.r, ent.g, ent.b, flagsPackedBase
        );
        continue;
      }

      const isLod0 = isSelected || camDistSq < lod0DistSq;
      const phase = this._computeEntityGaitPhase(ent, t);
      posBuf[0] = x; posBuf[1] = y; posBuf[2] = z;
      posBuf[3] = yaw; posBuf[4] = pitch; posBuf[5] = roll;

      evaluateCreatureFK(ent, seaZ, phase, posBuf);

      // Cheap soft ground contact & aerial shadow decal directly beneath torso (LOD 0 only)
      if (showShadows && isLod0) {
        const terrZ = sampleHeightBilinear(x, y, world, fields);
        const hAbove = Math.max(0, z - terrZ);
        if (hAbove < 140) {
          const shAlpha = 0.42 * Math.exp(-hAbove * 0.024);
          if (shAlpha > 0.025) {
            const shRad = Math.max(2.6, ent.boundingRadius * (0.95 + hAbove * 0.012));
            pushShadowInstance(gl, bShadow, x, y, terrZ + 0.24, shRad, shAlpha, yaw, 1.25);
          }
        }
      }

      const segCount = fkScratch.count;
      const emitJoints = showJoints && isLod0;
      for (let k = 0; k < segCount; ++k) {
        const seg = segs[k];
        const jx = fkScratch.jointX[k];
        const jy = fkScratch.jointY[k];
        const jz = fkScratch.jointZ[k];
        const q = fkScratch.worldQuats[k];
        const ot = seg.type < ORGAN_TINT.length ? seg.type : 0;
        const tint = ORGAN_TINT[ot];
        let sr = lerp(ent.r, tint[0], tint[3]);
        let sg = lerp(ent.g, tint[1], tint[3]);
        let sb = lerp(ent.b, tint[2], tint[3]);
        if (isAlpha && k === 0) {
          sr = lerp(sr, 1.0, 0.22);
          sg = lerp(sg, 0.84, 0.22);
          sb = lerp(sb, 0.24, 0.22);
        }
        const hp = seg.hp;
        const glow = ent.glow + (ot === 9 || ot === 16 ? 0.16 : 0) +
                     (ot === 17 ? (ent.display || 0) * 0.35 : 0) +
                     (isAlpha && k === 0 ? 0.12 : 0);
        const sLen = seg.length * (k === 0 ? alphaScale : 1.0);
        const sRx = seg.rx * alphaScale;
        const sRy = seg.ry * alphaScale;

        // Per-organ shader animation value quantized into bits 15..19 [0..31]
        let animVal = 0.0;
        if (ot === 1) {
          animVal = Math.max(ent.ingest || 0, Math.abs(ent.limbAction || 0));
        } else if (ot === 10) {
          const latchType = (ent.flags >> 4) & 3;
          animVal = latchType > 0 ? 1.0 : Math.max(0.0, ent.limbAction || 0);
        } else if (ot === 13) {
          animVal = ent.vocal || 0;
        } else if (ot === 8 || ot === 9 || ot === 11) {
          animVal = Math.min(1.0, 0.22 + 0.45 * (ent.glow || 0));
        } else if (ot === 17) {
          animVal = ent.display || 0;
        } else if (ot === 15) {
          animVal = (efFlags & 8) !== 0 ? 1.0 : 0.12;
        } else if (ot === 16) {
          animVal = (efFlags & 4) !== 0 ? 1.0 : 0.16;
        }
        const animQ = Math.max(0, Math.min(31, Math.round(animVal * 31)));
        const flagsPacked = flagsPackedBase | (animQ << 15);

        if (ot === 5) {
          // Eye: stalk + glossy spherical eyeball seated at stalk tip
          pushCreatureInstance(gl, bBody, jx, jy, jz, sLen * 0.72, q, sRx * 0.68, sRy * 0.68, hp, glow, ent.r * 0.85, ent.g * 0.85, ent.b * 0.85, flagsPacked);
          const eyeR = Math.max(sRx, sRy) * 0.90;
          const fwd = quatForward(q, this._scratchFwd);
          const eyeOff = sLen * 0.72;
          pushCreatureInstance(
            gl, bEye,
            jx + fwd[0] * eyeOff, jy + fwd[1] * eyeOff, jz + fwd[2] * eyeOff,
            eyeR, q, eyeR, eyeR, hp, glow, 0.96, 0.98, 1.0, flagsPacked
          );
        } else if (ot === 1) {
          // Mouth: articulated snapping mandible jaws
          pushCreatureInstance(gl, bMouth, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 2) {
          // Spike / Claw
          pushCreatureInstance(gl, bSpike, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 3) {
          // Armor Carapace Plate
          pushCreatureInstance(gl, bArmor, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 6) {
          // Photosynthesizer Solar Frond
          pushCreatureInstance(gl, bFrond, jx, jy, jz, sLen, q, sRx * 1.15, sRy * 1.05, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 10) {
          // Grip: clamping twin-claw pincer / suction pad
          pushCreatureInstance(gl, bGrip, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 8 || ot === 9 || ot === 11 || ot === 13) {
          // Pulsing organ sac bulb (Venom, PheromoneGland, SporeSac, inflating VocalSac)
          pushCreatureInstance(gl, bSac, jx, jy, jz, sLen, q, sRx * 1.05, sRy * 1.05, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 12) {
          // Wing Airfoil Membrane
          pushCreatureInstance(gl, bWing, jx, jy, jz, sLen, q, sRx * 1.12, sRy * 1.05, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 14) {
          // Ear: cupped acoustic pinna / lateral-line sensory fin
          pushCreatureInstance(gl, bEar, jx, jy, jz, sLen, q, sRx * 1.10, sRy * 1.10, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 15) {
          // BioLauncher: armored tapered siphon / bio-nozzle
          pushCreatureInstance(gl, bNozzle, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 16) {
          // Electrogen: ridged bio-electric capacitor plate
          pushCreatureInstance(gl, bElectro, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
        } else if (ot === 17) {
          // Crest: fanned ornamental display frill / deep-sea lure
          pushCreatureInstance(gl, bCrest, jx, jy, jz, sLen, q, sRx * 1.15, sRy * 1.10, hp, glow, sr, sg, sb, flagsPacked);
        } else {
          // Organic tapered limb/torso segment (vertical fins roll 90 deg around +X to align wide blade with ry)
          const isHorizFin = k > 0 && seg.rx > seg.ry * 1.65 && ot === 4;
          const isVertFin = k > 0 && seg.ry > seg.rx * 1.65 && ot === 4;
          if (isHorizFin) {
            pushCreatureInstance(gl, bFrond, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
          } else if (isVertFin) {
            const qVert = quatMul(q, this._scratchQRoll, this._scratchQFin);
            pushCreatureInstance(gl, bFrond, jx, jy, jz, sLen, qVert, sRy, sRx, hp, glow, sr, sg, sb, flagsPacked);
          } else {
            pushCreatureInstance(gl, bBody, jx, jy, jz, sLen, q, sRx, sRy, hp, glow, sr, sg, sb, flagsPacked);
          }
        }

        // Rounded organic joint sphere at articulated limb bases (LOD 0 only)
        if (emitJoints && k > 0 && ot !== 5) {
          const jr = Math.min(seg.rx, seg.ry) * 0.86;
          if (jr > 0.35) {
            pushCreatureInstance(gl, bJoint, jx, jy, jz, jr, q, jr, jr, hp, glow, sr * 0.92, sg * 0.92, sb * 0.92, flagsPackedBase);
          }
        }
      }
    }
  }

  _populateMicroBucket(state) {
    const gl = this.gl;
    const bMicro = this.buckets.micro;
    bMicro.count = 0;
    const mf = state.microFauna;
    if (!mf || mf.count === 0) return;

    const cnt = mf.count;
    if (cnt > bMicro.capacity) {
      ensureBucketCapacity(gl, bMicro, cnt);
    }
    const d = bMicro.data;
    const ex = this.camera.eye[0];
    const ey = this.camera.eye[1];
    const maxDistSq = Math.max(1800, this.qualityCfg.floraDist * 1.15) ** 2;
    let out = 0;
    for (let i = 0; i < cnt; ++i) {
      const mx = mf.x[i];
      const my = mf.y[i];
      const dx = mx - ex;
      const dy = my - ey;
      if (dx * dx + dy * dy > maxDistSq) continue;
      const g = mf.guild[i];
      const sc = g === 0 ? 1.55 : (g === 1 ? 1.40 : 1.35);
      const o = out * 8;
      d[o]     = mx;
      d[o + 1] = my;
      d[o + 2] = mf.z[i];
      d[o + 3] = mf.yaw[i];
      d[o + 4] = g;
      d[o + 5] = mf.phase[i];
      d[o + 6] = sc;
      d[o + 7] = 0;
      ++out;
    }
    bMicro.count = out;
  }

  _populateEffectBuckets(state) {
    const gl = this.gl;
    const bSph = this.buckets.effectSphere;
    const bRing = this.buckets.effectRing;
    bSph.count = 0;
    bRing.count = 0;
    const effects = state.worldEffects;
    if (!effects || effects.length === 0) return;

    const pushEf = (bucket, x, y, z, rad, r, g, b, alpha, kind) => {
      const idx = bucket.count;
      if (idx >= bucket.capacity) ensureBucketCapacity(gl, bucket, idx + 64);
      const o = idx * 8;
      const d = bucket.data;
      d[o]     = x;
      d[o + 1] = y;
      d[o + 2] = z;
      d[o + 3] = rad;
      d[o + 4] = r;
      d[o + 5] = g;
      d[o + 6] = b;
      d[o + 7] = kind + clamp(alpha, 0.02, 0.96);
      bucket.count = idx + 1;
    };

    for (let i = 0; i < effects.length; ++i) {
      const ef = effects[i];
      if (!this._inFrustum(ef.x, ef.y, ef.z, Math.max(ef.radius * 1.4, 8.0))) continue;
      const fade = 1.0 - ef.ageFrac;
      if (ef.kind === WORLD_EFFECT_KIND.INK_CLOUD) {
        const alpha = Math.min(0.82, fade * 1.15);
        pushEf(bSph, ef.x, ef.y, ef.z, ef.radius, ef.r, ef.g, ef.b, alpha, ef.kind);
      } else if (ef.kind === WORLD_EFFECT_KIND.SILK_PROJECTILE || ef.kind === WORLD_EFFECT_KIND.VENOM_GLOBULE) {
        pushEf(bSph, ef.x, ef.y, ef.z, ef.radius, ef.r, ef.g, ef.b, 0.88, ef.kind);
      } else if (ef.kind === WORLD_EFFECT_KIND.ACOUSTIC_RING) {
        pushEf(bRing, ef.x, ef.y, ef.z, ef.radius, ef.r, ef.g, ef.b, fade * 0.72, ef.kind);
      } else if (ef.kind === WORLD_EFFECT_KIND.ELECTRIC_PULSE && (ef.flags & 2) === 0) {
        pushEf(bRing, ef.x, ef.y, ef.z, ef.radius, ef.r, ef.g, ef.b, fade * 0.90, ef.kind);
      }
    }
  }

  _populateWorldObjectBuckets(state) {
    const gl = this.gl;
    const bCarc = this.buckets.objCarcass;
    const bEgg = this.buckets.objEgg;
    const bCache = this.buckets.objCache;
    bCarc.count = 0;
    bEgg.count = 0;
    bCache.count = 0;
    const objs = state.worldObjects;
    if (!objs || objs.length === 0) return;

    const pushObj = (bucket, obj) => {
      const idx = bucket.count;
      if (idx >= bucket.capacity) ensureBucketCapacity(gl, bucket, idx + 128);
      const o = idx * 8;
      const d = bucket.data;
      d[o]     = obj.x;
      d[o + 1] = obj.y;
      d[o + 2] = obj.z;
      d[o + 3] = Math.max(1.0, obj.radius);
      d[o + 4] = obj.r;
      d[o + 5] = obj.g;
      d[o + 6] = obj.b;
      const meta = (obj.kind * 8 + (obj.flags & 7)) + clamp(obj.progress, 0.0, 0.99);
      d[o + 7] = meta;
      bucket.count = idx + 1;
    };

    for (let i = 0; i < objs.length; ++i) {
      const obj = objs[i];
      if (!this._inFrustum(obj.x, obj.y, obj.z, Math.max(obj.radius * 1.6, 5.0))) continue;
      if (obj.kind === WORLD_OBJECT_KIND.CARCASS) {
        pushObj(bCarc, obj);
      } else if (obj.kind === WORLD_OBJECT_KIND.EGG) {
        pushObj(bEgg, obj);
      } else {
        pushObj(bCache, obj);
      }
    }
  }

  // ==========================================================================
  // 3D Projected HUD Overlay (Canvas2D HiDPI)
  // ==========================================================================

  _renderHud(state, dpr, nowMs = performance.now()) {
    const ctx = this.hudCtx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const world = state.world;
    const fields = state.fields;
    if (!world || !fields || !fields.heightU16) return;

    const p0 = { x: 0, y: 0, ndcZ: 0, visible: false };
    const p1 = { x: 0, y: 0, ndcZ: 0, visible: false };

    // 1. 3D Current / River Flow Vectors (when Currents overlay active)
    if (this.overlays.flow && fields.flowVx && fields.flowVy) {
      const gw = fields.width, gh = fields.height;
      const cw = world.worldWidth / gw;
      const ch = world.worldHeight / gh;
      const step = Math.max(3, Math.floor(gw / 26));
      const maxFlow = Math.max(fields.maxFlow || 1, 1e-4);

      ctx.strokeStyle = 'rgba(125, 211, 252, 0.55)';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let gy = step >> 1; gy < gh; gy += step) {
        for (let gx = step >> 1; gx < gw; gx += step) {
          const idx = gy * gw + gx;
          const vx = (fields.flowVx[idx] / 127.0) * maxFlow;
          const vy = (fields.flowVy[idx] / 127.0) * maxFlow;
          const mag = Math.hypot(vx, vy);
          if (mag < 0.8) continue;
          const wx = (gx + 0.5) * cw;
          const wy = (gy + 0.5) * ch;
          const wz = Math.max(sampleHeightBilinear(wx, wy, world, fields) + 1.5, world.seaZ + 0.8);
          const scale = Math.min(34, 8 + mag * 1.1) / mag;
          const ex = wx + vx * scale;
          const ey = wy + vy * scale;
          const ez = Math.max(sampleHeightBilinear(ex, ey, world, fields) + 1.5, world.seaZ + 0.8);
          projectWorldToScreen(wx, wy, wz, this.viewProj, w, h, p0);
          projectWorldToScreen(ex, ey, ez, this.viewProj, w, h, p1);
          if (!p0.visible || !p1.visible) continue;
          if (p0.x < -30 || p0.x > w + 30 || p0.y < -30 || p0.y > h + 30) continue;
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          const ang = Math.atan2(p1.y - p0.y, p1.x - p0.x);
          const ah = 4.5;
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p1.x - Math.cos(ang - 0.55) * ah, p1.y - Math.sin(ang - 0.55) * ah);
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p1.x - Math.cos(ang + 0.55) * ah, p1.y - Math.sin(ang + 0.55) * ah);
        }
      }
      ctx.stroke();
    }

    // 2. 3D Active Latch Tethers (Rock/Terrain Anchor, Host Parasite & Grip Object Carrying)
    if (state.latches && state.latches.length > 0) {
      for (const l of state.latches) {
        projectWorldToScreen(l.ax, l.ay, l.az, this.viewProj, w, h, p0);
        projectWorldToScreen(l.bx, l.by, l.bz, this.viewProj, w, h, p1);
        if (!p0.visible || !p1.visible) continue;
        ctx.strokeStyle = l.type === 2
          ? 'rgba(232, 121, 249, 0.88)'
          : (l.type === 3 ? 'rgba(245, 158, 11, 0.92)' : 'rgba(251, 191, 36, 0.82)');
        ctx.lineWidth = l.type === 2 ? 2.0 : (l.type === 3 ? 2.2 : 1.5);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.arc(p1.x, p1.y, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2A-Effects. Crisp 3D-Projected Electric Stun Lightning Arcs & Sticky Silk Snare Tethers
    if (state.worldEffects && state.worldEffects.length > 0) {
      const isToroidal = world.topology === 1;
      const halfW = world.worldWidth * 0.5;
      const halfH = world.worldHeight * 0.5;
      for (let i = 0; i < state.worldEffects.length; ++i) {
        const ef = state.worldEffects[i];
        if ((ef.flags & 2) === 0) continue; // Only endpoint-linked effects (ElectricPulse arcs & WebAnchor)
        let bx = ef.bx;
        let by = ef.by;
        if (isToroidal) {
          let dxW = bx - ef.x;
          let dyW = by - ef.y;
          if (dxW > halfW) dxW -= world.worldWidth;
          else if (dxW < -halfW) dxW += world.worldWidth;
          if (dyW > halfH) dyW -= world.worldHeight;
          else if (dyW < -halfH) dyW += world.worldHeight;
          bx = ef.x + dxW;
          by = ef.y + dyW;
        }
        projectWorldToScreen(ef.x, ef.y, ef.z, this.viewProj, w, h, p0);
        projectWorldToScreen(bx, by, ef.bz, this.viewProj, w, h, p1);
        if (!p0.visible || !p1.visible) continue;
        const fade = clamp(1.0 - ef.ageFrac, 0.1, 1.0);

        if (ef.kind === WORLD_EFFECT_KIND.ELECTRIC_PULSE) {
          // Jagged crackling cyan-white lightning bolt
          const segs = 6;
          const dx = p1.x - p0.x, dy = p1.y - p0.y;
          const len = Math.hypot(dx, dy) || 1.0;
          const nx = -dy / len, ny = dx / len;
          const jitter = Math.min(18, len * 0.14);
          ctx.strokeStyle = `rgba(56, 232, 255, ${(0.92 * fade).toFixed(2)})`;
          ctx.lineWidth = 2.6;
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          for (let s = 1; s < segs; ++s) {
            const t = s / segs;
            const j = Math.sin(nowMs * 0.045 + i * 3.7 + s * 4.3) * jitter;
            ctx.lineTo(p0.x + dx * t + nx * j, p0.y + dy * t + ny * j);
          }
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();

          ctx.strokeStyle = `rgba(240, 252, 255, ${(0.85 * fade).toFixed(2)})`;
          ctx.lineWidth = 1.1;
          ctx.stroke();
        } else if (ef.kind === WORLD_EFFECT_KIND.WEB_ANCHOR) {
          // Silvery sticky silk snare strands
          ctx.strokeStyle = `rgba(232, 240, 255, ${(0.78 * fade).toFixed(2)})`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();
          ctx.fillStyle = `rgba(245, 248, 255, ${(0.85 * fade).toFixed(2)})`;
          ctx.beginPath();
          ctx.arc(p0.x, p0.y, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 2B. 3D Social Overlay: Herd/Pack Halos, Alpha Crowns & Social Links
    if (this.overlays.social) {
      const selEnt = this.selectedId > 0 ? state.entities.get(this.selectedId) : null;
      const selGroupId = (selEnt && selEnt.groupId > 0) ? selEnt.groupId : 0;
      const pulse = 0.5 + 0.5 * Math.sin(nowMs * 0.008);

      // Active Social Links: Family Tethers, Parental Feeding, Pack Hunt Rally & Dominance Spars
      if (state.socialLinks && state.socialLinks.length > 0) {
        const pMid = { x: 0, y: 0, ndcZ: 0, visible: false };
        for (const sl of state.socialLinks) {
          projectWorldToScreen(sl.ax, sl.ay, sl.az + 2.0, this.viewProj, w, h, p0);
          projectWorldToScreen(sl.bx, sl.by, sl.bz + 2.0, this.viewProj, w, h, p1);
          if (!p0.visible || !p1.visible) continue;
          if ((p0.x < -60 && p1.x < -60) || (p0.x > w + 60 && p1.x > w + 60) ||
              (p0.y < -60 && p1.y < -60) || (p0.y > h + 60 && p1.y > h + 60)) continue;

          if (sl.type === 1) {
            // FamilyBond: soft emerald dashed tether
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.70)';
            ctx.lineWidth = 1.4;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(p1.x, p1.y);
            ctx.stroke();
            ctx.setLineDash([]);
          } else if (sl.type === 4) {
            // ParentalFeed: bright pulsing lime feed link
            ctx.strokeStyle = `rgba(163, 230, 53, ${(0.72 + 0.25 * pulse).toFixed(2)})`;
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(p1.x, p1.y);
            ctx.stroke();
            const mx = 0.5 * (p0.x + p1.x);
            const my = 0.5 * (p0.y + p1.y);
            ctx.fillStyle = '#bef264';
            ctx.beginPath();
            ctx.arc(mx, my, 3.0 + pulse * 1.5, 0, Math.PI * 2);
            ctx.fill();
          } else if (sl.type === 2) {
            // PackHunt: crimson dashed targeting line + reticle
            ctx.strokeStyle = 'rgba(244, 63, 94, 0.78)';
            ctx.lineWidth = 1.5;
            ctx.setLineDash([6, 4]);
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(p1.x, p1.y);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.strokeStyle = 'rgba(251, 113, 133, 0.92)';
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.arc(p1.x, p1.y, 5.0, 0, Math.PI * 2);
            ctx.stroke();
          } else if (sl.type === 3) {
            // DominanceSpar: amber clash arc & spark
            const mx = 0.5 * (sl.ax + sl.bx);
            const my = 0.5 * (sl.ay + sl.by);
            const mz = 0.5 * (sl.az + sl.bz) + 10.0;
            projectWorldToScreen(mx, my, mz, this.viewProj, w, h, pMid);
            ctx.strokeStyle = 'rgba(251, 191, 36, 0.95)';
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            if (pMid.visible) {
              ctx.quadraticCurveTo(pMid.x, pMid.y, p1.x, p1.y);
            } else {
              ctx.lineTo(p1.x, p1.y);
            }
            ctx.stroke();
            if (pMid.visible) {
              ctx.fillStyle = '#fef08a';
              ctx.beginPath();
              ctx.arc(pMid.x, pMid.y, 4.0, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
      }

      // Herd/Pack Halos, Centroid Badges & Alpha Crowns
      const groupAccum = new Map();
      const showLabels = this.camera.distance < 1150;
      const entPos = this._scratchSelPose;
      const camX = this.camera.eye[0], camY = this.camera.eye[1], camZ = this.camera.eye[2];
      const maxHudDistSq = 2800 * 2800;
      const activeSlots = state.activeSlots;
      const slotTable = state.slotTable;
      for (let si = 0; si < activeSlots.length; ++si) {
        const ent = slotTable[activeSlots[si]];
        if (!ent) continue;
        const gid = ent.groupId || 0;
        const role = ent.socialRole || 0;
        if (gid === 0 && role !== 4) continue;
        this.getInterpolatedEntityPos(ent, state, nowMs, entPos);
        const ex = entPos[0], ey = entPos[1], ez = entPos[2];
        const dxC = ex - camX, dyC = ey - camY, dzC = ez - camZ;
        if (dxC * dxC + dyC * dyC + dzC * dzC > maxHudDistSq) continue;
        if (!this._inFrustum(ex, ey, ez, 20.0)) continue;
        projectWorldToScreen(ex, ey, ez, this.viewProj, w, h, p0);
        if (!p0.visible || p0.x < -40 || p0.x > w + 40 || p0.y < -40 || p0.y > h + 40) continue;

        const isSelGroup = selGroupId > 0 && gid === selGroupId;
        const hue = (gid * 137.508) % 360;

        if (gid > 0 && (ent.groupSize || 0) >= 2) {
          let acc = groupAccum.get(gid);
          if (!acc) {
            acc = { sx: 0, sy: 0, sz: 0, n: 0, size: ent.groupSize || 2, hasHunter: false };
            groupAccum.set(gid, acc);
          }
          acc.sx += ex; acc.sy += ey; acc.sz += ez; acc.n += 1;
          if (role === 3) acc.hasHunter = true;

          // Subtle ground-ring halo per grouped member (brighter for selected creature's group)
          const ringR = Math.max(5.5, ent.boundingRadius * 1.15);
          projectWorldToScreen(ex + ringR, ey, ez, this.viewProj, w, h, p1);
          const screenR = p1.visible ? Math.max(5, Math.min(28, Math.hypot(p1.x - p0.x, p1.y - p0.y))) : 9;
          ctx.strokeStyle = isSelGroup
            ? `hsla(${hue.toFixed(0)}, 92%, 66%, 0.78)`
            : `hsla(${hue.toFixed(0)}, 75%, 60%, 0.34)`;
          ctx.lineWidth = isSelGroup ? 1.8 : 1.1;
          ctx.beginPath();
          ctx.ellipse(p0.x, p0.y + screenR * 0.25, screenR, screenR * 0.55, 0, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Alpha Crown hovering above group leader
        if (role === 4) {
          const crownZ = ez + Math.max(6.5, ent.boundingRadius * 1.15) + 3.5;
          projectWorldToScreen(ex, ey, crownZ, this.viewProj, w, h, p1);
          if (p1.visible) {
            const cx = p1.x;
            const cy = p1.y - 4;
            ctx.fillStyle = '#fbbf24';
            ctx.strokeStyle = '#78350f';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(cx - 6, cy + 4);
            ctx.lineTo(cx - 7, cy - 3);
            ctx.lineTo(cx - 3, cy + 0.5);
            ctx.lineTo(cx, cy - 5);
            ctx.lineTo(cx + 3, cy + 0.5);
            ctx.lineTo(cx + 7, cy - 3);
            ctx.lineTo(cx + 6, cy + 4);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          }
        }
      }

      if (showLabels && groupAccum.size > 0) {
        ctx.font = '600 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (const [gid, acc] of groupAccum.entries()) {
          if (acc.n < 2) continue;
          const cx = acc.sx / acc.n;
          const cy = acc.sy / acc.n;
          const cz = acc.sz / acc.n + 16.0;
          projectWorldToScreen(cx, cy, cz, this.viewProj, w, h, p0);
          if (!p0.visible || p0.x < 20 || p0.x > w - 20 || p0.y < 20 || p0.y > h - 20) continue;
          const hue = (gid * 137.508) % 360;
          const lbl = `${acc.hasHunter ? 'Pack' : 'Herd'} #${gid} (${acc.size})`;
          const tw = ctx.measureText(lbl).width;
          ctx.fillStyle = 'rgba(7, 13, 21, 0.72)';
          ctx.fillRect(p0.x - tw * 0.5 - 4, p0.y - 7, tw + 8, 14);
          ctx.strokeStyle = `hsla(${hue.toFixed(0)}, 85%, 64%, 0.72)`;
          ctx.lineWidth = 1;
          ctx.strokeRect(p0.x - tw * 0.5 - 4, p0.y - 7, tw + 8, 14);
          ctx.fillStyle = `hsl(${hue.toFixed(0)}, 90%, 78%)`;
          ctx.fillText(lbl, p0.x, p0.y);
        }
      }
    }

    // 3. Selected Creature 3D Halo & 3D Eye Vision Cone / Ray
    if (this.selectedId > 0) {
      const sel = state.entities.get(this.selectedId);
      let selPose = null;
      if (sel) {
        selPose = this.getInterpolatedEntityPose(sel, state, nowMs, this._scratchSelPose);
        const sx = selPose[0];
        const sy = selPose[1];
        const sz = selPose[2];
        const ringR = Math.max(6.0, sel.boundingRadius * 1.45);
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.92)';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        let started = false;
        const steps = 28;
        for (let i = 0; i <= steps; ++i) {
          const a = (i / steps) * Math.PI * 2;
          const rx = sx + Math.cos(a) * ringR;
          const ry = sy + Math.sin(a) * ringR;
          projectWorldToScreen(rx, ry, sz, this.viewProj, w, h, p0);
          if (p0.visible) {
            if (!started) { ctx.moveTo(p0.x, p0.y); started = true; }
            else ctx.lineTo(p0.x, p0.y);
          } else {
            started = false;
          }
        }
        ctx.stroke();

        // Label tag above selected creature
        projectWorldToScreen(sx, sy, sz + ringR * 0.9 + 4, this.viewProj, w, h, p0);
        if (p0.visible) {
          const label = `#${sel.id} Sp${sel.speciesId}`;
          ctx.font = '600 11px ui-monospace, monospace';
          const tw = ctx.measureText(label).width;
          ctx.fillStyle = 'rgba(7, 13, 21, 0.78)';
          ctx.fillRect(p0.x - tw * 0.5 - 5, p0.y - 16, tw + 10, 16);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.7)';
          ctx.lineWidth = 1;
          ctx.strokeRect(p0.x - tw * 0.5 - 5, p0.y - 16, tw + 10, 16);
          ctx.fillStyle = '#e0f2fe';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(label, p0.x, p0.y - 8);
        }
      }

      // 3D Eye Vision Cones & Target Ray (60 FPS FK-interpolated eye cones with server fallback)
      const insp = this.inspectorData;
      if (this.overlays.vision && insp && insp.found && insp.id === this.selectedId && insp.vision) {
        const vis = insp.vision;
        const range = vis.max_range || 96;
        const hfov = vis.half_fov || 0.85;
        let eyes = [];
        if (sel && selPose && sel.segments && sel.segments.length > 0) {
          const selT = this._computeEntityInterpT(sel, state, nowMs);
          const selPhase = this._computeEntityGaitPhase(sel, selT);
          evaluateCreatureFK(sel, world.seaZ, selPhase, selPose);
          for (let k = 0; k < fkScratch.count; ++k) {
            if (sel.segments[k].type !== 5) continue;
            const fwd = quatForward(fkScratch.worldQuats[k], this._scratchFwd);
            eyes.push({
              x: 0.5 * (fkScratch.jointX[k] + fkScratch.tipX[k]),
              y: 0.5 * (fkScratch.jointY[k] + fkScratch.tipY[k]),
              z: 0.5 * (fkScratch.jointZ[k] + fkScratch.tipZ[k]),
              dx: fwd[0],
              dy: fwd[1],
              dz: fwd[2],
            });
          }
        }
        if (eyes.length === 0) {
          eyes = vis.eyes || [];
        }

        for (const eye of eyes) {
          const ex = eye.x, ey = eye.y, ez = eye.z !== undefined ? eye.z : (insp.z || 0);
          const dx = eye.dx !== undefined ? eye.dx : Math.cos(eye.angle || 0);
          const dy = eye.dy !== undefined ? eye.dy : Math.sin(eye.angle || 0);
          const dz = eye.dz !== undefined ? eye.dz : 0;

          // Build local tangent basis around 3D eye forward vector
          let ux = 0, uy = 0, uz = 1;
          if (Math.abs(dz) > 0.92) { ux = 1; uy = 0; uz = 0; }
          let rx = dy * uz - dz * uy, ry = dz * ux - dx * uz, rz = dx * uy - dy * ux;
          const rLen = Math.hypot(rx, ry, rz) || 1;
          rx /= rLen; ry /= rLen; rz /= rLen;
          const bx = ry * dz - rz * dy, by = rz * dx - rx * dz, bz = rx * dy - ry * dx;

          projectWorldToScreen(ex, ey, ez, this.viewProj, w, h, p0);
          if (!p0.visible) continue;

          const coneR = Math.sin(hfov) * range;
          const coneL = Math.cos(hfov) * range;

          ctx.strokeStyle = 'rgba(56, 189, 248, 0.34)';
          ctx.lineWidth = 1.2;
          // 4 cone edge rays + far arc circle
          const rimPts = [];
          const rimSegs = 16;
          for (let i = 0; i <= rimSegs; ++i) {
            const phi = (i / rimSegs) * Math.PI * 2;
            const c = Math.cos(phi), s = Math.sin(phi);
            const fx = ex + dx * coneL + (rx * c + bx * s) * coneR;
            const fy = ey + dy * coneL + (ry * c + by * s) * coneR;
            const fz = ez + dz * coneL + (rz * c + bz * s) * coneR;
            const proj = projectWorldToScreen(fx, fy, fz, this.viewProj, w, h, { x: 0, y: 0, ndcZ: 0, visible: false });
            rimPts.push(proj);
          }

          ctx.beginPath();
          for (let q = 0; q < 4; ++q) {
            const rp = rimPts[q * 4];
            if (rp.visible) {
              ctx.moveTo(p0.x, p0.y);
              ctx.lineTo(rp.x, rp.y);
            }
          }
          let arcStart = false;
          for (const rp of rimPts) {
            if (rp.visible) {
              if (!arcStart) { ctx.moveTo(rp.x, rp.y); arcStart = true; }
              else ctx.lineTo(rp.x, rp.y);
            } else {
              arcStart = false;
            }
          }
          ctx.stroke();
        }

        // Vision hit ray to target (transform creature-local rel_angle/rel_pitch via interpolated 3D root quat)
        if (vis.target_class > 0 && vis.distance < 0.999 && sel && selPose) {
          const hitDist = vis.distance * range;
          const ra = vis.rel_angle || 0;
          const rp = vis.rel_pitch || 0;
          const ldx = Math.cos(rp) * Math.cos(ra);
          const ldy = Math.cos(rp) * Math.sin(ra);
          const ldz = Math.sin(rp);
          const sx = selPose[0];
          const sy = selPose[1];
          const sz = selPose[2];
          const qRoot = quatFromEulerYXZ(selPose[3], selPose[4], selPose[5], this._scratchQVis);
          const wDir = quatRotateVec(qRoot, ldx, ldy, ldz, this._scratchVisDir);
          const tx = sx + wDir[0] * hitDist;
          const ty = sy + wDir[1] * hitDist;
          const tz = sz + wDir[2] * hitDist;
          projectWorldToScreen(sx, sy, sz, this.viewProj, w, h, p0);
          projectWorldToScreen(tx, ty, tz, this.viewProj, w, h, p1);
          if (p0.visible && p1.visible) {
            ctx.strokeStyle = 'rgba(250, 204, 21, 0.92)';
            ctx.lineWidth = 1.8;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(p1.x, p1.y);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = '#fde047';
            ctx.beginPath();
            ctx.arc(p1.x, p1.y, 4, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    // 4. Terrain-Conforming 3D Brush Ring
    if (this.cursorWorld && this.activeTool !== 'select' && this.activeTool !== 'pan' && this.activeTool !== 'orbit') {
      const cx = this.cursorWorld.x;
      const cy = this.cursorWorld.y;
      const isSpawn = this.activeTool === 'spawn';
      const br = isSpawn ? 12 : this.brushRadius;
      const ringCol = this.activeTool === 'cull'
        ? 'rgba(251, 113, 133, 0.90)'
        : this.activeTool === 'sculpt_raise'
          ? 'rgba(251, 191, 36, 0.92)'
          : this.activeTool === 'sculpt_lower'
            ? 'rgba(56, 189, 248, 0.92)'
            : 'rgba(52, 211, 153, 0.90)';

      ctx.strokeStyle = ringCol;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      const segs = 36;
      let started = false;
      for (let i = 0; i <= segs; ++i) {
        const a = (i / segs) * Math.PI * 2;
        const px = cx + Math.cos(a) * br;
        const py = cy + Math.sin(a) * br;
        const pz = sampleHeightBilinear(px, py, world, fields) + 1.0;
        projectWorldToScreen(px, py, pz, this.viewProj, w, h, p0);
        if (p0.visible) {
          if (!started) { ctx.moveTo(p0.x, p0.y); started = true; }
          else ctx.lineTo(p0.x, p0.y);
        }
      }
      ctx.stroke();

      // Center elevation crosshair dot
      const cz = sampleHeightBilinear(cx, cy, world, fields) + 1.0;
      projectWorldToScreen(cx, cy, cz, this.viewProj, w, h, p0);
      if (p0.visible) {
        ctx.fillStyle = ringCol;
        ctx.beginPath();
        ctx.arc(p0.x, p0.y, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}
