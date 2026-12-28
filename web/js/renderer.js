// WebGL2 Multi-Layer Environmental Field + Instanced Hex-Cell Renderer + 2D Vector HUD.
import { FIELD_LAYER } from './protocol.js';

const FIELD_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aQuad;
out vec2 vNdc;
void main() {
  vNdc = aQuad;
  gl_Position = vec4(vNdc, 0.0, 1.0);
}`;

const FIELD_FS = `#version 300 es
precision highp float;
in vec2 vNdc;
out vec4 fragColor;

uniform vec2 uViewport;
uniform vec2 uCamPos;
uniform float uZoom;
uniform vec2 uWorldSize;
uniform int uTopology;
uniform float uSunlight;
uniform int uOvBiome;
uniform int uOvNutrient;
uniform int uOvTemp;
uniform int uOvPhero;

uniform sampler2D uTexRock;
uniform sampler2D uTexElev;
uniform sampler2D uTexPlant;
uniform sampler2D uTexNutrient;
uniform sampler2D uTexDetritus;
uniform sampler2D uTexTemp;
uniform sampler2D uTexPhero0;
uniform sampler2D uTexPhero1;
uniform sampler2D uTexPhero2;

vec3 tempColormap(float t) {
  vec3 c0 = vec3(0.08, 0.25, 0.72);
  vec3 c1 = vec3(0.08, 0.68, 0.68);
  vec3 c2 = vec3(0.95, 0.78, 0.16);
  vec3 c3 = vec3(0.92, 0.18, 0.22);
  if (t < 0.35) return mix(c0, c1, t / 0.35);
  if (t < 0.70) return mix(c1, c2, (t - 0.35) / 0.35);
  return mix(c2, c3, (t - 0.70) / 0.30);
}

void main() {
  vec2 screenPx = vNdc * 0.5 * uViewport;
  vec2 worldPos = uCamPos + vec2(screenPx.x, -screenPx.y) / uZoom;
  vec2 uv = worldPos / uWorldSize;

  if (uTopology == 1) {
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
      fragColor = vec4(0.025, 0.04, 0.065, 1.0);
      return;
    }
  }

  vec2 sampleUv = (uTopology == 0) ? fract(uv) : clamp(uv, 0.0, 1.0);

  float rock = texture(uTexRock, sampleUv).r;
  float elev = texture(uTexElev, sampleUv).r;
  float plant = texture(uTexPlant, sampleUv).r;
  float nutr = texture(uTexNutrient, sampleUv).r;
  float detr = texture(uTexDetritus, sampleUv).r;
  float temp = texture(uTexTemp, sampleUv).r;
  float ph0 = texture(uTexPhero0, sampleUv).r;
  float ph1 = texture(uTexPhero1, sampleUv).r;
  float ph2 = texture(uTexPhero2, sampleUv).r;

  vec3 col = vec3(0.035, 0.06, 0.095);

  if (uOvBiome == 1) {
    float dayTone = mix(0.32, 1.0, uSunlight);
    vec3 deepCol = vec3(0.025, 0.055, 0.105) * dayTone;
    vec3 shallowCol = vec3(0.06, 0.17, 0.24) * dayTone;
    col = mix(deepCol, shallowCol, smoothstep(0.15, 0.75, elev));

    // Algae / plant biomass
    vec3 plantCol = mix(vec3(0.05, 0.28, 0.15), vec3(0.14, 0.56, 0.26), clamp(plant * 1.2, 0.0, 1.0)) * dayTone;
    col = mix(col, plantCol, smoothstep(0.03, 0.85, plant) * 0.72);

    // Detritus / edible meat flecks
    vec3 detrCol = vec3(0.68, 0.44, 0.18) * mix(0.55, 1.0, uSunlight);
    col = mix(col, detrCol, smoothstep(0.04, 0.85, detr) * 0.58);
  }

  if (uOvNutrient == 1) {
    vec3 nCol = vec3(0.08, 0.72, 0.96);
    col = mix(col, nCol, smoothstep(0.05, 0.95, nutr) * 0.52);
  }

  if (uOvTemp == 1) {
    col = mix(col, tempColormap(temp), 0.46);
  }

  if (uOvPhero == 1) {
    vec3 phCol = vec3(ph0 * 1.05, ph1 * 0.95, ph2 * 1.15);
    col += phCol * 0.65;
  }

  // Rock barriers always render crisply on top of water fields
  if (rock > 0.35) {
    float ridge = smoothstep(0.65, 0.98, elev);
    vec3 rockBase = mix(vec3(0.16, 0.19, 0.24), vec3(0.32, 0.36, 0.43), ridge);
    float edge = smoothstep(0.35, 0.65, rock) * (1.0 - smoothstep(0.65, 0.95, rock));
    col = rockBase + vec3(0.12, 0.15, 0.19) * edge;
  }

  // Subtle world boundary guide
  vec2 edgeDist = min(abs(worldPos - floor(uv) * uWorldSize), abs((floor(uv) + 1.0) * uWorldSize - worldPos));
  float borderPx = min(edgeDist.x, edgeDist.y) * uZoom;
  if (borderPx < 1.35) {
    col = mix(col, vec3(0.28, 0.56, 0.82), 0.45);
  }

  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

const CELL_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aQuad;
layout(location = 1) in vec4 aPosRadAng;   // xy=worldPos, z=radius, w=cellWorldAngle
layout(location = 2) in vec4 aColorGlow;   // rgb=activeColor, w=glow
layout(location = 3) in vec4 aMeta;        // x=cellType, y=hp, z=flags, w=selected

uniform vec2 uViewport;
uniform vec2 uCamPos;
uniform float uZoom;

out vec2 vLocal;
out vec4 vColorGlow;
out vec4 vMeta;
out float vRadPx;

void main() {
  vec2 q = aQuad;
  float pad = 1.28; // extra quad padding for glow halo & spikes
  float r = aPosRadAng.z * pad;
  float ang = aPosRadAng.w;
  float ca = cos(ang);
  float sa = sin(ang);

  vec2 rotOffset = vec2(q.x * ca - q.y * sa, q.x * sa + q.y * ca) * r;
  vec2 worldPos = aPosRadAng.xy + rotOffset;
  vec2 rel = (worldPos - uCamPos) * uZoom;
  vec2 ndc = vec2(rel.x, -rel.y) / (0.5 * uViewport);

  gl_Position = vec4(ndc, 0.0, 1.0);
  vLocal = q * pad;
  vColorGlow = aColorGlow;
  vMeta = aMeta;
  vRadPx = aPosRadAng.z * uZoom;
}`;

const CELL_FS = `#version 300 es
precision highp float;

in vec2 vLocal;
in vec4 vColorGlow;
in vec4 vMeta;
in float vRadPx;
out vec4 fragColor;

// Signed distance to a regular pointy/flat hexagon of inscribed radius ~0.92.
float sdHex(vec2 p, float r) {
  const vec3 k = vec3(-0.866025404, 0.5, 0.577350269);
  p = abs(p);
  p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
  p -= vec2(clamp(p.x, -k.z * r, k.z * r), r);
  return length(p) * sign(p.y);
}

void main() {
  int ctype = int(vMeta.x + 0.5);
  float hp = clamp(vMeta.y, 0.0, 1.0);
  int flags = int(vMeta.z + 0.5);
  float selected = vMeta.w;
  bool isDormant = (flags & 2) != 0;
  bool isSpore = (flags & 8) != 0;

  vec2 p = vLocal;
  // Swap axes (p.yx) for pointy-top hex alignment matching C++ hex_to_local (flat edges along +/-X).
  float d = sdHex(p.yx, 0.92);

  // Spike cell protrudes forward (+X in cell local frame)
  if (ctype == 2) {
    float tri = max(abs(p.y) * 1.9 + (p.x - 0.15) * 0.72 - 0.78, -p.x - 0.2);
    d = min(d, tri);
  }

  float aa = max(0.035, 1.35 / max(vRadPx, 1.0));
  float alpha = 1.0 - smoothstep(-aa, aa, d);

  // Bioluminescent glow or selection halo outside hex
  float halo = 0.0;
  if (vColorGlow.w > 0.04) {
    halo = exp(-max(d, 0.0) * 4.5) * vColorGlow.w * 0.55;
  }
  if (selected > 0.5) {
    float ring = 1.0 - smoothstep(0.0, 0.12, abs(d - 0.14));
    halo = max(halo, ring * 0.95);
  }

  if (alpha < 0.01 && halo < 0.02) {
    discard;
  }

  vec3 base = vColorGlow.rgb;
  vec3 tint = base;
  float rLen = length(p);

  // Distinct procedural visual cues per cell type (all 12 cell types)
  if (ctype == 0) { // Core: warm nucleus ring
    tint = mix(base, vec3(1.0, 0.78, 0.22), 0.35);
    float ring = smoothstep(0.32, 0.40, rLen) * (1.0 - smoothstep(0.50, 0.58, rLen));
    float dotC = 1.0 - smoothstep(0.16, 0.24, rLen);
    tint = mix(tint, vec3(1.0, 0.95, 0.72), max(ring * 0.7, dotC * 0.85));
  } else if (ctype == 1) { // Mouth: forward jaw notch
    tint = mix(base, vec3(0.25, 0.82, 1.0), 0.32);
    float mouthCavity = 1.0 - smoothstep(0.22, 0.32, length(p - vec2(0.48, 0.0)));
    tint = mix(tint, vec3(0.05, 0.08, 0.14), mouthCavity * 0.85);
  } else if (ctype == 2) { // Spike: metallic forward blade
    tint = mix(base, vec3(0.96, 0.30, 0.42), 0.45);
    float tip = smoothstep(0.25, 1.05, p.x);
    tint = mix(tint, vec3(0.98, 0.92, 0.95), tip * 0.75);
  } else if (ctype == 3) { // Armor: heavy beveled shell plates
    tint = mix(base * 0.75, vec3(0.68, 0.76, 0.85), 0.55);
    float rim = smoothstep(-0.34, -0.10, d);
    tint = mix(tint, vec3(0.88, 0.93, 0.98), rim * 0.55);
  } else if (ctype == 4) { // Muscle: directional thrust chevrons
    tint = mix(base, vec3(0.98, 0.52, 0.18), 0.38);
    float stripe = sin((p.x - abs(p.y) * 0.75) * 15.0);
    tint *= (0.85 + 0.18 * smoothstep(-0.2, 0.4, stripe));
  } else if (ctype == 5) { // Eye: white sclera + directional dark pupil
    float sclera = 1.0 - smoothstep(0.45, 0.56, rLen);
    float pupil = 1.0 - smoothstep(0.18, 0.27, length(p - vec2(0.24, 0.0)));
    tint = mix(base, vec3(0.96, 0.98, 1.0), sclera * 0.92);
    tint = mix(tint, vec3(0.05, 0.07, 0.12), pupil * 0.95);
  } else if (ctype == 6) { // Photosynthesizer: lush chloroplast emerald
    tint = mix(base, vec3(0.16, 0.88, 0.42), 0.55);
    float vein = 1.0 - smoothstep(0.0, 0.08, abs(p.y)) * smoothstep(0.0, 0.08, abs(p.x));
    tint = mix(tint, vec3(0.65, 1.0, 0.72), vein * 0.35);
  } else if (ctype == 7) { // Fat: warm lipid sheen
    tint = mix(base, vec3(0.98, 0.86, 0.26), 0.50);
    float sheen = 1.0 - smoothstep(0.15, 0.48, length(p - vec2(-0.22, -0.22)));
    tint = mix(tint, vec3(1.0, 0.98, 0.82), sheen * 0.45);
  } else if (ctype == 8) { // Venom: neon violet/toxic core
    tint = mix(base, vec3(0.76, 0.28, 0.98), 0.55);
    float sac = 1.0 - smoothstep(0.22, 0.38, rLen);
    tint = mix(tint, vec3(0.55, 1.0, 0.22), sac * 0.75);
  } else if (ctype == 9) { // PheromoneGland: concentric rings
    tint = mix(base, vec3(0.18, 0.86, 0.78), 0.48);
    float rings = smoothstep(0.3, 0.6, sin(rLen * 18.0));
    tint = mix(tint, vec3(0.8, 1.0, 0.96), rings * 0.4);
  } else if (ctype == 10) { // Grip: anchoring claw ring
    tint = mix(base, vec3(0.92, 0.35, 0.88), 0.48);
    float ring = smoothstep(0.36, 0.44, rLen) * (1.0 - smoothstep(0.56, 0.64, rLen));
    tint = mix(tint, vec3(1.0, 0.82, 0.98), ring * 0.7);
  } else if (ctype == 11) { // SporeSac: clustered pods
    tint = mix(base, vec3(0.68, 0.94, 0.22), 0.48);
    float pods = min(
      min(length(p - vec2(0.26, 0.16)), length(p - vec2(-0.24, 0.20))),
      length(p - vec2(0.02, -0.28))
    );
    tint = mix(tint, vec3(0.98, 1.0, 0.78), (1.0 - smoothstep(0.14, 0.22, pods)) * 0.75);
  }

  // Cell border shading
  float border = smoothstep(-0.18, -0.02, d);
  tint = mix(tint, tint * 0.52, border * 0.65);

  // Damage visualization when cell HP drops
  if (hp < 0.85) {
    float dmg = 1.0 - hp / 0.85;
    float crack = smoothstep(0.06, 0.0, abs(p.x * 0.7 + p.y * 0.9 - 0.1));
    tint = mix(tint, vec3(0.75, 0.10, 0.14), dmg * 0.55 + crack * dmg * 0.35);
  }

  // Dormancy & Spore visual states
  if (isDormant) {
    tint = mix(tint, vec3(0.45, 0.62, 0.82), 0.52) * 0.72;
  }
  if (isSpore) {
    tint = mix(tint, vec3(0.85, 1.0, 0.78), 0.42);
    alpha *= 0.78;
  }

  // Active bioluminescence boost
  tint += vColorGlow.rgb * vColorGlow.w * 0.45;

  vec3 haloCol = (selected > 0.5) ? vec3(0.35, 0.90, 1.0) : (vColorGlow.rgb + 0.2);
  vec3 finalRgb = mix(haloCol, tint, alpha);
  float finalA = max(alpha, halo);
  fragColor = vec4(clamp(finalRgb, 0.0, 1.0), finalA);
}`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${log}`);
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${log}`);
  }
  return prog;
}

export class WorldRenderer {
  constructor(glCanvas, hudCanvas) {
    this.glCanvas = glCanvas;
    this.hudCanvas = hudCanvas;
    this.hudCtx = hudCanvas.getContext('2d');

    const gl = glCanvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
    if (!gl) {
      throw new Error('WebGL2 is required but not available in this browser.');
    }
    this.gl = gl;

    this.camera = { x: 1024, y: 1024, zoom: 0.45 };
    this.overlays = {
      biome: true,
      nutrient: false,
      temp: false,
      flow: false,
      phero: false,
      vision: true,
    };

    this.selectedId = 0;
    this.inspectorData = null;
    this.cursorWorld = null;
    this.activeTool = 'select';
    this.brushRadius = 56;

    this.width = 1;
    this.height = 1;
    this.dpr = 1;

    this._initGL();
  }

  _initGL() {
    const gl = this.gl;
    this.fieldProg = linkProgram(gl, FIELD_VS, FIELD_FS);
    this.cellProg = linkProgram(gl, CELL_VS, CELL_FS);

    this.fieldUniforms = {
      uViewport: gl.getUniformLocation(this.fieldProg, 'uViewport'),
      uCamPos: gl.getUniformLocation(this.fieldProg, 'uCamPos'),
      uZoom: gl.getUniformLocation(this.fieldProg, 'uZoom'),
      uWorldSize: gl.getUniformLocation(this.fieldProg, 'uWorldSize'),
      uTopology: gl.getUniformLocation(this.fieldProg, 'uTopology'),
      uSunlight: gl.getUniformLocation(this.fieldProg, 'uSunlight'),
      uOvBiome: gl.getUniformLocation(this.fieldProg, 'uOvBiome'),
      uOvNutrient: gl.getUniformLocation(this.fieldProg, 'uOvNutrient'),
      uOvTemp: gl.getUniformLocation(this.fieldProg, 'uOvTemp'),
      uOvPhero: gl.getUniformLocation(this.fieldProg, 'uOvPhero'),
      uTexRock: gl.getUniformLocation(this.fieldProg, 'uTexRock'),
      uTexElev: gl.getUniformLocation(this.fieldProg, 'uTexElev'),
      uTexPlant: gl.getUniformLocation(this.fieldProg, 'uTexPlant'),
      uTexNutrient: gl.getUniformLocation(this.fieldProg, 'uTexNutrient'),
      uTexDetritus: gl.getUniformLocation(this.fieldProg, 'uTexDetritus'),
      uTexTemp: gl.getUniformLocation(this.fieldProg, 'uTexTemp'),
      uTexPhero0: gl.getUniformLocation(this.fieldProg, 'uTexPhero0'),
      uTexPhero1: gl.getUniformLocation(this.fieldProg, 'uTexPhero1'),
      uTexPhero2: gl.getUniformLocation(this.fieldProg, 'uTexPhero2'),
    };

    this.cellUniforms = {
      uViewport: gl.getUniformLocation(this.cellProg, 'uViewport'),
      uCamPos: gl.getUniformLocation(this.cellProg, 'uCamPos'),
      uZoom: gl.getUniformLocation(this.cellProg, 'uZoom'),
    };

    // Static 4-vertex quad VBO shared by field & instanced cell VAOs (divisor=0)
    // for broad Android GLES3 / ANGLE WebGL2 compatibility.
    const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    this.quadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);

    // Full-screen quad VAO
    this.quadVao = gl.createVertexArray();
    gl.bindVertexArray(this.quadVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);
    gl.bindVertexArray(null);

    // Instanced hex-cell VAO + dynamic buffer (12 floats per instance)
    this.instanceFloats = 12;
    this.maxInstances = 8192;
    this.instanceData = new Float32Array(this.maxInstances * this.instanceFloats);

    this.cellVao = gl.createVertexArray();
    this.cellVbo = gl.createBuffer();
    gl.bindVertexArray(this.cellVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.cellVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.instanceData.byteLength, gl.DYNAMIC_DRAW);

    const stride = this.instanceFloats * 4;
    for (let i = 0; i < 3; ++i) {
      const loc = i + 1;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, stride, i * 16);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);

    // 9 R8 textures for environmental fields
    this.texKeys = ['rock', 'elevation', 'plant', 'nutrient', 'detritus', 'temperature', 'phero0', 'phero1', 'phero2'];
    this.textures = {};
    this.texGridW = 0;
    this.texGridH = 0;
    for (const k of this.texKeys) {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, k === 'rock' ? gl.NEAREST : gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, k === 'rock' ? gl.NEAREST : gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      this.textures[k] = tex;
    }
  }

  resize() {
    const rect = this.glCanvas.parentElement.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(1, Math.floor(rect.width));
    this.height = Math.max(1, Math.floor(rect.height));
    const pw = Math.floor(this.width * this.dpr);
    const ph = Math.floor(this.height * this.dpr);
    if (this.glCanvas.width !== pw || this.glCanvas.height !== ph) {
      this.glCanvas.width = pw;
      this.glCanvas.height = ph;
      this.hudCanvas.width = pw;
      this.hudCanvas.height = ph;
    }
  }

  fitWorld(world) {
    if (!world) return;
    if (this.glCanvas && this.glCanvas.parentElement) {
      this.resize();
    }
    this.camera.x = world.worldWidth * 0.5;
    this.camera.y = world.worldHeight * 0.5;
    const pad = 0.90;
    this.camera.zoom = Math.min(
      (this.width * pad) / world.worldWidth,
      (this.height * pad) / world.worldHeight
    );
  }

  screenToWorld(sx, sy) {
    const wx = this.camera.x + (sx - this.width * 0.5) / this.camera.zoom;
    const wy = this.camera.y + (sy - this.height * 0.5) / this.camera.zoom;
    return { x: wx, y: wy };
  }

  worldToScreen(wx, wy) {
    return {
      x: (wx - this.camera.x) * this.camera.zoom + this.width * 0.5,
      y: (wy - this.camera.y) * this.camera.zoom + this.height * 0.5,
    };
  }

  _nearestWorld(wx, wy, world) {
    if (!world || world.topology !== 0) return { x: wx, y: wy };
    const ww = world.worldWidth;
    const wh = world.worldHeight;
    let dx = wx - this.camera.x;
    let dy = wy - this.camera.y;
    dx -= Math.round(dx / ww) * ww;
    dy -= Math.round(dy / wh) * wh;
    return { x: this.camera.x + dx, y: this.camera.y + dy };
  }

  _syncFieldTextures(state) {
    const f = state.fields;
    if (!state.world || f.width === 0 || f.height === 0) return;
    if (f.dirtyMask === 0 && !f.terrainDirty && this.texGridW === f.width && this.texGridH === f.height) {
      return;
    }

    const gl = this.gl;
    const wrap = state.world.topology === 0 ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    const needAlloc = this.texGridW !== f.width || this.texGridH !== f.height;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    const upload = (key, data, scaleRock = false) => {
      if (!data) return;
      gl.bindTexture(gl.TEXTURE_2D, this.textures[key]);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
      let src = data;
      if (scaleRock) {
        src = new Uint8Array(data.length);
        for (let i = 0; i < data.length; ++i) src[i] = data[i] ? 255 : 0;
      }
      if (needAlloc) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, f.width, f.height, 0, gl.RED, gl.UNSIGNED_BYTE, src);
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, f.width, f.height, gl.RED, gl.UNSIGNED_BYTE, src);
      }
    };

    if (needAlloc || f.terrainDirty) {
      upload('rock', f.rock, true);
      upload('elevation', f.elevation);
      f.terrainDirty = false;
    }
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.PLANT)) upload('plant', f.plant);
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.NUTRIENT)) upload('nutrient', f.nutrient);
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.DETRITUS)) upload('detritus', f.detritus);
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.TEMPERATURE)) upload('temperature', f.temperature);
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.PHERO0)) upload('phero0', f.phero0);
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.PHERO1)) upload('phero1', f.phero1);
    if (needAlloc || (f.dirtyMask & FIELD_LAYER.PHERO2)) upload('phero2', f.phero2);

    this.texGridW = f.width;
    this.texGridH = f.height;
    f.dirtyMask = 0;
  }

  render(state) {
    this.resize();
    const gl = this.gl;
    const pw = this.glCanvas.width;
    const ph = this.glCanvas.height;
    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0.025, 0.045, 0.075, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (!state.world) {
      this._renderHud(state);
      return;
    }

    const world = state.world;
    this._syncFieldTextures(state);

    // Pass 1: Environmental Field Quad
    gl.disable(gl.BLEND);
    gl.useProgram(this.fieldProg);
    gl.bindVertexArray(this.quadVao);

    const fu = this.fieldUniforms;
    gl.uniform2f(fu.uViewport, this.width, this.height);
    gl.uniform2f(fu.uCamPos, this.camera.x, this.camera.y);
    gl.uniform1f(fu.uZoom, this.camera.zoom);
    gl.uniform2f(fu.uWorldSize, world.worldWidth, world.worldHeight);
    gl.uniform1i(fu.uTopology, world.topology);
    gl.uniform1f(fu.uSunlight, state.frameMeta.sunlight);
    gl.uniform1i(fu.uOvBiome, this.overlays.biome ? 1 : 0);
    gl.uniform1i(fu.uOvNutrient, this.overlays.nutrient ? 1 : 0);
    gl.uniform1i(fu.uOvTemp, this.overlays.temp ? 1 : 0);
    gl.uniform1i(fu.uOvPhero, this.overlays.phero ? 1 : 0);

    const uTexLocs = [
      fu.uTexRock, fu.uTexElev, fu.uTexPlant, fu.uTexNutrient,
      fu.uTexDetritus, fu.uTexTemp, fu.uTexPhero0, fu.uTexPhero1, fu.uTexPhero2,
    ];
    for (let unit = 0; unit < this.texKeys.length; ++unit) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, this.textures[this.texKeys[unit]]);
      gl.uniform1i(uTexLocs[unit], unit);
    }

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);

    // Pass 2: Instanced Hex-Cell Creatures
    const ww = world.worldWidth;
    const wh = world.worldHeight;
    const toroidal = world.topology === 0;
    const halfViewW = (this.width * 0.5) / this.camera.zoom + 64;
    const halfViewH = (this.height * 0.5) / this.camera.zoom + 64;

    let count = 0;
    let buf = this.instanceData;
    const strideF = this.instanceFloats;

    const ensureCap = (needed) => {
      if (needed <= this.maxInstances) return;
      while (this.maxInstances < needed) this.maxInstances *= 2;
      const next = new Float32Array(this.maxInstances * strideF);
      next.set(buf);
      buf = next;
      this.instanceData = next;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cellVbo);
      gl.bufferData(gl.ARRAY_BUFFER, buf.byteLength, gl.DYNAMIC_DRAW);
    };

    // Determine visible toroidal tile offsets
    const txMin = toroidal ? Math.floor((this.camera.x - halfViewW) / ww) : 0;
    const txMax = toroidal ? Math.floor((this.camera.x + halfViewW) / ww) : 0;
    const tyMin = toroidal ? Math.floor((this.camera.y - halfViewH) / wh) : 0;
    const tyMax = toroidal ? Math.floor((this.camera.y + halfViewH) / wh) : 0;

    for (const ent of state.entities.values()) {
      const cells = ent.cells;
      if (!cells || cells.length === 0) continue;
      const ca = Math.cos(ent.angle);
      const sa = Math.sin(ent.angle);
      const sel = ent.id === this.selectedId ? 1.0 : 0.0;
      const cr = ent.cellRadius;

      for (let ty = tyMin; ty <= tyMax; ++ty) {
        const ey = ent.y + ty * wh;
        if (Math.abs(ey - this.camera.y) > halfViewH) continue;
        for (let tx = txMin; tx <= txMax; ++tx) {
          const ex = ent.x + tx * ww;
          if (Math.abs(ex - this.camera.x) > halfViewW) continue;

          ensureCap(count + cells.length);
          for (let c = 0; c < cells.length; ++c) {
            const cell = cells[c];
            const wx = ex + cell.lx * ca - cell.ly * sa;
            const wy = ey + cell.lx * sa + cell.ly * ca;
            const cellAng = ent.angle + cell.ori * (Math.PI / 3.0);
            const o = count * strideF;
            buf[o] = wx;
            buf[o + 1] = wy;
            buf[o + 2] = cr;
            buf[o + 3] = cellAng;
            buf[o + 4] = ent.r;
            buf[o + 5] = ent.g;
            buf[o + 6] = ent.b;
            buf[o + 7] = ent.glow;
            buf[o + 8] = cell.type;
            buf[o + 9] = cell.hp;
            buf[o + 10] = ent.flags;
            buf[o + 11] = sel;
            ++count;
          }
        }
      }
    }

    if (count > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.cellProg);
      gl.bindVertexArray(this.cellVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cellVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, buf.subarray(0, count * strideF));

      gl.uniform2f(this.cellUniforms.uViewport, this.width, this.height);
      gl.uniform2f(this.cellUniforms.uCamPos, this.camera.x, this.camera.y);
      gl.uniform1f(this.cellUniforms.uZoom, this.camera.zoom);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
      gl.bindVertexArray(null);
    }

    this._renderHud(state);
  }

  _renderHud(state) {
    const ctx = this.hudCtx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    if (!state.world) return;

    const world = state.world;
    const f = state.fields;

    // 1. Current / Flow Field Vectors Overlay
    if (this.overlays.flow && f.flowVx && f.flowVy && f.width > 0 && f.height > 0) {
      const cw = world.worldWidth / f.width;
      const ch = world.worldHeight / f.height;
      const step = Math.max(1, Math.round(28 / Math.max(cw * this.camera.zoom, 1)));
      const minW = this.screenToWorld(0, 0);
      const maxW = this.screenToWorld(this.width, this.height);
      const gx0 = Math.floor(minW.x / cw) - 1;
      const gx1 = Math.ceil(maxW.x / cw) + 1;
      const gy0 = Math.floor(minW.y / ch) - 1;
      const gy1 = Math.ceil(maxW.y / ch) + 1;

      ctx.strokeStyle = 'rgba(125, 211, 252, 0.55)';
      ctx.fillStyle = 'rgba(186, 230, 253, 0.7)';
      ctx.lineWidth = 1.25;
      ctx.beginPath();

      for (let gy = Math.floor(gy0 / step) * step; gy <= gy1; gy += step) {
        if (world.topology === 1 && (gy < 0 || gy >= f.height)) continue;
        const igy = ((gy % f.height) + f.height) % f.height;
        for (let gx = Math.floor(gx0 / step) * step; gx <= gx1; gx += step) {
          if (world.topology === 1 && (gx < 0 || gx >= f.width)) continue;
          const igx = ((gx % f.width) + f.width) % f.width;
          const idx = igy * f.width + igx;
          if (f.rock && f.rock[idx]) continue;

          const vx = (f.flowVx[idx] / 127.0);
          const vy = (f.flowVy[idx] / 127.0);
          const mag = Math.hypot(vx, vy);
          if (mag < 0.06) continue;

          const p = this.worldToScreen((gx + 0.5) * cw, (gy + 0.5) * ch);
          const len = Math.min(22, Math.max(6, mag * 20));
          const dx = (vx / mag) * len;
          const dy = (vy / mag) * len;
          ctx.moveTo(p.x - dx * 0.4, p.y - dy * 0.4);
          ctx.lineTo(p.x + dx * 0.6, p.y + dy * 0.6);
          // Tiny arrowhead
          const hx = p.x + dx * 0.6;
          const hy = p.y + dy * 0.6;
          const px = -dy * 0.25;
          const py = dx * 0.25;
          ctx.moveTo(hx, hy);
          ctx.lineTo(hx - dx * 0.3 + px, hy - dy * 0.3 + py);
          ctx.moveTo(hx, hy);
          ctx.lineTo(hx - dx * 0.3 - px, hy - dy * 0.3 - py);
        }
      }
      ctx.stroke();
    }

    // 2. Active Latch Tethers (Rock Anchors & Parasite Siphons)
    if (state.latches.length > 0) {
      const ww = world.worldWidth;
      const wh = world.worldHeight;
      for (const l of state.latches) {
        let dx = l.bx - l.ax;
        let dy = l.by - l.ay;
        if (world.topology === 0) {
          if (dx > ww * 0.5) dx -= ww;
          if (dx < -ww * 0.5) dx += ww;
          if (dy > wh * 0.5) dy -= wh;
          if (dy < -wh * 0.5) dy += wh;
        }
        const na = this._nearestWorld(l.ax, l.ay, world);
        const pa = this.worldToScreen(na.x, na.y);
        const pb = this.worldToScreen(na.x + dx, na.y + dy);
        if (pa.x < -50 || pa.x > this.width + 50 || pa.y < -50 || pa.y > this.height + 50) continue;

        ctx.strokeStyle = l.type === 2 ? 'rgba(232, 121, 249, 0.92)' : 'rgba(251, 191, 36, 0.85)';
        ctx.lineWidth = l.type === 2 ? 2.2 : 1.6;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();

        ctx.fillStyle = l.type === 2 ? '#f0abfc' : '#fde68a';
        ctx.beginPath();
        ctx.arc(pb.x, pb.y, 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 3. Selected Creature Reticle & Vision Cone / Ray Overlay
    if (this.selectedId > 0) {
      const ent = state.entities.get(this.selectedId);
      if (ent) {
        const ne = this._nearestWorld(ent.x, ent.y, world);
        const sc = this.worldToScreen(ne.x, ne.y);
        const retR = Math.max(16, (ent.cellRadius * 4.5) * this.camera.zoom);

        // Eye Vision Cones & Detected Ray (computed live from 30Hz entity pose + cells)
        if (this.overlays.vision && this.inspectorData && this.inspectorData.found && this.inspectorData.id === ent.id) {
          const vis = this.inspectorData.vision;
          if (vis) {
            const rangePx = vis.max_range * this.camera.zoom;
            const hfov = vis.half_fov;
            const ca = Math.cos(ent.angle);
            const sa = Math.sin(ent.angle);
            let drewEye = false;
            if (ent.cells && ent.cells.length > 0) {
              for (const cell of ent.cells) {
                if (cell.type !== 5) continue; // CellType::Eye
                drewEye = true;
                const wx = ne.x + cell.lx * ca - cell.ly * sa;
                const wy = ne.y + cell.lx * sa + cell.ly * ca;
                const eyeAng = ent.angle + cell.ori * (Math.PI / 3.0);
                const ep = this.worldToScreen(wx, wy);
                ctx.fillStyle = 'rgba(56, 189, 248, 0.10)';
                ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(ep.x, ep.y);
                ctx.arc(ep.x, ep.y, rangePx, eyeAng - hfov, eyeAng + hfov);
                ctx.closePath();
                ctx.fill();
                ctx.stroke();
              }
            }
            if (drewEye && vis.target_class > 0 && vis.distance < 0.999) {
              const rayAng = ent.angle + vis.rel_angle;
              const hitDist = vis.distance * vis.max_range;
              const hp = this.worldToScreen(ne.x + Math.cos(rayAng) * hitDist, ne.y + Math.sin(rayAng) * hitDist);
              const rgb = vis.color || [1, 1, 1];
              const colCss = `rgb(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)})`;
              ctx.strokeStyle = '#fbbf24';
              ctx.lineWidth = 1.8;
              ctx.setLineDash([5, 3]);
              ctx.beginPath();
              ctx.moveTo(sc.x, sc.y);
              ctx.lineTo(hp.x, hp.y);
              ctx.stroke();
              ctx.setLineDash([]);

              ctx.fillStyle = colCss;
              ctx.strokeStyle = '#fff';
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.arc(hp.x, hp.y, 4.5, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();
            }
          }
        }

        // Selection Reticle
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.92)';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(sc.x, sc.y, retR, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // 4. God-Mode Brush Cursor Preview
    if (this.cursorWorld && this.activeTool !== 'select' && this.activeTool !== 'pan') {
      const cp = this.worldToScreen(this.cursorWorld.x, this.cursorWorld.y);
      const rPx = this.activeTool === 'spawn' ? 14 : this.brushRadius * this.camera.zoom;
      ctx.strokeStyle = this.activeTool === 'cull' ? 'rgba(251, 113, 133, 0.9)' : 'rgba(56, 189, 248, 0.85)';
      ctx.fillStyle = this.activeTool === 'cull' ? 'rgba(251, 113, 133, 0.12)' : 'rgba(56, 189, 248, 0.08)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, Math.max(4, rPx), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // 5. World Scale Bar (bottom-right of viewport)
    const barWorld = 100;
    const barPx = barWorld * this.camera.zoom;
    if (barPx >= 20 && barPx <= 240) {
      const x0 = this.width - barPx - 16;
      const y0 = this.height - 16;
      ctx.strokeStyle = 'rgba(200, 225, 250, 0.65)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x0, y0 - 4);
      ctx.lineTo(x0, y0);
      ctx.lineTo(x0 + barPx, y0);
      ctx.lineTo(x0 + barPx, y0 - 4);
      ctx.stroke();
      ctx.fillStyle = 'rgba(200, 225, 250, 0.75)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${barWorld}u`, x0 + barPx * 0.5, y0 - 6);
    }
  }
}
