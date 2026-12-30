// Zero-dependency 3D Math (Z-up right-handed), Deterministic Creature FK,
// Camera Projection, and Ray-Heightfield Intersection for Critter Commons 3D.

export const PI = Math.PI;
export const TWO_PI = Math.PI * 2;

export function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function wrapAngle(a) {
  if (!Number.isFinite(a)) return 0;
  let r = (a + PI) % TWO_PI;
  if (r < 0) r += TWO_PI;
  r -= PI;
  return r >= PI ? r - TWO_PI : r;
}

export function lerpAngle(a, b, t) {
  return wrapAngle(a + wrapAngle(b - a) * t);
}

// ============================================================================
// Quaternion (w, x, y, z) — exact match with C++ cc::Quat (right-handed Z-up)
// Identity basis: forward = (+1, 0, 0), right = (0, -1, 0), up = (0, 0, +1).
// ============================================================================

export function quatFromEulerYXZ(yaw, pitch, roll, out = [1, 0, 0, 0]) {
  const hy = 0.5 * yaw;
  const hp = 0.5 * pitch;
  const hr = 0.5 * roll;

  const cy = Math.cos(hy), sy = Math.sin(hy);
  const cp = Math.cos(hp), sp = Math.sin(hp);
  const cr = Math.cos(hr), sr = Math.sin(hr);

  // q_yaw = (cy, 0, 0, sy), q_pitch = (cp, 0, -sp, 0), q_roll = (cr, sr, 0, 0)
  // First qyp = q_yaw * q_pitch
  const ypw = cy * cp;
  const ypx = sy * sp;
  const ypy = -cy * sp;
  const ypz = sy * cp;

  // Then q = qyp * q_roll
  let w = ypw * cr - ypx * sr;
  let x = ypw * sr + ypx * cr;
  let y = ypy * cr + ypz * sr;
  let z = ypz * cr - ypy * sr;

  const lenSq = w * w + x * x + y * y + z * z;
  if (lenSq > 1e-20) {
    const inv = 1.0 / Math.sqrt(lenSq);
    w *= inv; x *= inv; y *= inv; z *= inv;
  } else {
    w = 1; x = 0; y = 0; z = 0;
  }
  out[0] = w; out[1] = x; out[2] = y; out[3] = z;
  return out;
}

export function quatMul(a, b, out = [1, 0, 0, 0]) {
  const aw = a[0], ax = a[1], ay = a[2], az = a[3];
  const bw = b[0], bx = b[1], by = b[2], bz = b[3];
  let w = aw * bw - ax * bx - ay * by - az * bz;
  let x = aw * bx + ax * bw + ay * bz - az * by;
  let y = aw * by - ax * bz + ay * bw + az * bx;
  let z = aw * bz + ax * by - ay * bx + az * bw;
  const lenSq = w * w + x * x + y * y + z * z;
  if (lenSq > 1e-20) {
    const inv = 1.0 / Math.sqrt(lenSq);
    w *= inv; x *= inv; y *= inv; z *= inv;
  } else {
    w = 1; x = 0; y = 0; z = 0;
  }
  out[0] = w; out[1] = x; out[2] = y; out[3] = z;
  return out;
}

export function quatRotateVec(q, vx, vy, vz, out = [0, 0, 0]) {
  const qw = q[0], qx = q[1], qy = q[2], qz = q[3];
  const tx = 2.0 * (qy * vz - qz * vy);
  const ty = 2.0 * (qz * vx - qx * vz);
  const tz = 2.0 * (qx * vy - qy * vx);
  out[0] = vx + qw * tx + (qy * tz - qz * ty);
  out[1] = vy + qw * ty + (qz * tx - qx * tz);
  out[2] = vz + qw * tz + (qx * ty - qy * tx);
  return out;
}

export function quatForward(q, out = [1, 0, 0]) {
  const qw = q[0], qx = q[1], qy = q[2], qz = q[3];
  out[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
  out[1] = 2.0 * (qx * qy + qw * qz);
  out[2] = 2.0 * (qx * qz - qw * qy);
  return out;
}

// ============================================================================
// Column-major 4x4 Matrix Math (WebGL2 convention)
// ============================================================================

export function mat4Create() {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

export function mat4Multiply(a, b, out = new Float32Array(16)) {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let col = 0; col < 4; ++col) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4]     = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[col * 4 + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[col * 4 + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[col * 4 + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
  return out;
}

export function mat4Perspective(fovyRad, aspect, near, far, out = new Float32Array(16)) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / Math.max(aspect, 1e-4);
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1.0;
  out[14] = (2.0 * far * near) * nf;
  return out;
}

export function mat4Ortho(left, right, bottom, top, near, far, out = new Float32Array(16)) {
  const lr = 1.0 / (left - right);
  const bt = 1.0 / (bottom - top);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = -2.0 * lr;
  out[5] = -2.0 * bt;
  out[10] = 2.0 * nf;
  out[12] = (left + right) * lr;
  out[13] = (top + bottom) * bt;
  out[14] = (far + near) * nf;
  out[15] = 1.0;
  return out;
}

export function snapOrthoTargetSubTexel(
  tx,
  ty,
  tz,
  viewMat,
  texelWorldW,
  texelWorldH = texelWorldW,
  out = [0, 0, 0]
) {
  if (!viewMat || texelWorldW <= 1e-8 || texelWorldH <= 1e-8) {
    out[0] = tx;
    out[1] = ty;
    out[2] = tz;
    return out;
  }
  const rx = viewMat[0], ry = viewMat[4], rz = viewMat[8];
  const ux = viewMat[1], uy = viewMat[5], uz = viewMat[9];
  const u = tx * rx + ty * ry + tz * rz;
  const v = tx * ux + ty * uy + tz * uz;
  const du = Math.round(u / texelWorldW) * texelWorldW - u;
  const dv = Math.round(v / texelWorldH) * texelWorldH - v;
  out[0] = tx + rx * du + ux * dv;
  out[1] = ty + ry * du + uy * dv;
  out[2] = tz + rz * du + uz * dv;
  return out;
}

export function mat4LookAt(eye, target, up, out = new Float32Array(16)) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz);
  if (len < 1e-6) { zx = 0; zy = 0; zz = 1; }
  else { zx /= len; zy /= len; zz /= len; }

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    // Fallback when looking straight down +Z/-Z
    xx = 1; xy = 0; xz = 0;
  } else {
    xx /= len; xy /= len; xz /= len;
  }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

export function mat4Invert(a, out = new Float32Array(16)) {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  out[0]  = ( a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1]  = (-a01 * b11 + a02 * b10 - a03 * b09) * det;
  out[2]  = ( a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3]  = (-a21 * b05 + a22 * b04 - a23 * b03) * det;
  out[4]  = (-a10 * b11 + a12 * b08 - a13 * b07) * det;
  out[5]  = ( a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6]  = (-a30 * b05 + a32 * b02 - a33 * b01) * det;
  out[7]  = ( a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8]  = ( a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9]  = (-a00 * b10 + a01 * b08 - a03 * b06) * det;
  out[10] = ( a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (-a20 * b04 + a21 * b02 - a23 * b00) * det;
  out[12] = (-a10 * b09 + a11 * b07 - a12 * b06) * det;
  out[13] = ( a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (-a30 * b03 + a31 * b01 - a32 * b00) * det;
  out[15] = ( a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

export function projectWorldToScreen(wx, wy, wz, viewProj, cssW, cssH, out = { x: 0, y: 0, ndcZ: 0, visible: false }) {
  const cx = viewProj[0] * wx + viewProj[4] * wy + viewProj[8]  * wz + viewProj[12];
  const cy = viewProj[1] * wx + viewProj[5] * wy + viewProj[9]  * wz + viewProj[13];
  const cz = viewProj[2] * wx + viewProj[6] * wy + viewProj[10] * wz + viewProj[14];
  const cw = viewProj[3] * wx + viewProj[7] * wy + viewProj[11] * wz + viewProj[15];

  if (cw <= 1e-4) {
    out.visible = false;
    return out;
  }
  const invW = 1.0 / cw;
  const nx = cx * invW;
  const ny = cy * invW;
  const nz = cz * invW;
  out.x = (nx * 0.5 + 0.5) * cssW;
  out.y = (0.5 - ny * 0.5) * cssH;
  out.ndcZ = nz;
  out.visible = nz >= -1.0 && nz <= 1.0;
  return out;
}

export function unprojectScreenRay(sx, sy, cssW, cssH, invViewProj) {
  const ndcX = (sx / Math.max(cssW, 1)) * 2.0 - 1.0;
  const ndcY = 1.0 - (sy / Math.max(cssH, 1)) * 2.0;

  const unproj = (ndcZ) => {
    const x = invViewProj[0] * ndcX + invViewProj[4] * ndcY + invViewProj[8]  * ndcZ + invViewProj[12];
    const y = invViewProj[1] * ndcX + invViewProj[5] * ndcY + invViewProj[9]  * ndcZ + invViewProj[13];
    const z = invViewProj[2] * ndcX + invViewProj[6] * ndcY + invViewProj[10] * ndcZ + invViewProj[14];
    const w = invViewProj[3] * ndcX + invViewProj[7] * ndcY + invViewProj[11] * ndcZ + invViewProj[15];
    const invW = Math.abs(w) > 1e-8 ? (1.0 / w) : 1.0;
    return [x * invW, y * invW, z * invW];
  };

  const pNear = unproj(-1.0);
  const pFar = unproj(1.0);
  let dx = pFar[0] - pNear[0];
  let dy = pFar[1] - pNear[1];
  let dz = pFar[2] - pNear[2];
  const len = Math.hypot(dx, dy, dz) || 1.0;
  return {
    origin: pNear,
    dir: [dx / len, dy / len, dz / len],
  };
}

// ============================================================================
// Bilinear Heightfield Sampling & Ray-Heightfield Intersection
// ============================================================================

export function sampleHeightBilinear(wx, wy, world, fields) {
  if (!world || !fields || !fields.heightU16) return 0;
  const gw = fields.width;
  const gh = fields.height;
  const ww = world.worldWidth;
  const wh = world.worldHeight;
  if (gw < 2 || gh < 2 || ww <= 0 || wh <= 0) return 0;

  const isToroidal = world.topology === 0;
  let fx = (wx / ww) * gw - 0.5;
  let fy = (wy / wh) * gh - 0.5;

  let x0 = Math.floor(fx);
  let y0 = Math.floor(fy);
  const tx = fx - x0;
  const ty = fy - y0;

  const wrapOrClamp = (i, n) => {
    if (isToroidal) {
      const r = i % n;
      return r < 0 ? r + n : r;
    }
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
  };

  const gx0 = wrapOrClamp(x0, gw);
  const gx1 = wrapOrClamp(x0 + 1, gw);
  const gy0 = wrapOrClamp(y0, gh);
  const gy1 = wrapOrClamp(y0 + 1, gh);

  const h = fields.heightU16;
  const scale = world.terrainHeightScale / 65535.0;
  const h00 = h[gy0 * gw + gx0];
  const h10 = h[gy0 * gw + gx1];
  const h01 = h[gy1 * gw + gx0];
  const h11 = h[gy1 * gw + gx1];

  const hx0 = h00 + (h10 - h00) * tx;
  const hx1 = h01 + (h11 - h01) * tx;
  return (hx0 + (hx1 - hx0) * ty) * scale;
}

export function raycastHeightfield(rayOrigin, rayDir, world, fields) {
  if (!world || !fields || !fields.heightU16) return null;
  const ox = rayOrigin[0], oy = rayOrigin[1], oz = rayOrigin[2];
  const dx = rayDir[0], dy = rayDir[1], dz = rayDir[2];
  const ww = world.worldWidth;
  const wh = world.worldHeight;
  const maxZ = world.terrainHeightScale * 1.05;
  const minZ = -10.0;
  const seaZ = Number.isFinite(world.seaZ) ? world.seaZ : (world.seaLevel * world.terrainHeightScale);

  // Clip ray interval to Z slab [minZ, maxZ] and, for bounded worlds, XY world box [0, ww] x [0, wh]
  const maxRayDist = Math.max(8000.0, Math.hypot(ww, wh) * 2.5 + maxZ * 2.0);
  let tMin = 0.5;
  let tMax = maxRayDist;

  const clipSlab = (o, d, lo, hi) => {
    if (Math.abs(d) > 1e-6) {
      const tA = (lo - o) / d;
      const tB = (hi - o) / d;
      const tLo = Math.min(tA, tB);
      const tHi = Math.max(tA, tB);
      if (tHi < tMin || tLo > tMax) return false;
      tMin = Math.max(tMin, tLo);
      tMax = Math.min(tMax, tHi);
      return true;
    }
    return o >= lo && o <= hi;
  };

  let insideBox = clipSlab(oz, dz, minZ, maxZ);
  if (insideBox && world.topology !== 0) {
    insideBox = clipSlab(ox, dx, 0.0, ww) && clipSlab(oy, dy, 0.0, wh);
  }

  if (!insideBox || tMin > tMax) {
    // Fallback to sea level plane
    if (Math.abs(dz) > 1e-5) {
      const ts = (seaZ - oz) / dz;
      if (ts > 0 && ts < maxRayDist) {
        return { x: ox + dx * ts, y: oy + dy * ts, z: seaZ, t: ts, hitTerrain: false };
      }
    }
    return null;
  }

  const steps = Math.max(ww, wh) > 4096 ? 144 : 96;
  const dt = (tMax - tMin) / steps;
  let prevT = tMin;
  const startX = ox + dx * prevT;
  const startY = oy + dy * prevT;
  const startZ = oz + dz * prevT;
  const startHz = sampleHeightBilinear(startX, startY, world, fields);
  if (startZ <= startHz) {
    return { x: startX, y: startY, z: startHz, t: prevT, hitTerrain: true };
  }

  for (let i = 1; i <= steps; ++i) {
    const t = tMin + i * dt;
    const px = ox + dx * t;
    const py = oy + dy * t;
    const pz = oz + dz * t;
    const hz = sampleHeightBilinear(px, py, world, fields);

    if (pz <= hz) {
      // Binary refinement for crisp terrain intersection
      let lo = prevT;
      let hi = t;
      for (let it = 0; it < 10; ++it) {
        const mid = 0.5 * (lo + hi);
        const mx = ox + dx * mid;
        const my = oy + dy * mid;
        const mz = oz + dz * mid;
        if (mz - sampleHeightBilinear(mx, my, world, fields) > 0) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      const bestT = 0.5 * (lo + hi);
      const bx = ox + dx * bestT;
      const by = oy + dy * bestT;
      const bz = sampleHeightBilinear(bx, by, world, fields);
      return { x: bx, y: by, z: bz, t: bestT, hitTerrain: true };
    }
    prevT = t;
  }

  // Fallback to sea level plane
  if (Math.abs(dz) > 1e-5) {
    const ts = (seaZ - oz) / dz;
    if (ts > 0 && ts < maxRayDist) {
      return { x: ox + dx * ts, y: oy + dy * ts, z: seaZ, t: ts, hitTerrain: false };
    }
  }
  return null;
}

// ============================================================================
// Deterministic 3D Forward Kinematics (matches C++ evaluate_segment_poses)
// Pre-allocated scratch arrays for zero per-frame GC churn.
// ============================================================================

export const MAX_SEGS = 24;
const _rawJointX = new Float32Array(MAX_SEGS);
const _rawJointY = new Float32Array(MAX_SEGS);
const _rawJointZ = new Float32Array(MAX_SEGS);
const _rawTipX = new Float32Array(MAX_SEGS);
const _rawTipY = new Float32Array(MAX_SEGS);
const _rawTipZ = new Float32Array(MAX_SEGS);
const _locQuats = Array.from({ length: MAX_SEGS }, () => [1, 0, 0, 0]);
const _qAttach = [1, 0, 0, 0];
const _qJoint = [1, 0, 0, 0];
const _qTmp = [1, 0, 0, 0];
const _qRoot = [1, 0, 0, 0];
const _vTmp = [0, 0, 0];

// Output pose scratch buffer filled by evaluateCreatureFK:
export const fkScratch = {
  count: 0,
  jointX: new Float32Array(MAX_SEGS),
  jointY: new Float32Array(MAX_SEGS),
  jointZ: new Float32Array(MAX_SEGS),
  tipX: new Float32Array(MAX_SEGS),
  tipY: new Float32Array(MAX_SEGS),
  tipZ: new Float32Array(MAX_SEGS),
  worldQuats: Array.from({ length: MAX_SEGS }, () => [1, 0, 0, 0]),
};

export function computeWaterBlend(pz, seaZ, coreR) {
  const sub = seaZ - pz;
  return clamp((sub + 0.5 * coreR) / Math.max(coreR * 1.5, 2.0), 0.0, 1.0);
}

export function evaluateCreatureFK(ent, seaZ, phaseOverride = null, posOverride = null) {
  const segs = ent.segments;
  const count = segs ? Math.min(segs.length, MAX_SEGS) : 0;
  fkScratch.count = count;
  if (count === 0) return fkScratch;

  const rx = posOverride ? posOverride[0] : ent.x;
  const ry = posOverride ? posOverride[1] : ent.y;
  const rz = posOverride ? posOverride[2] : ent.z;
  const yaw = posOverride ? posOverride[3] : ent.yaw;
  const pitch = posOverride ? posOverride[4] : ent.pitch;
  const roll = posOverride ? posOverride[5] : ent.roll;

  quatFromEulerYXZ(yaw, pitch, roll, _qRoot);

  const safePhase = phaseOverride !== null ? phaseOverride : ent.gaitPhase;
  const drive = clamp(ent.gaitDrive, -1.0, 1.0);
  const turnCmd = clamp(ent.turn, -1.0, 1.0);
  const pjCmd = clamp(ent.pitchJump, -1.0, 1.0);
  const laCmd = clamp(ent.limbAction, -1.0, 1.0);
  const coreSeg = segs[0];
  const coreR = Math.max(coreSeg.rx, coreSeg.ry, 0.5);
  const wb = computeWaterBlend(rz, seaZ, coreR);

  const comX = ent.comX || 0;
  const comY = ent.comY || 0;
  const comZ = ent.comZ || 0;

  for (let k = 0; k < count; ++k) {
    const seg = segs[k];
    if (k === 0) {
      const halfL = 0.5 * seg.length;
      _rawJointX[0] = -halfL; _rawJointY[0] = 0; _rawJointZ[0] = 0;
      _rawTipX[0] = halfL;    _rawTipY[0] = 0;   _rawTipZ[0] = 0;
      const q0 = _locQuats[0];
      q0[0] = 1; q0[1] = 0; q0[2] = 0; q0[3] = 0;
    } else {
      const p = (seg.parentIdx >= 0 && seg.parentIdx < k) ? seg.parentIdx : 0;
      const u = seg.attachU;
      _rawJointX[k] = _rawJointX[p] + (_rawTipX[p] - _rawJointX[p]) * u;
      _rawJointY[k] = _rawJointY[p] + (_rawTipY[p] - _rawJointY[p]) * u;
      _rawJointZ[k] = _rawJointZ[p] + (_rawTipZ[p] - _rawJointZ[p]) * u;

      const side = seg.side;
      const envScale = 1.0 + wb * (seg.cpgWaterScale - 1.0);
      let segDrive = drive;
      let rudderYaw = 0.0;
      if (side > 0) {
        segDrive = clamp(drive - 0.85 * turnCmd, -1.0, 1.0);
      } else if (side < 0) {
        segDrive = clamp(drive + 0.85 * turnCmd, -1.0, 1.0);
      } else if (Math.cos(seg.attachYaw) < -0.5) {
        rudderYaw = 0.35 * turnCmd;
      }

      const theta = safePhase * seg.cpgFreq + seg.cpgPhase;
      const driveAmp = segDrive * envScale;
      const liftBase = side !== 0
        ? Math.min(1.0, Math.max(Math.abs(drive), 0.70 * Math.abs(turnCmd)))
        : Math.abs(drive);
      const liftAmp = liftBase * envScale;
      const yawOsc = -seg.cpgAmpYaw * Math.sin(theta) * driveAmp;
      const pitchOsc = seg.cpgAmpPitch * Math.cos(theta) * liftAmp;

      let gpPitch = 0.0;
      let gpYaw = 0.0;
      if (seg.gpChannel === 1) {
        gpPitch = 0.65 * pjCmd;
      } else if (seg.gpChannel === 2) {
        gpPitch = 0.55 * laCmd;
        if (side > 0) gpYaw = -0.45 * laCmd;
        else if (side < 0) gpYaw = 0.45 * laCmd;
      }

      const activePitch = clamp(seg.restPitch + pitchOsc + gpPitch, -1.45, 1.45);
      const activeYaw = clamp(seg.restYaw + yawOsc + gpYaw + rudderYaw, -1.80, 1.80);

      quatFromEulerYXZ(seg.attachYaw, seg.attachPitch, 0, _qAttach);
      quatFromEulerYXZ(activeYaw, activePitch, 0, _qJoint);
      quatMul(_locQuats[p], _qAttach, _qTmp);
      quatMul(_qTmp, _qJoint, _locQuats[k]);

      quatForward(_locQuats[k], _vTmp);
      _rawTipX[k] = _rawJointX[k] + _vTmp[0] * seg.length;
      _rawTipY[k] = _rawJointY[k] + _vTmp[1] * seg.length;
      _rawTipZ[k] = _rawJointZ[k] + _vTmp[2] * seg.length;
    }

    // Transform local (CoM-relative) joint & tip to world space
    quatRotateVec(_qRoot, _rawJointX[k] - comX, _rawJointY[k] - comY, _rawJointZ[k] - comZ, _vTmp);
    fkScratch.jointX[k] = rx + _vTmp[0];
    fkScratch.jointY[k] = ry + _vTmp[1];
    fkScratch.jointZ[k] = rz + _vTmp[2];

    quatRotateVec(_qRoot, _rawTipX[k] - comX, _rawTipY[k] - comY, _rawTipZ[k] - comZ, _vTmp);
    fkScratch.tipX[k] = rx + _vTmp[0];
    fkScratch.tipY[k] = ry + _vTmp[1];
    fkScratch.tipZ[k] = rz + _vTmp[2];

    quatMul(_qRoot, _locQuats[k], fkScratch.worldQuats[k]);
  }
  return fkScratch;
}
