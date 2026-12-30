import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MAX_SEGS,
  PI,
  TWO_PI,
  clamp,
  computeWaterBlend,
  evaluateCreatureFK,
  fkScratch,
  lerp,
  lerpAngle,
  mat4Create,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  mat4Perspective,
  projectWorldToScreen,
  quatForward,
  quatFromEulerYXZ,
  quatMul,
  quatRotateVec,
  raycastHeightfield,
  sampleHeightBilinear,
  snapOrthoTargetSubTexel,
  unprojectScreenRay,
  wrapAngle,
} from '../../web/js/math3d.js';

function assertClose(actual, expected, eps = 1e-6, msg = '') {
  assert.ok(
    Math.abs(actual - expected) <= eps,
    `${msg ? msg + ': ' : ''}expected ${expected} +/- ${eps}, got ${actual}`
  );
}

function assertVecClose(actual, expected, eps = 1e-6, msg = '') {
  assert.equal(actual.length, expected.length, `${msg} length mismatch`);
  for (let i = 0; i < expected.length; ++i) {
    assertClose(actual[i], expected[i], eps, `${msg}[${i}]`);
  }
}

test('wrapAngle handles range boundaries, -0, and non-finite inputs', () => {
  assertClose(wrapAngle(0), 0, 1e-12);
  assertClose(wrapAngle(1.25), 1.25, 1e-12);
  assertClose(wrapAngle(-1.75), -1.75, 1e-12);
  assertClose(wrapAngle(-PI), -PI, 1e-12);

  // +PI wraps to -PI (half-open [-PI, PI))
  assertClose(wrapAngle(PI), -PI, 1e-12);
  assertClose(wrapAngle(3 * PI), -PI, 1e-12);
  assertClose(wrapAngle(2.5 * PI), 0.5 * PI, 1e-12);
  assertClose(wrapAngle(-2.5 * PI), -0.5 * PI, 1e-12);
  assertClose(wrapAngle(TWO_PI), 0, 1e-12);

  // -0 canonicalizes to +0
  assert.ok(Object.is(wrapAngle(-0), 0));

  // NaN / Infinity sanitize to 0
  assert.equal(wrapAngle(NaN), 0);
  assert.equal(wrapAngle(Infinity), 0);
  assert.equal(wrapAngle(-Infinity), 0);
});

test('lerpAngle takes shortest arc across +/-PI seam', () => {
  assertClose(lerpAngle(-0.2, 0.4, 0), -0.2, 1e-12);
  assertClose(lerpAngle(-0.2, 0.4, 1), 0.4, 1e-12);
  assertClose(lerpAngle(-0.2, 0.4, 0.5), 0.1, 1e-12);

  // Across +PI / -PI seam: PI - 0.1 -> -PI + 0.1 has delta +0.2
  const mid = lerpAngle(PI - 0.1, -PI + 0.1, 0.5);
  assertClose(Math.abs(mid), PI, 1e-12);

  // Quarter way backward from -PI + 0.2 to PI - 0.2 (delta = -0.4)
  assertClose(lerpAngle(-PI + 0.2, PI - 0.2, 0.25), -PI + 0.1, 1e-12);
});

test('clamp and lerp behave accurately on boundaries', () => {
  assert.equal(clamp(-5, 0, 10), 0);
  assert.equal(clamp(15, 0, 10), 10);
  assert.equal(clamp(4, 0, 10), 4);
  assertClose(lerp(10, 20, 0.25), 12.5, 1e-12);
});

test('quatFromEulerYXZ, quatMul, quatRotateVec, quatForward match Z-up conventions', () => {
  const qId = quatFromEulerYXZ(0, 0, 0);
  assertVecClose(qId, [1, 0, 0, 0], 1e-12, 'identity quat');
  assertVecClose(quatForward(qId), [1, 0, 0], 1e-12, 'identity forward');
  assertVecClose(quatRotateVec(qId, 2, -3, 4), [2, -3, 4], 1e-12, 'identity rotate');

  // +90 deg yaw rotates +X -> +Y, +Y -> -X, +Z -> +Z
  const qYaw90 = quatFromEulerYXZ(PI * 0.5, 0, 0);
  assertVecClose(quatForward(qYaw90), [0, 1, 0], 1e-12, 'yaw90 forward');
  assertVecClose(quatRotateVec(qYaw90, 0, 1, 0), [-1, 0, 0], 1e-12, 'yaw90 left');
  assertVecClose(quatRotateVec(qYaw90, 0, 0, 1), [0, 0, 1], 1e-12, 'yaw90 up');

  // +90 deg pitch tilts nose (+X) up toward +Z
  const qPitch90 = quatFromEulerYXZ(0, PI * 0.5, 0);
  assertVecClose(quatForward(qPitch90), [0, 0, 1], 1e-12, 'pitch90 forward');
  assertVecClose(quatRotateVec(qPitch90, 0, 0, 1), [-1, 0, 0], 1e-12, 'pitch90 up');

  // +90 deg roll rotates +Y (left) -> +Z (up)
  const qRoll90 = quatFromEulerYXZ(0, 0, PI * 0.5);
  assertVecClose(quatForward(qRoll90), [1, 0, 0], 1e-12, 'roll90 forward');
  assertVecClose(quatRotateVec(qRoll90, 0, 1, 0), [0, 0, 1], 1e-12, 'roll90 left');

  // Composition order must equal R_z(yaw) * R_-y(pitch) * R_x(roll)
  const yaw = 0.73, pitch = -0.41, roll = 0.52;
  const qDirect = quatFromEulerYXZ(yaw, pitch, roll);
  const qY = quatFromEulerYXZ(yaw, 0, 0);
  const qP = quatFromEulerYXZ(0, pitch, 0);
  const qR = quatFromEulerYXZ(0, 0, roll);
  const qComp = quatMul(qY, quatMul(qP, qR));
  assertVecClose(qDirect, qComp, 1e-12, 'YXZ composition');

  // Unit length & quatForward consistency with quatRotateVec(q, 1, 0, 0)
  const norm = Math.hypot(...qDirect);
  assertClose(norm, 1.0, 1e-12, 'quat norm');
  assertVecClose(quatForward(qDirect), quatRotateVec(qDirect, 1, 0, 0), 1e-12, 'forward == rot(+X)');
});

test('mat4Ortho, mat4Perspective, mat4LookAt, mat4Multiply, and mat4Invert', () => {
  const eye = [120, -80, 95];
  const target = [20, 40, 10];
  const view = mat4LookAt(eye, target, [0, 0, 1]);
  const persp = mat4Perspective(Math.PI / 4, 16 / 9, 2.0, 2000.0);
  const vpPersp = mat4Multiply(persp, view);
  const invPersp = mat4Invert(vpPersp);
  assert.ok(invPersp !== null, 'perspective viewProj should be invertible');

  const prod = mat4Multiply(vpPersp, invPersp);
  const id = mat4Create();
  assertVecClose(prod, id, 1e-4, 'M * M^-1 == I');

  // Ortho viewProj roundtrip
  const ortho = mat4Ortho(-200, 200, -150, 150, -500, 5000);
  const vpOrtho = mat4Multiply(ortho, view);
  const invOrtho = mat4Invert(vpOrtho);
  assert.ok(invOrtho !== null, 'ortho viewProj should be invertible');
  assertVecClose(mat4Multiply(vpOrtho, invOrtho), id, 1e-4, 'ortho M * M^-1 == I');

  // Singular matrix returns null
  assert.equal(mat4Invert(new Float32Array(16)), null);
  const singular = mat4Create();
  singular[0] = 0; singular[5] = 0;
  assert.equal(mat4Invert(singular), null);

  // Straight-down lookAt fallback (up parallel to view dir) still produces valid invertible matrix
  const topView = mat4LookAt([50, 60, 200], [50, 60, 0], [0, 0, 1]);
  for (const v of topView) assert.ok(Number.isFinite(v));
  assert.ok(mat4Invert(topView) !== null);
});

test('snapOrthoTargetSubTexel quantizes target onto view-aligned texel grid', () => {
  const view = mat4LookAt([100, 100, 120], [0, 0, 0], [0, 0, 1]);
  const tw = 4.0, th = 2.5;

  // Invalid inputs return original coords unchanged
  assertVecClose(snapOrthoTargetSubTexel(1.3, 2.7, 3.9, null, tw, th), [1.3, 2.7, 3.9], 1e-12);
  assertVecClose(snapOrthoTargetSubTexel(1.3, 2.7, 3.9, view, 0, th), [1.3, 2.7, 3.9], 1e-12);

  // Base snapped point
  const base = snapOrthoTargetSubTexel(10.0, 20.0, 5.0, view, tw, th, [0, 0, 0]);
  const rx = view[0], ry = view[4], rz = view[8];
  const ux = view[1], uy = view[5], uz = view[9];

  // Shift target by small sub-texel offset (< 0.5 texel) along view right & up
  const px = base[0] + rx * 0.22 * tw - ux * 0.19 * th;
  const py = base[1] + ry * 0.22 * tw - uy * 0.19 * th;
  const pz = base[2] + rz * 0.22 * tw - uz * 0.19 * th;
  const snapped = snapOrthoTargetSubTexel(px, py, pz, view, tw, th, [0, 0, 0]);
  assertVecClose(snapped, base, 1e-5, 'sub-texel jitter eliminated');

  // Verify snapped projection coordinates are exact multiples of tw, th
  const u = snapped[0] * rx + snapped[1] * ry + snapped[2] * rz;
  const v = snapped[0] * ux + snapped[1] * uy + snapped[2] * uz;
  assertClose(u / tw, Math.round(u / tw), 1e-5, 'u multiple of tw');
  assertClose(v / th, Math.round(v / th), 1e-5, 'v multiple of th');
});

test('projectWorldToScreen and unprojectScreenRay roundtrip accurately', () => {
  const eye = [300, 300, 250];
  const target = [100, 100, 20];
  const view = mat4LookAt(eye, target, [0, 0, 1]);
  const cssW = 800, cssH = 600;

  for (const proj of [
    mat4Perspective(Math.PI / 4, cssW / cssH, 2.0, 3000.0),
    mat4Ortho(-260, 260, -195, 195, -500, 3000),
  ]) {
    const vp = mat4Multiply(proj, view);
    const invVp = mat4Invert(vp);
    const pt = [135, 82, 28];
    const scr = projectWorldToScreen(pt[0], pt[1], pt[2], vp, cssW, cssH);
    assert.equal(scr.visible, true);
    assert.ok(scr.x > 0 && scr.x < cssW);
    assert.ok(scr.y > 0 && scr.y < cssH);

    const ray = unprojectScreenRay(scr.x, scr.y, cssW, cssH, invVp);
    const len = Math.hypot(...ray.dir);
    assertClose(len, 1.0, 1e-5, 'unit ray dir');

    // Closest distance from pt to ray (origin + t * dir)
    const vx = pt[0] - ray.origin[0];
    const vy = pt[1] - ray.origin[1];
    const vz = pt[2] - ray.origin[2];
    const t = vx * ray.dir[0] + vy * ray.dir[1] + vz * ray.dir[2];
    assert.ok(t > 0, 'point should be ahead of near plane');
    const dist = Math.hypot(
      vx - ray.dir[0] * t,
      vy - ray.dir[1] * t,
      vz - ray.dir[2] * t
    );
    assert.ok(dist < 1e-2, `roundtrip ray miss distance too large: ${dist}`);
  }

  // Point behind perspective camera -> visible: false
  const vpP = mat4Multiply(mat4Perspective(Math.PI / 4, cssW / cssH, 2.0, 3000.0), view);
  const behind = projectWorldToScreen(500, 500, 500, vpP, cssW, cssH);
  assert.equal(behind.visible, false);
});

test('sampleHeightBilinear handles texel centers, bounded clamping, and toroidal wrapping', () => {
  assert.equal(sampleHeightBilinear(10, 10, null, null), 0);

  const h = new Uint16Array([
    0, 10000, 20000, 30000,
    40000, 50000, 60000, 65535,
    10000, 20000, 30000, 40000,
    5000, 15000, 25000, 35000,
  ]);
  const fields = { width: 4, height: 4, heightU16: h };
  const worldBounded = { worldWidth: 400, worldHeight: 400, terrainHeightScale: 655.35, topology: 1 };
  const worldToroidal = { ...worldBounded, topology: 0 };

  // Texel center (1, 1) -> wx = 1.5 * 100 = 150, wy = 150 -> value 50000 * 0.01 = 500
  assertClose(sampleHeightBilinear(150, 150, worldBounded, fields), 500.0, 1e-3);

  // Midpoint of (0,0)=0, (1,0)=10000, (0,1)=40000, (1,1)=50000 -> avg 25000 -> 250.0
  assertClose(sampleHeightBilinear(100, 100, worldBounded, fields), 250.0, 1e-3);

  // Out-of-bounds negative X: bounded clamps to col 0; toroidal wraps between col 3 and col 0
  const bLeft = sampleHeightBilinear(0, 50, worldBounded, fields);
  assertClose(bLeft, 0.0, 1e-3, 'bounded left border clamp');

  // At wx = 0, fx = -0.5 -> midpoint between gx=3 (30000) and gx=0 (0) at gy=0 -> 15000 -> 150.0
  const tLeft = sampleHeightBilinear(0, 50, worldToroidal, fields);
  assertClose(tLeft, 150.0, 1e-3, 'toroidal seam wrap');
});

test('raycastHeightfield returns terrain hits, seaZ fallback, and misses', () => {
  const gw = 16, gh = 16;
  const h = new Uint16Array(gw * gh);
  for (let y = 0; y < gh; ++y) {
    for (let x = 0; x < gw; ++x) {
      // Mountain peak near center (8, 8)
      const d = Math.hypot(x - 7.5, y - 7.5);
      h[y * gw + x] = Math.max(0, Math.round(50000 - d * 5500));
    }
  }
  const fields = { width: gw, height: gh, heightU16: h };
  const world = {
    worldWidth: 160,
    worldHeight: 160,
    terrainHeightScale: 100,
    seaLevel: 0.3,
    seaZ: 30,
    topology: 1,
  };

  // Diagonal ray aimed at peak around (80, 80)
  const dirRaw = [-0.5, -0.5, -1.0];
  const dl = Math.hypot(...dirRaw);
  const dir = dirRaw.map((v) => v / dl);
  const hit = raycastHeightfield([130, 130, 150], dir, world, fields);
  assert.ok(hit !== null && hit.hitTerrain === true, 'should hit terrain mountain');
  const exactZ = sampleHeightBilinear(hit.x, hit.y, world, fields);
  assertClose(hit.z, exactZ, 1e-2, 'hit Z matches bilinear terrain surface');

  // Ray starting below terrain returns t=0.5 with hitTerrain: true
  const insideHit = raycastHeightfield([80, 80, 5], [0, 0, -1], world, fields);
  assert.ok(insideHit !== null && insideHit.hitTerrain === true);
  assertClose(insideHit.t, 0.5, 1e-6);

  // Diagonal ray leaving bounded world above seabed falls back to seaZ plane (hitTerrain: false)
  const outDirRaw = [-0.8, 0, -0.6];
  const exitHit = raycastHeightfield([10, 10, 45], outDirRaw, world, fields);
  assert.ok(exitHit !== null);
  assert.equal(exitHit.hitTerrain, false);
  assertClose(exitHit.z, 30, 1e-4, 'seaZ fallback on bounded exit');

  // Bounded ray outside world box hitting sea plane -> seaZ fallback
  const outsideHit = raycastHeightfield([-50, -50, 80], [0, 0, -1], world, fields);
  assert.ok(outsideHit !== null);
  assert.equal(outsideHit.hitTerrain, false);
  assertClose(outsideHit.z, 30, 1e-4);

  // Upward ray above world -> miss (null)
  assert.equal(raycastHeightfield([80, 80, 150], [0, 0, 1], world, fields), null);
});

test('computeWaterBlend transitions smoothly from terrestrial (0) to submerged (1)', () => {
  assert.equal(computeWaterBlend(100, 50, 2), 0);
  assert.equal(computeWaterBlend(10, 50, 2), 1);
  const atSea = computeWaterBlend(50, 50, 2);
  assertClose(atSea, 1.0 / 3.0, 1e-6);
  assert.ok(computeWaterBlend(48, 50, 2) > atSea);
});

test('evaluateCreatureFK computes root CoM offset, CPG swim/walk, GP channels 1/2, and bilateral rudder', () => {
  // Empty segments guard
  evaluateCreatureFK({ segments: [] }, 50);
  assert.equal(fkScratch.count, 0);

  const ent = {
    x: 100,
    y: 200,
    z: 40, // underwater relative to seaZ=50 -> wb = 1.0
    yaw: 0,
    pitch: 0,
    roll: 0,
    gaitPhase: PI * 0.5, // sin(theta) = 1, cos(theta) = 0 (with phase=0)
    gaitDrive: 0.8,
    turn: 0.5,
    pitchJump: 0.6,
    limbAction: -0.5,
    comX: 1.5,
    comY: 0,
    comZ: 0,
    segments: [
      // 0: Core (length 6)
      {
        parentIdx: -1, attachU: 0, side: 0, attachYaw: 0, attachPitch: 0,
        restYaw: 0, restPitch: 0, length: 6, rx: 2, ry: 2,
        cpgFreq: 1, cpgPhase: 0, cpgAmpYaw: 0, cpgAmpPitch: 0, cpgWaterScale: 1, gpChannel: 0,
      },
      // 1: Left flipper (side=+1, gpChannel=0, cpgWaterScale=1.5)
      {
        parentIdx: 0, attachU: 0.5, side: 1, attachYaw: PI * 0.5, attachPitch: 0,
        restYaw: 0, restPitch: 0, length: 4, rx: 1, ry: 1,
        cpgFreq: 1, cpgPhase: 0, cpgAmpYaw: 0.4, cpgAmpPitch: 0.2, cpgWaterScale: 1.5, gpChannel: 0,
      },
      // 2: Spine / hop segment (gpChannel=1 -> pitchJump)
      {
        parentIdx: 0, attachU: 1.0, side: 0, attachYaw: 0, attachPitch: 0,
        restYaw: 0, restPitch: 0, length: 3, rx: 1, ry: 1,
        cpgFreq: 0, cpgPhase: 0, cpgAmpYaw: 0, cpgAmpPitch: 0, cpgWaterScale: 1, gpChannel: 1,
      },
      // 3: Right mandible/pincer (side=-1, gpChannel=2 -> limbAction)
      {
        parentIdx: 2, attachU: 1.0, side: -1, attachYaw: -0.3, attachPitch: 0,
        restYaw: 0, restPitch: 0, length: 2, rx: 0.5, ry: 0.5,
        cpgFreq: 0, cpgPhase: 0, cpgAmpYaw: 0, cpgAmpPitch: 0, cpgWaterScale: 1, gpChannel: 2,
      },
      // 4: Bilateral tail rudder (side=0, attachYaw=PI -> cos < -0.5)
      {
        parentIdx: 0, attachU: 0.0, side: 0, attachYaw: PI, attachPitch: 0,
        restYaw: 0, restPitch: 0, length: 5, rx: 0.5, ry: 1.2,
        cpgFreq: 0, cpgPhase: 0, cpgAmpYaw: 0, cpgAmpPitch: 0, cpgWaterScale: 1, gpChannel: 0,
      },
    ],
  };

  const out = evaluateCreatureFK(ent, 50);
  assert.equal(out.count, 5);
  assert.ok(out.count <= MAX_SEGS);

  // Root CoM offset comX=1.5 shifts rawJoint (-3) to -4.5 and rawTip (+3) to +1.5
  assertClose(out.jointX[0], 100 - 4.5, 1e-4, 'root jointX with comX');
  assertClose(out.tipX[0], 100 + 1.5, 1e-4, 'root tipX with comX');

  // Segment 1 (side=+1): segDrive = clamp(0.8 - 0.85*0.5) = 0.375; wb=1 -> envScale=1.5
  // theta = PI/2 -> sin=1, cos=0 -> yawOsc = -0.4 * 1 * (0.375 * 1.5) = -0.225
  const seg1ExpectedYaw = PI * 0.5 - 0.225;
  const fwd1 = quatForward(out.worldQuats[1]);
  assertClose(fwd1[0], Math.cos(seg1ExpectedYaw), 1e-4, 'seg1 CPG yaw X');
  assertClose(fwd1[1], Math.sin(seg1ExpectedYaw), 1e-4, 'seg1 CPG yaw Y');

  // Segment 2 (gpChannel=1): gpPitch = 0.65 * 0.6 = 0.39 -> tipZ rises by 3 * sin(0.39)
  assertClose(out.jointX[2], out.tipX[0], 1e-4, 'seg2 attached at tip of core');
  assertClose(out.tipZ[2] - out.jointZ[2], 3 * Math.sin(0.39), 1e-4, 'seg2 GP channel 1 pitch');

  // Segment 3 (gpChannel=2, side=-1): gpPitch = 0.55 * (-0.5) = -0.275, gpYaw = 0.45 * (-0.5) = -0.225
  const qSeg2 = quatFromEulerYXZ(0, 0.39, 0);
  const qSeg3Att = quatFromEulerYXZ(-0.3, 0, 0);
  const qSeg3Jnt = quatFromEulerYXZ(-0.225, -0.275, 0);
  const expectedSeg3 = quatMul(quatMul(qSeg2, qSeg3Att), qSeg3Jnt);
  const fwd3Exp = quatForward(expectedSeg3);
  const fwd3Act = quatForward(out.worldQuats[3]);
  assertVecClose(fwd3Act, fwd3Exp, 1e-4, 'seg3 GP channel 2 forward');

  // Segment 4 (tail rudder): attachYaw=PI + rudderYaw(0.35 * 0.5 = 0.175)
  const fwd4 = quatForward(out.worldQuats[4]);
  assertClose(fwd4[0], Math.cos(PI + 0.175), 1e-4, 'tail rudder yaw X');
  assertClose(fwd4[1], Math.sin(PI + 0.175), 1e-4, 'tail rudder yaw Y');

  // posOverride & phaseOverride override entity fields
  const out2 = evaluateCreatureFK(ent, 50, 0.0, [10, 20, 100, PI * 0.5, 0, 0]);
  assertClose(out2.jointY[0], 20 - 4.5, 1e-4, 'posOverride rotated root');
  assertClose(out2.jointZ[0], 100, 1e-4, 'posOverride Z');
});
