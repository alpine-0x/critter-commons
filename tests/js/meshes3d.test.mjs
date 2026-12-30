import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildOrganMeshAtlas,
  createArmorPlateMesh,
  createCarcassMesh,
  createCrestFrillMesh,
  createEarFinMesh,
  createEffectRingMesh,
  createEffectSphereMesh,
  createEggMesh,
  createElectrogenMesh,
  createEyeMesh,
  createFinFrondMesh,
  createFoodCacheMesh,
  createKelpMesh,
  createMacroChevronMesh,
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
} from '../../web/js/meshes3d.js';

function assertValidMesh(mesh, label, expectedTris = null, { doubleSided = false } = {}) {
  assert.ok(mesh.positions instanceof Float32Array, `${label}: positions must be Float32Array`);
  assert.ok(mesh.normals instanceof Float32Array, `${label}: normals must be Float32Array`);
  assert.ok(mesh.uvs instanceof Float32Array, `${label}: uvs must be Float32Array`);
  assert.ok(
    mesh.indices instanceof Uint16Array || mesh.indices instanceof Uint32Array,
    `${label}: indices must be typed int array`
  );

  assert.equal(mesh.positions.length % 3, 0, `${label}: positions length % 3`);
  assert.equal(mesh.normals.length, mesh.positions.length, `${label}: normals length mismatch`);
  const vertCount = mesh.positions.length / 3;
  assert.equal(mesh.uvs.length, vertCount * 2, `${label}: uvs length mismatch`);
  assert.equal(mesh.indices.length % 3, 0, `${label}: indices length % 3`);

  if (expectedTris !== null) {
    assert.equal(mesh.indices.length, expectedTris * 3, `${label}: expected ${expectedTris} tris`);
  }

  for (let i = 0; i < mesh.positions.length; ++i) {
    assert.ok(Number.isFinite(mesh.positions[i]), `${label}: non-finite position at ${i}`);
    assert.ok(Number.isFinite(mesh.normals[i]), `${label}: non-finite normal at ${i}`);
  }
  for (let i = 0; i < mesh.uvs.length; ++i) {
    assert.ok(Number.isFinite(mesh.uvs[i]), `${label}: non-finite uv at ${i}`);
  }

  for (let i = 0; i < vertCount; ++i) {
    const nx = mesh.normals[i * 3];
    const ny = mesh.normals[i * 3 + 1];
    const nz = mesh.normals[i * 3 + 2];
    const len = Math.hypot(nx, ny, nz);
    assert.ok(Math.abs(len - 1.0) < 1e-4, `${label}: vertex ${i} normal not unit length (${len})`);
  }

  for (let t = 0; t < mesh.indices.length; t += 3) {
    const i0 = mesh.indices[t];
    const i1 = mesh.indices[t + 1];
    const i2 = mesh.indices[t + 2];
    assert.ok(i0 < vertCount && i1 < vertCount && i2 < vertCount, `${label}: index out of bounds`);
    assert.ok(i0 !== i1 && i1 !== i2 && i0 !== i2, `${label}: degenerate triangle indices`);

    const ax = mesh.positions[i0 * 3], ay = mesh.positions[i0 * 3 + 1], az = mesh.positions[i0 * 3 + 2];
    const bx = mesh.positions[i1 * 3], by = mesh.positions[i1 * 3 + 1], bz = mesh.positions[i1 * 3 + 2];
    const cx = mesh.positions[i2 * 3], cy = mesh.positions[i2 * 3 + 1], cz = mesh.positions[i2 * 3 + 2];

    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const fx = aby * acz - abz * acy;
    const fy = abz * acx - abx * acz;
    const fz = abx * acy - aby * acx;
    const flen = Math.hypot(fx, fy, fz);
    assert.ok(flen > 1e-6, `${label}: degenerate triangle area at tri ${t / 3}`);

    if (!doubleSided) {
      const dot = (fx * mesh.normals[i0 * 3] + fy * mesh.normals[i0 * 3 + 1] + fz * mesh.normals[i0 * 3 + 2]) / flen;
      assert.ok(dot > 0.999, `${label}: triangle ${t / 3} normal disagrees with winding (dot=${dot})`);
    }
  }
}

function assertOutwardWinding(mesh, center, label, startIdx = 0, count = mesh.indices.length) {
  for (let t = startIdx; t < startIdx + count; t += 3) {
    const i0 = mesh.indices[t];
    const i1 = mesh.indices[t + 1];
    const i2 = mesh.indices[t + 2];
    const ax = mesh.positions[i0 * 3], ay = mesh.positions[i0 * 3 + 1], az = mesh.positions[i0 * 3 + 2];
    const bx = mesh.positions[i1 * 3], by = mesh.positions[i1 * 3 + 1], bz = mesh.positions[i1 * 3 + 2];
    const cx = mesh.positions[i2 * 3], cy = mesh.positions[i2 * 3 + 1], cz = mesh.positions[i2 * 3 + 2];

    const fx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
    const fy = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    const fz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const mx = (ax + bx + cx) / 3 - center[0];
    const my = (ay + by + cy) / 3 - center[1];
    const mz = (az + bz + cz) / 3 - center[2];
    assert.ok(
      fx * mx + fy * my + fz * mz > 0,
      `${label}: tri ${t / 3} winds inward relative to center [${center.join(',')}]`
    );
  }
}

test('buildOrganMeshAtlas builds 11 contiguous non-overlapping organs totaling 74 tris (222 indices)', () => {
  const atlas = buildOrganMeshAtlas();
  assertValidMesh(atlas, 'OrganMeshAtlas', 74);
  assert.equal(atlas.ranges.length, 11);

  const expectedCounts = [
    24, // 0 BodyPrism (8 tris)
    24, // 1 EyeGem (8 tris)
    12, // 2 SpikeHorn (4 tris)
    24, // 3 ArmorShield (8 tris)
    12, // 4 FrondBlade (4 tris)
    12, // 5 WingAirfoil (4 tris)
    24, // 6 MouthMandibles (8 tris)
    24, // 7 GripPincers (8 tris)
    24, // 8 OrganSac (8 tris)
    18, // 9 CrestFan (6 tris)
    24, // 10 BioTechOrgan (8 tris)
  ];

  let cursor = 0;
  for (let i = 0; i < 11; ++i) {
    const r = atlas.ranges[i];
    assert.equal(r.indexOffset, cursor, `range[${i}] offset`);
    assert.equal(r.indexCount, expectedCounts[i], `range[${i}] count`);
    cursor += r.indexCount;
  }
  assert.equal(cursor, 222);

  // Outward winding relative to each organ's interior center(s)
  assertOutwardWinding(atlas, [0.5, 0, 0], 'BodyPrism', atlas.ranges[0].indexOffset, 24);
  assertOutwardWinding(atlas, [0, 0, 0], 'EyeGem', atlas.ranges[1].indexOffset, 24);
  assertOutwardWinding(atlas, [0.32, 0, -0.10], 'SpikeHorn', atlas.ranges[2].indexOffset, 12);
  assertOutwardWinding(atlas, [0.5, 0, -0.05], 'ArmorShield', atlas.ranges[3].indexOffset, 24);
  assertOutwardWinding(atlas, [0.52, 0, 0.01], 'FrondBlade', atlas.ranges[4].indexOffset, 12);
  assertOutwardWinding(atlas, [0.50, -0.02, 0.06], 'WingAirfoil', atlas.ranges[5].indexOffset, 12);
  assertOutwardWinding(atlas, [0.32, 0, 0.22], 'MouthUpper', atlas.ranges[6].indexOffset, 12);
  assertOutwardWinding(atlas, [0.31, 0, -0.19], 'MouthLower', atlas.ranges[6].indexOffset + 12, 12);
  assertOutwardWinding(atlas, [0.60, 0.62, 0], 'GripLeft', atlas.ranges[7].indexOffset, 12);
  assertOutwardWinding(atlas, [0.60, -0.62, 0], 'GripRight', atlas.ranges[7].indexOffset + 12, 12);
  assertOutwardWinding(atlas, [0.53, 0, 0], 'OrganSac', atlas.ranges[8].indexOffset, 24);
  assertOutwardWinding(atlas, [0.68, 0, 0.14], 'CrestFan', atlas.ranges[9].indexOffset, 18);
  assertOutwardWinding(atlas, [0.56, 0, 0], 'BioTechOrgan', atlas.ranges[10].indexOffset, 24);

  // UV split encoding for shader-articulated organs (MouthMandibles & GripPincers)
  for (let k = 0; k < 24; ++k) {
    const mIdx = atlas.indices[atlas.ranges[6].indexOffset + k];
    const expectedV = k < 12 ? 0.25 : 0.75;
    assert.equal(atlas.uvs[mIdx * 2 + 1], expectedV, `MouthMandibles uv.y at ${k}`);

    const gIdx = atlas.indices[atlas.ranges[7].indexOffset + k];
    assert.equal(atlas.uvs[gIdx * 2 + 1], expectedV, `GripPincers uv.y at ${k}`);
  }
});

test('all standalone world, flora, microfauna, effect, and object mesh builders produce valid outward geometry', () => {
  const macro = createMacroChevronMesh();
  assertValidMesh(macro, 'MacroChevron', 4);
  assertOutwardWinding(macro, [-0.11, 0.0, 0.06], 'MacroChevron');

  const shadow = createShadowDiscMesh();
  assertValidMesh(shadow, 'ShadowDisc', 2);

  const tree = createTreeMesh();
  assertValidMesh(tree, 'Tree', 11);
  assertOutwardWinding(tree, [0, 0, 0.18], 'TreeTrunk', 0, 9);
  assertOutwardWinding(tree, [0, 0, 0.40], 'TreeLowerCrown', 9, 12);
  assertOutwardWinding(tree, [0, 0, 0.70], 'TreeUpperCrown', 21, 12);

  assertValidMesh(createShrubMesh(), 'Shrub', 8, { doubleSided: true });
  assertValidMesh(createKelpMesh(), 'Kelp', 6, { doubleSided: true });

  const rock = createRockMesh();
  assertValidMesh(rock, 'Rock', 10);
  assertOutwardWinding(rock, [0.04, -0.025, 0.365], 'Rock');

  const micro = createMicroSwarmMesh();
  assertValidMesh(micro, 'MicroSwarm', 8, { doubleSided: true });
  assertOutwardWinding(micro, [0, 0, 0], 'MicroSwarmBody', 0, 18);

  const ring8 = createEffectRingMesh(8);
  assertValidMesh(ring8, 'EffectRing(8)', 48);
  const ring12 = createEffectRingMesh(12);
  assertValidMesh(ring12, 'EffectRing(12)', 72);

  const sphere = createEffectSphereMesh();
  assertValidMesh(sphere, 'EffectSphere', 20);
  assertOutwardWinding(sphere, [0, 0, 0], 'EffectSphere');

  const egg = createEggMesh();
  assertValidMesh(egg, 'Egg', 8);
  assertOutwardWinding(egg, [0, 0, 0.11], 'Egg');

  const carcass = createCarcassMesh();
  assertValidMesh(carcass, 'Carcass', 8);
  assertOutwardWinding(carcass, [0, 0, 0.25], 'Carcass');

  const cache = createFoodCacheMesh();
  assertValidMesh(cache, 'FoodCache', 10);
  assertOutwardWinding(cache, [0.02, 0.01, 0.29], 'FoodCache');
});

test('backwards-compatible single-organ mesh exports match atlas triangle counts', () => {
  assertValidMesh(createTaperedCapsule(), 'createTaperedCapsule', 8);
  const shiftedSphere = createSphere(8, 5, 2.5);
  assertValidMesh(shiftedSphere, 'createSphere', 20);
  assertOutwardWinding(shiftedSphere, [2.5, 0, 0], 'createSphere');

  assertValidMesh(createEyeMesh(), 'createEyeMesh', 8);
  assertValidMesh(createSpikeMesh(), 'createSpikeMesh', 4);
  assertValidMesh(createArmorPlateMesh(), 'createArmorPlateMesh', 8);
  assertValidMesh(createFinFrondMesh(), 'createFinFrondMesh', 4);
  assertValidMesh(createWingMesh(), 'createWingMesh', 4);
  assertValidMesh(createMouthJawMesh(), 'createMouthJawMesh', 8);
  assertValidMesh(createPincerGripMesh(), 'createPincerGripMesh', 8);
  assertValidMesh(createSacBulbMesh(), 'createSacBulbMesh', 8);
  assertValidMesh(createCrestFrillMesh(), 'createCrestFrillMesh', 6);
  assertValidMesh(createNozzleMesh(), 'createNozzleMesh', 8);
  assertValidMesh(createEarFinMesh(), 'createEarFinMesh', 8);
  assertValidMesh(createElectrogenMesh(), 'createElectrogenMesh', 8);
});
