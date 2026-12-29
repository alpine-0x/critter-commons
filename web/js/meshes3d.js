// Zero-dependency Procedural 3D Unit Geometries for Critter Commons WebGL2 Engine.
// All creature/organ unit meshes align along +X [0..1] with Y = width, Z = thickness (Z-up).
// All flora/boulder unit meshes align along +Z [0..1] (base at z = 0, canopy/tip at z = 1).

function computeSmoothNormals(positions, indices) {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;
    const abx = positions[ib] - positions[ia];
    const aby = positions[ib + 1] - positions[ia + 1];
    const abz = positions[ib + 2] - positions[ia + 2];
    const acx = positions[ic] - positions[ia];
    const acy = positions[ic + 1] - positions[ia + 1];
    const acz = positions[ic + 2] - positions[ia + 2];
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    normals[ia] += nx; normals[ia + 1] += ny; normals[ia + 2] += nz;
    normals[ib] += nx; normals[ib + 1] += ny; normals[ib + 2] += nz;
    normals[ic] += nx; normals[ic + 1] += ny; normals[ic + 2] += nz;
  }
  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
    if (l > 1e-8) {
      normals[i] /= l;
      normals[i + 1] /= l;
      normals[i + 2] /= l;
    } else {
      normals[i] = 0;
      normals[i + 1] = 0;
      normals[i + 2] = 1;
    }
  }
  return normals;
}

function weldGridSeamNormals(normals, rings, radialSegs) {
  const stride = radialSegs + 1;
  for (let i = 0; i <= rings; ++i) {
    const a = (i * stride) * 3;
    const b = (i * stride + radialSegs) * 3;
    const nx = normals[a] + normals[b];
    const ny = normals[a + 1] + normals[b + 1];
    const nz = normals[a + 2] + normals[b + 2];
    const l = Math.hypot(nx, ny, nz);
    if (l > 1e-8) {
      normals[a] = normals[b] = nx / l;
      normals[a + 1] = normals[b + 1] = ny / l;
      normals[a + 2] = normals[b + 2] = nz / l;
    }
  }
}

// 1. Organic Tapered Capsule along +X from x=0 (joint) to x=1 (tip), radius 1 in Y/Z.
export function createTaperedCapsule(radialSegs = 12, lengthSegs = 8) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= lengthSegs; ++i) {
    const u = i / lengthSegs;
    // Smooth organic plump-middle tapered silhouette (rounded at both ends, gently narrower toward distal tip)
    const s = Math.sin(u * Math.PI);
    const r = Math.pow(Math.max(0, s), 0.56) * (1.06 - 0.18 * u);
    const x = u;
    for (let j = 0; j <= radialSegs; ++j) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      const cy = Math.cos(phi);
      const cz = Math.sin(phi);
      positions.push(x, cy * r, cz * r);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < lengthSegs; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      if (i > 0) indices.push(a, d, b);
      if (i < lengthSegs - 1) indices.push(b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, lengthSegs, radialSegs);
  // Assign exact outward axial normals at collapsed start/end poles (u=0 -> -X, u=1 -> +X)
  for (let j = 0; j <= radialSegs; ++j) {
    const p0 = j * 3;
    normArr[p0] = -1; normArr[p0 + 1] = 0; normArr[p0 + 2] = 0;
    const p1 = (lengthSegs * stride + j) * 3;
    normArr[p1] = 1; normArr[p1 + 1] = 0; normArr[p1 + 2] = 0;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

// 2. Unit Sphere centered at (centerX, 0, 0) for rounded limb joints & eyes.
export function createSphere(radialSegs = 10, rings = 6, centerX = 0.0) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= rings; ++i) {
    const v = i / rings;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    for (let j = 0; j <= radialSegs; ++j) {
      const u = j / radialSegs;
      const phi = u * Math.PI * 2;
      const nx = cosT;
      const ny = sinT * Math.cos(phi);
      const nz = sinT * Math.sin(phi);
      positions.push(centerX + nx, ny, nz);
      normals.push(nx, ny, nz);
      uvs.push(v, u);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      if (i > 0) indices.push(a, b, d);
      if (i < rings - 1) indices.push(b, c, d);
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

// 3. Glossy Unit Eye Sphere centered at (0, 0, 0) (uv.x near 0.0 = pupil facing forward +X).
export function createEyeMesh() {
  return createSphere(12, 8, 0.0);
}

// 4. Organic Curved Spike / Claw / Mandible along +X [0..1.25].
export function createSpikeMesh(radialSegs = 8, rings = 6) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    const r = Math.pow(1.0 - u, 0.85) * (u === 0 ? 0.55 : 0.92);
    const x = u * 1.25;
    const curveZ = -0.14 * u * u; // Subtle raptorial downward claw curve
    for (let j = 0; j <= radialSegs; ++j) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      positions.push(x, Math.cos(phi) * r, curveZ + Math.sin(phi) * r * 0.85);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, d, b);
      if (i < rings - 1) indices.push(b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, rings, radialSegs);
  // Tip pole (u=1) normal points along tip tangent (+1, 0, -0.22) normalized
  const tl = Math.hypot(1.0, -0.22);
  for (let j = 0; j <= radialSegs; ++j) {
    const p1 = (rings * stride + j) * 3;
    normArr[p1] = 1.0 / tl; normArr[p1 + 1] = 0; normArr[p1 + 2] = -0.22 / tl;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

// 5. Domed Dorsal Armor Carapace Plate along +X [0..1].
export function createArmorPlateMesh() {
  const radialSegs = 8;
  const rings = 5;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    const x = -0.06 + u * 1.12;
    const profile = Math.sin(u * Math.PI);
    const ry = 1.18 * Math.pow(Math.max(0.02, profile), 0.45);
    const rz = 1.22 * Math.pow(Math.max(0.02, profile), 0.50);
    for (let j = 0; j <= radialSegs; ++j) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      const sy = Math.cos(phi) * ry;
      // Slightly flattened underside, ridged dorsal spine on +Z
      const szRaw = Math.sin(phi) * rz;
      const sz = szRaw > 0 ? szRaw * (1.0 + 0.18 * Math.pow(Math.sin(phi), 3)) : szRaw * 0.72;
      positions.push(x, sy, sz);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, rings, radialSegs);
  // Assign exact outward axial normals at collapsed start/end poles (u=0 -> -X, u=1 -> +X)
  for (let j = 0; j <= radialSegs; ++j) {
    const p0 = j * 3;
    normArr[p0] = -1; normArr[p0 + 1] = 0; normArr[p0 + 2] = 0;
    const p1 = (rings * stride + j) * 3;
    normArr[p1] = 1; normArr[p1 + 1] = 0; normArr[p1 + 2] = 0;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

// 6. Organic Fin / Solar Frond Leaf Blade along +X [0..1.15].
export function createFinFrondMesh() {
  const segs = 7;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= segs; ++i) {
    const u = i / segs;
    const x = u * 1.15;
    const width = Math.sin(Math.pow(u, 0.75) * Math.PI) * 1.32;
    const thick = (1.0 - 0.65 * u) * 0.42;
    const archZ = Math.sin(u * Math.PI) * 0.18;
    // 4-vertex diamond cross section: top ridge, left edge, bottom ridge, right edge
    positions.push(
      x, 0, archZ + thick,
      x, width, archZ,
      x, 0, archZ - thick * 0.65,
      x, -width, archZ
    );
    uvs.push(u, 0.0, u, 0.5, u, 1.0, u, 0.5);
  }

  for (let i = 0; i < segs; ++i) {
    const b0 = i * 4;
    const b1 = (i + 1) * 4;
    for (let k = 0; k < 4; ++k) {
      const kn = (k + 1) & 3;
      indices.push(b0 + k, b1 + k, b0 + kn, b1 + k, b1 + kn, b0 + kn);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 7. Ground Contact Shadow Quad in XY plane [-1, 1]^2 at z=0.
export function createShadowDiscMesh() {
  return {
    positions: new Float32Array([
      -1, -1, 0,
       1, -1, 0,
       1,  1, 0,
      -1,  1, 0,
    ]),
    normals: new Float32Array([
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
    ]),
    uvs: new Float32Array([
      -1, -1,
       1, -1,
       1,  1,
      -1,  1,
    ]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
}

// ============================================================================
// Living Flora & Environmental Scatter Unit Meshes (Z-up, base at z=0)
// uv.x encodes height/material role (0..0.3 = trunk/stem, 0.3..1.0 = foliage/tip)
// ============================================================================

function appendCone(positions, uvs, indices, z0, z1, r0, r1, segs, u0, u1) {
  const base = positions.length / 3;
  for (let j = 0; j <= segs; ++j) {
    const phi = (j / segs) * Math.PI * 2;
    const c = Math.cos(phi), s = Math.sin(phi);
    positions.push(c * r0, s * r0, z0);
    uvs.push(u0, j / segs);
    positions.push(c * r1, s * r1, z1);
    uvs.push(u1, j / segs);
  }
  for (let j = 0; j < segs; ++j) {
    const a = base + j * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    indices.push(a, c, b, b, c, d);
  }
}

// 8. Forest Tree (tapered trunk + 3 layered organic foliage crowns)
export function createTreeMesh() {
  const positions = [];
  const uvs = [];
  const indices = [];
  appendCone(positions, uvs, indices, 0.0, 0.36, 0.11, 0.06, 6, 0.0, 0.25);
  appendCone(positions, uvs, indices, 0.26, 0.64, 0.48, 0.14, 7, 0.35, 0.68);
  appendCone(positions, uvs, indices, 0.48, 0.86, 0.38, 0.09, 7, 0.55, 0.85);
  appendCone(positions, uvs, indices, 0.68, 1.00, 0.24, 0.01, 6, 0.75, 1.00);
  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 9. Meadow Shrub / Coastal Reed Tuft (3 angled leaf blades/clusters)
export function createShrubMesh() {
  const positions = [];
  const uvs = [];
  const indices = [];
  const blades = 5;
  for (let b = 0; b < blades; ++b) {
    const ang = (b / blades) * Math.PI * 2 + 0.3;
    const ox = Math.cos(ang) * 0.14;
    const oy = Math.sin(ang) * 0.14;
    const lean = 0.24 + (b % 2) * 0.12;
    const h = 0.72 + (b % 3) * 0.14;
    const base = positions.length / 3;
    const perpX = -Math.sin(ang) * 0.15;
    const perpY = Math.cos(ang) * 0.15;
    positions.push(
      ox - perpX, oy - perpY, 0.0,
      ox + perpX, oy + perpY, 0.0,
      ox + Math.cos(ang) * lean * 0.6 - perpX * 0.7, oy + Math.sin(ang) * lean * 0.6 - perpY * 0.7, h * 0.55,
      ox + Math.cos(ang) * lean * 0.6 + perpX * 0.7, oy + Math.sin(ang) * lean * 0.6 + perpY * 0.7, h * 0.55,
      ox + Math.cos(ang) * lean, oy + Math.sin(ang) * lean, h
    );
    uvs.push(0.2, 0, 0.2, 1, 0.65, 0, 0.65, 1, 1.0, 0.5);
    indices.push(
      base, base + 1, base + 2,
      base + 1, base + 3, base + 2,
      base + 2, base + 3, base + 4
    );
  }
  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 10. Swaying Underwater Kelp Ribbon (vertical segmented undulating fronds)
export function createKelpMesh() {
  const positions = [];
  const uvs = [];
  const indices = [];
  const segs = 6;
  // Two crossed vertical ribbons so kelp reads well from every orbit angle
  for (let strand = 0; strand < 2; ++strand) {
    const ang = strand * (Math.PI * 0.5);
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const base = positions.length / 3;
    for (let i = 0; i <= segs; ++i) {
      const u = i / segs;
      const w = (0.18 + 0.14 * Math.sin(u * Math.PI)) * (1.0 - 0.35 * u);
      const wave = Math.sin(u * Math.PI * 2.0 + strand * 1.4) * 0.09;
      positions.push(
        -ca * w - sa * wave, -sa * w + ca * wave, u,
         ca * w - sa * wave,  sa * w + ca * wave, u
      );
      uvs.push(u, 0, u, 1);
    }
    for (let i = 0; i < segs; ++i) {
      const a = base + i * 2;
      // Single-sided ribbon indices; FLORA_FS flips N via gl_FrontFacing with CULL_FACE disabled
      indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
  }
  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 11. Weathered Angular Boulder / Reef Rock (displaced low-poly spheroid sitting at z=0)
export function createRockMesh() {
  const s = createSphere(7, 5, 0.0);
  const p = s.positions;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    const n = 0.84 + 0.22 * Math.sin(x * 4.3 + y * 3.1) * Math.cos(z * 5.2 - x * 2.4);
    p[i] = x * n;
    p[i + 1] = y * n * 0.92;
    p[i + 2] = (z * 0.68 + 0.42) * n; // Rests embedded cleanly on terrain
  }
  const normArr = computeSmoothNormals(p, s.indices);
  weldGridSeamNormals(normArr, 5, 7);
  // Assign outward polar normals at i=0 (+X) and i=rings (-X)
  const stride = 8;
  for (let j = 0; j <= 7; ++j) {
    const p0 = j * 3;
    normArr[p0] = 1; normArr[p0 + 1] = 0; normArr[p0 + 2] = 0;
    const p1 = (5 * stride + j) * 3;
    normArr[p1] = -1; normArr[p1 + 1] = 0; normArr[p1 + 2] = 0;
  }
  s.normals = normArr;
  return s;
}

// 12. Swept Cambered Airfoil Wing along +X [0..1.18] (leading edge +Y, tapered membrane -Y, cambered +Z).
export function createWingMesh() {
  const segs = 8;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= segs; ++i) {
    const u = i / segs;
    const x = u * 1.18;
    // Swept broad airfoil planform tapering gracefully at wingtip
    const spanEnv = Math.sin(Math.pow(u, 0.65) * Math.PI * 0.96 + 0.06);
    const leadY = (0.35 + 0.58 * spanEnv) * (1.0 - 0.12 * u);
    const trailY = -(0.55 + 0.92 * spanEnv) * (1.0 - 0.30 * u * u);
    const camberZ = (0.24 * spanEnv) * (1.0 - 0.35 * u);
    const sparThick = (0.42 - 0.28 * u);
    // 4-point airfoil cross section: leading spar, dorsal ridge, trailing edge, ventral ridge
    positions.push(
      x, leadY, camberZ * 0.35,
      x, leadY * 0.25, camberZ + sparThick,
      x, trailY, camberZ * 0.10 - 0.05,
      x, leadY * 0.15, camberZ - sparThick * 0.45
    );
    uvs.push(u, 0.0, u, 0.35, u, 1.0, u, 0.65);
  }

  for (let i = 0; i < segs; ++i) {
    const b0 = i * 4;
    const b1 = (i + 1) * 4;
    for (let k = 0; k < 4; ++k) {
      const kn = (k + 1) & 3;
      indices.push(b0 + k, b1 + k, b0 + kn, b1 + k, b1 + kn, b0 + kn);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 13. Lightweight Stylized Micro-Fauna Swarm Unit Mesh (fuselage + flutter wing quads; uv.y > 0.5 = wingtip).
export function createMicroSwarmMesh() {
  const positions = new Float32Array([
    // Central elongated diamond body (0..5)
     0.65,  0.00,  0.00, // 0 nose
    -0.65,  0.00,  0.00, // 1 tail
     0.05,  0.22,  0.16, // 2 top-left
     0.05, -0.22,  0.16, // 3 top-right
     0.05,  0.00, -0.18, // 4 bottom
    // Left wing triangle (5..7)
     0.22,  0.10,  0.06, // 5 root front
    -0.25,  0.10,  0.04, // 6 root back
    -0.06,  1.15,  0.22, // 7 left tip
    // Right wing triangle (8..10)
     0.22, -0.10,  0.06, // 8 root front
    -0.25, -0.10,  0.04, // 9 root back
    -0.06, -1.15,  0.22, // 10 right tip
  ]);
  const uvs = new Float32Array([
    0.0, 0.0,
    1.0, 0.0,
    0.5, 0.1,
    0.5, 0.1,
    0.5, 0.0,
    0.4, 0.2,
    0.7, 0.2,
    0.5, 1.0,
    0.4, 0.2,
    0.7, 0.2,
    0.5, 1.0,
  ]);
  const indices = new Uint16Array([
    0, 2, 3,  0, 4, 2,  0, 3, 4,
    1, 3, 2,  1, 2, 4,  1, 4, 3,
    5, 7, 6,
    8, 9, 10,
  ]);
  return { positions, normals: computeSmoothNormals(positions, indices), uvs, indices };
}

// ============================================================================
// Milestone B Bespoke Procedural Organ Meshes (+X [0..1], Y = width, Z = height)
// ============================================================================

// Helper: append an organic curved mandible/claw tube along +X with custom profile callback
function appendCurvedPart(positions, uvs, indices, rings, radialSegs, uvYTag, sampleFn) {
  const base = positions.length / 3;
  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    const p = sampleFn(u);
    for (let j = 0; j <= radialSegs; ++j) {
      const phi = (j / radialSegs) * Math.PI * 2;
      const cy = Math.cos(phi);
      const cz = Math.sin(phi);
      positions.push(
        p.x,
        p.cy + cy * p.ry,
        p.cz + cz * p.rz
      );
      uvs.push(u, uvYTag);
    }
  }
  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = base + i * stride + j;
      const b = base + (i + 1) * stride + j;
      const c = base + (i + 1) * stride + (j + 1);
      const d = base + i * stride + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }
}

// 14. Split Upper & Lower Mandible Jaw Pair (uv.y = 0.25 upper +Z, uv.y = 0.75 lower -Z).
export function createMouthJawMesh() {
  const positions = [];
  const uvs = [];
  const indices = [];
  const rings = 6;
  const radial = 7;

  // Upper jaw (+Z, curves gently down at tip into fang-beak)
  appendCurvedPart(positions, uvs, indices, rings, radial, 0.25, (u) => {
    const env = Math.sin(Math.pow(u, 0.65) * Math.PI * 0.92 + 0.08);
    return {
      x: u * 1.15,
      cy: 0.0,
      cz: 0.22 + 0.26 * Math.sin(u * Math.PI * 0.75) - 0.14 * u * u,
      ry: (0.98 - 0.58 * u) * Math.max(0.18, env),
      rz: (0.44 - 0.22 * u) * Math.max(0.22, env),
    };
  });

  // Lower jaw (-Z, curves gently up toward upper tip)
  appendCurvedPart(positions, uvs, indices, rings, radial, 0.75, (u) => {
    const env = Math.sin(Math.pow(u, 0.65) * Math.PI * 0.92 + 0.08);
    return {
      x: u * 1.10,
      cy: 0.0,
      cz: -0.22 - 0.22 * Math.sin(u * Math.PI * 0.75) + 0.14 * u * u,
      ry: (0.90 - 0.56 * u) * Math.max(0.18, env),
      rz: (0.38 - 0.18 * u) * Math.max(0.22, env),
    };
  });

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 15. Articulated Twin-Claw Pincer / Suction Grip (uv.y = 0.25 left +Y, uv.y = 0.75 right -Y).
export function createPincerGripMesh() {
  const positions = [];
  const uvs = [];
  const indices = [];
  const rings = 6;
  const radial = 6;

  // Base suction palm cuff (uv.y = 0.50 -> stays anchored at hinge)
  appendCurvedPart(positions, uvs, indices, 3, radial, 0.50, (u) => {
    const env = Math.sin(u * Math.PI * 0.85 + 0.15);
    return {
      x: u * 0.34,
      cy: 0.0,
      cz: 0.0,
      ry: 0.92 * env,
      rz: 0.78 * env,
    };
  });

  // Left claw (+Y, bows outward then hooks inward at tip)
  appendCurvedPart(positions, uvs, indices, rings, radial, 0.25, (u) => {
    const bow = Math.sin(u * Math.PI) * 0.58;
    const taper = Math.pow(1.0 - u * 0.88, 0.70);
    return {
      x: 0.16 + u * 1.04,
      cy: 0.34 + bow - 0.32 * u * u,
      cz: 0.0,
      ry: 0.36 * taper,
      rz: 0.42 * taper,
    };
  });

  // Right claw (-Y, mirror hook)
  appendCurvedPart(positions, uvs, indices, rings, radial, 0.75, (u) => {
    const bow = Math.sin(u * Math.PI) * 0.58;
    const taper = Math.pow(1.0 - u * 0.88, 0.70);
    return {
      x: 0.16 + u * 1.04,
      cy: -(0.34 + bow - 0.32 * u * u),
      cz: 0.0,
      ry: 0.36 * taper,
      rz: 0.42 * taper,
    };
  });

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 16. Translucent Pulsing Organ Sac Bulb (Venom, SporeSac, PheromoneGland, VocalSac).
export function createSacBulbMesh(radialSegs = 10, rings = 8) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    // Pinched stem at u=0, plump inflated globe centered around u=0.58, rounded tip at u=1
    const bulb = Math.sin(u * Math.PI);
    const swell = 0.62 + 0.68 * Math.exp(-Math.pow((u - 0.58) / 0.28, 2.0));
    const r = Math.pow(Math.max(0, bulb), 0.52) * swell;
    const x = u * 1.06;
    for (let j = 0; j <= radialSegs; ++j) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      positions.push(x, Math.cos(phi) * r, Math.sin(phi) * r);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      if (i > 0) indices.push(a, d, b);
      if (i < rings - 1) indices.push(b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, rings, radialSegs);
  // Assign exact outward axial normals at collapsed start/end poles (u=0 -> -X, u=1 -> +X)
  for (let j = 0; j <= radialSegs; ++j) {
    const p0 = j * 3;
    normArr[p0] = -1; normArr[p0 + 1] = 0; normArr[p0 + 2] = 0;
    const p1 = (rings * stride + j) * 3;
    normArr[p1] = 1; normArr[p1 + 1] = 0; normArr[p1 + 2] = 0;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

// 17. Fanned Ornamental Display Crest Frill (scalloped radial membrane rays; unfolds via display actuator).
export function createCrestFrillMesh() {
  const rays = 8;
  const steps = 4;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let s = 0; s <= steps; ++s) {
    const u = s / steps;
    for (let r = 0; r <= rays; ++r) {
      const v = r / rays; // 0..1 across fan width
      const fanAng = (v - 0.5) * 1.85; // Fan spread in XY/XZ
      const scallop = 1.0 + 0.12 * Math.sin(v * Math.PI * rays);
      const dist = (0.12 + 1.08 * u) * scallop;
      const x = Math.cos(fanAng * 0.65) * dist;
      const y = Math.sin(fanAng) * dist * (0.28 + 1.05 * u);
      const z = Math.sin(u * Math.PI * 0.85) * 0.35 + Math.cos(fanAng) * 0.18 * u;
      positions.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const stride = rays + 1;
  for (let s = 0; s < steps; ++s) {
    for (let r = 0; r < rays; ++r) {
      const a = s * stride + r;
      const b = (s + 1) * stride + r;
      const c = (s + 1) * stride + (r + 1);
      const d = s * stride + (r + 1);
      indices.push(a, d, b, b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 18. BioLauncher Tapered Siphon / Armored Bio-Nozzle along +X [0..1.14].
export function createNozzleMesh(radialSegs = 10) {
  const profile = [
    { x: 0.00, r: 0.65 },
    { x: 0.18, r: 1.05 }, // Muscular collar swell
    { x: 0.38, r: 0.88 },
    { x: 0.72, r: 0.64 }, // Tapered barrel
    { x: 0.96, r: 0.56 },
    { x: 1.10, r: 0.78 }, // Flared muzzle lip
    { x: 1.14, r: 0.44 }, // Inner bore rim
  ];
  const positions = [];
  const uvs = [];
  const indices = [];
  const rings = profile.length - 1;

  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    const pr = profile[i];
    for (let j = 0; j <= radialSegs; ++j) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      positions.push(pr.x, Math.cos(phi) * pr.r, Math.sin(phi) * pr.r);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, rings, radialSegs);
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

// 19. Directional Acoustic Pinna / Lateral-Line Ear Fin along +X [0..1.08].
export function createEarFinMesh() {
  const rings = 6;
  const cols = 6;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    const x = u * 1.08;
    const width = Math.sin(Math.pow(u, 0.72) * Math.PI) * 1.18;
    for (let j = 0; j <= cols; ++j) {
      const v = j / cols;
      const s = (v - 0.5) * 2.0; // [-1, 1]
      // Cupped dish profile concave toward forward/outward
      const y = s * width;
      const cup = (1.0 - s * s) * (0.48 * Math.sin(u * Math.PI));
      const z = -cup + 0.14 * u;
      positions.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const stride = cols + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < cols; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      if (i > 0) indices.push(a, d, b);
      if (i < rings - 1) indices.push(b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  return { positions: posArr, normals: computeSmoothNormals(posArr, idxArr), uvs: new Float32Array(uvs), indices: idxArr };
}

// 20. Ridged Bio-Electric Electrogen Capacitor Plate along +X [0..1.06].
export function createElectrogenMesh() {
  const radialSegs = 8;
  const rings = 9;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= rings; ++i) {
    const u = i / rings;
    const x = u * 1.06;
    const env = Math.sin(Math.max(0.02, u) * Math.PI);
    // Alternating ridged electrocyte capacitor fins along length
    const rib = 1.0 + 0.34 * Math.pow(0.5 + 0.5 * Math.sin(u * Math.PI * 7.0), 2.0);
    const ry = Math.pow(env, 0.45) * 0.96 * rib;
    const rz = Math.pow(env, 0.50) * 1.04 * rib;
    for (let j = 0; j <= radialSegs; ++j) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      positions.push(x, Math.cos(phi) * ry, Math.sin(phi) * rz);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings; ++i) {
    for (let j = 0; j < radialSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, rings, radialSegs);
  // Assign exact outward axial normal at collapsed distal tip (u=1 -> +X)
  for (let j = 0; j <= radialSegs; ++j) {
    const p1 = (rings * stride + j) * 3;
    normArr[p1] = 1; normArr[p1 + 1] = 0; normArr[p1 + 2] = 0;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

// 21. 3D Horizontal Wave Ring Mesh (radius 1 in XY, tube radius 0.08) for AcousticRing & ElectricPulse waves.
export function createEffectRingMesh(majorSegs = 24, minorSegs = 6) {
  const positions = [];
  const uvs = [];
  const indices = [];
  const R = 1.0;
  const r = 0.065;

  for (let i = 0; i <= majorSegs; ++i) {
    const u = i / majorSegs;
    const theta = u * Math.PI * 2;
    const ct = Math.cos(theta), st = Math.sin(theta);
    for (let j = 0; j <= minorSegs; ++j) {
      const v = j / minorSegs;
      const phi = v * Math.PI * 2;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const rad = R + r * cp;
      positions.push(ct * rad, st * rad, sp * r);
      uvs.push(u, v);
    }
  }

  const stride = minorSegs + 1;
  for (let i = 0; i < majorSegs; ++i) {
    for (let j = 0; j < minorSegs; ++j) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, b, d, b, c, d);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, majorSegs, minorSegs);
  // Weld major seam (i=0 and i=majorSegs)
  for (let j = 0; j <= minorSegs; ++j) {
    const a = j * 3;
    const b = (majorSegs * stride + j) * 3;
    const nx = normArr[a] + normArr[b];
    const ny = normArr[a + 1] + normArr[b + 1];
    const nz = normArr[a + 2] + normArr[b + 2];
    const l = Math.hypot(nx, ny, nz);
    if (l > 1e-8) {
      normArr[a] = normArr[b] = nx / l;
      normArr[a + 1] = normArr[b + 1] = ny / l;
      normArr[a + 2] = normArr[b + 2] = nz / l;
    }
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}


// ============================================================================
// Milestone C Interactive World Object Meshes (Egg, Carcass, FoodCache)
// ============================================================================

/**
 * Smooth asymmetrical ovoid Egg mesh (unit radius ~1, slightly tapered toward +Z top).
 */
export function createEggMesh(lonSegs = 12, latSegs = 8) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= latSegs; ++i) {
    const v = i / latSegs;
    const phi = v * Math.PI; // 0 = top (+Z), pi = bottom (-Z)
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    // Taper gently toward the top pole for an organic avian/reptilian egg profile
    const taper = 1.0 - 0.22 * cosP;
    const r = sinP * taper * 0.86;
    const z = cosP * 1.18;
    for (let j = 0; j <= lonSegs; ++j) {
      const u = j / lonSegs;
      const th = u * Math.PI * 2.0;
      positions.push(Math.cos(th) * r, Math.sin(th) * r, z);
      uvs.push(u, v);
    }
  }

  const stride = lonSegs + 1;
  for (let i = 0; i < latSegs; ++i) {
    for (let j = 0; j < lonSegs; ++j) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      if (i > 0) indices.push(a, b, d);
      if (i < latSegs - 1) indices.push(b, c, d);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, latSegs, lonSegs);
  for (let j = 0; j <= lonSegs; ++j) {
    const pTop = j * 3;
    normArr[pTop] = 0; normArr[pTop + 1] = 0; normArr[pTop + 2] = 1;
    const pBot = (latSegs * stride + j) * 3;
    normArr[pBot] = 0; normArr[pBot + 1] = 0; normArr[pBot + 2] = -1;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

/**
 * Organic slumped Carcass mesh (elongated ribbed dome resting flat on terrain/seabed).
 */
export function createCarcassMesh(lonSegs = 12, latSegs = 7) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= latSegs; ++i) {
    const v = i / latSegs;
    const phi = v * Math.PI;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    for (let j = 0; j <= lonSegs; ++j) {
      const u = j / lonSegs;
      const th = u * Math.PI * 2.0;
      const rib = 1.0 + 0.11 * Math.sin(th * 4.0) * sinP;
      const x = Math.cos(th) * sinP * 1.28 * rib;
      const y = Math.sin(th) * sinP * 0.88 * rib;
      const z = (cosP >= 0.0 ? cosP * 0.68 : cosP * 0.30);
      positions.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const stride = lonSegs + 1;
  for (let i = 0; i < latSegs; ++i) {
    for (let j = 0; j < lonSegs; ++j) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      if (i > 0) indices.push(a, b, d);
      if (i < latSegs - 1) indices.push(b, c, d);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, latSegs, lonSegs);
  for (let j = 0; j <= lonSegs; ++j) {
    const pTop = j * 3;
    normArr[pTop] = 0; normArr[pTop + 1] = 0; normArr[pTop + 2] = 1;
    const pBot = (latSegs * stride + j) * 3;
    normArr[pBot] = 0; normArr[pBot + 1] = 0; normArr[pBot + 2] = -1;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}

/**
 * Clustered Nest / FoodCache mound mesh (bumpy organic cache pile).
 */
export function createFoodCacheMesh(lonSegs = 10, latSegs = 6) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= latSegs; ++i) {
    const v = i / latSegs;
    const phi = v * Math.PI;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    for (let j = 0; j <= lonSegs; ++j) {
      const u = j / lonSegs;
      const th = u * Math.PI * 2.0;
      const clump = 1.0 + 0.18 * Math.cos(th * 3.0 + phi * 2.0) * sinP;
      const x = Math.cos(th) * sinP * 1.12 * clump;
      const y = Math.sin(th) * sinP * 1.12 * clump;
      const z = (cosP >= 0.0 ? cosP * 0.72 : cosP * 0.25) * clump;
      positions.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const stride = lonSegs + 1;
  for (let i = 0; i < latSegs; ++i) {
    for (let j = 0; j < lonSegs; ++j) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      if (i > 0) indices.push(a, b, d);
      if (i < latSegs - 1) indices.push(b, c, d);
    }
  }

  const posArr = new Float32Array(positions);
  const idxArr = new Uint16Array(indices);
  const normArr = computeSmoothNormals(posArr, idxArr);
  weldGridSeamNormals(normArr, latSegs, lonSegs);
  for (let j = 0; j <= lonSegs; ++j) {
    const pTop = j * 3;
    normArr[pTop] = 0; normArr[pTop + 1] = 0; normArr[pTop + 2] = 1;
    const pBot = (latSegs * stride + j) * 3;
    normArr[pBot] = 0; normArr[pBot + 1] = 0; normArr[pBot + 2] = -1;
  }
  return { positions: posArr, normals: normArr, uvs: new Float32Array(uvs), indices: idxArr };
}
