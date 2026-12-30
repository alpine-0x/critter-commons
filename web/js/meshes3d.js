// Zero-dependency Faceted Pixel-3D Unit Geometries & Organ Atlas for Critter Commons WebGL2 Engine.
// All creature/organ unit meshes align along +X [0..1] with Y = width, Z = thickness (Z-up).
// All flora/boulder/world-object unit meshes align along +Z (base at z = 0, canopy/tip at z = 1).

function createFlatMeshBuilder() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  let vertCount = 0;

  const pushTri = (a, b, c, uva = [0, 0], uvb = [1, 0], uvc = [0.5, 1]) => {
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-8) {
      nx /= len;
      ny /= len;
      nz /= len;
    } else {
      nx = 0;
      ny = 0;
      nz = 1;
    }
    positions.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    normals.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
    uvs.push(uva[0], uva[1], uvb[0], uvb[1], uvc[0], uvc[1]);
    indices.push(vertCount, vertCount + 1, vertCount + 2);
    vertCount += 3;
  };

  // Helper: push an outward-facing triangle relative to interior reference center `center`
  const pushOutwardTri = (a, b, c, center, uva, uvb, uvc) => {
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const mx = (a[0] + b[0] + c[0]) / 3 - center[0];
    const my = (a[1] + b[1] + c[1]) / 3 - center[1];
    const mz = (a[2] + b[2] + c[2]) / 3 - center[2];
    if (nx * mx + ny * my + nz * mz >= 0) {
      pushTri(a, b, c, uva, uvb, uvc);
    } else {
      pushTri(a, c, b, uva, uvc, uvb);
    }
  };

  const pushBipyramid = (basePt, tipPt, ringPts, uvU0 = 0, uvU1 = 1, uvMid = 0.45, uvYVal = null) => {
    const n = ringPts.length;
    const midX = (basePt[0] + tipPt[0]) * 0.5;
    const midY = (basePt[1] + tipPt[1]) * 0.5;
    const midZ = (basePt[2] + tipPt[2]) * 0.5;
    const center = [midX, midY, midZ];
    for (let i = 0; i < n; ++i) {
      const j = (i + 1) % n;
      const v0 = uvYVal !== null ? uvYVal : i / n;
      const v1 = uvYVal !== null ? uvYVal : (i + 1) / n;
      const vm = uvYVal !== null ? uvYVal : (i + 0.5) / n;
      pushOutwardTri(basePt, ringPts[j], ringPts[i], center, [uvU0, vm], [uvMid, v1], [uvMid, v0]);
      pushOutwardTri(ringPts[i], ringPts[j], tipPt, center, [uvMid, v0], [uvMid, v1], [uvU1, vm]);
    }
  };

  const build = () => ({
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  });

  return {
    pushTri,
    pushOutwardTri,
    pushBipyramid,
    get indexCount() {
      return indices.length;
    },
    build,
  };
}

// ============================================================================
// Unified 11-Organ Faceted Pixel-3D Organ Atlas (74 tris total, 0 joint spheres)
//   0: BodyPrism      (8 tris)
//   1: EyeGem         (8 tris)
//   2: SpikeHorn      (4 tris)
//   3: ArmorShield    (8 tris)
//   4: FrondBlade     (4 tris)
//   5: WingAirfoil    (4 tris)
//   6: MouthMandibles (8 tris, uv.y=0.25 upper +Z, uv.y=0.75 lower -Z)
//   7: GripPincers    (8 tris, uv.y=0.25 left +Y, uv.y=0.75 right -Y)
//   8: OrganSac       (8 tris)
//   9: CrestFan       (6 tris)
//  10: BioTechOrgan   (8 tris)
// ============================================================================

function appendBodyPrism(b) {
  // 4-sided stretched diamond prism along +X [0..1], slight dorsal-ventral prominence
  const base = [0.0, 0.0, 0.0];
  const tip = [1.0, 0.0, 0.0];
  const ring = [
    [0.42, 0.96, 0.0],
    [0.42, 0.0, 0.98],
    [0.42, -0.96, 0.0],
    [0.42, 0.0, -0.88],
  ];
  b.pushBipyramid(base, tip, ring, 0.0, 1.0, 0.42);
}

function appendEyeGem(b) {
  // 8-tri crystal octahedron centered at (0,0,0); uv.x=0 at forward +X pupil
  const fwd = [1.0, 0.0, 0.0];
  const back = [-1.0, 0.0, 0.0];
  const ring = [
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
  ];
  b.pushBipyramid(fwd, back, ring, 0.0, 1.0, 0.45);
}

function appendSpikeHorn(b) {
  // 4-tri curved tetrahedral claw/horn along +X [0..1.25]
  const p0 = [0.0, 0.0, 0.62];
  const p1 = [0.0, 0.68, -0.45];
  const p2 = [0.0, -0.68, -0.45];
  const tip = [1.25, 0.0, -0.14];
  const center = [0.32, 0.0, -0.10];
  b.pushOutwardTri(p0, p2, p1, center, [0.0, 0.5], [0.0, 1.0], [0.0, 0.0]);
  b.pushOutwardTri(p0, p1, tip, center, [0.0, 0.2], [0.0, 0.5], [1.0, 0.35]);
  b.pushOutwardTri(p1, p2, tip, center, [0.0, 0.5], [0.0, 0.8], [1.0, 0.65]);
  b.pushOutwardTri(p2, p0, tip, center, [0.0, 0.8], [0.0, 0.2], [1.0, 0.5]);
}

function appendArmorShield(b) {
  // 8-tri ridged carapace plate along +X [-0.05..1.05]
  const back = [-0.05, 0.0, -0.05];
  const front = [1.05, 0.0, -0.05];
  const ring = [
    [0.48, 1.18, 0.02],
    [0.48, 0.0, 1.24],
    [0.48, -1.18, 0.02],
    [0.48, 0.0, -0.68],
  ];
  b.pushBipyramid(back, front, ring, 0.0, 1.0, 0.50);
}

function appendFrondBlade(b) {
  // 4-tri cambered diamond leaf/fin blade along +X [0..1.15]
  const base = [0.0, 0.0, 0.06];
  const tip = [1.15, 0.0, 0.10];
  const left = [0.46, 1.26, -0.06];
  const right = [0.46, -1.26, -0.06];
  const center = [0.52, 0.0, 0.01];
  b.pushOutwardTri(base, left, tip, center, [0.0, 0.5], [0.45, 0.0], [1.0, 0.5]);
  b.pushOutwardTri(base, tip, right, center, [0.0, 0.5], [1.0, 0.5], [0.45, 1.0]);
  b.pushOutwardTri(base, right, left, center, [0.0, 0.5], [0.45, 1.0], [0.45, 0.0]);
  b.pushOutwardTri(tip, left, right, center, [1.0, 0.5], [0.45, 0.0], [0.45, 1.0]);
}

function appendWingAirfoil(b) {
  // 4-tri swept cambered airfoil delta along +X [0..1.18]
  const root = [0.0, 0.22, 0.05];
  const lead = [0.54, 0.88, 0.24];
  const tip = [1.18, 0.16, 0.08];
  const trail = [0.34, -1.36, -0.08];
  const center = [0.50, -0.02, 0.06];
  b.pushOutwardTri(root, lead, tip, center, [0.0, 0.15], [0.46, 0.0], [1.0, 0.2]);
  b.pushOutwardTri(root, tip, trail, center, [0.0, 0.15], [1.0, 0.2], [0.30, 1.0]);
  b.pushOutwardTri(root, trail, lead, center, [0.0, 0.15], [0.30, 1.0], [0.46, 0.0]);
  b.pushOutwardTri(lead, trail, tip, center, [0.46, 0.0], [0.30, 1.0], [1.0, 0.2]);
}

function appendMouthMandibles(b) {
  // 8-tri split upper (+Z, uv.y=0.25) and lower (-Z, uv.y=0.75) jaws hinged at x=0.05
  // Upper jaw (4 tris)
  const u0 = [0.05, 0.0, 0.42];
  const u1 = [0.05, 0.84, 0.12];
  const u2 = [0.05, -0.84, 0.12];
  const uTip = [1.15, 0.0, 0.20];
  const uCenter = [0.32, 0.0, 0.22];
  b.pushOutwardTri(u0, u2, u1, uCenter, [0.0, 0.25], [0.0, 0.25], [0.0, 0.25]);
  b.pushOutwardTri(u0, u1, uTip, uCenter, [0.0, 0.25], [0.1, 0.25], [1.0, 0.25]);
  b.pushOutwardTri(u1, u2, uTip, uCenter, [0.1, 0.25], [0.1, 0.25], [1.0, 0.25]);
  b.pushOutwardTri(u2, u0, uTip, uCenter, [0.1, 0.25], [0.0, 0.25], [1.0, 0.25]);

  // Lower jaw (4 tris)
  const l0 = [0.05, 0.0, -0.40];
  const l1 = [0.05, 0.78, -0.10];
  const l2 = [0.05, -0.78, -0.10];
  const lTip = [1.10, 0.0, -0.16];
  const lCenter = [0.31, 0.0, -0.19];
  b.pushOutwardTri(l0, l1, l2, lCenter, [0.0, 0.75], [0.0, 0.75], [0.0, 0.75]);
  b.pushOutwardTri(l0, l2, lTip, lCenter, [0.0, 0.75], [0.1, 0.75], [1.0, 0.75]);
  b.pushOutwardTri(l2, l1, lTip, lCenter, [0.1, 0.75], [0.1, 0.75], [1.0, 0.75]);
  b.pushOutwardTri(l1, l0, lTip, lCenter, [0.1, 0.75], [0.0, 0.75], [1.0, 0.75]);
}

function appendGripPincers(b) {
  // 8-tri twin claw pincers: left (+Y, uv.y=0.25) and right (-Y, uv.y=0.75), hinged at x=0.16
  // Left claw (4 tris)
  const lb = [0.12, 0.34, 0.0];
  const lm0 = [0.58, 0.92, 0.28];
  const lm1 = [0.58, 0.92, -0.28];
  const lTip = [1.14, 0.26, 0.0];
  const lCenter = [0.60, 0.62, 0.0];
  b.pushOutwardTri(lb, lm0, lm1, lCenter, [0.0, 0.25], [0.45, 0.25], [0.45, 0.25]);
  b.pushOutwardTri(lb, lTip, lm0, lCenter, [0.0, 0.25], [1.0, 0.25], [0.45, 0.25]);
  b.pushOutwardTri(lb, lm1, lTip, lCenter, [0.0, 0.25], [0.45, 0.25], [1.0, 0.25]);
  b.pushOutwardTri(lm0, lTip, lm1, lCenter, [0.45, 0.25], [1.0, 0.25], [0.45, 0.25]);

  // Right claw (4 tris)
  const rb = [0.12, -0.34, 0.0];
  const rm0 = [0.58, -0.92, 0.28];
  const rm1 = [0.58, -0.92, -0.28];
  const rTip = [1.14, -0.26, 0.0];
  const rCenter = [0.60, -0.62, 0.0];
  b.pushOutwardTri(rb, rm1, rm0, rCenter, [0.0, 0.75], [0.45, 0.75], [0.45, 0.75]);
  b.pushOutwardTri(rb, rm0, rTip, rCenter, [0.0, 0.75], [0.45, 0.75], [1.0, 0.75]);
  b.pushOutwardTri(rb, rTip, rm1, rCenter, [0.0, 0.75], [1.0, 0.75], [0.45, 0.75]);
  b.pushOutwardTri(rm0, rm1, rTip, rCenter, [0.45, 0.75], [0.45, 0.75], [1.0, 0.75]);
}

function appendOrganSac(b) {
  // 8-tri plump distal-swelled octahedron bulb along +X [0..1.06]
  const base = [0.0, 0.0, 0.0];
  const tip = [1.06, 0.0, 0.0];
  const ring = [
    [0.58, 1.08, 0.0],
    [0.58, 0.0, 1.08],
    [0.58, -1.08, 0.0],
    [0.58, 0.0, -1.08],
  ];
  b.pushBipyramid(base, tip, ring, 0.0, 1.0, 0.56);
}

function appendCrestFan(b) {
  // 6-tri scalloped radial display fan along +X [0..1.14]
  const base = [0.0, 0.0, -0.04];
  const keel = [0.42, 0.0, -0.18];
  const r0 = [0.76, 1.08, 0.22];
  const r1 = [1.14, 0.38, 0.38];
  const r2 = [1.14, -0.38, 0.38];
  const r3 = [0.76, -1.08, 0.22];
  const center = [0.68, 0.0, 0.14];
  // 3 upper fan wedges
  b.pushOutwardTri(base, r0, r1, center, [0.0, 0.5], [0.7, 0.05], [1.0, 0.35]);
  b.pushOutwardTri(base, r1, r2, center, [0.0, 0.5], [1.0, 0.35], [1.0, 0.65]);
  b.pushOutwardTri(base, r2, r3, center, [0.0, 0.5], [1.0, 0.65], [0.7, 0.95]);
  // 3 lower keel closure facets
  b.pushOutwardTri(base, keel, r0, center, [0.0, 0.5], [0.4, 0.5], [0.7, 0.05]);
  b.pushOutwardTri(keel, r1, r0, center, [0.4, 0.5], [1.0, 0.35], [0.7, 0.05]);
  b.pushOutwardTri(keel, r3, r2, center, [0.4, 0.5], [0.7, 0.95], [1.0, 0.65]);
}

function appendBioTechOrgan(b) {
  // 8-tri faceted siphon/nozzle/capacitor/ear prism along +X [0..1.12]
  const base = [0.0, 0.0, 0.0];
  const tip = [1.12, 0.0, 0.0];
  const ring = [
    [0.36, 1.02, 0.0],
    [0.36, 0.0, 1.02],
    [0.36, -1.02, 0.0],
    [0.36, 0.0, -0.96],
  ];
  b.pushBipyramid(base, tip, ring, 0.0, 1.0, 0.36);
}

export function buildOrganMeshAtlas() {
  const b = createFlatMeshBuilder();
  const builders = [
    appendBodyPrism,      // 0
    appendEyeGem,         // 1
    appendSpikeHorn,      // 2
    appendArmorShield,    // 3
    appendFrondBlade,     // 4
    appendWingAirfoil,    // 5
    appendMouthMandibles, // 6
    appendGripPincers,    // 7
    appendOrganSac,       // 8
    appendCrestFan,       // 9
    appendBioTechOrgan,   // 10
  ];
  const ranges = [];
  for (let i = 0; i < builders.length; ++i) {
    const indexOffset = b.indexCount;
    builders[i](b);
    ranges.push({
      indexOffset,
      indexCount: b.indexCount - indexOffset,
    });
  }
  const mesh = b.build();
  return {
    positions: mesh.positions,
    normals: mesh.normals,
    uvs: mesh.uvs,
    indices: mesh.indices,
    ranges,
  };
}

// ============================================================================
// Macro Organism Pixel-Chevron (4-triangle 3D directional isometric dart)
// ============================================================================

export function createMacroChevronMesh() {
  const b = createFlatMeshBuilder();
  const nose = [0.78, 0.0, 0.0];
  const left = [-0.52, 0.56, -0.06];
  const right = [-0.52, -0.56, -0.06];
  const dorsal = [-0.18, 0.0, 0.36];
  const center = [-0.11, 0.0, 0.06];

  b.pushOutwardTri(nose, left, dorsal, center, [1, 0.5], [0, 0], [0.4, 0.5]);
  b.pushOutwardTri(nose, dorsal, right, center, [1, 0.5], [0.4, 0.5], [0, 1]);
  b.pushOutwardTri(left, right, dorsal, center, [0, 0], [0, 1], [0.4, 0.5]);
  b.pushOutwardTri(nose, right, left, center, [1, 0.5], [0, 1], [0, 0]);
  return b.build();
}

// ============================================================================
// Ground Contact Shadow Quad in XY plane [-1, 1]^2 at z=0
// ============================================================================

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
// Faceted Pixel-3D Living Flora & Environmental Scatter Unit Meshes
// uv.x encodes height/material role (0..0.3 = trunk/stem, 0.3..1.0 = foliage/tip)
// ============================================================================

// Stepped diorama conifer/canopy tree: 3-tri trunk + 4-tri lower tier + 4-tri upper tier = 11 tris (<= 14t)
export function createTreeMesh() {
  const b = createFlatMeshBuilder();

  // 3-sided tapered trunk (3 tris)
  const trBase = [];
  const trTop = [];
  for (let i = 0; i < 3; ++i) {
    const a = (i / 3) * Math.PI * 2;
    trBase.push([Math.cos(a) * 0.11, Math.sin(a) * 0.11, 0.0]);
    trTop.push([Math.cos(a) * 0.05, Math.sin(a) * 0.05, 0.36]);
  }
  const trCenter = [0, 0, 0.18];
  for (let i = 0; i < 3; ++i) {
    const j = (i + 1) % 3;
    b.pushOutwardTri(trBase[i], trBase[j], trTop[i], trCenter, [0.05, 0], [0.05, 1], [0.24, 0.5]);
  }

  // Lower pyramid foliage crown (4 tris)
  const lPeak = [0, 0, 0.72];
  const lRing = [
    [0.48, 0.0, 0.28],
    [0.0, 0.48, 0.28],
    [-0.48, 0.0, 0.28],
    [0.0, -0.48, 0.28],
  ];
  const lCenter = [0, 0, 0.40];
  for (let i = 0; i < 4; ++i) {
    const j = (i + 1) % 4;
    b.pushOutwardTri(lRing[i], lRing[j], lPeak, lCenter, [0.38, 0], [0.38, 1], [0.74, 0.5]);
  }

  // Upper pyramid foliage crown (4 tris, rotated 45 deg for tiered silhouette)
  const uPeak = [0, 0, 1.0];
  const uRing = [
    [0.24, 0.24, 0.56],
    [-0.24, 0.24, 0.56],
    [-0.24, -0.24, 0.56],
    [0.24, -0.24, 0.56],
  ];
  const uCenter = [0, 0, 0.70];
  for (let i = 0; i < 4; ++i) {
    const j = (i + 1) % 4;
    b.pushOutwardTri(uRing[i], uRing[j], uPeak, uCenter, [0.62, 0], [0.62, 1], [1.0, 0.5]);
  }

  return b.build();
}

// Faceted Meadow Shrub / Reed Tuft: 4 angled 2-tri diamond blades = 8 tris (<= 8t)
export function createShrubMesh() {
  const b = createFlatMeshBuilder();
  const blades = 4;
  for (let i = 0; i < blades; ++i) {
    const ang = (i / blades) * Math.PI * 2 + 0.35;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const px = -sa * 0.20, py = ca * 0.20;
    const lean = 0.28 + (i & 1) * 0.12;
    const h = 0.76 + (i % 2) * 0.16;
    const base = [ca * 0.08, sa * 0.08, 0.0];
    const left = [ca * 0.18 + px, sa * 0.18 + py, h * 0.45];
    const right = [ca * 0.18 - px, sa * 0.18 - py, h * 0.45];
    const tip = [ca * (0.12 + lean), sa * (0.12 + lean), h];
    b.pushTri(base, right, tip, [0.18, 0.5], [0.55, 1.0], [1.0, 0.5]);
    b.pushTri(base, tip, left, [0.18, 0.5], [1.0, 0.5], [0.55, 0.0]);
  }
  return b.build();
}

// Faceted Underwater Kelp Ribbon: 2 crossed 3-tri zigzag blades = 6 tris (<= 6t)
export function createKelpMesh() {
  const b = createFlatMeshBuilder();
  for (let s = 0; s < 2; ++s) {
    const ang = s * Math.PI * 0.5 + 0.2;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const w0 = 0.20, w1 = 0.16;
    const bL = [-ca * w0, -sa * w0, 0.0];
    const bR = [ca * w0, sa * w0, 0.0];
    const mL = [-ca * w1 - sa * 0.08, -sa * w1 + ca * 0.08, 0.48];
    const mR = [ca * w1 - sa * 0.08, sa * w1 + ca * 0.08, 0.48];
    const tip = [sa * 0.09, -ca * 0.09, 1.0];
    b.pushTri(bL, bR, mL, [0.0, 0], [0.0, 1], [0.5, 0]);
    b.pushTri(bR, mR, mL, [0.0, 1], [0.5, 1], [0.5, 0]);
    b.pushTri(mL, mR, tip, [0.5, 0], [0.5, 1], [1.0, 0.5]);
  }
  return b.build();
}

// Angular Faceted Boulder / Reef Rock: 5-sided asymmetric bipyramid = 10 tris (<= 10t)
export function createRockMesh() {
  const b = createFlatMeshBuilder();
  const top = [0.08, -0.05, 0.88];
  const bot = [0.0, 0.0, -0.15];
  const ring = [
    [0.92, 0.15, 0.26],
    [0.24, 0.88, 0.34],
    [-0.84, 0.52, 0.22],
    [-0.78, -0.64, 0.28],
    [0.32, -0.82, 0.24],
  ];
  b.pushBipyramid(bot, top, ring, 0.0, 1.0, 0.45);
  return b.build();
}

// ============================================================================
// Faceted Micro-Fauna, Effects & World Objects
// ============================================================================

export function createMicroSwarmMesh() {
  const b = createFlatMeshBuilder();
  const nose = [0.65, 0.0, 0.0];
  const tail = [-0.65, 0.0, 0.0];
  const ring = [
    [0.05, 0.24, 0.14],
    [0.05, 0.0, 0.22],
    [0.05, -0.24, 0.14],
    [0.05, 0.0, -0.18],
  ];
  // 4-sided diamond body (only 6 tris using 3-sided or full 8 tris -> 8 body + 2 wing = 10 tris)
  const triRing = [
    [0.05, 0.24, 0.14],
    [0.05, -0.24, 0.14],
    [0.05, 0.0, -0.18],
  ];
  b.pushBipyramid(tail, nose, triRing, 1.0, 0.0, 0.5, 0.05);
  // Left & right wing triangles (uv.y = 1.0 at wingtip for shader flutter)
  b.pushTri([0.22, 0.10, 0.06], [-0.06, 1.15, 0.22], [-0.25, 0.10, 0.04], [0.4, 0.2], [0.5, 1.0], [0.7, 0.2]);
  b.pushTri([0.22, -0.10, 0.06], [-0.25, -0.10, 0.04], [-0.06, -1.15, 0.22], [0.4, 0.2], [0.7, 0.2], [0.5, 1.0]);
  return b.build();
}

export function createEffectRingMesh(majorSegs = 8) {
  const b = createFlatMeshBuilder();
  const R = 1.0;
  const r = 0.08;
  const minor = 3;
  const rings = [];
  for (let i = 0; i < majorSegs; ++i) {
    const theta = (i / majorSegs) * Math.PI * 2;
    const ct = Math.cos(theta), st = Math.sin(theta);
    const sec = [];
    for (let j = 0; j < minor; ++j) {
      const phi = (j / minor) * Math.PI * 2;
      const rad = R + r * Math.cos(phi);
      sec.push([ct * rad, st * rad, Math.sin(phi) * r]);
    }
    rings.push(sec);
  }
  for (let i = 0; i < majorSegs; ++i) {
    const ni = (i + 1) % majorSegs;
    const s0 = rings[i];
    const s1 = rings[ni];
    const thetaMid = ((i + 0.5) / majorSegs) * Math.PI * 2;
    const center = [Math.cos(thetaMid) * R, Math.sin(thetaMid) * R, 0];
    for (let j = 0; j < minor; ++j) {
      const nj = (j + 1) % minor;
      b.pushOutwardTri(s0[j], s1[j], s0[nj], center, [i / majorSegs, j / minor], [(i + 1) / majorSegs, j / minor], [i / majorSegs, (j + 1) / minor]);
      b.pushOutwardTri(s1[j], s1[nj], s0[nj], center, [(i + 1) / majorSegs, j / minor], [(i + 1) / majorSegs, (j + 1) / minor], [i / majorSegs, (j + 1) / minor]);
    }
  }
  return b.build();
}

export function createEffectSphereMesh() {
  // 20-tri faceted icosahedron
  const b = createFlatMeshBuilder();
  const t = (1 + Math.sqrt(5)) * 0.5;
  const rawVerts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  const verts = rawVerts.map(([x, y, z]) => {
    const l = Math.hypot(x, y, z);
    return [x / l, y / l, z / l];
  });
  const faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  const center = [0, 0, 0];
  for (const [ia, ib, ic] of faces) {
    const va = verts[ia], vb = verts[ib], vc = verts[ic];
    b.pushOutwardTri(va, vb, vc, center, [va[0] * 0.5 + 0.5, va[2] * 0.5 + 0.5], [vb[0] * 0.5 + 0.5, vb[2] * 0.5 + 0.5], [vc[0] * 0.5 + 0.5, vc[2] * 0.5 + 0.5]);
  }
  return b.build();
}

// Faceted Egg (8 tris): tapered ovoid bipyramid
export function createEggMesh() {
  const b = createFlatMeshBuilder();
  const top = [0.0, 0.0, 1.18];
  const bot = [0.0, 0.0, -0.96];
  const ring = [
    [0.88, 0.0, -0.18],
    [0.0, 0.88, -0.18],
    [-0.88, 0.0, -0.18],
    [0.0, -0.88, -0.18],
  ];
  b.pushBipyramid(bot, top, ring, 0.0, 1.0, 0.42);
  return b.build();
}

// Faceted Carcass (8 tris): elongated slumped rib-mound
export function createCarcassMesh() {
  const b = createFlatMeshBuilder();
  const top = [0.0, 0.0, 0.72];
  const bot = [0.0, 0.0, -0.22];
  const ring = [
    [1.26, 0.0, 0.08],
    [0.0, 0.88, 0.14],
    [-1.26, 0.0, 0.08],
    [0.0, -0.88, 0.14],
  ];
  b.pushBipyramid(bot, top, ring, 0.0, 1.0, 0.50);
  return b.build();
}

// Faceted FoodCache / Nest Mound (10 tris): 5-sided clustered mound
export function createFoodCacheMesh() {
  const b = createFlatMeshBuilder();
  const top = [0.04, 0.02, 0.78];
  const bot = [0.0, 0.0, -0.20];
  const ring = [
    [1.10, 0.0, 0.12],
    [0.34, 1.08, 0.18],
    [-0.92, 0.64, 0.10],
    [-0.88, -0.68, 0.14],
    [0.36, -1.04, 0.10],
  ];
  b.pushBipyramid(bot, top, ring, 0.0, 1.0, 0.50);
  return b.build();
}

// ============================================================================
// Backwards-Compatible Single-Mesh Exports (for legacy renderer.js pre-M3b)
// ============================================================================

function singleOrganMesh(appendFn) {
  const b = createFlatMeshBuilder();
  appendFn(b);
  return b.build();
}

export function createTaperedCapsule() { return singleOrganMesh(appendBodyPrism); }
export function createSphere(_r = 8, _l = 5, centerX = 0.0) {
  const m = createEffectSphereMesh();
  if (centerX !== 0.0) {
    for (let i = 0; i < m.positions.length; i += 3) m.positions[i] += centerX;
  }
  return m;
}
export function createEyeMesh() { return singleOrganMesh(appendEyeGem); }
export function createSpikeMesh() { return singleOrganMesh(appendSpikeHorn); }
export function createArmorPlateMesh() { return singleOrganMesh(appendArmorShield); }
export function createFinFrondMesh() { return singleOrganMesh(appendFrondBlade); }
export function createWingMesh() { return singleOrganMesh(appendWingAirfoil); }
export function createMouthJawMesh() { return singleOrganMesh(appendMouthMandibles); }
export function createPincerGripMesh() { return singleOrganMesh(appendGripPincers); }
export function createSacBulbMesh() { return singleOrganMesh(appendOrganSac); }
export function createCrestFrillMesh() { return singleOrganMesh(appendCrestFan); }
export function createNozzleMesh() { return singleOrganMesh(appendBioTechOrgan); }
export function createEarFinMesh() { return singleOrganMesh(appendBioTechOrgan); }
export function createElectrogenMesh() { return singleOrganMesh(appendBioTechOrgan); }
