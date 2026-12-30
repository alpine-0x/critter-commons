// Deep 3D Creature Inspector, Faceted Isometric 3D Limb-Tree Preview & Bio-Circuit CTRNN Debugger.
import { buildOrganMeshAtlas } from './meshes3d.js';
import { BIOME_NAMES, CELL_COLORS, SEX_NAMES, SKIN_PATTERN_NAMES, SOCIAL_ROLE_NAMES } from './protocol.js';

export const BRAIN_SENSOR_COUNT = 59;
export const BRAIN_DRIVE_COUNT = 5;
export const BRAIN_INPUT_COUNT = 64;
export const BRAIN_HIDDEN_COUNT = 20;
export const BRAIN_OUTPUT_COUNT = 28;
export const BRAIN_TOTAL_NODES = 112;

const VISION_CLASS_NAMES = ['None', 'Creature', 'Spore', 'Rock', 'Food'];
const VISION_REL_NAMES = ['None', 'Kin', 'Groupmate', 'Alpha', 'Prey/Threat'];
const GP_CHANNEL_NAMES = ['CPG', 'Pitch/Hop', 'Action'];
const PLASTIC_RULE_NAMES = ['Hebbian', 'AntiHebb', 'ModOnly'];
const DRIVE_CSS_CLASSES = ['hunger', 'fear', 'mating', 'social', 'fatigue'];

// Map OrganType (0..17) to unified 11-organ faceted atlas index (0..10)
export const ORGAN_TYPE_TO_ATLAS = [
  0,  // 0 Core -> BodyPrism
  6,  // 1 Mouth -> MouthMandibles
  2,  // 2 Spike -> SpikeHorn
  3,  // 3 Armor -> ArmorShield
  0,  // 4 Muscle -> BodyPrism
  1,  // 5 Eye -> EyeGem
  4,  // 6 Photosynthesizer -> FrondBlade
  0,  // 7 Fat -> BodyPrism
  8,  // 8 Venom -> OrganSac
  8,  // 9 PheromoneGland -> OrganSac
  7,  // 10 Grip -> GripPincers
  8,  // 11 SporeSac -> OrganSac
  5,  // 12 Wing -> WingAirfoil
  8,  // 13 VocalSac -> OrganSac
  10, // 14 Ear -> BioTechOrgan
  10, // 15 BioLauncher -> BioTechOrgan
  10, // 16 Electrogen -> BioTechOrgan
  9,  // 17 Crest -> CrestFan
];

let _cachedAtlas = null;
function getOrganAtlas() {
  if (!_cachedAtlas) {
    _cachedAtlas = buildOrganMeshAtlas();
  }
  return _cachedAtlas;
}

export function hexToRgb(hex) {
  const clean = (hex || '#94a3b8').replace('#', '');
  const n = parseInt(clean, 16);
  if (!Number.isFinite(n)) return [148, 163, 184];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function distPointToSeg2D(px, py, ax, ay, bx, by) {
  const vx = bx - ax, vy = by - ay;
  const wx = px - ax, wy = py - ay;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-6) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lenSq));
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
}

export function distPointToPolyline2D(px, py, pts) {
  let best = Infinity;
  for (let i = 0; i < pts.length - 1; ++i) {
    const d = distPointToSeg2D(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    if (d < best) best = d;
  }
  return best;
}

function traceOctagon(ctx, cx, cy, r) {
  const k = r * 0.41421356; // tan(pi/8)
  ctx.beginPath();
  ctx.moveTo(Math.round(cx - k), Math.round(cy - r));
  ctx.lineTo(Math.round(cx + k), Math.round(cy - r));
  ctx.lineTo(Math.round(cx + r), Math.round(cy - k));
  ctx.lineTo(Math.round(cx + r), Math.round(cy + k));
  ctx.lineTo(Math.round(cx + k), Math.round(cy + r));
  ctx.lineTo(Math.round(cx - k), Math.round(cy + r));
  ctx.lineTo(Math.round(cx - r), Math.round(cy + k));
  ctx.lineTo(Math.round(cx - r), Math.round(cy - k));
  ctx.closePath();
}

export class CreatureInspector {
  constructor(onLocateEntity = null) {
    this.onLocateEntity = onLocateEntity;
    this.elEmpty = document.getElementById('insp-empty');
    this.elBody = document.getElementById('insp-body');
    this.elSwatch = document.getElementById('insp-swatch');
    this.elId = document.getElementById('insp-id');
    this.elSpecies = document.getElementById('insp-species');
    this.elGen = document.getElementById('insp-gen');
    this.elSub = document.getElementById('insp-sub');
    this.elBadges = document.getElementById('insp-badges');
    this.elSocial = document.getElementById('insp-social');
    this.elSocialRoleBadge = document.getElementById('insp-social-role');
    this.elTraits = document.getElementById('insp-traits');
    this.elDrives = document.getElementById('insp-drives');
    this.elRewardMod = document.getElementById('insp-reward-mod');
    this.elBrainMeta = document.getElementById('insp-brain-meta');
    this.elBrainHover = document.getElementById('insp-brain-hover');
    this.elBrainNodes = document.getElementById('insp-brain-nodes');
    this.elCellHover = document.getElementById('insp-cell-hover');

    this.brainCanvas = document.getElementById('brain-canvas');
    this.brainCtx = this.brainCanvas ? this.brainCanvas.getContext('2d') : null;
    this.brainNodeTargets = [];
    this.brainEdgeTargets = [];
    this.hoveredBrainNode = -1;
    this.hoveredBrainEdge = -1;

    this.barEnergy = document.getElementById('bar-energy');
    this.txtEnergy = document.getElementById('txt-energy');
    this.barHp = document.getElementById('bar-hp');
    this.txtHp = document.getElementById('txt-hp');
    this.barO2 = document.getElementById('bar-oxygen');
    this.txtO2 = document.getElementById('txt-oxygen');
    this.barHyd = document.getElementById('bar-hydration');
    this.txtHyd = document.getElementById('txt-hydration');
    this.barToxin = document.getElementById('bar-toxin');
    this.txtToxin = document.getElementById('txt-toxin');
    this.barBio = document.getElementById('bar-bio');
    this.txtBio = document.getElementById('txt-bio');

    this.anatomyCanvas = document.getElementById('anatomy-canvas');
    this.anatomyCtx = this.anatomyCanvas.getContext('2d');
    this.anatomyHitTargets = [];
    this.hoveredSegK = -1;

    // Orthographic isometric 3D turntable camera state
    this.previewYaw = -0.7854; // -45 deg
    this.previewPitch = 0.61548; // ~35.264 deg canonical isometric elevation
    this._dragging = false;
    this._lastDrag = { x: 0, y: 0 };

    this.activeBank = 'sensors';
    this.lastData = null;

    document.querySelectorAll('.reg-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.reg-tab').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.activeBank = btn.dataset.bank;
        if (this.lastData && this.lastData.found && this.lastData.brain) {
          this._renderBrainNodes(this.lastData.brain.nodes || []);
        }
      });
    });

    if (this.brainCanvas) {
      this.brainCanvas.addEventListener('pointermove', (ev) => this._onBrainHover(ev));
      this.brainCanvas.addEventListener('mouseleave', () => {
        if (this.hoveredBrainNode !== -1 || this.hoveredBrainEdge !== -1) {
          this.hoveredBrainNode = -1;
          this.hoveredBrainEdge = -1;
          if (this.lastData && this.lastData.found && this.lastData.brain) {
            this._renderBrainGraph(this.lastData.brain);
          }
        }
        if (this.elBrainHover) {
          this.elBrainHover.textContent = 'Hover node or synapse • Gold halo = learned Δw';
        }
      });
    }

    this.anatomyCanvas.addEventListener('pointerdown', (ev) => {
      this._dragging = true;
      this._lastDrag = { x: ev.clientX, y: ev.clientY };
      this.anatomyCanvas.setPointerCapture(ev.pointerId);
    });
    this.anatomyCanvas.addEventListener('pointermove', (ev) => {
      if (this._dragging) {
        const dx = ev.clientX - this._lastDrag.x;
        const dy = ev.clientY - this._lastDrag.y;
        this._lastDrag = { x: ev.clientX, y: ev.clientY };
        this.previewYaw += dx * 0.014;
        this.previewPitch = Math.max(-1.35, Math.min(1.35, this.previewPitch + dy * 0.012));
        if (this.lastData && this.lastData.found) {
          this._renderAnatomy3D(this.lastData.cells || []);
        }
      } else {
        this._onAnatomyHover(ev);
      }
    });
    const endDrag = () => { this._dragging = false; };
    this.anatomyCanvas.addEventListener('pointerup', endDrag);
    this.anatomyCanvas.addEventListener('pointercancel', endDrag);
    this.anatomyCanvas.addEventListener('mouseleave', () => {
      this._dragging = false;
      if (this.hoveredSegK !== -1) {
        this.hoveredSegK = -1;
        if (this.lastData && this.lastData.found) {
          this._renderAnatomy3D(this.lastData.cells || []);
        }
      }
      this.elCellHover.textContent = 'Drag to rotate • Hover limb';
    });
  }

  clear(msg = null) {
    this.lastData = null;
    this.hoveredSegK = -1;
    this.hoveredBrainNode = -1;
    this.hoveredBrainEdge = -1;
    this.elBody.classList.add('hidden');
    this.elEmpty.classList.remove('hidden');
    if (msg) this.elEmpty.textContent = msg;
  }

  update(data) {
    if (!data || !data.found) {
      this.clear(data && data.id ? `Creature #${data.id} died or despawned.` : null);
      return;
    }

    this.lastData = data;
    this.elEmpty.classList.add('hidden');
    this.elBody.classList.remove('hidden');

    const [cr, cg, cb] = data.color || [0.3, 0.8, 0.4];
    this.elSwatch.style.background = `rgb(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)})`;
    this.elId.textContent = String(data.id);
    this.elSpecies.textContent = `Sp ${data.species_id}`;
    this.elGen.textContent = `Gen ${data.generation}`;
    const spd = Math.hypot(data.vx || 0, data.vy || 0, data.vz || 0);
    const wd = data.water_depth || 0;
    const medStr = wd > 0.5 ? `depth ${wd.toFixed(1)}` : `alt ${(-wd).toFixed(1)}`;
    const bName = BIOME_NAMES[data.biome] || 'Unknown';
    this.elSub.textContent = `Age ${data.age_ticks}t • v=${spd.toFixed(1)} • m=${data.mass.toFixed(1)} • ${bName} (${medStr})`;

    const ePct = Math.max(0, Math.min(100, (data.energy / Math.max(data.max_energy, 1e-4)) * 100));
    const hPct = Math.max(0, Math.min(100, (data.hp / Math.max(data.max_hp, 1e-4)) * 100));
    const o2 = data.oxygen !== undefined ? data.oxygen : 1.0;
    const hyd = data.hydration !== undefined ? data.hydration : 1.0;
    const o2Pct = Math.max(0, Math.min(100, o2 * 100));
    const hydPct = Math.max(0, Math.min(100, hyd * 100));
    const tPct = Math.max(0, Math.min(100, (data.toxin / 20.0) * 100));
    const bPct = Math.max(0, Math.min(100, (data.biomass / 12.0) * 100));

    this.barEnergy.style.width = `${ePct.toFixed(1)}%`;
    this.txtEnergy.textContent = `${data.energy.toFixed(1)}/${data.max_energy.toFixed(1)}`;
    this.barHp.style.width = `${hPct.toFixed(1)}%`;
    this.txtHp.textContent = `${data.hp.toFixed(1)}/${data.max_hp.toFixed(1)}`;
    if (this.barO2) {
      this.barO2.style.width = `${o2Pct.toFixed(1)}%`;
      this.txtO2.textContent = `${o2Pct.toFixed(0)}%`;
    }
    if (this.barHyd) {
      this.barHyd.style.width = `${hydPct.toFixed(1)}%`;
      this.txtHyd.textContent = `${hydPct.toFixed(0)}%`;
    }
    this.barToxin.style.width = `${tPct.toFixed(1)}%`;
    this.txtToxin.textContent = data.toxin.toFixed(2);
    this.barBio.style.width = `${bPct.toFixed(1)}%`;
    this.txtBio.textContent = data.biomass.toFixed(2);

    // Status badges
    const badges = [];
    const tr = data.traits || {};
    const aq = tr.aquatic_terrestrial !== undefined ? tr.aquatic_terrestrial : 0.5;
    if (aq < 0.33) badges.push('Aquatic (Gills)');
    else if (aq > 0.67) badges.push('Terrestrial (Lungs)');
    else badges.push('Amphibious');
    if (data.limb_contact > 0.05) badges.push(`Grounded ${(data.limb_contact * 100).toFixed(0)}%`);
    if ((data.altitude || 0) > 4.0 && wd <= 0.5) badges.push(`Airborne (alt ${data.altitude.toFixed(1)})`);
    if ((data.flags & 2) !== 0) badges.push('Dormant');
    if ((data.flags & 8) !== 0) badges.push('Spore');
    if (data.latch_type === 1) badges.push('Substrate Grip');
    if (data.latch_type === 2) badges.push('Host Parasite');
    if (data.latch_type === 3) badges.push(data.carried_object_id ? `Carrying #${data.carried_object_id}` : 'Carrying Object');
    if ((data.shelter || 0) >= 0.20) badges.push(`Shelter ${(data.shelter * 100).toFixed(0)}%`);
    if (tr.oviparity !== undefined && tr.oviparity >= 0.50) badges.push('Oviparous');
    if ((data.stun_ticks || 0) > 0) badges.push(`Stunned (${data.stun_ticks}t)`);
    if ((data.web_ticks || 0) > 0) badges.push(`Webbed (${data.web_ticks}t)`);
    const courtPeak = data.social
      ? Math.max(data.social.courtship_display_score || 0, data.social.courtship_song_score || 0)
      : 0;
    if (courtPeak >= 0.25) {
      badges.push(`Courting ${Math.round(courtPeak * 100)}%`);
    }
    if (data.vision) {
      const slots = data.vision.slots;
      let pushedSlot = false;
      if (slots) {
        if (slots.threat && slots.threat.cls > 0) {
          const cls = VISION_CLASS_NAMES[slots.threat.cls] || 'Target';
          badges.push(`Threat/Prey: ${cls} d=${(slots.threat.d || 0).toFixed(2)}`);
          pushedSlot = true;
        }
        if (slots.mate && slots.mate.cls > 0) {
          const rel = slots.mate.rel > 0 ? (VISION_REL_NAMES[slots.mate.rel] || 'Kin') : 'Mate';
          badges.push(`Kin/Mate: ${rel} d=${(slots.mate.d || 0).toFixed(2)}`);
          pushedSlot = true;
        }
        if (slots.obj && slots.obj.cls > 0) {
          const cls = VISION_CLASS_NAMES[slots.obj.cls] || 'Obj';
          badges.push(`Obj: ${cls} d=${(slots.obj.d || 0).toFixed(2)}`);
          pushedSlot = true;
        }
      }
      if (!pushedSlot && data.vision.target_class > 0) {
        const cls = VISION_CLASS_NAMES[data.vision.target_class] || 'Unknown';
        const rel = data.vision.social_rel > 0 ? ` (${VISION_REL_NAMES[data.vision.social_rel] || ''})` : '';
        badges.push(`Sees ${cls}${rel} d=${data.vision.distance.toFixed(2)}`);
      }
    }
    if (data.acoustics && data.acoustics.intensity > 0.05) {
      const kinTag = data.acoustics.is_kin > 0 ? 'Kin' : 'Stranger';
      badges.push(`Hears ${kinTag} ${(data.acoustics.intensity * 100).toFixed(0)}%`);
    }
    this.elBadges.innerHTML = badges.map((b) => `<span class="tag">${b}</span>`).join('');

    // Social & Family Card
    if (this.elSocial) {
      const soc = data.social || {};
      const sexLabel = soc.sex_name || SEX_NAMES[soc.sex || 0] || 'Hermaphrodite';
      const roleLabel = soc.role_name || SOCIAL_ROLE_NAMES[soc.role || 0] || 'Solitary';
      if (this.elSocialRoleBadge) {
        this.elSocialRoleBadge.textContent = roleLabel;
        this.elSocialRoleBadge.className = `tag role-badge role-${roleLabel.toLowerCase()}`;
      }
      const mkLink = (eid) => (eid > 0
        ? `<button class="entity-link" data-eid="${eid}" title="Locate Creature #${eid}">#${eid}</button>`
        : '—');
      const grpStr = soc.group_id > 0 ? `#${soc.group_id} (${soc.group_size || 1})` : 'Solitary';
      const famStr = soc.family_id > 0 ? `#${soc.family_id}` : '—';
      const socRows = [
        ['Sex', sexLabel],
        ['Group', grpStr],
        ['Alpha', mkLink(soc.alpha_id || 0)],
        ['Family', famStr],
        ['Parent', mkLink(soc.family_parent_id || 0)],
        ['Offspring', String(soc.offspring_count || 0)],
        ['Dominance', `${(soc.dominance_score || 0).toFixed(2)} (${soc.dominance_wins || 0}W)`],
        ['Alarm', `${Math.round((soc.alarm_level || 0) * 100)}%`],
        ['Pack Tgt', mkLink(soc.pack_target_id || 0)],
        ['Courtship', `D${Math.round((soc.courtship_display_score || 0) * 100)}% S${Math.round((soc.courtship_song_score || 0) * 100)}%`],
      ];
      this.elSocial.innerHTML = socRows
        .map(([k, v]) => `<div class="trait-item"><span>${k}</span><span>${v}</span></div>`)
        .join('');
      this.elSocial.querySelectorAll('.entity-link').forEach((btn) => {
        btn.addEventListener('click', () => {
          const eid = Number(btn.dataset.eid);
          if (eid > 0 && this.onLocateEntity) {
            this.onLocateEntity(eid);
          }
        });
      });
    }

    // Physiology & Habitat Traits
    const dietLabel = tr.diet < 0.3 ? 'Herb' : (tr.diet < 0.65 ? 'Omni' : 'Carn');
    const habLabel = aq < 0.33 ? 'Gills' : (aq > 0.67 ? 'Lungs' : 'Amphib');
    const items = [
      ['Habitat', `${aq.toFixed(2)} (${habLabel})`],
      ['Buoyancy', `${(tr.buoyancy_bias || 0).toFixed(2)}`],
      ['Diet', `${tr.diet.toFixed(2)} (${dietLabel})`],
      ['Toxin Res', `${(tr.toxin_resistance * 100).toFixed(0)}%`],
      ['Temp Pref', `${tr.temp_preference.toFixed(1)}°C`],
      ['Mut Rate', tr.mutation_rate.toFixed(3)],
      ['Sex Bias', `${(tr.mating_preference * 100).toFixed(0)}%`],
      ['Clutch', `${(tr.offspring_energy_share * 100).toFixed(0)}%`],
      ['Repro Thr', `${(tr.repro_energy_ratio * 100).toFixed(0)}%`],
      ['Symmetry', tr.bilateral ? 'Bilateral' : 'Asym'],
      ['Sociability', `${((tr.sociability ?? 0.35) * 100).toFixed(0)}%`],
      ['Dom Drive', `${((tr.dominance_drive ?? 0.35) * 100).toFixed(0)}%`],
      ['Parent Care', `${((tr.parental_care ?? 0.30) * 100).toFixed(0)}%`],
      ['Pack Coord', `${((tr.pack_coordination ?? 0.30) * 100).toFixed(0)}%`],
      ['Dimorphism', `${((tr.sexual_dimorphism ?? 0.35) * 100).toFixed(0)}%`],
      ['Mate Sel', `${((tr.mate_selectivity ?? 0.08) * 100).toFixed(0)}%`],
      ['Mate Pref', `O${Math.round((tr.mate_pref_ornament ?? 0.35) * 100)} S${Math.round((tr.mate_pref_song ?? 0.35) * 100)} D${Math.round((tr.mate_pref_dominance ?? 0.30) * 100)}`],
      ['Skin Pattern', `${SKIN_PATTERN_NAMES[tr.pattern_type || 0] || 'Solid'} (${Math.round((tr.pattern_contrast ?? 0.35) * 100)}%)`],
    ];
    if ((data.wing_area || 0) > 0.1) {
      items.push(['Wing Area', `${data.wing_area.toFixed(1)}`]);
      items.push(['Wing Load', `${(data.wing_loading || 0).toFixed(4)}`]);
    }
    this.elTraits.innerHTML = items
      .map(([k, v]) => `<div class="trait-item"><span>${k}</span><span>${v}</span></div>`)
      .join('');

    // Orthographic Isometric Faceted 3D Limb-Tree Anatomy Preview
    this._renderAnatomy3D(data.cells || []);

    // Plastic CTRNN Brain, Homeostatic Drives & Live Neural Bank
    const brain = data.brain || {
      synapse_count: 0,
      active_hidden: 0,
      reward_mod: 0,
      mean_plastic_delta: 0,
      drives: [],
      hidden_tau: [],
      nodes: [],
      synapses: [],
    };
    this._renderDrives(brain);
    if (this.elBrainMeta) {
      const dw = brain.mean_plastic_delta || 0;
      this.elBrainMeta.textContent =
        `${brain.synapse_count} syn • ${brain.active_hidden} hid • Δw ${dw.toFixed(2)}`;
    }
    this._renderBrainGraph(brain);
    this._renderBrainNodes(brain.nodes || []);
  }

  _project3D(x, y, z, cx, cy, scale) {
    // Pure orthographic isometric projection (zero perspective foreshortening)
    const cyaw = Math.cos(this.previewYaw), syaw = Math.sin(this.previewYaw);
    const cp = Math.cos(this.previewPitch), sp = Math.sin(this.previewPitch);

    const rx = x * cyaw - y * syaw;
    const ry = x * syaw + y * cyaw;
    const rz = z;

    const sx3 = rx;
    const sy3 = rz * cp + ry * sp;
    const depth = -ry * cp + rz * sp;

    return {
      x: cx + sx3 * scale,
      y: cy - sy3 * scale,
      depth,
      persp: 1.0,
    };
  }

  _renderAnatomy3D(segs) {
    const canvas = this.anatomyCanvas;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width || 320));
    const h = Math.max(150, Math.floor(rect.height || 195));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = this.anatomyCtx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#0a1014';
    ctx.fillRect(0, 0, w, h);
    this.anatomyHitTargets = [];

    // Subtle dark field-monitor coordinate grid
    ctx.strokeStyle = '#122026';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = 16; gx < w; gx += 16) {
      ctx.moveTo(gx + 0.5, 0);
      ctx.lineTo(gx + 0.5, h);
    }
    for (let gy = 16; gy < h; gy += 16) {
      ctx.moveTo(0, gy + 0.5);
      ctx.lineTo(w, gy + 0.5);
    }
    ctx.stroke();

    if (!segs || segs.length === 0) return;

    // Bounding extent across grown segments
    let maxExt = 5.5;
    for (const s of segs) {
      if (!s.grown) continue;
      const r = Math.max(s.rx || 1, s.ry || 1);
      const dj = Math.hypot(s.jx || 0, s.jy || 0, s.jz || 0) + r;
      const dt = Math.hypot(s.tx || 0, s.ty || 0, s.tz || 0) + r;
      maxExt = Math.max(maxExt, dj, dt);
    }
    const cx = Math.round(w * 0.5);
    const cy = Math.round(h * 0.52);
    const scale = Math.min(w * 0.40, h * 0.40) / maxExt;

    // Crisp octagonal isometric reference plane ring at z = -maxExt * 0.42
    const gz = -maxExt * 0.42;
    ctx.strokeStyle = '#1f3640';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 8; ++i) {
      const a = (i / 8) * Math.PI * 2;
      const gp = this._project3D(Math.cos(a) * maxExt * 0.88, Math.sin(a) * maxExt * 0.88, gz, cx, cy, scale);
      if (i === 0) ctx.moveTo(Math.round(gp.x) + 0.5, Math.round(gp.y) + 0.5);
      else ctx.lineTo(Math.round(gp.x) + 0.5, Math.round(gp.y) + 0.5);
    }
    ctx.stroke();

    const atlas = getOrganAtlas();
    const aPos = atlas.positions;
    const aIdx = atlas.indices;
    const aRanges = atlas.ranges;

    // Sun direction for 3-band cel lighting
    const sunX = 0.48, sunY = 0.36, sunZ = 0.80;
    const sunLen = Math.hypot(sunX, sunY, sunZ);
    const sxN = sunX / sunLen, syN = sunY / sunLen, szN = sunZ / sunLen;

    const faces = [];
    const segHitList = [];
    let grownCnt = 0;

    for (const s of segs) {
      if (!s.grown) continue;
      grownCnt++;
      const jx = s.jx || 0, jy = s.jy || 0, jz = s.jz || 0;
      const tx = s.tx || 0, ty = s.ty || 0, tz = s.tz || 0;
      const pJ = this._project3D(jx, jy, jz, cx, cy, scale);
      const pT = this._project3D(tx, ty, tz, cx, cy, scale);
      const avgRad = 0.5 * ((s.rx || 1.2) + (s.ry || 1.2)) * scale;
      const wPx = Math.max(4, avgRad * 1.45);
      segHitList.push({
        depth: 0.5 * (pJ.depth + pT.depth),
        ax: pJ.x,
        ay: pJ.y,
        bx: pT.x,
        by: pT.y,
        hitR: Math.max(7, wPx * 0.65),
        seg: s,
      });

      // Local orthonormal basis along segment (fwd, left, up)
      let fx = tx - jx, fy = ty - jy, fz = tz - jz;
      let fLen = Math.hypot(fx, fy, fz);
      if (fLen < 1e-4) {
        fx = 1; fy = 0; fz = 0;
        fLen = s.length || 1.0;
      } else {
        fx /= fLen; fy /= fLen; fz /= fLen;
      }
      const refX = Math.abs(fz) < 0.92 ? 0 : 1;
      const refY = 0;
      const refZ = Math.abs(fz) < 0.92 ? 1 : 0;
      let lx = refY * fz - refZ * fy;
      let ly = refZ * fx - refX * fz;
      let lz = refX * fy - refY * fx;
      const lLen = Math.hypot(lx, ly, lz) || 1.0;
      lx /= lLen; ly /= lLen; lz /= lLen;
      const ux = fy * lz - fz * ly;
      const uy = fz * lx - fx * lz;
      const uz = fx * ly - fy * lx;

      const sLen = s.length || fLen || 1.0;
      const sRx = Math.max(0.25, s.rx || 1.0);
      const sRy = Math.max(0.25, s.ry || 1.0);
      const isEye = s.type === 5;

      const atlasId = ORGAN_TYPE_TO_ATLAS[s.type] ?? 0;
      const range = aRanges[atlasId];
      const baseRgb = isEye ? [230, 234, 216] : hexToRgb(CELL_COLORS[s.type]);
      const hpFrac = Math.max(0, Math.min(1, (s.hp || 0) / Math.max(s.max_hp || 1, 1e-4)));
      const isHovered = s.k === this.hoveredSegK;

      // For Eye segments, draw stalk (BodyPrism) + EyeGem at tip
      const parts = isEye
        ? [
            { r: aRanges[0], ox: jx, oy: jy, oz: jz, len: sLen * 0.72, rx: sRx * 0.65, ry: sRy * 0.65, rgb: hexToRgb(CELL_COLORS[0]) },
            {
              r: range,
              ox: jx + fx * sLen * 0.72,
              oy: jy + fy * sLen * 0.72,
              oz: jz + fz * sLen * 0.72,
              len: Math.max(sRx, sRy) * 0.90,
              rx: Math.max(sRx, sRy) * 0.90,
              ry: Math.max(sRx, sRy) * 0.90,
              rgb: baseRgb,
            },
          ]
        : [{ r: range, ox: jx, oy: jy, oz: jz, len: sLen, rx: sRx, ry: sRy, rgb: baseRgb }];

      for (const part of parts) {
        const end = part.r.indexOffset + part.r.indexCount;
        for (let idx = part.r.indexOffset; idx < end; idx += 3) {
          const i0 = aIdx[idx] * 3;
          const i1 = aIdx[idx + 1] * 3;
          const i2 = aIdx[idx + 2] * 3;

          const xform = (vi) => {
            const px = aPos[vi] * part.len;
            const py = aPos[vi + 1] * part.rx;
            const pz = aPos[vi + 2] * part.ry;
            return [
              part.ox + fx * px + lx * py + ux * pz,
              part.oy + fy * px + ly * py + uy * pz,
              part.oz + fz * px + lz * py + uz * pz,
            ];
          };

          const v0 = xform(i0);
          const v1 = xform(i1);
          const v2 = xform(i2);

          const p0 = this._project3D(v0[0], v0[1], v0[2], cx, cy, scale);
          const p1 = this._project3D(v1[0], v1[1], v1[2], cx, cy, scale);
          const p2 = this._project3D(v2[0], v2[1], v2[2], cx, cy, scale);

          // Back-face cull in Y-down canvas coordinates (front-facing has area2D < 0)
          const area2D = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
          if (area2D >= -0.05) continue;

          // Compute 3D world face normal for 3-band cel shading
          const e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
          const e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
          let nx = e1y * e2z - e1z * e2y;
          let ny = e1z * e2x - e1x * e2z;
          let nz = e1x * e2y - e1y * e2x;
          const nLen = Math.hypot(nx, ny, nz) || 1.0;
          nx /= nLen; ny /= nLen; nz /= nLen;
          const ndl = nx * sxN + ny * syN + nz * szN;

          // 3-band cel quantization
          const band = ndl > 0.35 ? 1.15 : (ndl > -0.15 ? 0.86 : 0.56);
          const dim = 0.45 + 0.55 * hpFrac;
          const cr = Math.min(255, Math.round(part.rgb[0] * band * dim));
          const cg = Math.min(255, Math.round(part.rgb[1] * band * dim));
          const cb = Math.min(255, Math.round(part.rgb[2] * band * dim));

          faces.push({
            avgDepth: (p0.depth + p1.depth + p2.depth) / 3,
            p0x: Math.round(p0.x),
            p0y: Math.round(p0.y),
            p1x: Math.round(p1.x),
            p1y: Math.round(p1.y),
            p2x: Math.round(p2.x),
            p2y: Math.round(p2.y),
            fill: `rgb(${cr},${cg},${cb})`,
            stroke: isHovered ? '#e6ead8' : (hpFrac < 0.5 ? '#e85d56' : '#090e12'),
            isHovered,
          });
        }
      }
    }

    segHitList.sort((a, b) => a.depth - b.depth);
    this.anatomyHitTargets = segHitList;

    // Sort all visible facets back-to-front and render crisp flat polygons with 1px ink outlines
    faces.sort((a, b) => a.avgDepth - b.avgDepth);
    ctx.lineJoin = 'round';
    for (const f of faces) {
      ctx.beginPath();
      ctx.moveTo(f.p0x, f.p0y);
      ctx.lineTo(f.p1x, f.p1y);
      ctx.lineTo(f.p2x, f.p2y);
      ctx.closePath();
      ctx.fillStyle = f.fill;
      ctx.fill();
      ctx.strokeStyle = f.stroke;
      ctx.lineWidth = f.isHovered ? 1.5 : 1;
      ctx.stroke();
    }

    // Crisp pupil pixel marker on Eye tips
    for (const it of segHitList) {
      if (it.seg.type !== 5) continue;
      const px = Math.round(it.bx);
      const py = Math.round(it.by);
      ctx.fillStyle = '#090e12';
      ctx.fillRect(px - 2, py - 2, 4, 4);
      ctx.fillStyle = '#4cc9e8';
      ctx.fillRect(px - 1, py - 1, 2, 2);
    }

    // 3D Orthographic Axis Orientation Gizmo (bottom-left: FWD +X cyan, L +Y coral, UP +Z green)
    const gx = 26, gy = h - 22;
    const gLen = 15;
    const o = this._project3D(0, 0, 0, gx, gy, 1);
    const fx = this._project3D(gLen, 0, 0, gx, gy, 1);
    const fy = this._project3D(0, gLen, 0, gx, gy, 1);
    const fz = this._project3D(0, 0, gLen, gx, gy, 1);

    const drawAxis = (p, color, lbl) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(o.x) + 0.5, Math.round(o.y) + 0.5);
      ctx.lineTo(Math.round(p.x) + 0.5, Math.round(p.y) + 0.5);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = '9px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, Math.round(p.x + (p.x - o.x) * 0.38), Math.round(p.y + (p.y - o.y) * 0.38));
    };
    drawAxis(fx, '#4cc9e8', 'FWD');
    drawAxis(fy, '#e85d56', 'L');
    drawAxis(fz, '#58c472', 'UP');

    // Segment count summary top-right
    ctx.fillStyle = '#8aa29e';
    ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(`${grownCnt}/${segs.length} segs`, w - 7, 6);
  }

  _onAnatomyHover(ev) {
    const rect = this.anatomyCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;

    // Check front-most hit first (reverse of depth-sorted order)
    let hit = null;
    for (let i = this.anatomyHitTargets.length - 1; i >= 0; --i) {
      const t = this.anatomyHitTargets[i];
      if (distPointToSeg2D(mx, my, t.ax, t.ay, t.bx, t.by) <= t.hitR) {
        hit = t.seg;
        break;
      }
    }

    const nextK = hit ? hit.k : -1;
    if (nextK !== this.hoveredSegK) {
      this.hoveredSegK = nextK;
      if (this.lastData && this.lastData.found) {
        this._renderAnatomy3D(this.lastData.cells || []);
      }
    }

    if (hit) {
      const rx = hit.rx || 0, ry = hit.ry || 0, len = hit.length || 0;
      const flat = Math.max(rx, ry) / Math.max(Math.min(rx, ry), 0.1);
      const shapeTag = hit.type === 12
        ? 'Wing'
        : (hit.type === 15
          ? (['Silk/Web', 'Ink/Smoke', 'Spit Venom'][hit.param % 3] || 'Launcher')
          : (hit.type === 13
            ? (['Alarm', 'Courtship', 'Rally'][hit.param % 3] || 'Vocal')
            : (hit.type === 17
              ? 'Crest'
              : (flat > 1.6 ? 'Fin' : (len / Math.max(rx, ry, 0.1) > 2.6 ? 'Leg' : 'Body')))));
      const ch = GP_CHANNEL_NAMES[hit.gp_ch || 0] || 'CPG';
      const cpgStr = (Math.abs(hit.cpg_amp_pitch || 0) > 0.01 || Math.abs(hit.cpg_amp_yaw || 0) > 0.01)
        ? ` CPG(${(hit.cpg_amp_pitch || 0).toFixed(2)}/${(hit.cpg_amp_yaw || 0).toFixed(2)} @${(hit.cpg_freq || 1).toFixed(1)}x ${ch})`
        : '';
      this.elCellHover.textContent =
        `${hit.name}#${hit.k} HP ${hit.hp.toFixed(1)}/${hit.max_hp.toFixed(1)} ${shapeTag} ${len.toFixed(1)}×${rx.toFixed(1)}×${ry.toFixed(1)}${cpgStr}`;
    } else {
      this.elCellHover.textContent = 'Drag to rotate • Hover limb';
    }
  }

  _renderDrives(brain) {
    if (this.elRewardMod) {
      const mod = brain.reward_mod || 0;
      const sign = mod >= 0 ? '+' : '';
      this.elRewardMod.textContent = `Mod ${sign}${mod.toFixed(2)}`;
      if (mod > 0.05) {
        this.elRewardMod.style.color = '#58c472';
        this.elRewardMod.style.background = '#143822';
      } else if (mod < -0.05) {
        this.elRewardMod.style.color = '#e85d56';
        this.elRewardMod.style.background = '#421918';
      } else {
        this.elRewardMod.style.color = '';
        this.elRewardMod.style.background = '';
      }
    }
    if (!this.elDrives) return;
    const drives = brain.drives || [];
    this.elDrives.innerHTML = drives.map((d, idx) => {
      const pct = Math.max(0, Math.min(100, (d.v || 0) * 100));
      const cls = DRIVE_CSS_CLASSES[idx] || 'social';
      return `<div class="drive-row">
        <span class="drive-label">${d.n}</span>
        <div class="drive-bar"><div class="drive-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
        <span class="num">${pct.toFixed(0)}%</span>
      </div>`;
    }).join('');
  }

  _renderBrainGraph(brain) {
    if (!this.brainCanvas || !this.brainCtx) return;
    const canvas = this.brainCanvas;
    const nodes = brain.nodes || [];
    const syns = brain.synapses || [];
    const activeH = Math.max(0, Math.min(BRAIN_HIDDEN_COUNT, brain.active_hidden || 0));
    const taus = brain.hidden_tau || [];

    // Collect only connected inputs & outputs (ignoring inactive hidden endpoints) so layout stays legible.
    const inSet = new Set();
    const outSet = new Set();
    for (const sy of syns) {
      if (!sy.en) continue;
      if (sy.s >= BRAIN_INPUT_COUNT && sy.s < BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT &&
          (sy.s - BRAIN_INPUT_COUNT) >= activeH) continue;
      if (sy.d >= BRAIN_INPUT_COUNT && sy.d < BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT &&
          (sy.d - BRAIN_INPUT_COUNT) >= activeH) continue;
      if (sy.s < BRAIN_INPUT_COUNT) inSet.add(sy.s);
      if (sy.d >= BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT) outSet.add(sy.d);
    }
    const inList = Array.from(inSet).sort((a, b) => a - b);
    const hidList = [];
    for (let k = 0; k < activeH; ++k) hidList.push(BRAIN_INPUT_COUNT + k);
    const outList = Array.from(outSet).sort((a, b) => a - b);

    const maxCol = Math.max(inList.length, hidList.length, outList.length, 1);
    const desiredH = Math.max(220, Math.min(360, maxCol * 13 + 26));
    if (canvas.style.height !== `${desiredH}px`) {
      canvas.style.height = `${desiredH}px`;
    }

    const rect = canvas.getBoundingClientRect();
    const w = Math.max(220, Math.floor(rect.width || 320));
    const h = Math.max(180, Math.floor(rect.height || desiredH));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = this.brainCtx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#0a1014';
    ctx.fillRect(0, 0, w, h);
    this.brainNodeTargets = [];
    this.brainEdgeTargets = [];

    // Oscilloscope PCB background grid
    ctx.strokeStyle = '#122026';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = 16; gx < w; gx += 16) {
      ctx.moveTo(gx + 0.5, 0);
      ctx.lineTo(gx + 0.5, h);
    }
    for (let gy = 16; gy < h; gy += 16) {
      ctx.moveTo(0, gy + 0.5);
      ctx.lineTo(w, gy + 0.5);
    }
    ctx.stroke();

    if (syns.length === 0 && activeH === 0) {
      ctx.fillStyle = '#8aa29e';
      ctx.font = '11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('(empty CTRNN brain)', Math.round(w * 0.5), Math.round(h * 0.5));
      return;
    }

    const posMap = new Map();
    const padTop = 13, padBot = 13;
    const usableH = Math.max(40, h - padTop - padBot);
    const xIn = 64;
    const xHid = Math.round(w * 0.5);
    const xOut = w - 66;

    const placeCol = (list, xPos) => {
      const n = list.length;
      for (let idx = 0; idx < n; ++idx) {
        const yPos = n === 1
          ? Math.round(padTop + usableH * 0.5)
          : Math.round(padTop + (idx / (n - 1)) * usableH);
        posMap.set(list[idx], { x: xPos, y: yPos });
      }
    };
    placeCol(inList, xIn);
    placeCol(hidList, xHid);
    placeCol(outList, xOut);

    // Draw crisp stepped/angled bio-circuit synapse traces
    for (let idx = 0; idx < syns.length; ++idx) {
      const sy = syns[idx];
      if (!sy.en) continue;
      const pA = posMap.get(sy.s);
      const pB = posMap.get(sy.d);
      if (!pA || !pB) continue;

      const lw = sy.lw || 0;
      const bw = sy.bw || 0;
      const dw = lw - bw;
      const absDw = Math.abs(dw);
      const isPlastic = Math.abs(sy.p || 0) > 1e-4;
      const isHoveredEdge = (idx === this.hoveredBrainEdge);
      const isIncident = (this.hoveredBrainNode !== -1 &&
        (sy.s === this.hoveredBrainNode || sy.d === this.hoveredBrainNode));
      const dimmed = (this.hoveredBrainNode !== -1 && !isIncident) ||
                     (this.hoveredBrainEdge !== -1 && !isHoveredEdge);

      const srcVal = nodes[sy.s] ? (nodes[sy.s].v || 0) : 0;
      const signal = Math.min(1, Math.abs(srcVal * lw) * 0.45);
      const baseAlpha = dimmed ? 0.12 : (0.34 + 0.58 * signal);
      const lineW = Math.max(1, Math.min(3, Math.round(0.8 + Math.abs(lw) * 0.55)));
      const col = lw >= 0
        ? `rgba(76, 201, 232, ${baseAlpha.toFixed(2)})`
        : `rgba(232, 93, 86, ${baseAlpha.toFixed(2)})`;

      const isSelf = sy.s === sy.d;
      const isSameCol = !isSelf && Math.abs(pA.x - pB.x) < 2;
      let pts;
      if (isSelf) {
        pts = [
          [pA.x, pA.y],
          [pA.x + 10, pA.y - 6],
          [pA.x + 16, pA.y],
          [pA.x + 10, pA.y + 6],
          [pA.x, pA.y],
        ];
      } else if (isSameCol) {
        const dir = (sy.s < sy.d) ? 1 : -1;
        const offset = Math.round(dir * (16 + Math.min(28, Math.abs(pB.y - pA.y) * 0.18)));
        const bx = pA.x + offset;
        pts = [
          [pA.x, pA.y],
          [bx, pA.y],
          [bx, pB.y],
          [pB.x, pB.y],
        ];
      } else {
        // 3-segment PCB trace: horizontal stub -> 45-deg/angled bus -> horizontal entry
        const dx = pB.x - pA.x;
        const stub = Math.round(dx * 0.22);
        pts = [
          [pA.x, pA.y],
          [pA.x + stub, pA.y],
          [pB.x - stub, pB.y],
          [pB.x, pB.y],
        ];
      }

      const strokePoly = () => {
        ctx.beginPath();
        ctx.moveTo(pts[0][0] + 0.5, pts[0][1] + 0.5);
        for (let k = 1; k < pts.length; ++k) {
          ctx.lineTo(pts[k][0] + 0.5, pts[k][1] + 0.5);
        }
        ctx.stroke();
      };

      // Phosphor gold plasticity halo when learned weight has diverged from genetic baseline
      if (isPlastic && absDw > 0.02 && !dimmed) {
        const haloAlpha = Math.min(0.90, 0.34 + absDw * 0.45);
        ctx.strokeStyle = `rgba(240, 180, 60, ${haloAlpha.toFixed(2)})`;
        ctx.lineWidth = lineW + 2;
        ctx.setLineDash([]);
        strokePoly();
      }

      ctx.strokeStyle = isHoveredEdge ? '#e6ead8' : col;
      ctx.lineWidth = isHoveredEdge ? (lineW + 1) : lineW;
      ctx.setLineDash(isPlastic && absDw <= 0.02 ? [3, 2] : []);
      strokePoly();
      ctx.setLineDash([]);

      this.brainEdgeTargets.push({ idx, sy, pts });
    }

    // Draw square (I/O) & octagonal (Hidden) oscilloscope nodes
    const compact = maxCol > 18;
    const drawNode = (nodeId, colKind) => {
      const p = posMap.get(nodeId);
      if (!p) return;
      const nd = nodes[nodeId] || { n: `#${nodeId}`, v: 0 };
      const v = Math.max(-1, Math.min(1, nd.v || 0));
      const isHovered = (nodeId === this.hoveredBrainNode);
      const isDrive = nodeId >= BRAIN_SENSOR_COUNT && nodeId < BRAIN_INPUT_COUNT;
      const rad = colKind === 'hid' ? (compact ? 6 : 7) : (compact ? 3 : 4);

      // Hidden time-constant octagonal frame (larger outer ring = longer memory tau)
      if (colKind === 'hid') {
        const tau = taus[nodeId - BRAIN_INPUT_COUNT] || 0.5;
        const tauNorm = Math.max(0, Math.min(1, Math.log(tau / 0.05) / Math.log(8.0 / 0.05)));
        ctx.strokeStyle = `rgba(138, 162, 158, ${(0.35 + 0.50 * tauNorm).toFixed(2)})`;
        ctx.lineWidth = tauNorm > 0.55 ? 2 : 1;
        traceOctagon(ctx, p.x, p.y, rad + 3);
        ctx.stroke();
      }

      const absV = Math.abs(v);
      let fill = '#162329';
      if (absV > 0.04) {
        fill = v >= 0
          ? `rgba(76, 201, 232, ${(0.35 + 0.65 * absV).toFixed(2)})`
          : `rgba(232, 93, 86, ${(0.35 + 0.65 * absV).toFixed(2)})`;
      }
      ctx.fillStyle = fill;
      ctx.strokeStyle = isHovered ? '#e6ead8' : (isDrive ? '#f0b43c' : '#8aa29e');
      ctx.lineWidth = isHovered ? 2 : 1;

      if (colKind === 'hid') {
        traceOctagon(ctx, p.x, p.y, rad);
        ctx.fill();
        ctx.stroke();
      } else {
        const x0 = Math.round(p.x - rad);
        const y0 = Math.round(p.y - rad);
        const sz = rad * 2;
        ctx.fillRect(x0, y0, sz, sz);
        ctx.strokeRect(x0 + 0.5, y0 + 0.5, sz - 1, sz - 1);
      }

      // Crisp node labels
      ctx.font = compact ? '8px ui-monospace, monospace' : '9px ui-monospace, monospace';
      ctx.fillStyle = isHovered ? '#e6ead8' : (isDrive ? '#f0b43c' : '#a9beb8');
      ctx.textBaseline = 'middle';
      const shortName = (nd.n || '').replace(/^[SDO]_/, '').slice(0, 9);
      if (colKind === 'in') {
        ctx.textAlign = 'right';
        ctx.fillText(shortName, p.x - rad - 4, p.y);
      } else if (colKind === 'out') {
        ctx.textAlign = 'left';
        ctx.fillText(shortName, p.x + rad + 4, p.y);
      } else {
        ctx.textAlign = 'center';
        ctx.fillStyle = absV > 0.45 ? '#090e12' : '#e6ead8';
        ctx.fillText(String(nodeId - BRAIN_INPUT_COUNT), p.x, p.y + 0.5);
      }

      this.brainNodeTargets.push({ nodeId, x: p.x, y: p.y, rad: rad + 4, nd, colKind });
    };

    for (const id of inList) drawNode(id, 'in');
    for (const id of hidList) drawNode(id, 'hid');
    for (const id of outList) drawNode(id, 'out');
  }

  _onBrainHover(ev) {
    if (!this.brainCanvas || !this.lastData || !this.lastData.found || !this.lastData.brain) return;
    const rect = this.brainCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;

    let hitNode = -1;
    let hitNodeObj = null;
    for (const t of this.brainNodeTargets) {
      if (Math.hypot(mx - t.x, my - t.y) <= t.rad) {
        hitNode = t.nodeId;
        hitNodeObj = t;
        break;
      }
    }

    let hitEdge = -1;
    let hitEdgeObj = null;
    if (hitNode === -1) {
      let bestD = 6.0;
      for (const e of this.brainEdgeTargets) {
        const d = distPointToPolyline2D(mx, my, e.pts);
        if (d < bestD) {
          bestD = d;
          hitEdge = e.idx;
          hitEdgeObj = e;
        }
      }
    }

    if (hitNode !== this.hoveredBrainNode || hitEdge !== this.hoveredBrainEdge) {
      this.hoveredBrainNode = hitNode;
      this.hoveredBrainEdge = hitEdge;
      this._renderBrainGraph(this.lastData.brain);
    }

    if (this.elBrainHover) {
      const nodes = this.lastData.brain.nodes || [];
      if (hitNodeObj) {
        const v = hitNodeObj.nd.v || 0;
        let extra = '';
        if (hitNodeObj.colKind === 'hid') {
          const tau = (this.lastData.brain.hidden_tau || [])[hitNode - BRAIN_INPUT_COUNT];
          if (tau !== undefined) extra = ` • τ=${tau.toFixed(2)}s`;
        }
        this.elBrainHover.textContent = `${hitNodeObj.nd.n} = ${v.toFixed(3)}${extra}`;
      } else if (hitEdgeObj) {
        const sy = hitEdgeObj.sy;
        const sn = nodes[sy.s] ? nodes[sy.s].n : `#${sy.s}`;
        const dn = nodes[sy.d] ? nodes[sy.d].n : `#${sy.d}`;
        const dw = (sy.lw || 0) - (sy.bw || 0);
        const pTag = Math.abs(sy.p || 0) > 1e-4
          ? ` [${PLASTIC_RULE_NAMES[sy.r || 0]} η=${sy.p.toFixed(2)} Δ${dw >= 0 ? '+' : ''}${dw.toFixed(2)}]`
          : '';
        this.elBrainHover.textContent =
          `${sn} → ${dn} w=${(sy.lw || 0).toFixed(2)} (base ${(sy.bw || 0).toFixed(2)})${pTag}`;
      } else {
        this.elBrainHover.textContent = 'Hover node or synapse • Gold halo = learned Δw';
      }
    }
  }

  _renderBrainNodes(nodes) {
    if (!this.elBrainNodes) return;
    let lo = 0, hi = BRAIN_SENSOR_COUNT;
    if (this.activeBank === 'drives') {
      lo = BRAIN_SENSOR_COUNT;
      hi = BRAIN_INPUT_COUNT;
    } else if (this.activeBank === 'hidden') {
      lo = BRAIN_INPUT_COUNT;
      hi = BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT;
    } else if (this.activeBank === 'outputs') {
      lo = BRAIN_INPUT_COUNT + BRAIN_HIDDEN_COUNT;
      hi = BRAIN_TOTAL_NODES;
    }

    const slice = nodes.slice(lo, hi);
    const html = slice.map((r) => {
      const clamped = Math.max(-1, Math.min(1, r.v));
      const left = clamped >= 0 ? 50 : 50 + clamped * 50;
      const width = Math.abs(clamped) * 50;
      const barCol = clamped >= 0 ? '#4cc9e8' : '#e85d56';
      return `<div class="reg-row">
        <div class="reg-top"><span class="reg-name">${r.n}</span><span class="reg-val">${r.v.toFixed(3)}</span></div>
        <div class="reg-bar"><div class="reg-bar-fill" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%;background:${barCol}"></div></div>
      </div>`;
    }).join('');
    this.elBrainNodes.innerHTML = html;
  }
}
