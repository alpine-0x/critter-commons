// Deep 3D Creature Inspector, Interactive 3D Limb-Tree Preview & GP Bytecode Debugger.
import { BIOME_NAMES, CELL_COLORS, CELL_NAMES, SEX_NAMES, SOCIAL_ROLE_NAMES } from './protocol.js';

const VISION_CLASS_NAMES = ['None', 'Creature', 'Spore', 'Rock', 'Food'];
const VISION_REL_NAMES = ['None', 'Kin', 'Groupmate', 'Alpha', 'Prey/Threat'];
const GP_CHANNEL_NAMES = ['CPG', 'Pitch/Hop', 'Action'];

function distPointToSeg2D(px, py, ax, ay, bx, by) {
  const vx = bx - ax, vy = by - ay;
  const wx = px - ax, wy = py - ay;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-6) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lenSq));
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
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
    this.elGpMeta = document.getElementById('insp-gp-meta');
    this.elGpCode = document.getElementById('insp-gp-code');
    this.elGpRegs = document.getElementById('insp-gp-regs');
    this.elCellHover = document.getElementById('insp-cell-hover');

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

    // 3D interactive preview camera state
    this.previewYaw = -0.65;
    this.previewPitch = 0.42;
    this._dragging = false;
    this._lastDrag = { x: 0, y: 0 };

    this.activeBank = 'sensors';
    this.lastData = null;
    this.lastCodeSig = '';

    document.querySelectorAll('.reg-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.reg-tab').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.activeBank = btn.dataset.bank;
        if (this.lastData && this.lastData.found) {
          this._renderRegs(this.lastData.gp.regs);
        }
      });
    });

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
    this.lastCodeSig = '';
    this.hoveredSegK = -1;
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
    if (data.vision && data.vision.target_class > 0) {
      const cls = VISION_CLASS_NAMES[data.vision.target_class] || 'Unknown';
      const rel = data.vision.social_rel > 0 ? ` (${VISION_REL_NAMES[data.vision.social_rel] || ''})` : '';
      badges.push(`Sees ${cls}${rel} d=${data.vision.distance.toFixed(2)}`);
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
    ];
    if ((data.wing_area || 0) > 0.1) {
      items.push(['Wing Area', `${data.wing_area.toFixed(1)}`]);
      items.push(['Wing Load', `${(data.wing_loading || 0).toFixed(4)}`]);
    }
    this.elTraits.innerHTML = items
      .map(([k, v]) => `<div class="trait-item"><span>${k}</span><span>${v}</span></div>`)
      .join('');

    // 3D Rotatable Limb-Tree Anatomy Preview
    this._renderAnatomy3D(data.cells || []);

    // Linear GP disassembly (only rewrite DOM if program changed)
    const gp = data.gp || { length: 0, steps: 0, end_pc: 0, code: [], regs: [] };
    this.elGpMeta.textContent = `${gp.length} inst • ${gp.steps} steps • PC=${gp.end_pc}`;
    const sig = `${data.id}:${gp.length}:${gp.code.join('\n')}`;
    if (sig !== this.lastCodeSig) {
      this.lastCodeSig = sig;
      this.elGpCode.textContent = gp.code.length > 0 ? gp.code.join('\n') : '(empty GP program)';
    }

    this._renderRegs(gp.regs || []);
  }

  _project3D(x, y, z, cx, cy, scale, maxExt = 18.0) {
    // Rotate by previewYaw around Z, then view from elevation previewPitch above horizon
    const cyaw = Math.cos(this.previewYaw), syaw = Math.sin(this.previewYaw);
    const cp = Math.cos(this.previewPitch), sp = Math.sin(this.previewPitch);

    const rx = x * cyaw - y * syaw;
    const ry = x * syaw + y * cyaw;
    const rz = z;

    // At pitch=0: +Z is screen UP, -Y is toward viewer. At pitch=+PI/2: top-down (+Y up, +Z toward viewer).
    const sx3 = rx;
    const sy3 = rz * cp + ry * sp;
    const depth = -ry * cp + rz * sp;

    // Gentle scale-invariant perspective foreshortening
    const camDist = Math.max(48.0, maxExt * 4.5);
    const persp = camDist / Math.max(camDist * 0.25, camDist - depth);
    return {
      x: cx + sx3 * scale * persp,
      y: cy - sy3 * scale * persp,
      depth,
      persp,
    };
  }

  _renderAnatomy3D(segs) {
    const canvas = this.anatomyCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width || 320));
    const h = Math.max(150, Math.floor(rect.height || 195));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }

    const ctx = this.anatomyCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    this.anatomyHitTargets = [];

    if (!segs || segs.length === 0) return;

    // Determine bounding extent across all grown segments
    let maxExt = 5.5;
    for (const s of segs) {
      if (!s.grown) continue;
      const r = Math.max(s.rx || 1, s.ry || 1);
      const dj = Math.hypot(s.jx || 0, s.jy || 0, s.jz || 0) + r;
      const dt = Math.hypot(s.tx || 0, s.ty || 0, s.tz || 0) + r;
      maxExt = Math.max(maxExt, dj, dt);
    }
    const cx = w * 0.5;
    const cy = h * 0.52;
    const scale = Math.min(w * 0.42, h * 0.42) / maxExt;

    // Subtle 3D reference ground ring at z = -maxExt * 0.45
    const gz = -maxExt * 0.42;
    ctx.strokeStyle = 'rgba(125, 211, 252, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 24; ++i) {
      const a = (i / 24) * Math.PI * 2;
      const gp = this._project3D(Math.cos(a) * maxExt * 0.9, Math.sin(a) * maxExt * 0.9, gz, cx, cy, scale, maxExt);
      if (i === 0) ctx.moveTo(gp.x, gp.y);
      else ctx.lineTo(gp.x, gp.y);
    }
    ctx.stroke();

    // Build depth-sorted draw list of 3D segments
    const items = [];
    for (const s of segs) {
      if (!s.grown) continue;
      const pJ = this._project3D(s.jx || 0, s.jy || 0, s.jz || 0, cx, cy, scale, maxExt);
      const pT = this._project3D(s.tx || 0, s.ty || 0, s.tz || 0, cx, cy, scale, maxExt);
      const avgDepth = 0.5 * (pJ.depth + pT.depth);
      const avgRad = 0.5 * ((s.rx || 1.2) + (s.ry || 1.2)) * scale * 0.5 * (pJ.persp + pT.persp);
      items.push({ seg: s, pJ, pT, avgDepth, avgRad });
    }
    items.sort((a, b) => a.avgDepth - b.avgDepth);

    for (const it of items) {
      const s = it.seg;
      const col = CELL_COLORS[s.type] || '#94a3b8';
      const hpFrac = Math.max(0, Math.min(1, (s.hp || 0) / Math.max(s.max_hp || 1, 1e-4)));
      const isHovered = s.k === this.hoveredSegK;
      const wPx = Math.max(3.5, it.avgRad * 1.65);

      this.anatomyHitTargets.push({
        ax: it.pJ.x, ay: it.pJ.y,
        bx: it.pT.x, by: it.pT.y,
        hitR: Math.max(7, wPx * 0.65),
        seg: s,
      });

      // Outer outline / highlight
      ctx.lineCap = 'round';
      ctx.strokeStyle = isHovered
        ? '#ffffff'
        : (hpFrac < 0.5 ? '#fb7185' : 'rgba(10, 18, 28, 0.85)');
      ctx.lineWidth = wPx + (isHovered ? 3.5 : 2.2);
      ctx.beginPath();
      ctx.moveTo(it.pJ.x, it.pJ.y);
      ctx.lineTo(it.pT.x, it.pT.y);
      ctx.stroke();

      // Main colored segment body
      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.35 + 0.65 * hpFrac;
      ctx.lineWidth = wPx;
      ctx.beginPath();
      ctx.moveTo(it.pJ.x, it.pJ.y);
      ctx.lineTo(it.pT.x, it.pT.y);
      ctx.stroke();

      // Specular highlight stripe along segment spine
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.32)';
      ctx.lineWidth = Math.max(1.2, wPx * 0.25);
      ctx.beginPath();
      ctx.moveTo(it.pJ.x, it.pJ.y);
      ctx.lineTo(it.pT.x, it.pT.y);
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      // Joint ball
      ctx.fillStyle = s.k === 0 ? '#fef3c7' : '#e2e8f0';
      ctx.beginPath();
      ctx.arc(it.pJ.x, it.pJ.y, Math.max(2.0, wPx * 0.26), 0, Math.PI * 2);
      ctx.fill();

      // Eye pupil marker on Eye segments
      if (s.type === 5) {
        ctx.fillStyle = '#090d16';
        ctx.beginPath();
        ctx.arc(it.pT.x, it.pT.y, Math.max(2.4, wPx * 0.36), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 3D Axis Orientation Gizmo (bottom-left: FWD +X cyan, UP +Z green)
    const gx = 28, gy = h - 22;
    const gLen = 16;
    const o = this._project3D(0, 0, 0, gx, gy, 1, 20);
    const fx = this._project3D(gLen, 0, 0, gx, gy, 1, 20);
    const fy = this._project3D(0, gLen, 0, gx, gy, 1, 20);
    const fz = this._project3D(0, 0, gLen, gx, gy, 1, 20);

    const drawAxis = (p, color, lbl) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(o.x, o.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = '9px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, p.x + (p.x - o.x) * 0.35, p.y + (p.y - o.y) * 0.35);
    };
    drawAxis(fx, '#38bdf8', 'FWD');
    drawAxis(fy, '#f472b6', 'L');
    drawAxis(fz, '#34d399', 'UP');

    // Segment count summary top-right
    const grownCnt = items.length;
    ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
    ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(`${grownCnt}/${segs.length} segs`, w - 8, 6);
  }

  _onAnatomyHover(ev) {
    const rect = this.anatomyCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;

    // Check front-most hit first (reverse of depth-sorted draw order)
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
        : (flat > 1.6 ? 'Fin' : (len / Math.max(rx, ry, 0.1) > 2.6 ? 'Leg' : 'Body'));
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

  _renderRegs(regs) {
    let lo = 0, hi = 44;
    if (this.activeBank === 'memory') { lo = 44; hi = 60; }
    else if (this.activeBank === 'outputs') { lo = 60; hi = 80; }

    const slice = regs.slice(lo, hi);
    const html = slice.map((r) => {
      const clamped = Math.max(-1, Math.min(1, r.v));
      const left = clamped >= 0 ? 50 : 50 + clamped * 50;
      const width = Math.abs(clamped) * 50;
      const barCol = clamped >= 0 ? '#38bdf8' : '#fb7185';
      return `<div class="reg-row">
        <div class="reg-top"><span class="reg-name">${r.n}</span><span class="reg-val">${r.v.toFixed(3)}</span></div>
        <div class="reg-bar"><div class="reg-bar-fill" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%;background:${barCol}"></div></div>
      </div>`;
    }).join('');
    this.elGpRegs.innerHTML = html;
  }
}
