// Deep Creature Inspector & Linear GP Bytecode Debugger UI.
import { CELL_COLORS, CELL_NAMES } from './protocol.js';

const VISION_CLASS_NAMES = ['None', 'Creature', 'Spore', 'Rock', 'Food'];

export class CreatureInspector {
  constructor() {
    this.elEmpty = document.getElementById('insp-empty');
    this.elBody = document.getElementById('insp-body');
    this.elSwatch = document.getElementById('insp-swatch');
    this.elId = document.getElementById('insp-id');
    this.elSpecies = document.getElementById('insp-species');
    this.elGen = document.getElementById('insp-gen');
    this.elSub = document.getElementById('insp-sub');
    this.elBadges = document.getElementById('insp-badges');
    this.elTraits = document.getElementById('insp-traits');
    this.elGpMeta = document.getElementById('insp-gp-meta');
    this.elGpCode = document.getElementById('insp-gp-code');
    this.elGpRegs = document.getElementById('insp-gp-regs');
    this.elCellHover = document.getElementById('insp-cell-hover');

    this.barEnergy = document.getElementById('bar-energy');
    this.txtEnergy = document.getElementById('txt-energy');
    this.barHp = document.getElementById('bar-hp');
    this.txtHp = document.getElementById('txt-hp');
    this.barToxin = document.getElementById('bar-toxin');
    this.txtToxin = document.getElementById('txt-toxin');
    this.barBio = document.getElementById('bar-bio');
    this.txtBio = document.getElementById('txt-bio');

    this.anatomyCanvas = document.getElementById('anatomy-canvas');
    this.anatomyCtx = this.anatomyCanvas.getContext('2d');
    this.anatomyHitTargets = [];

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

    this.anatomyCanvas.addEventListener('mousemove', (ev) => this._onAnatomyHover(ev));
    this.anatomyCanvas.addEventListener('mouseleave', () => {
      this.elCellHover.textContent = 'Hover a cell';
    });
  }

  clear(msg = null) {
    this.lastData = null;
    this.lastCodeSig = '';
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
    const spd = Math.hypot(data.vx || 0, data.vy || 0);
    this.elSub.textContent = `Age ${data.age_ticks}t • Parent #${data.parent_id} • v=${spd.toFixed(1)} • m=${data.mass.toFixed(1)}`;

    const ePct = Math.max(0, Math.min(100, (data.energy / Math.max(data.max_energy, 1e-4)) * 100));
    const hPct = Math.max(0, Math.min(100, (data.hp / Math.max(data.max_hp, 1e-4)) * 100));
    const tPct = Math.max(0, Math.min(100, (data.toxin / 20.0) * 100));
    const bPct = Math.max(0, Math.min(100, (data.biomass / 12.0) * 100));

    this.barEnergy.style.width = `${ePct.toFixed(1)}%`;
    this.txtEnergy.textContent = `${data.energy.toFixed(1)}/${data.max_energy.toFixed(1)}`;
    this.barHp.style.width = `${hPct.toFixed(1)}%`;
    this.txtHp.textContent = `${data.hp.toFixed(1)}/${data.max_hp.toFixed(1)}`;
    this.barToxin.style.width = `${tPct.toFixed(1)}%`;
    this.txtToxin.textContent = data.toxin.toFixed(2);
    this.barBio.style.width = `${bPct.toFixed(1)}%`;
    this.txtBio.textContent = data.biomass.toFixed(2);

    // Status badges
    const badges = [];
    if ((data.flags & 2) !== 0) badges.push('Dormant');
    if ((data.flags & 8) !== 0) badges.push('Spore');
    if (data.latch_type === 1) badges.push('Rock Anchored');
    if (data.latch_type === 2) badges.push('Host Parasite');
    if (data.vision && data.vision.target_class > 0) {
      const cls = VISION_CLASS_NAMES[data.vision.target_class] || 'Unknown';
      badges.push(`Sees ${cls} d=${data.vision.distance.toFixed(2)}`);
    }
    this.elBadges.innerHTML = badges.map((b) => `<span class="tag">${b}</span>`).join('');

    // Traits
    const tr = data.traits || {};
    const dietLabel = tr.diet < 0.3 ? 'Herb' : (tr.diet < 0.65 ? 'Omni' : 'Carn');
    const items = [
      ['Diet', `${tr.diet.toFixed(2)} (${dietLabel})`],
      ['Toxin Res', `${(tr.toxin_resistance * 100).toFixed(0)}%`],
      ['Temp Pref', `${tr.temp_preference.toFixed(1)}°C`],
      ['Mut Rate', tr.mutation_rate.toFixed(3)],
      ['Sex Bias', `${(tr.mating_preference * 100).toFixed(0)}%`],
      ['Clutch', `${(tr.offspring_energy_share * 100).toFixed(0)}%`],
      ['Repro Thr', `${(tr.repro_energy_ratio * 100).toFixed(0)}%`],
      ['Symmetry', tr.bilateral ? 'Bilateral' : 'Asym'],
    ];
    this.elTraits.innerHTML = items
      .map(([k, v]) => `<div class="trait-item"><span>${k}</span><span>${v}</span></div>`)
      .join('');

    // Anatomy diagram
    this._renderAnatomy(data.cells || []);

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

  _renderAnatomy(cells) {
    const canvas = this.anatomyCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width || 320));
    const h = Math.max(140, Math.floor(rect.height || 185));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }

    const ctx = this.anatomyCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    this.anatomyHitTargets = [];

    if (cells.length === 0) return;

    // Project axial (q, r) to 2D unit hex coordinates
    const pts = cells.map((c) => ({
      ...c,
      ux: c.q + 0.5 * c.r,
      uy: 0.8660254 * c.r,
    }));

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of pts) {
      minX = Math.min(minX, p.ux);
      maxX = Math.max(maxX, p.ux);
      minY = Math.min(minY, p.uy);
      maxY = Math.max(maxY, p.uy);
    }
    const spanX = Math.max(1.8, (maxX - minX) + 1.6);
    const spanY = Math.max(1.8, (maxY - minY) + 1.6);
    const scale = Math.min((w - 28) / spanX, (h - 24) / spanY, 38);
    const cx = w * 0.5 - ((minX + maxX) * 0.5) * scale;
    const cy = h * 0.5 - ((minY + maxY) * 0.5) * scale;
    const rHex = scale * 0.48;

    // Forward (+X) heading arrow
    ctx.strokeStyle = 'rgba(125, 211, 252, 0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(12, h - 12);
    ctx.lineTo(38, h - 12);
    ctx.lineTo(33, h - 15);
    ctx.moveTo(38, h - 12);
    ctx.lineTo(33, h - 9);
    ctx.stroke();
    ctx.fillStyle = 'rgba(125, 211, 252, 0.55)';
    ctx.font = '9px ui-monospace, monospace';
    ctx.fillText('FWD', 42, h - 9);

    for (const p of pts) {
      const sx = cx + p.ux * scale;
      const sy = cy + p.uy * scale;
      this.anatomyHitTargets.push({ x: sx, y: sy, r: rHex, cell: p });

      const col = CELL_COLORS[p.type] || '#94a3b8';
      ctx.beginPath();
      for (let v = 0; v < 6; ++v) {
        const ang = (Math.PI / 6) + v * (Math.PI / 3);
        const vx = sx + Math.cos(ang) * rHex;
        const vy = sy + Math.sin(ang) * rHex;
        if (v === 0) ctx.moveTo(vx, vy);
        else ctx.lineTo(vx, vy);
      }
      ctx.closePath();

      if (p.grown) {
        const hpFrac = Math.max(0, Math.min(1, p.hp / Math.max(p.max_hp, 1e-4)));
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.28 + 0.68 * hpFrac;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = hpFrac < 0.5 ? '#fb7185' : 'rgba(240, 249, 255, 0.65)';
        ctx.lineWidth = p.k === 0 ? 2.2 : 1.2;
        ctx.stroke();

        // Orientation tick
        const oriAng = p.ori * (Math.PI / 3);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx + Math.cos(oriAng) * rHex * 0.72, sy + Math.sin(oriAng) * rHex * 0.72);
        ctx.stroke();

        // Short cell letter
        ctx.fillStyle = '#070d14';
        ctx.font = `bold ${Math.max(8, Math.floor(rHex * 0.62))}px ui-monospace, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const abbrev = (CELL_NAMES[p.type] || '?').slice(0, 2).toUpperCase();
        ctx.fillText(abbrev, sx, sy);
      } else {
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  _onAnatomyHover(ev) {
    const rect = this.anatomyCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    for (const t of this.anatomyHitTargets) {
      if (Math.hypot(mx - t.x, my - t.y) <= t.r) {
        const c = t.cell;
        const st = c.grown ? `HP ${c.hp.toFixed(1)}/${c.max_hp.toFixed(1)}` : 'Ungrown';
        this.elCellHover.textContent = `${c.name} (${c.q},${c.r}) ${st}`;
        return;
      }
    }
    this.elCellHover.textContent = 'Hover a cell';
  }

  _renderRegs(regs) {
    let lo = 0, hi = 32;
    if (this.activeBank === 'memory') { lo = 32; hi = 48; }
    else if (this.activeBank === 'outputs') { lo = 48; hi = 64; }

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
