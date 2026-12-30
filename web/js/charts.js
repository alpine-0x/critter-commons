// Live Ecology & Phylogeny Analytics Charts (90s Field-Station Stepped Pixel Oscilloscope).

const MAX_HISTORY = 240;

const TROPHIC_SERIES = [
  { label: 'Auto', color: '#58c472' },
  { label: 'Herb', color: '#4cc9e8' },
  { label: 'Omni', color: '#f0b43c' },
  { label: 'Carn', color: '#e85d56' },
  { label: 'Para', color: '#b68be8' },
  { label: 'Scav', color: '#e08b4c' },
];

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.floor(rect.width || 340));
  const h = Math.max(90, Math.floor(rect.height || 115));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = '#0a1014';
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawGrid(ctx, w, h, maxLabel, minLabel = '0') {
  ctx.strokeStyle = '#14232a';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i <= 3; ++i) {
    const y = Math.round((h - 14) * (i / 4) + 6) + 0.5;
    ctx.moveTo(4, y);
    ctx.lineTo(w - 4, y);
  }
  // Vertical time grid ticks
  for (let x = 44; x < w - 8; x += 48) {
    ctx.moveTo(x + 0.5, 6);
    ctx.lineTo(x + 0.5, h - 6);
  }
  ctx.stroke();

  // Sharp Y-axis spine and tick notches
  ctx.strokeStyle = '#2d4550';
  ctx.beginPath();
  ctx.moveTo(3.5, 6);
  ctx.lineTo(3.5, h - 6);
  for (let i = 0; i <= 4; ++i) {
    const y = Math.round((h - 14) * (i / 4) + 6) + 0.5;
    ctx.moveTo(2, y);
    ctx.lineTo(7, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#8aa29e';
  ctx.font = '9px ui-monospace, monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(maxLabel, 9, 4);
  ctx.textBaseline = 'bottom';
  ctx.fillText(minLabel, 9, h - 3);
}

function drawLineSeries(ctx, w, h, samples, getter, color, maxVal, dashed = false) {
  if (samples.length < 2 || maxVal <= 0) return;
  const padTop = 10;
  const padBot = 8;
  const plotH = h - padTop - padBot;
  const dx = (w - 10) / Math.max(1, samples.length - 1);

  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.setLineDash(dashed ? [4, 2] : []);
  ctx.beginPath();
  let prevY = 0;
  for (let i = 0; i < samples.length; ++i) {
    const v = Math.max(0, getter(samples[i]));
    const x = Math.round(5 + i * dx) + 0.5;
    const y = Math.round(padTop + plotH * (1 - Math.min(1, v / maxVal))) + 0.5;
    if (i === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, prevY);
      ctx.lineTo(x, y);
    }
    prevY = y;
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

export class EcologyCharts {
  constructor(onLocateSpecies) {
    this.onLocateSpecies = onLocateSpecies;
    this.history = [];
    this.phylogeny = null;

    this.cPop = document.getElementById('chart-pop');
    this.cMatter = document.getElementById('chart-matter');
    this.cTrophic = document.getElementById('chart-trophic');
    this.cTraits = document.getElementById('chart-traits');
    this.cSocial = document.getElementById('chart-social');
    this.cCognition = document.getElementById('chart-cognition');
    this.cObjects = document.getElementById('chart-objects');
    this.cPhylo = document.getElementById('chart-phylo');

    this.legPop = document.getElementById('ch-pop-legend');
    this.legMatter = document.getElementById('ch-mat-legend');
    this.legTrophic = document.getElementById('ch-troph-legend');
    this.legTraits = document.getElementById('ch-trait-legend');
    this.legSocial = document.getElementById('ch-social-legend');
    this.legCognition = document.getElementById('ch-cog-legend');
    this.legObjects = document.getElementById('ch-obj-legend');
    this.elPhyloSummary = document.getElementById('phylo-summary');
    this.elCladeTbody = document.getElementById('clade-tbody');
  }

  reset() {
    this.history = [];
    this.phylogeny = null;
    this.renderAll();
  }

  setHistory(samples) {
    this.history = Array.isArray(samples) ? samples.slice(-MAX_HISTORY) : [];
    this.renderAll();
  }

  pushSample(sample) {
    if (this.history.length > 0 && this.history[this.history.length - 1].tick === sample.tick) {
      this.history[this.history.length - 1] = sample;
    } else {
      this.history.push(sample);
      if (this.history.length > MAX_HISTORY) {
        this.history.shift();
      }
    }
    this.renderCharts();
  }

  updatePhylogeny(data) {
    this.phylogeny = data;
    this.renderPhylogeny();
  }

  renderAll() {
    this.renderCharts();
    this.renderPhylogeny();
  }

  renderCharts() {
    const hist = this.history;
    const latest = hist.length > 0 ? hist[hist.length - 1] : null;

    // 1. Population & States
    {
      const { ctx, w, h } = setupCanvas(this.cPop);
      let maxV = 10;
      for (const s of hist) maxV = Math.max(maxV, s.alive || 0);
      maxV *= 1.1;
      drawGrid(ctx, w, h, Math.round(maxV).toString());
      drawLineSeries(ctx, w, h, hist, (s) => s.alive, '#4cc9e8', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.spores, '#58c472', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.dormant, '#8aa29e', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.latched, '#b68be8', maxV);
      if (latest) {
        const mfCnt = latest.micro_fauna || 0;
        const airCnt = latest.habitat_aerial || 0;
        this.legPop.innerHTML =
          `<span style="color:#4cc9e8">Alive:${latest.alive}</span> ` +
          `<span style="color:#8fd9ee">Air:${airCnt}</span> ` +
          `<span style="color:#b68be8">Micro:${mfCnt}</span> ` +
          `<span style="color:#58c472">Sp:${latest.spores}</span>`;
      }
    }

    // 2. Matter & Biomass Balance
    {
      const { ctx, w, h } = setupCanvas(this.cMatter);
      let maxV = 10;
      for (const s of hist) maxV = Math.max(maxV, s.total_matter || 0);
      maxV *= 1.1;
      drawGrid(ctx, w, h, maxV.toFixed(0));
      drawLineSeries(ctx, w, h, hist, (s) => s.total_matter, '#e6ead8', maxV, true);
      drawLineSeries(ctx, w, h, hist, (s) => s.dissolved, '#4cc9e8', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.plant, '#58c472', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.detritus, '#e08b4c', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.entity_bio, '#e85d56', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.micro_bio || 0, '#b68be8', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.world_objects_bio || 0, '#f0b43c', maxV);
      if (latest) {
        this.legMatter.innerHTML =
          `<span style="color:#4cc9e8">N</span> ` +
          `<span style="color:#58c472">P</span> ` +
          `<span style="color:#e08b4c">D</span> ` +
          `<span style="color:#e85d56">Bio</span> ` +
          `<span style="color:#b68be8">Mic</span> ` +
          `<span style="color:#f0b43c">Obj</span> ` +
          `<span style="color:#e6ead8">Σ=${latest.total_matter.toFixed(0)}</span>`;
      }
    }

    // 3. Trophic Breakdown (Stepped Pixel Stacked Area)
    {
      const { ctx, w, h } = setupCanvas(this.cTrophic);
      const padTop = 10, padBot = 8, plotH = h - padTop - padBot;
      drawGrid(ctx, w, h, '100%');
      if (hist.length >= 2) {
        const dx = (w - 10) / Math.max(1, hist.length - 1);
        const prevTop = new Float32Array(hist.length);
        for (let k = 0; k < TROPHIC_SERIES.length; ++k) {
          const nextTop = new Float32Array(hist.length);
          for (let i = 0; i < hist.length; ++i) {
            const arr = hist[i].trophic || [0, 0, 0, 0, 0, 0];
            const tot = Math.max(1, arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5]);
            nextTop[i] = prevTop[i] + (arr[k] || 0) / tot;
          }
          ctx.fillStyle = TROPHIC_SERIES[k].color;
          ctx.globalAlpha = 0.78;
          ctx.beginPath();
          let prevY = 0;
          for (let i = 0; i < hist.length; ++i) {
            const x = Math.round(5 + i * dx);
            const y = Math.round(padTop + plotH * (1 - Math.min(1, nextTop[i])));
            if (i === 0) ctx.moveTo(x, y);
            else {
              ctx.lineTo(x, prevY);
              ctx.lineTo(x, y);
            }
            prevY = y;
          }
          for (let i = hist.length - 1; i >= 0; --i) {
            const x = Math.round(5 + i * dx);
            const y = Math.round(padTop + plotH * (1 - Math.min(1, prevTop[i])));
            if (i < hist.length - 1) ctx.lineTo(x, prevY);
            ctx.lineTo(x, y);
            prevY = y;
          }
          ctx.closePath();
          ctx.fill();
          ctx.globalAlpha = 1.0;
          prevTop.set(nextTop);
        }
      }
      if (latest && latest.trophic) {
        const t = latest.trophic;
        this.legTrophic.innerHTML = TROPHIC_SERIES
          .map((s, idx) => `<span style="color:${s.color}">${s.label}:${t[idx] || 0}</span>`)
          .join(' ');
      }
    }

    // 4. Evolved Trait Trends (normalized [0..1])
    {
      const { ctx, w, h } = setupCanvas(this.cTraits);
      drawGrid(ctx, w, h, '1.0');
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_diet || 0, '#e85d56', 1.0);
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_tox_res || 0, '#b68be8', 1.0);
      drawLineSeries(ctx, w, h, hist, (s) => (s.mean_cells || 0) / 16.0, '#58c472', 1.0);
      drawLineSeries(ctx, w, h, hist, (s) => (s.mean_gp_len || 0) / 80.0, '#4cc9e8', 1.0);
      drawLineSeries(ctx, w, h, hist, (s) => (s.mean_mut || 0) * 3.0, '#f0b43c', 1.0);
      if (latest) {
        this.legTraits.innerHTML =
          `<span style="color:#e85d56">Diet:${(latest.mean_diet || 0).toFixed(2)}</span> ` +
          `<span style="color:#58c472">Cells:${(latest.mean_cells || 0).toFixed(1)}</span> ` +
          `<span style="color:#4cc9e8">Syn:${(latest.mean_gp_len || 0).toFixed(0)}</span>`;
      }
    }

    // 5. Social Dynamics
    if (this.cSocial) {
      const { ctx, w, h } = setupCanvas(this.cSocial);
      drawGrid(ctx, w, h, '1.0');
      drawLineSeries(
        ctx, w, h, hist,
        (s) => (s.alive > 0 ? (s.grouped_entities || 0) / s.alive : 0),
        '#4cc9e8', 1.0
      );
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_sociability || 0, '#f0b43c', 1.0);
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_pack_coord || 0, '#e85d56', 1.0);
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_parental_care || 0, '#58c472', 1.0);
      drawLineSeries(
        ctx, w, h, hist,
        (s) => (s.alive > 0 ? Math.min(1, ((s.alphas || 0) * 4) / s.alive) : 0),
        '#e6ead8', 1.0, true
      );
      if (latest && this.legSocial) {
        const grpPct = latest.alive > 0 ? Math.round(((latest.grouped_entities || 0) / latest.alive) * 100) : 0;
        this.legSocial.innerHTML =
          `<span style="color:#4cc9e8">Grp:${latest.active_groups || 0}(${grpPct}%)</span> ` +
          `<span style="color:#f0b43c">α:${latest.alphas || 0}</span> ` +
          `<span style="color:#58c472">Juv:${latest.bonded_juveniles || 0}</span> ` +
          `<span style="color:#e85d56">Pk:${latest.pack_kills || 0}</span>`;
      }
    }

    // 6. Cognition, Plasticity & Courtship
    if (this.cCognition) {
      const { ctx, w, h } = setupCanvas(this.cCognition);
      let maxV = 1.0;
      for (const s of hist) {
        maxV = Math.max(
          maxV,
          s.mean_plastic_delta || 0,
          s.mean_mate_selectivity || 0,
          s.mean_courtship_score || 0
        );
      }
      drawGrid(ctx, w, h, maxV.toFixed(2));
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_plastic_delta || 0, '#f0b43c', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_courtship_score || 0, '#e879b9', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.mean_mate_selectivity || 0, '#b68be8', maxV, true);
      if (latest && this.legCognition) {
        this.legCognition.innerHTML =
          `<span style="color:#f0b43c">Δw:${(latest.mean_plastic_delta || 0).toFixed(2)}</span> ` +
          `<span style="color:#e879b9">Crt:${latest.courtship_matings || 0}</span> ` +
          `<span style="color:#b68be8">Sel:${(latest.mean_mate_selectivity || 0).toFixed(2)}</span> ` +
          `<span style="color:#58c472">Cult:${latest.cultural_imitations || 0}</span>`;
      }
    }

    // 7. World Objects, Active Vocal/Bio Effects & Symbiosis
    if (this.cObjects) {
      const { ctx, w, h } = setupCanvas(this.cObjects);
      let maxV = 8;
      for (const s of hist) {
        maxV = Math.max(
          maxV,
          s.carcasses || 0,
          s.eggs || 0,
          s.active_acoustics || 0,
          s.active_effects || 0
        );
      }
      maxV *= 1.1;
      drawGrid(ctx, w, h, Math.round(maxV).toString());
      drawLineSeries(ctx, w, h, hist, (s) => s.carcasses || 0, '#e08b4c', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.eggs || 0, '#f0b43c', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.active_acoustics || 0, '#4cc9e8', maxV);
      drawLineSeries(ctx, w, h, hist, (s) => s.active_effects || 0, '#b68be8', maxV);
      if (latest && this.legObjects) {
        this.legObjects.innerHTML =
          `<span style="color:#e08b4c">Carc:${latest.carcasses || 0}</span> ` +
          `<span style="color:#f0b43c">Egg:${latest.eggs || 0}</span> ` +
          `<span style="color:#4cc9e8">Ac:${latest.active_acoustics || 0}</span> ` +
          `<span style="color:#b68be8">Fx:${latest.active_effects || 0}</span> ` +
          `<span style="color:#58c472">Cln:${latest.symbiotic_cleanings || 0}</span>`;
      }
    }
  }

  renderPhylogeny() {
    const data = this.phylogeny;
    const { ctx, w, h } = setupCanvas(this.cPhylo);

    if (!data || !data.clades || data.clades.length === 0) {
      this.elPhyloSummary.textContent = '0 clades';
      this.elCladeTbody.innerHTML = '';
      return;
    }

    this.elPhyloSummary.textContent = `${data.extant} extant / ${data.total} total`;
    const clades = data.clades;

    // Subtle crisp timeline grid
    ctx.strokeStyle = '#14232a';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 22; x < w - 10; x += 48) {
      ctx.moveTo(x + 0.5, 6);
      ctx.lineTo(x + 0.5, h - 6);
    }
    ctx.stroke();

    // Draw clade timeline & parent-branch tree (top 28 clades by importance)
    const treeClades = clades.slice(0, 28);
    const maxTick = Math.max(10, data.tick || 10);
    const padL = 24, padR = 10, padT = 8, padB = 10;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const rowH = plotH / Math.max(1, treeClades.length);

    const yById = new Map();
    treeClades.forEach((c, idx) => {
      yById.set(c.id, Math.round(padT + (idx + 0.5) * rowH));
    });

    const xOfTick = (t) => Math.round(padL + (Math.min(maxTick, Math.max(0, t)) / maxTick) * plotW);

    // Draw vertical parent -> daughter clade branch connectors
    ctx.strokeStyle = '#354c54';
    ctx.lineWidth = 1;
    for (const c of treeClades) {
      if (c.parent > 0 && yById.has(c.parent)) {
        const x = xOfTick(c.founded) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, yById.get(c.parent) + 0.5);
        ctx.lineTo(x, yById.get(c.id) + 0.5);
        ctx.stroke();
      }
    }

    // Draw horizontal clade lifespans
    for (const c of treeClades) {
      const y = yById.get(c.id);
      const x0 = xOfTick(c.founded);
      const x1 = xOfTick(c.alive > 0 ? maxTick : (c.extinct || maxTick));
      const [r, g, b] = c.rgb || [0.3, 0.8, 0.5];
      const col = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;

      const barH = Math.max(2, Math.min(4, Math.round(Math.log2((c.alive || 1) + 1) * 0.9)));
      ctx.fillStyle = col;
      ctx.globalAlpha = c.alive > 0 ? 0.95 : 0.35;
      ctx.fillRect(x0, y - (barH >> 1), Math.max(2, x1 - x0), barH);

      ctx.globalAlpha = 0.88;
      ctx.fillStyle = '#e6ead8';
      ctx.font = '8px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`S${c.id}`, padL - 3, y);
    }
    ctx.globalAlpha = 1.0;

    // Render interactive clade table
    this.elCladeTbody.innerHTML = clades.slice(0, 60).map((c) => {
      const [r, g, b] = c.rgb || [0.3, 0.8, 0.5];
      const sw = `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
      const cls = c.alive === 0 ? 'extinct' : '';
      return `<tr class="${cls}" data-sid="${c.id}" title="Click to locate living member of Species ${c.id}">
        <td><span class="swatch" style="background:${sw};width:9px;height:9px;margin-right:4px"></span>#${c.id}</td>
        <td>${c.parent > 0 ? '#' + c.parent : '—'}</td>
        <td>${c.alive}</td>
        <td>${c.peak}</td>
        <td>${c.gen}</td>
        <td>${c.diet.toFixed(2)}</td>
      </tr>`;
    }).join('');

    this.elCladeTbody.querySelectorAll('tr').forEach((row) => {
      row.addEventListener('click', () => {
        const sid = Number(row.dataset.sid);
        if (sid > 0 && this.onLocateSpecies) {
          this.onLocateSpecies(sid);
        }
      });
    });
  }
}
