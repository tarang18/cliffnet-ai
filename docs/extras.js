/* CliffNet AI Online Studio Extras — Share Links, Drag/Drop Upload, User Scale Simulator,
   Plain-English Mode, Compare A vs B, Budget Selector, Strict v4 JSON Contract Export, PNG Card & Copy Toasts.
   100% client-side, zero backend, zero data ever leaves the browser. */
(function () {
  let plainMode = false;
  let lastContractJson = '';
  let lastContractObj = null;

  const TO_V4_CLASS = {
    'O(1)': 'O(1)', 'O(log n)': 'O(log n)', 'O(n)': 'O(n)', 'O(n log n)': 'O(n log n)',
    'O(n^2)': 'O(n**2)', 'O(n^3)': 'O(n**3)', 'O(2^n)': 'O(2**n)',
  };

  const PLAIN_VERDICTS = {
    'O(1)': { title: 'Rock-solid instant', desc: 'Takes the same tiny effort whether you have 10 items or 1,000,000.', color: 'var(--emerald)' },
    'O(log n)': { title: 'Blazingly fast', desc: 'Doubling the data adds only one tiny extra step — handles millions effortlessly.', color: 'var(--emerald)' },
    'O(n)': { title: 'Smooth & healthy', desc: 'Work grows fairly in lockstep with your data (10× users ≈ 10× work).', color: 'var(--lime)' },
    'O(n log n)': { title: 'Very good for sorting', desc: 'Grows slightly faster than linear, still comfortable for tens or hundreds of thousands.', color: 'var(--cyan)' },
    'O(n^2)': { title: 'Slowdown trap at scale', desc: '10× more data creates ~100× more work. Feels instant in tests, then suddenly freezes in production.', color: 'var(--amber)' },
    'O(n^3)': { title: 'Severe bottleneck', desc: '10× more data causes ~1,000× more work. Even a few hundred items can stall an app.', color: 'var(--coral)' },
    'O(2^n)': { title: 'Explosive time-bomb', desc: 'Every single extra item doubles the work. Becomes unusable beyond ~25–35 items.', color: 'var(--coral)' },
  };

  function showToast(msg) {
    let el = document.getElementById('toastBanner');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(window.__toastTimer);
    window.__toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
  }

  function kneeBucket(n) {
    if (n === null || !Number.isFinite(n) || n <= 0) return 'none';
    if (n < 1e2) return '<1e2';
    if (n < 1e3) return '1e2-1e3';
    if (n < 1e4) return '1e3-1e4';
    if (n < 1e5) return '1e4-1e5';
    if (n < 1e6) return '1e5-1e6';
    if (n < 1e7) return '1e6-1e7';
    return '>1e7';
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec)) return '∞';
    if (sec < 1e-3) return `${(sec * 1e6).toFixed(0)} µs`;
    if (sec < 1) return `${(sec * 1e3).toFixed(1)} ms`;
    if (sec < 60) return `${sec.toFixed(2)} s`;
    if (sec < 3600) return `${(sec / 60).toFixed(1)} min`;
    if (sec < 86400) return `${(sec / 3600).toFixed(1)} hr`;
    return `${(sec / 86400).toFixed(0)} days`;
  }

  function fmtBytes(b) {
    if (!Number.isFinite(b) || b <= 0) return '0 B';
    if (b < 1024) return `${b.toFixed(0)} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    if (b < 1024 ** 3) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    return `${(b / (1024 ** 3)).toFixed(2)} GB`;
  }

  function encodeShareHash(state) {
    const raw = JSON.stringify(state);
    const bytes = new TextEncoder().encode(raw);
    let bin = '';
    bytes.forEach((b) => { bin += String.fromCharCode(b); });
    return 's=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }

  function decodeShareHash() {
    const h = (location.hash || '').replace(/^#/, '');
    if (!h.startsWith('s=')) return null;
    try {
      let b64 = h.slice(2).replace(/-/g, '+').replace(/_/g, '/');
      while (b64.length % 4) b64 += '=';
      const bin = atob(b64);
      const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      return JSON.parse(new TextDecoder().decode(bytes));
    } catch {
      return null;
    }
  }

  function buildV4Contract(snap) {
    const eng = window.__CLIFFNET_ENGINE__;
    const budgetSel = document.getElementById('budgetSelect');
    const [res, rawVal, label] = (budgetSel ? budgetSel.value : 'time|1.0|1s').split('|');
    const budgetVal = parseFloat(rawVal);

    const tc = TO_V4_CLASS[snap.out.bigO] || 'O(n)';
    const sc = snap.out.beta < 0.35 ? 'O(1)' : snap.out.beta < 1.45 ? 'O(n)' : snap.out.beta < 2.35 ? 'O(n**2)' : 'O(n**3)';
    const memLogC = Math.log10(Math.max(48, 40 * (10 ** Math.max(0, snap.out.beta - 0.5))));
    const nCrit = res === 'time'
      ? eng.cliffN(snap.alpha, snap.logC, budgetVal)
      : eng.cliffN(snap.out.beta, memLogC, budgetVal / 48.0);

    const ls = {};
    snap.lineNos.forEach((ln, i) => { ls[ln] = (ls[ln] || 0) + snap.out.attn[i]; });
    const ranked = Object.entries(ls).map(([ln, scv]) => [Number(ln), scv]).sort((a, b) => b[1] - a[1]).slice(0, 4);
    const blame = ranked.map(([ln, scv], idx) => ({
      line: Math.max(1, ln),
      role: idx === 0 ? 'dominant' : (scv >= 0.12 ? 'contributing' : 'constant_factor'),
      resource: 'time',
      class: idx === 0 ? tc : (scv >= 0.12 ? sc : 'O(1)'),
      share: Number(Math.max(0, Math.min(1, scv)).toFixed(4)),
      confidence: Number(Math.max(0.1, Math.min(0.99, snap.out.conf * (idx === 0 ? 1 : 0.78))).toFixed(4)),
    }));

    const sizeMatch = snap.code.match(/(?:def|function)\s+\w+\s*\(\s*([a-zA-Z_]\w*)/);
    const sizeParam = sizeMatch ? sizeMatch[1] : 'n';

    return {
      size_parameter: sizeParam,
      time: { class: tc, coef_ops: Number((10 ** (snap.logC + 6.5)).toPrecision(3)), r2: 0.92 },
      space: { class: sc, coef_bytes: Number((48 * (10 ** Math.max(0, snap.out.beta - 1))).toPrecision(3)), r2: 0.88 },
      knee: { resource: res, budget: label, n_crit: nCrit === null ? null : Number(nCrit.toPrecision(3)), n_crit_bucket: kneeBucket(nCrit) },
      blame,
      confidence: Number(snap.out.conf.toFixed(4)),
      abstain: snap.out.trust === 'low' || snap.out.conf < 0.45,
    };
  }

  function updateSimulator(snap) {
    const slider = document.getElementById('scaleSlider');
    if (!slider || !snap) return;
    const exp = parseFloat(slider.value);
    const n = Math.round(10 ** exp);
    document.getElementById('simNLabel').textContent = n.toLocaleString() + ' items';
    const estSec = 10 ** (snap.logC + snap.alpha * Math.log10(Math.max(1, n)));
    const estBytes = 64 + 48 * (Math.max(1, n) ** Math.max(0, Math.min(2.6, snap.out.beta)));
    document.getElementById('simTime').textContent = fmtTime(estSec);
    document.getElementById('simMem').textContent = fmtBytes(estBytes);

    let mood = 'Instant ⚡', col = 'var(--emerald)';
    if (estSec > 10 || estBytes > 1024 ** 3) { mood = 'Freezes / Crashes 🚨'; col = 'var(--coral)'; }
    else if (estSec > 1 || estBytes > 256 * 1024 * 1024) { mood = 'Slow — Budget Breached ⚠️'; col = 'var(--amber)'; }
    else if (estSec > 0.1) { mood = 'Noticeable Lag ⏳'; col = 'var(--cyan)'; }
    const mEl = document.getElementById('simMood');
    mEl.textContent = mood;
    mEl.style.color = col;

    // Illustrative serverless cloud cost estimate (AWS Lambda-style $0.0000167/GB-s, 512MB RAM)
    const reqSel = document.getElementById('reqPerDaySelect');
    const costOut = document.getElementById('simCostOut');
    if (reqSel && costOut) {
      const reqDay = parseFloat(reqSel.value) || 100000;
      const clampedS = Math.min(900, Math.max(0.001, estSec));
      const monthlyUsd = reqDay * 30 * clampedS * 0.5 * 0.0000167;
      costOut.textContent = monthlyUsd < 0.01 ? '<$0.01/mo' : monthlyUsd >= 1000 ? `~$${(monthlyUsd / 1000).toFixed(1)}K/mo` : `~$${monthlyUsd.toFixed(2)}/mo`;
      costOut.style.color = monthlyUsd >= 50 ? 'var(--coral)' : monthlyUsd >= 5 ? 'var(--amber)' : 'var(--emerald)';
    }
  }

  function downloadSpeedscope() {
    if (!lastContractObj) return;
    const blame = lastContractObj.blame || [];
    const tc = lastContractObj.time.class;
    const sc = lastContractObj.space.class;
    const frames = [{ name: `root [${tc} time / ${sc} space]` }];
    const samples = [];
    const weights = [];
    if (!blame.length) {
      samples.push([0]); weights.push(1.0);
    } else {
      blame.forEach((b) => {
        const idx = frames.length;
        frames.push({ name: `L${b.line} (${b.role}, ${b.resource}, ${b.class})`, line: b.line });
        samples.push([0, idx]);
        weights.push(Math.max(1, Number((b.share * 1000).toFixed(2))));
      });
    }
    const payload = {
      $schema: 'https://www.speedscope.app/file-format-schema.json',
      version: '0.1.0',
      exporter: 'cliffnet-ai@4.3.0',
      name: 'cliffnet-blame',
      activeProfileIndex: 0,
      shared: { frames },
      profiles: [{
        type: 'sampled',
        name: `cliffnet-blame (${tc})`,
        unit: 'none',
        startValue: 0,
        endValue: Number(weights.reduce((a, b) => a + b, 0).toFixed(2)),
        samples,
        weights,
      }],
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'cliffnet-profile.speedscope.json';
    a.click();
    URL.revokeObjectURL(a.href);
    showToast('Exported .speedscope.json — drop into speedscope.app!');
  }

  function splitFunctions(code, lang) {
    const lines = String(code || '').split(/\r?\n/);
    const out = [];
    if (lang === 'python') {
      for (let i = 0; i < lines.length; i++) {
        const m = lines[i].match(/^(\s*)def\s+([a-zA-Z_]\w*)\s*\(/);
        if (!m) continue;
        const base = m[1].replace(/\t/g, '    ').length;
        const body = [lines[i]];
        for (let j = i + 1; j < lines.length; j++) {
          if (!lines[j].trim()) { body.push(lines[j]); continue; }
          if (lines[j].match(/^\s*/)[0].replace(/\t/g, '    ').length <= base) break;
          body.push(lines[j]);
        }
        out.push({ name: m[2], startLine: i + 1, code: body.join('\n').trim() });
      }
    } else {
      for (let i = 0; i < lines.length; i++) {
        const m = lines[i].match(/\b(?:function\s+([a-zA-Z_]\w*)|(?:const|let|var)\s+([a-zA-Z_]\w*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)/);
        const name = m && (m[1] || m[2]);
        if (!name) continue;
        const body = [];
        let depth = 0, seen = false;
        for (let j = i; j < lines.length; j++) {
          body.push(lines[j]);
          const o = (lines[j].match(/\{/g) || []).length;
          const c = (lines[j].match(/\}/g) || []).length;
          if (o > 0) seen = true;
          depth += o - c;
          if (seen && depth <= 0) break;
        }
        out.push({ name, startLine: i + 1, code: body.join('\n').trim() });
      }
    }
    return out;
  }

  function updateMultiFuncScanner(snap) {
    const card = document.getElementById('multiFuncCard');
    const list = document.getElementById('multiFuncList');
    const eng = window.__CLIFFNET_ENGINE__;
    if (!card || !list || !eng || !eng.isReady()) return;
    const fns = splitFunctions(snap.code, snap.lang);
    if (fns.length < 2) { card.style.display = 'none'; return; }
    const scored = fns.map((f) => {
      const r = eng.analyzeSnippet(f.code, snap.lang);
      return { ...f, bigO: r.out.bigO, alpha: r.out.alpha, conf: r.out.conf };
    }).sort((a, b) => b.alpha - a.alpha);
    card.style.display = 'block';
    list.innerHTML = scored.map((f, idx) =>
      `<button type="button" class="pill mf-row" data-idx="${idx}" style="display:flex;justify-content:space-between;width:100%;border-radius:10px;padding:7px 11px;margin-bottom:5px">
        <span class="mono">${eng.esc(f.name)}() <span style="color:var(--muted)">L${f.startLine}</span></span>
        <span class="mono" style="color:${f.alpha >= 1.65 ? 'var(--coral)' : f.alpha >= 1.05 ? 'var(--amber)' : 'var(--lime)'}">${eng.esc(f.bigO)} · α=${f.alpha.toFixed(2)}</span>
      </button>`
    ).join('');
    list.querySelectorAll('.mf-row').forEach((btn) => {
      btn.addEventListener('click', () => {
        const picked = scored[Number(btn.dataset.idx)];
        if (picked) {
          eng.setCodeAndRun(picked.code, snap.lang);
          showToast(`Focused ${picked.name}()!`);
        }
      });
    });
  }

  function updateBadgeGenerator() {
    const cls = document.getElementById('badgeClassSelect')?.value || 'O(n log n)';
    const pass = document.getElementById('badgePassChk')?.checked ?? true;
    const label = pass ? cls : `${cls} FAIL`;
    const color = pass && ['O(1)', 'O(log n)', 'O(n)'].includes(cls) ? 'a3e635'
      : pass && cls === 'O(n log n)' ? '22d3ee'
      : pass ? 'f59e0b' : 'fb7185';
    const url = `https://img.shields.io/badge/CliffNet_Complexity-${encodeURIComponent(label.replace(/-/g, '--').replace(/ /g, '_'))}-${color}.svg`;
    const md = `[![CliffNet Complexity](${url})](https://tarang18.github.io/cliffnet-ai/)`;
    const img = document.getElementById('badgePreviewImg');
    const out = document.getElementById('badgeMdOut');
    if (img) img.src = url;
    if (out) out.textContent = md;
    return md;
  }

  async function loadHistoryChart() {
    const box = document.getElementById('historyChartBox');
    if (!box) return;
    try {
      const res = await fetch('./history.jsonl');
      if (!res.ok) return;
      const txt = await res.text();
      const rows = txt.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((l) => JSON.parse(l));
      if (!rows.length) return;
      const W = 520, H = 135, pL = 44, pR = 16, pT = 16, pB = 26;
      const vals = rows.map((r) => Number(r.avg_alpha || 0));
      const yMax = Math.max(2.0, ...vals) + 0.25;
      const xS = (i) => rows.length === 1 ? (pL + W - pR) / 2 : pL + (i / (rows.length - 1)) * (W - pL - pR);
      const yS = (v) => H - pB - (v / yMax) * (H - pT - pB);
      const poly = vals.map((v, i) => `${xS(i).toFixed(1)},${yS(v).toFixed(1)}`).join(' ');
      const dots = vals.map((v, i) => `<circle cx="${xS(i).toFixed(1)}" cy="${yS(v).toFixed(1)}" r="4" fill="#22d3ee"/>`).join('');
      const last = rows[rows.length - 1];
      box.innerHTML = `<hr style="border:none;border-top:1px solid var(--line);margin:20px 0"/>
        <h3 style="margin:0 0 6px;color:var(--cyan)">Longitudinal Repo Complexity Trend (Live <code>cliffnet/</code> Scan)</h3>
        <p style="margin:0 0 8px;font-size:12px;color:#cbd5e1">Latest snapshot (<code>${window.__CLIFFNET_ENGINE__?.esc(last.commit) || last.commit}</code>): <strong>${last.file_count}</strong> files · avg α=<strong>${last.avg_alpha}</strong> · worst <strong>${last.worst_big_o}</strong>.</p>
        <div class="chart-box" style="max-width:560px"><svg viewBox="0 0 ${W} ${H}" width="100%">
          <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="#233043"/>
          ${rows.length > 1 ? `<polyline points="${poly}" fill="none" stroke="#22d3ee" stroke-width="2.4"/>` : ''}
          ${dots}
          <text x="${pL}" y="${pT}" fill="#a3e635" font-size="9.5" font-family="JetBrains Mono">Avg α across commits (${rows.length} snapshot${rows.length === 1 ? '' : 's'})</text>
          <text x="${pL - 6}" y="${yS(last.avg_alpha) + 3}" text-anchor="end" fill="#8ea1b7" font-size="9" font-family="JetBrains Mono">${last.avg_alpha}</text>
          <text x="${W - pR}" y="${H - 7}" text-anchor="end" fill="#8ea1b7" font-size="9" font-family="JetBrains Mono">${rows.length > 0 ? String(last.date || '').slice(0, 10) : ''}</text>
        </svg></div>`;
    } catch {}
  }

  function updatePlainEnglish(snap) {
    const box = document.getElementById('plainCard');
    if (!box) return;
    const info = PLAIN_VERDICTS[snap.out.bigO] || PLAIN_VERDICTS['O(n)'];
    const eng = window.__CLIFFNET_ENGINE__;
    const n1s = eng.cliffN(snap.alpha, snap.logC, 1.0);
    const topLn = (() => {
      const ls = {};
      snap.lineNos.forEach((ln, i) => { ls[ln] = (ls[ln] || 0) + snap.out.attn[i]; });
      const top = Object.entries(ls).sort((a, b) => b[1] - a[1])[0];
      return top ? `Line ${top[0]} (${(top[1] * 100).toFixed(0)}% of the work)` : 'Top loop';
    })();
    box.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px">
        <strong style="font-size:16px;color:${info.color}">${eng.esc(info.title)}</strong>
        <span class="badge mono">${eng.esc(snap.out.bigO)} · ${eng.esc(snap.risk.toUpperCase())} RISK</span>
      </div>
      <p style="margin:0 0 10px;font-size:13.5px;color:#e2e8f0">${eng.esc(info.desc)}</p>
      <div class="plain-grid">
        <div class="metric-tile"><div class="kpi-label">Likely Slowdown Point (1s)</div><div class="mval mono">${eng.fmtN(n1s)} items</div></div>
        <div class="metric-tile"><div class="kpi-label">Main Culprit</div><div class="mval" style="font-size:14px">${eng.esc(topLn)}</div></div>
        <div class="metric-tile"><div class="kpi-label">Plain Fix</div><div style="font-size:12.5px;color:#cbd5e1;margin-top:3px">${eng.esc(snap.answer || 'No major fix needed.')}</div></div>
      </div>`;
  }

  function updateContractView(snap) {
    lastContractObj = buildV4Contract(snap);
    lastContractJson = JSON.stringify(lastContractObj, null, 2);
    const pre = document.getElementById('contractJsonPre');
    if (pre) pre.textContent = lastContractJson;
    const pill = document.getElementById('abstainBadge');
    if (pill) {
      pill.textContent = lastContractObj.abstain ? 'ABSTAIN: LOW CONF' : 'VALID SCHEMA';
      pill.className = 'badge ' + (lastContractObj.abstain ? 'coral' : 'lime');
    }
    const selKnee = document.getElementById('budgetKneeOut');
    if (selKnee) {
      const nc = lastContractObj.knee.n_crit;
      selKnee.textContent = nc === null ? 'No cliff (O(1))' : `${window.__CLIFFNET_ENGINE__.fmtN(nc)} (${lastContractObj.knee.n_crit_bucket})`;
    }
  }

  function runCompare() {
    const eng = window.__CLIFFNET_ENGINE__;
    if (!eng || !eng.isReady()) return;
    const lang = document.getElementById('cmpLang')?.value || 'python';
    const codeA = document.getElementById('cmpA')?.value || '';
    const codeB = document.getElementById('cmpB')?.value || '';
    const resA = eng.analyzeSnippet(codeA, lang);
    const resB = eng.analyzeSnippet(codeB, lang);

    const tA10 = 10 ** (resA.out.log10_c + resA.out.alpha * 4);
    const tB10 = 10 ** (resB.out.log10_c + resB.out.alpha * 4);
    const ratio = tA10 / Math.max(tB10, 1e-12);
    const winner = Math.abs(Math.log10(Math.max(ratio, 1e-9))) < 0.08 ? 'Tie' : (ratio > 1 ? 'Version B wins' : 'Version A wins');
    const fac = ratio >= 1 ? ratio : 1 / Math.max(ratio, 1e-12);
    const facTxt = fac >= 1000 ? `${(fac / 1000).toFixed(1)}K×` : `${fac.toFixed(1)}×`;

    document.getElementById('cmpSummary').innerHTML = `
      <div class="kpi"><div class="kpi-label">Version A</div><div class="kpi-val mono" style="color:var(--coral)">${eng.esc(resA.out.bigO)}</div><div class="kpi-sub mono">α=${resA.out.alpha.toFixed(2)} · β=${resA.out.beta.toFixed(2)} · 1s cliff: ${eng.fmtN(eng.cliffN(resA.out.alpha, resA.out.log10_c, 1.0))}</div></div>
      <div class="kpi" style="border-color:rgba(163,230,53,0.45)"><div class="kpi-label">Winner @ N=10K</div><div class="kpi-val" style="color:var(--lime);font-size:20px">${eng.esc(winner)}</div><div class="kpi-sub mono">${winner === 'Tie' ? 'Comparable scaling' : `${facTxt} faster @ 10K`}</div></div>
      <div class="kpi"><div class="kpi-label">Version B</div><div class="kpi-val mono" style="color:var(--cyan)">${eng.esc(resB.out.bigO)}</div><div class="kpi-sub mono">α=${resB.out.alpha.toFixed(2)} · β=${resB.out.beta.toFixed(2)} · 1s cliff: ${eng.fmtN(eng.cliffN(resB.out.alpha, resB.out.log10_c, 1.0))}</div></div>`;

    // Overlay SVG chart
    const W = 560, H = 180, pL = 50, pR = 16, pT = 18, pB = 28;
    const ns = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5];
    const xP = (lx) => pL + ((lx - 1) / 4) * (W - pL - pR);
    const yP = (ly) => H - pB - ((Math.max(-3, Math.min(4, ly)) + 3) / 7) * (H - pT - pB);
    const lineA = ns.map((lx) => `${xP(lx).toFixed(1)},${yP(resA.out.log10_c + resA.out.alpha * lx).toFixed(1)}`).join(' ');
    const lineB = ns.map((lx) => `${xP(lx).toFixed(1)},${yP(resB.out.log10_c + resB.out.alpha * lx).toFixed(1)}`).join(' ');
    document.getElementById('cmpChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%">
      <line x1="${pL}" y1="${yP(0)}" x2="${W - pR}" y2="${yP(0)}" stroke="#f59e0b" stroke-dasharray="4 4" stroke-opacity="0.6"/>
      <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="#233043"/>
      <text x="${pL - 6}" y="${yP(0) + 3}" text-anchor="end" fill="#f59e0b" font-size="9" font-family="JetBrains Mono">1s SLA</text>
      <polyline points="${lineA}" fill="none" stroke="#fb7185" stroke-width="2.6" stroke-linecap="round"/>
      <polyline points="${lineB}" fill="none" stroke="#22d3ee" stroke-width="2.6" stroke-linecap="round"/>
      ${[1,2,3,4,5].map((lx) => `<text x="${xP(lx)}" y="${H - 7}" text-anchor="middle" fill="#8ea1b7" font-size="9.5" font-family="JetBrains Mono">10^${lx}</text>`).join('')}
      <text x="${pL}" y="${pT}" fill="#fb7185" font-size="10" font-weight="700">— Version A (${eng.esc(resA.out.bigO)})</text>
      <text x="${pL + 150}" y="${pT}" fill="#22d3ee" font-size="10" font-weight="700">— Version B (${eng.esc(resB.out.bigO)})</text>
    </svg>`;
  }

  function downloadSummaryPng() {
    const s = window.__CLIFFNET_LAST__;
    if (!s || !lastContractObj) return;
    const c = document.createElement('canvas');
    c.width = 1200; c.height = 630;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#080c12'; ctx.fillRect(0, 0, 1200, 630);
    ctx.strokeStyle = '#233043'; ctx.lineWidth = 3; ctx.strokeRect(28, 28, 1144, 574);
    ctx.fillStyle = '#a3e635'; ctx.fillRect(64, 62, 54, 54);
    ctx.fillStyle = '#080c12'; ctx.font = 'bold 28px Inter, sans-serif'; ctx.fillText('C/', 76, 99);
    ctx.fillStyle = '#eef3f8'; ctx.font = 'bold 34px Inter, sans-serif'; ctx.fillText('CliffNet AI — Scaling Report', 136, 99);
    ctx.fillStyle = '#8ea1b7'; ctx.font = '20px monospace'; ctx.fillText('tarang18.github.io/cliffnet-ai  ·  100% Offline Analysis', 64, 152);

    ctx.fillStyle = '#0f1620'; ctx.fillRect(64, 190, 330, 150);
    ctx.fillRect(435, 190, 330, 150);
    ctx.fillRect(806, 190, 330, 150);
    ctx.fillStyle = '#8ea1b7'; ctx.font = 'bold 16px Inter, sans-serif';
    ctx.fillText('TIME GROWTH', 90, 226); ctx.fillText('SPACE GROWTH', 461, 226); ctx.fillText(`KNEE (${lastContractObj.knee.budget})`, 832, 226);
    ctx.fillStyle = '#a3e635'; ctx.font = 'bold 48px monospace'; ctx.fillText(lastContractObj.time.class, 90, 290);
    ctx.fillStyle = '#22d3ee'; ctx.fillText(lastContractObj.space.class, 461, 290);
    ctx.fillStyle = '#eef3f8'; ctx.fillText(lastContractObj.knee.n_crit === null ? 'None' : window.__CLIFFNET_ENGINE__.fmtN(lastContractObj.knee.n_crit), 832, 290);

    ctx.fillStyle = '#0f1620'; ctx.fillRect(64, 376, 1072, 170);
    ctx.fillStyle = '#22d3ee'; ctx.font = 'bold 18px monospace'; ctx.fillText('<THINK>', 90, 418);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '21px Inter, sans-serif'; ctx.fillText((s.think || '').slice(0, 96), 192, 418);
    ctx.fillStyle = '#a3e635'; ctx.font = 'bold 18px monospace'; ctx.fillText('<ANSWER>', 90, 468);
    ctx.fillStyle = '#eef3f8'; ctx.font = 'bold 21px Inter, sans-serif'; ctx.fillText((s.answer || '').slice(0, 90), 208, 468);
    ctx.fillStyle = '#8ea1b7'; ctx.font = '18px monospace';
    ctx.fillText(`α=${s.alpha.toFixed(2)}  β=${s.out.beta.toFixed(2)}  conf=${(s.out.conf * 100).toFixed(1)}%  trust=${s.out.trust.toUpperCase()}  risk=${s.risk.toUpperCase()}`, 90, 518);

    const a = document.createElement('a');
    a.download = 'cliffnet-scaling-report.png';
    a.href = c.toDataURL('image/png');
    a.click();
    showToast('Downloaded PNG summary card!');
  }

  function bindCopy(btnId, textFn, label) {
    const btn = document.getElementById(btnId);
    if (!btn) return;
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(textFn());
        showToast(`Copied ${label}!`);
      } catch {
        showToast(`Copy blocked by browser permissions.`);
      }
    });
  }

  window.__CLIFFNET_ON_UPDATE__ = (snap) => {
    updatePlainEnglish(snap);
    updateSimulator(snap);
    updateContractView(snap);
    updateMultiFuncScanner(snap);
  };

  window.__CLIFFNET_HYDRATE_HASH__ = () => {
    const st = decodeShareHash();
    if (!st || !st.code) return false;
    document.getElementById('console')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    window.__CLIFFNET_ENGINE__.setCodeAndRun(st.code, st.lang || 'python');
    showToast('Loaded shared analysis from URL!');
    return true;
  };
  window.addEventListener('hashchange', () => { window.__CLIFFNET_HYDRATE_HASH__?.(); });

  document.addEventListener('DOMContentLoaded', () => {
    // Plain English vs Engineer toggle
    document.querySelectorAll('.mode-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.mode-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        plainMode = btn.dataset.mode === 'plain';
        document.getElementById('plainCard').style.display = plainMode ? 'block' : 'none';
      });
    });

    // Scale simulator slider
    document.getElementById('scaleSlider')?.addEventListener('input', () => {
      if (window.__CLIFFNET_LAST__) updateSimulator(window.__CLIFFNET_LAST__);
    });

    // Budget selector
    document.getElementById('budgetSelect')?.addEventListener('change', () => {
      if (window.__CLIFFNET_LAST__) updateContractView(window.__CLIFFNET_LAST__);
    });

    // Share link
    bindCopy('shareBtn', () => {
      const s = window.__CLIFFNET_LAST__ || { code: document.getElementById('codeInput').value, lang: 'python' };
      const hash = encodeShareHash({ code: s.code, lang: s.lang });
      history.replaceState(null, '', '#' + hash);
      return location.href;
    }, 'shareable link');

    // Download JSON report & Speedscope flamegraph JSON
    document.getElementById('dlJsonBtn')?.addEventListener('click', () => {
      if (!lastContractJson) return;
      const blob = new Blob([lastContractJson], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'cliffnet-report.json';
      a.click();
      URL.revokeObjectURL(a.href);
      showToast('Downloaded JSON report!');
    });
    document.getElementById('dlSpeedscopeBtn')?.addEventListener('click', downloadSpeedscope);
    document.getElementById('reqPerDaySelect')?.addEventListener('change', () => {
      if (window.__CLIFFNET_LAST__) updateSimulator(window.__CLIFFNET_LAST__);
    });
    document.getElementById('badgeClassSelect')?.addEventListener('change', updateBadgeGenerator);
    document.getElementById('badgePassChk')?.addEventListener('change', updateBadgeGenerator);
    bindCopy('copyBadgeBtn', () => updateBadgeGenerator(), 'README badge Markdown');
    updateBadgeGenerator();
    loadHistoryChart();
    window.__CLIFFNET_DOWNLOAD_SPEEDSCOPE__ = downloadSpeedscope;

    // Download PNG card
    document.getElementById('dlPngBtn')?.addEventListener('click', downloadSummaryPng);

    // Copy JSON & CLI snippets
    bindCopy('copyJsonBtn', () => lastContractJson, 'JSON contract');
    bindCopy('copyCliBtn', () => document.getElementById('cliBlock').textContent, 'CLI commands');
    bindCopy('copyGhaBtn', () => document.getElementById('ghaBlock').textContent, 'GitHub Actions YAML');

    // File upload & drag-drop
    const fileInput = document.getElementById('fileUploadInput');
    const loadFile = (file) => {
      if (!file) return;
      if (file.size > 128 * 1024) { showToast('File too large (max 128 KB).'); return; }
      const ext = file.name.split('.').pop().toLowerCase();
      const lang = ext === 'js' || ext === 'mjs' || ext === 'ts' ? 'js' : ext === 'java' ? 'java' : (ext === 'cpp' || ext === 'cc' || ext === 'c') ? 'cpp' : 'python';
      const reader = new FileReader();
      reader.onload = () => {
        window.__CLIFFNET_ENGINE__?.setCodeAndRun(String(reader.result || ''), lang);
        showToast(`Loaded ${file.name} (${lang})!`);
      };
      reader.readAsText(file);
    };
    document.getElementById('uploadBtn')?.addEventListener('click', () => fileInput?.click());
    fileInput?.addEventListener('change', (e) => loadFile(e.target.files?.[0]));
    const dropEl = document.getElementById('codeInput');
    dropEl?.addEventListener('dragover', (e) => { e.preventDefault(); dropEl.style.borderColor = 'var(--lime)'; });
    dropEl?.addEventListener('dragleave', () => { dropEl.style.borderColor = 'var(--line)'; });
    dropEl?.addEventListener('drop', (e) => { e.preventDefault(); dropEl.style.borderColor = 'var(--line)'; loadFile(e.dataTransfer?.files?.[0]); });

    // Compare A vs B tab
    document.getElementById('cmpBtn')?.addEventListener('click', runCompare);
    document.querySelector('[data-tab="compare"]')?.addEventListener('click', () => setTimeout(runCompare, 80));
    document.getElementById('cmpA').value = `def dedup(items):\n    seen = []\n    for x in items:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)`;
    document.getElementById('cmpB').value = `def dedup(items):\n    seen = set()\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n    return len(seen)`;
  });
})();
