/* CliffNet Browser Inference Engine — executes trained NumPy weights directly in JS */
(function () {
  const PRESETS = [
    {
      label: 'Hidden `in list` Trap',
      code: `def dedup(items):\n    seen = []\n    for x in items:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)`
    },
    {
      label: 'pop(0) Queue Trap',
      code: `def drain(nums):\n    buf = list(nums)\n    total = 0\n    while len(buf) > 0:\n        total += buf.pop(0)\n    return total`
    },
    {
      label: 'String += Quadratic',
      code: `def join_chars(arr):\n    s = ''\n    for x in arr:\n        s += 'a'\n    return len(s)`
    },
    {
      label: 'Naive Fibonacci',
      code: `def solve(arr):\n    def fib(k):\n        if k <= 1:\n            return k\n        return fib(k - 1) + fib(k - 2)\n    return fib(len(arr))`
    },
    {
      label: 'Memoized Fib (capped)',
      code: `from functools import lru_cache\ndef solve(arr):\n    @lru_cache(maxsize=None)\n    def fib(k):\n        if k <= 1:\n            return k\n        return fib(k - 1) + fib(k - 2)\n    return fib(len(arr))`
    },
    {
      label: 'Binary Search',
      code: `def search(arr):\n    lo, hi = 0, len(arr) - 1\n    target = arr[-1] + 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return lo`
    },
    {
      label: 'Sorted Builtin',
      code: `def ends(arr):\n    s = sorted(arr)\n    return s[0] + s[-1]`
    },
    {
      label: 'Triple Nested Loop',
      code: `def triples(arr):\n    n = len(arr)\n    total = 0\n    for i in range(n):\n        for j in range(n):\n            for k in range(n):\n                total += (arr[i] + arr[j] + arr[k]) & 1\n    return total`
    },
    {
      label: 'Hash Set Dedup',
      code: `def dedup_fast(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return len(out)`
    }
  ];

  let MODEL = null;

  function gelu(x) {
    const c = Math.sqrt(2 / Math.PI);
    return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
  }

  function softmax(arr) {
    let m = -Infinity;
    for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    const exps = arr.map((v) => Math.exp(v - m));
    const s = exps.reduce((a, b) => a + b, 0) || 1e-12;
    return exps.map((e) => e / s);
  }

  function layerNorm(mat, gamma, beta) {
    return mat.map((row) => {
      const d = row.length;
      const mean = row.reduce((a, b) => a + b, 0) / d;
      let v = 0;
      for (let i = 0; i < d; i++) v += (row[i] - mean) ** 2;
      const inv = 1 / Math.sqrt(v / d + 1e-5);
      return row.map((x, i) => (x - mean) * inv * gamma[i] + beta[i]);
    });
  }

  function matMul(A, B) {
    const m = A.length, k = B.length, n = B[0].length;
    const out = Array.from({ length: m }, () => new Array(n).fill(0));
    for (let i = 0; i < m; i++) {
      for (let p = 0; p < k; p++) {
        const a = A[i][p];
        if (a === 0) continue;
        for (let j = 0; j < n; j++) out[i][j] += a * B[p][j];
      }
    }
    return out;
  }

  function addBias(M, b) {
    return M.map((r) => r.map((x, j) => x + b[j]));
  }

  function addMat(A, B) {
    return A.map((r, i) => r.map((x, j) => x + B[i][j]));
  }

  function forwardModel(xRaw) {
    const p = MODEL.params;
    const d = MODEL.d_model;
    const scale = 1 / Math.sqrt(d);
    const x = xRaw.map((row) => row.map((v, j) => (v - MODEL.feat_mean[j]) / MODEL.feat_std[j]));

    const h0 = addBias(matMul(x, p.W_in), p.b_in).map((r) => r.map(gelu));
    const h1 = layerNorm(h0, p.ln1_g, p.ln1_b);

    let h2 = h1;
    if (MODEL.use_attention) {
      const Q = matMul(h1, p.W_q);
      const K = matMul(h1, p.W_k);
      const V = matMul(h1, p.W_v);
      const scores = Q.map((qr) =>
        K.map((kr) => {
          let s = 0;
          for (let j = 0; j < d; j++) s += qr[j] * kr[j];
          return s * scale;
        })
      );
      const A = scores.map(softmax);
      const ctx = matMul(A, V);
      const attnOut = addBias(matMul(ctx, p.W_o), p.b_o);
      h2 = layerNorm(addMat(h1, attnOut), p.ln2_g, p.ln2_b);
    }

    const hf1 = addBias(matMul(h2, p.W_f1), p.b_f1).map((r) => r.map(gelu));
    const hf2 = addBias(matMul(hf1, p.W_f2), p.b_f2);
    const h3 = layerNorm(addMat(h2, hf2), p.ln3_g, p.ln3_b);

    let poolW;
    if (MODEL.use_attention) {
      const ps = h3.map((r) => {
        let s = p.b_pool[0];
        for (let j = 0; j < d; j++) s += r[j] * p.w_pool[j];
        return s;
      });
      poolW = softmax(ps);
    } else {
      poolW = new Array(h3.length).fill(1 / h3.length);
    }
    const pooled = new Array(d).fill(0);
    for (let i = 0; i < h3.length; i++) {
      for (let j = 0; j < d; j++) pooled[j] += poolW[i] * h3[i][j];
    }

    const reg = p.b_reg.map((b, c) => {
      let s = b;
      for (let j = 0; j < d; j++) s += pooled[j] * p.W_reg[j][c];
      return s;
    });
    const logits = p.b_cls.map((b, c) => {
      let s = b;
      for (let j = 0; j < d; j++) s += pooled[j] * p.W_cls[j][c];
      return s;
    });
    const temp = Math.max(0.1, MODEL.conformal.temperature || 1.0);
    const probs = softmax(logits.map((l) => l / temp));
    return {
      alpha: Math.max(0, Math.min(3.8, reg[0])),
      log10_c: reg[1],
      beta: Math.max(0, Math.min(2.8, reg[2])),
      probs,
      attn: poolW
    };
  }

  /* Mirrors cliffnet/parser.py's 36-dim AST node cues directly in JS for instant offline browser demos */
  function extractFeaturesFromPython(source) {
    const lines = source.split('\n');
    const hashVars = new Set();
    const strVars = new Set();
    const funcs = {};
    const hints = [];
    const records = [];
    const indentStack = []; // { indent, isLoop, isConst }
    let maxLoopDepth = 0;
    let curFunc = null;
    let hasMemo = /@(functools\.)?(lru_)?cache|memo\s*=/.test(source);

    lines.forEach((raw) => {
      const mSet = raw.match(/^\s*([a-zA-Z_]\w*)\s*=\s*(set\(|dict\(|\{|\{.*:)/);
      if (mSet) hashVars.add(mSet[1]);
      const mStr = raw.match(/^\s*([a-zA-Z_]\w*)\s*=\s*(['"]|str\()/);
      if (mStr) strVars.add(mStr[1]);
      const mFn = raw.match(/^\s*def\s+([a-zA-Z_]\w*)\s*\(/);
      if (mFn) funcs[mFn[1]] = { calls: 0, divArgs: 0 };
    });

    Object.keys(funcs).forEach((fn) => {
      const re = new RegExp(`\\b${fn}\\s*\\(([^)]*)\\)`, 'g');
      let m;
      const bodyLines = source.split('\n');
      for (const ln of bodyLines) {
        if (ln.includes(`def ${fn}(`)) continue;
        while ((m = re.exec(ln)) !== null) {
          funcs[fn].calls += 1;
          if (/\/\/\s*2|>>\s*1|\[:mid\]|\[mid:\]/.test(m[1])) funcs[fn].divArgs += 1;
        }
      }
    });

    const addHint = (line, severity, message) => {
      if (!hints.some((h) => h.line === line && h.message === message)) {
        hints.push({ line, severity, message });
      }
    };

    lines.forEach((raw, idx) => {
      const lineNo = idx + 1;
      const trimmed = raw.trim();
      if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('import ') || trimmed.startsWith('from ')) return;
      const indent = raw.search(/\S/);
      while (indentStack.length > 0 && indentStack[indentStack.length - 1].indent >= indent) {
        indentStack.pop();
      }
      const loopDepth = indentStack.filter((s) => s.isLoop && !s.isConst).length;
      const vec = new Array(36).fill(0);

      if (/^def\s+/.test(trimmed)) {
        vec[0] = 1;
        const name = trimmed.match(/^def\s+([a-zA-Z_]\w*)/)?.[1];
        curFunc = name;
        const info = funcs[name] || { calls: 0, divArgs: 0 };
        if (info.calls >= 2) {
          if (info.divArgs >= 2) vec[29] = 1;
          else if (!hasMemo) {
            vec[30] = 1;
            addHint(lineNo, 'critical', `Branching recursion in \`${name}\` without memoization scales exponentially (~O(2^n)). Add \`@lru_cache\` or DP.`);
          }
        } else if (info.calls === 1) {
          if (info.divArgs >= 1) vec[29] = 1;
          else vec[28] = 1;
        }
        if (hasMemo) vec[31] = 1;
      } else if (/^for\s+/.test(trimmed)) {
        vec[1] = 1;
        const isConst = /range\(\s*\d+\s*\)/.test(trimmed);
        vec[13] = isConst ? 0 : 1;
        vec[14] = isConst ? 1 : 0;
        vec[35] = isConst ? 1 : 0;
        indentStack.push({ indent, isLoop: true, isConst });
        if (!isConst) maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1);
        if (!isConst && loopDepth + 1 >= 3) {
          addHint(lineNo, 'critical', 'Triple-nested loop detected (~O(n^3)). Precompute lookups or prune search space.');
        }
      } else if (/^while\s+/.test(trimmed)) {
        vec[2] = 1;
        const lookAhead = lines.slice(idx + 1, idx + 8).join('\n');
        const halving = /\/\/=\s*2|>>=\s*1|\/\/\s*2/.test(lookAhead);
        vec[16] = halving ? 1 : 0;
        vec[17] = halving ? 0 : 1;
        vec[13] = halving ? 0 : 1;
        indentStack.push({ indent, isLoop: true, isConst: halving });
        if (!halving) maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1);
      } else if (/^if\s+/.test(trimmed)) {
        vec[4] = 1;
      } else if (/^return\s+/.test(trimmed)) {
        vec[5] = 1;
      } else if (/\+=/.test(trimmed)) {
        vec[8] = 1;
        const lhs = trimmed.split('+=')[0].trim();
        if (loopDepth > 0 && strVars.has(lhs)) {
          vec[22] = 1; vec[26] = 1;
          addHint(lineNo, 'warning', `String \`+=\` inside a loop on \`${lhs}\` copies the full string repeatedly (~O(n^2)). Use a list and \`''.join()\`.`);
        }
      } else if (/=/.test(trimmed) && !/==|!=|<=|>=/.test(trimmed)) {
        vec[6] = 1;
      }

      // Cross-cutting cues on the line
      if (/\[.+\s+for\s+.+\s+in\s+.+\]/.test(trimmed)) {
        vec[3] = 1;
        const gens = (trimmed.match(/\bfor\s+/g) || []).length;
        vec[13] = 1;
        if (gens >= 2) {
          vec[33] = 1;
          maxLoopDepth = Math.max(maxLoopDepth, loopDepth + gens);
        } else {
          maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1);
        }
        if (loopDepth > 0) vec[26] = 1;
      }
      if (/\b(not\s+)?in\s+([a-zA-Z_]\w*)/.test(trimmed)) {
        vec[9] = 1;
        const container = trimmed.match(/\bin\s+([a-zA-Z_]\w*)/)?.[1];
        if (hashVars.has(container)) vec[24] = 1;
        else if (loopDepth > 0 && /^if\s+/.test(trimmed)) {
          vec[19] = 1;
          addHint(lineNo, 'critical', `Linear membership scan \`in ${container}\` inside a loop (~O(n^2)). Convert \`${container}\` to a \`set\` once outside the loop.`);
        }
      }
      if (/\.(pop|insert)\(\s*0\b/.test(trimmed)) {
        vec[7] = 1; vec[20] = 1;
        if (loopDepth > 0) {
          addHint(lineNo, 'critical', '`list.pop(0)` / `insert(0)` shifts every remaining element (O(n)). Use `collections.deque.popleft()` instead.');
        }
      }
      if (/\.(index|count|remove)\(/.test(trimmed)) {
        vec[7] = 1; vec[21] = 1;
        if (loopDepth > 0) addHint(lineNo, 'warning', 'Linear list scan method inside a loop (~O(n^2)). Use a dict/set lookup.');
      }
      if (/\b(sorted\(|\.sort\()/.test(trimmed)) {
        vec[7] = 1; vec[23] = 1;
        if (loopDepth > 0) addHint(lineNo, 'critical', 'Sorting inside a loop multiplies work to O(n^2 log n). Move outside the loop.');
      }
      if (/\b(set|dict|Counter|defaultdict)\(/.test(trimmed)) {
        vec[7] = 1; vec[24] = 1;
      }
      if (/\b(bisect|heappush|heappop|heapify)/.test(trimmed)) {
        vec[7] = 1; vec[25] = 1;
      }
      if (loopDepth > 0 && /\.append\(|\.extend\(/.test(trimmed)) {
        vec[7] = 1; vec[26] = 1;
      }
      if (loopDepth > 0 && /\[[^\]]*:[^\]]*\]/.test(trimmed)) {
        vec[10] = 1; vec[27] = 1;
        addHint(lineNo, 'warning', 'Slicing inside a loop allocates an O(n) copy each iteration (~O(n^2)).');
      }
      if (/\b(sum|min|max|any|all)\(/.test(trimmed)) {
        vec[7] = 1; vec[32] = 1;
      }
      if (curFunc && new RegExp(`\\b${curFunc}\\s*\\(`).test(trimmed) && !/^def\s+/.test(trimmed)) {
        const info = funcs[curFunc] || { calls: 0, divArgs: 0 };
        vec[7] = 1;
        if (info.calls >= 2 && info.divArgs < 2 && !hasMemo) vec[30] = 1;
        else if (info.divArgs >= 1) vec[29] = 1;
        else vec[28] = 1;
        if (hasMemo) vec[31] = 1;
      }

      const curDepth = indentStack.filter((s) => s.isLoop && !s.isConst).length;
      vec[11] = Math.min(1, curDepth / 4);
      records.push({ vec, lineNo });
    });

    if (records.length === 0) records.push({ vec: new Array(36).fill(0), lineNo: 1 });
    const maxLdNorm = Math.min(1, maxLoopDepth / 4);
    const features = records.map((r, i) => {
      const v = r.vec.slice();
      v[12] = maxLdNorm;
      v[34] = i / Math.max(1, records.length - 1);
      return v;
    });
    return { features, lineNos: records.map((r) => r.lineNo), hints };
  }

  function cliffN(alpha, log10C, budgetS) {
    if (alpha <= 0.08) return null;
    const logN = (Math.log10(budgetS) - log10C) / alpha;
    if (logN > 12) return 1e12;
    if (logN < 0) return 1;
    return Math.round(10 ** logN);
  }

  function fmtN(v) {
    if (v === null) return 'No cliff';
    if (v >= 1e9) return (v / 1e9).toFixed(1) + 'B';
    if (v >= 1e6) return (v / 1e6).toFixed(1) + 'M';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'K';
    return String(v);
  }

  function renderCurveSvg(alpha, loA, hiA, logC) {
    const W = 440, H = 170, padL = 48, padR = 16, padT = 16, padB = 28;
    const logNs = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]; // 10..100k
    const yMin = -3, yMax = 4; // 1ms..10,000s (log10 seconds)
    const xPos = (lx) => padL + ((lx - 1) / 4) * (W - padL - padR);
    const yPos = (ly) => H - padB - ((Math.max(yMin, Math.min(yMax, ly)) - yMin) / (yMax - yMin)) * (H - padT - padB);

    const upper = logNs.map((lx) => `${xPos(lx).toFixed(1)},${yPos(logC + hiA * lx).toFixed(1)}`);
    const lower = [...logNs].reverse().map((lx) => `${xPos(lx).toFixed(1)},${yPos(logC + loA * lx).toFixed(1)}`);
    const mid = logNs.map((lx) => `${xPos(lx).toFixed(1)},${yPos(logC + alpha * lx).toFixed(1)}`).join(' ');

    const sla1sY = yPos(0);
    const sla100msY = yPos(-1);

    return `
      <svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Log-log scaling curve">
        <line x1="${padL}" y1="${sla100msY}" x2="${W - padR}" y2="${sla100msY}" stroke="#f59e0b" stroke-dasharray="4 4" stroke-opacity="0.6" />
        <text x="${padL - 6}" y="${sla100msY + 3}" text-anchor="end" fill="#f59e0b" font-size="9" font-family="JetBrains Mono">100ms</text>
        <line x1="${padL}" y1="${sla1sY}" x2="${W - padR}" y2="${sla1sY}" stroke="#fb7185" stroke-dasharray="4 4" stroke-opacity="0.7" />
        <text x="${padL - 6}" y="${sla1sY + 3}" text-anchor="end" fill="#fb7185" font-size="9" font-family="JetBrains Mono">1s SLA</text>
        <polygon points="${upper.concat(lower).join(' ')}" fill="rgba(163,230,53,0.18)" />
        <polyline points="${mid}" fill="none" stroke="#a3e635" stroke-width="2.5" stroke-linecap="round" />
        ${[1, 2, 3, 4, 5].map((lx) => `<text x="${xPos(lx)}" y="${H - 8}" text-anchor="middle" fill="#8fa1b5" font-size="9.5" font-family="JetBrains Mono">10^${lx}</text>`).join('')}
        <text x="${padL}" y="${padT}" fill="#8fa1b5" font-size="9">Input size N →</text>
      </svg>`;
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function analyzeAndRender() {
    if (!MODEL) return;
    const code = document.getElementById('codeInput').value;
    const t0 = performance.now();
    const { features, lineNos, hints } = extractFeaturesFromPython(code);
    const out = forwardModel(features);
    const dt = performance.now() - t0;

    const qA = MODEL.conformal.alpha_q90 || 0.35;
    const qB = MODEL.conformal.beta_q90 || 0.35;
    const loA = Math.max(0, out.alpha - qA), hiA = Math.min(3.8, out.alpha + qA);
    const loB = Math.max(0, out.beta - qB), hiB = Math.min(2.8, out.beta + qB);
    let bestIdx = 0;
    for (let i = 1; i < out.probs.length; i++) if (out.probs[i] > out.probs[bestIdx]) bestIdx = i;
    const bigO = MODEL.classes[bestIdx];
    const conf = out.probs[bestIdx];

    const risk =
      bigO === 'O(2^n)' || bigO === 'O(n^3)' || out.alpha >= 2.5 ? 'critical' :
      bigO === 'O(n^2)' || out.alpha >= 1.65 ? 'high' :
      bigO === 'O(n log n)' || out.alpha >= 1.08 ? 'moderate' : 'low';

    document.getElementById('inferTime').textContent = `${dt.toFixed(2)} ms (browser)`;
    document.getElementById('kpiBigO').textContent = bigO;
    document.getElementById('kpiConf').textContent = `${(conf * 100).toFixed(1)}% confidence`;
    document.getElementById('kpiAlpha').textContent = out.alpha.toFixed(2);
    document.getElementById('kpiAlphaBand').textContent = `90% [${loA.toFixed(2)}, ${hiA.toFixed(2)}]`;
    document.getElementById('kpiBeta').textContent = out.beta.toFixed(2);
    document.getElementById('kpiBetaBand').textContent = `90% [${loB.toFixed(2)}, ${hiB.toFixed(2)}]`;

    const rp = document.getElementById('riskPill');
    rp.className = `risk-pill risk-${risk}`;
    rp.textContent = `${risk} risk`;

    document.getElementById('cliffsRow').innerHTML = [
      { label: '100 ms SLA', s: 0.1 },
      { label: '1 sec SLA', s: 1.0 },
      { label: '10 sec SLA', s: 10.0 }
    ].map(({ label, s }) => `
      <div class="cliff">
        <div class="sla">${label}</div>
        <div class="nval mono">${fmtN(cliffN(out.alpha, out.log10_c, s))}</div>
        <div class="band">safe: ${fmtN(cliffN(hiA, out.log10_c, s))}</div>
      </div>`).join('');

    document.getElementById('chartBox').innerHTML = renderCurveSvg(out.alpha, loA, hiA, out.log10_c);

    document.getElementById('probBars').innerHTML = MODEL.classes.map((cls, i) => `
      <div class="bar-row">
        <span class="mono" style="font-weight:${i === bestIdx ? 800 : 500};color:${i === bestIdx ? 'var(--lime)' : 'var(--muted)'}">${cls}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, out.probs[i] * 100).toFixed(1)}%"></div></div>
        <span class="mono" style="text-align:right;font-size:11px;color:var(--muted)">${(out.probs[i] * 100).toFixed(1)}%</span>
      </div>`).join('');

    const lineScores = {};
    lineNos.forEach((ln, i) => { lineScores[ln] = (lineScores[ln] || 0) + out.attn[i]; });
    const maxScore = Math.max(0.01, ...Object.values(lineScores));
    const srcLines = code.split('\n');
    document.getElementById('heatView').innerHTML = srcLines.map((txt, idx) => {
      const ln = idx + 1;
      const sc = lineScores[ln] || 0;
      const intensity = Math.min(0.42, (sc / maxScore) * 0.42);
      return `<div class="heat-line" style="background:rgba(163,230,53,${intensity.toFixed(3)})">
        <span class="heat-ln">${ln}</span>
        <span class="heat-pct">${sc > 0.005 ? (sc * 100).toFixed(1) + '%' : ''}</span>
        <span class="heat-code">${escapeHtml(txt || ' ')}</span>
      </div>`;
    }).join('');

    document.getElementById('hintsBox').innerHTML = hints.length > 0
      ? hints.map((h) => `<div class="hint ${h.severity}"><strong>L${h.line}:</strong> ${escapeHtml(h.message)}</div>`).join('')
      : `<div class="hint" style="border-left-color:var(--lime);background:rgba(163,230,53,0.08)">No classic quadratic/exponential trap detected on this snippet.</div>`;
  }

  async function init() {
    const res = await fetch('./weights.json');
    MODEL = await res.json();
    const totalParams = Object.values(MODEL.params).reduce((sum, p) => sum + (Array.isArray(p[0]) ? p.length * p[0].length : p.length), 0);
    document.getElementById('paramBadge').textContent = `${totalParams.toLocaleString()} params · Pure JS`;

    const row = document.getElementById('presetRow');
    PRESETS.forEach((pr, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset-btn' + (idx === 0 ? ' active' : '');
      btn.textContent = pr.label;
      btn.addEventListener('click', () => {
        document.querySelectorAll('.preset-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById('codeInput').value = pr.code;
        analyzeAndRender();
      });
      row.appendChild(btn);
    });
    document.getElementById('codeInput').value = PRESETS[0].code;
    document.getElementById('runBtn').addEventListener('click', analyzeAndRender);
    analyzeAndRender();
  }

  init().catch((err) => {
    document.getElementById('paramBadge').textContent = 'Weights load error';
    console.error(err);
  });
})();
