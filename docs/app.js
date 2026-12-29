/* CliffNet AI v2 Studio — Runs BOTH CliffNet (AST Self-Attention) AND CliffLM (4-head causal Transformer) offline in JS */
(function () {
  const PRESETS = {
    python: [
      {
        label: 'triple_sum',
        code: `def triple_sum(arr):\n    n = len(arr)\n    total = 0\n    for i in range(n):\n        for j in range(n):\n            for k in range(n):\n                total += arr[i] + arr[j] + arr[k]\n    return total`
      },
      {
        label: 'dedup',
        code: `def dedup(items):\n    seen = []\n    for x in items:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)`
      },
      {
        label: 'drain',
        code: `def drain(nums):\n    buf = list(nums)\n    total = 0\n    while len(buf) > 0:\n        total += buf.pop(0)\n    return total`
      },
      {
        label: 'lower_bound',
        code: `def lower_bound(arr):\n    lo, hi = 0, len(arr) - 1\n    target = arr[-1] + 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return lo`
      }
    ]
  };

  let MODEL = null;
  let LM = null;
  let currentLang = 'python';
  let lastAutoFixCode = null;
  let streamTimer = null;

  /* ---------- Shared Tensor Ops ---------- */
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
  const addBias = (M, b) => M.map((r) => r.map((x, j) => x + b[j]));
  const addMat = (A, B) => A.map((r, i) => r.map((x, j) => x + B[i][j]));

  /* ---------- CliffNet v2 Forward Pass ---------- */
  function forwardCliffNet(xRaw) {
    const p = MODEL.params;
    const d = MODEL.d_model;
    const scale = 1 / Math.sqrt(d);
    const x = xRaw.map((row) => row.map((v, j) => (v - MODEL.feat_mean[j]) / MODEL.feat_std[j]));
    const h0 = addBias(matMul(x, p.W_in), p.b_in).map((r) => r.map(gelu));
    const h1 = layerNorm(h0, p.ln1_g, p.ln1_b);
    let h2 = h1;
    if (MODEL.use_attention) {
      const Q = matMul(h1, p.W_q), K = matMul(h1, p.W_k), V = matMul(h1, p.W_v);
      const scores = Q.map((qr) => K.map((kr) => { let s = 0; for (let j = 0; j < d; j++) s += qr[j] * kr[j]; return s * scale; }));
      const A = scores.map(softmax);
      h2 = layerNorm(addMat(h1, addBias(matMul(matMul(A, V), p.W_o), p.b_o)), p.ln2_g, p.ln2_b);
    }
    const hf1 = addBias(matMul(h2, p.W_f1), p.b_f1).map((r) => r.map(gelu));
    const h3 = layerNorm(addMat(h2, addBias(matMul(hf1, p.W_f2), p.b_f2)), p.ln3_g, p.ln3_b);
    const poolW = MODEL.use_attention
      ? softmax(h3.map((r) => { let s = p.b_pool[0]; for (let j = 0; j < d; j++) s += r[j] * p.w_pool[j]; return s; }))
      : new Array(h3.length).fill(1 / h3.length);
    const pooled = new Array(d).fill(0);
    for (let i = 0; i < h3.length; i++) for (let j = 0; j < d; j++) pooled[j] += poolW[i] * h3[i][j];

    const reg = p.b_reg.map((b, c) => { let s = b; for (let j = 0; j < d; j++) s += pooled[j] * p.W_reg[j][c]; return s; });
    const logits = p.b_cls.map((b, c) => { let s = b; for (let j = 0; j < d; j++) s += pooled[j] * p.W_cls[j][c]; return s; });
    const temp = Math.max(0.1, MODEL.conformal.temperature || 1.0);
    const probs = softmax(logits.map((l) => l / temp));

    let ent = 0;
    for (const pr of probs) ent -= pr * Math.log(Math.max(pr, 1e-12));
    const normEnt = ent / Math.log(MODEL.classes.length);

    let distSq = 0;
    const cent = MODEL.ood_centroid || new Array(d).fill(0);
    for (let j = 0; j < d; j++) distSq += (pooled[j] - cent[j]) ** 2;
    const oodDist = Math.sqrt(distSq);
    const limit = Math.max(0.5, MODEL.conformal.ood_dist_p95 || 4.0);
    let bestIdx = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[bestIdx]) bestIdx = i;
    const conf = probs[bestIdx];
    const trust = (oodDist <= limit * 1.15 && conf >= 0.72) ? 'high' : (oodDist <= limit * 1.75 && conf >= 0.45) ? 'moderate' : 'low';

    return {
      alpha: Math.max(0, Math.min(3.8, reg[0])),
      log10_c: reg[1],
      beta: Math.max(0, Math.min(2.8, reg[2])),
      probs, bestIdx, bigO: MODEL.classes[bestIdx], conf,
      entropy: normEnt, oodDist, trust, attn: poolW
    };
  }

  /* ---------- CliffLM Causal 4-Head Decoder Forward + Greedy Autoregressive Decode ---------- */
  function lmGenerate(promptTokens, maxNew = 44) {
    if (!LM) return [];
    const p = LM.params, d = LM.d_model, H = LM.n_heads, hd = d / H, scale = 1 / Math.sqrt(hd);
    const tokToId = {};
    LM.vocab.forEach((t, i) => { tokToId[t] = i; });
    const ids = promptTokens.filter((t) => t in tokToId).map((t) => tokToId[t]);
    const eosId = tokToId['<eos>'];
    const out = [];

    for (let step = 0; step < maxNew; step++) {
      if (ids.length >= LM.max_len) break;
      const T = ids.length;
      const x = ids.map((id, pos) => p.tok_emb[id].map((v, j) => v + p.pos_emb[pos][j]));
      const h1 = layerNorm(x, p.ln1_g, p.ln1_b);
      const Q = matMul(h1, p.W_q), K = matMul(h1, p.W_k), V = matMul(h1, p.W_v);

      const ctx = Array.from({ length: T }, () => new Array(d).fill(0));
      for (let h = 0; h < H; h++) {
        const off = h * hd;
        for (let t = 0; t < T; t++) {
          const sc = [];
          for (let s = 0; s <= t; s++) {
            let dot = 0;
            for (let j = 0; j < hd; j++) dot += Q[t][off + j] * K[s][off + j];
            sc.push(dot * scale);
          }
          const aw = softmax(sc);
          for (let s = 0; s <= t; s++) {
            for (let j = 0; j < hd; j++) ctx[t][off + j] += aw[s] * V[s][off + j];
          }
        }
      }
      const x2 = addMat(x, addBias(matMul(ctx, p.W_o), p.b_o));
      const h2 = layerNorm(x2, p.ln2_g, p.ln2_b);
      const hf1 = addBias(matMul(h2, p.W_f1), p.b_f1).map((r) => r.map(gelu));
      const x3 = addMat(x2, addBias(matMul(hf1, p.W_f2), p.b_f2));
      const hf = layerNorm(x3, p.lnf_g, p.lnf_b);
      const last = hf[T - 1];
      let bestId = 0, bestLogit = -Infinity;
      for (let v = 0; v < LM.vocab.length; v++) {
        let s = p.b_head[v];
        for (let j = 0; j < d; j++) s += last[j] * p.W_head[j][v];
        if (s > bestLogit) { bestLogit = s; bestId = v; }
      }
      if (bestId === eosId) break;
      ids.push(bestId);
      out.push(LM.vocab[bestId]);
    }
    return out;
  }

  function buildLmPrompt(out, hints, hasMemo, hasHalving, risk) {
    const clsMap = { 'O(1)': 'CLS_O1', 'O(log n)': 'CLS_OLOGN', 'O(n)': 'CLS_ON', 'O(n log n)': 'CLS_ONLOGN', 'O(n^2)': 'CLS_ON2', 'O(n^3)': 'CLS_ON3', 'O(2^n)': 'CLS_O2N' };
    const alp = out.alpha < 0.5 ? 'ALP_LOW' : out.alpha < 1.55 ? 'ALP_MID' : out.alpha < 2.45 ? 'ALP_QUAD' : out.alpha < 3.15 ? 'ALP_CUBIC' : 'ALP_EXP';
    const mem = out.beta < 0.4 ? 'MEM_CONST' : out.beta < 1.45 ? 'MEM_LIN' : 'MEM_QUAD';
    const codes = new Set(hints.map((h) => h.code));
    const trap =
      codes.has('exp_rec') ? 'TRAP_BRANCH' :
      codes.has('triple') ? 'TRAP_TRIPLE' :
      codes.has('in_list') ? 'TRAP_IN_LIST' :
      codes.has('pop0') ? 'TRAP_POP0' :
      codes.has('str_add') ? 'TRAP_STR_ADD' :
      codes.has('slice') ? 'TRAP_SLICE' :
      codes.has('sort_loop') ? 'TRAP_SORT_LOOP' :
      codes.has('index') ? 'TRAP_INDEX' :
      hasMemo ? 'REC_MEMO' : hasHalving ? 'REC_HALVE' : 'TRAP_NONE';
    const rTok = { low: 'RISK_LOW', moderate: 'RISK_MOD', high: 'RISK_HIGH', critical: 'RISK_CRIT' }[risk] || 'RISK_LOW';
    const cTok = out.conf >= 0.8 ? 'CONF_HIGH' : out.conf >= 0.55 ? 'CONF_MED' : 'CONF_LOW';
    return ['<bos>', clsMap[out.bigO] || 'CLS_ON', alp, mem, trap, rTok, cTok, 'SEP'];
  }

  /* ---------- Multi-Language AST / Structural Feature Extractor ---------- */
  function extractFeatures(source, lang) {
    const lines = source.split('\n');
    const hashVars = new Set(), strVars = new Set(), funcs = {};
    const hints = [], records = [];
    const indentStack = [];
    let braceDepth = 0, maxLoopDepth = 0, curFunc = null;
    const hasMemo = /@(functools\.)?(lru_)?cache|memo\s*=|Map\(/.test(source) && /lru_cache|@cache|memo/.test(source);
    let hasHalvingAny = false;

    if (lang === 'python') {
      lines.forEach((raw) => {
        const mS = raw.match(/^\s*([a-zA-Z_]\w*)\s*=\s*(set\(|dict\(|\{|\{.*:)/);
        if (mS) hashVars.add(mS[1]);
        const mStr = raw.match(/^\s*([a-zA-Z_]\w*)\s*=\s*(['"]|str\()/);
        if (mStr) strVars.add(mStr[1]);
        const mFn = raw.match(/^\s*def\s+([a-zA-Z_]\w*)\s*\(/);
        if (mFn) funcs[mFn[1]] = { calls: 0, divArgs: 0 };
      });
      Object.keys(funcs).forEach((fn) => {
        const re = new RegExp(`\\b${fn}\\s*\\(([^)]*)\\)`, 'g');
        let m;
        for (const ln of lines) {
          if (ln.includes(`def ${fn}(`)) continue;
          while ((m = re.exec(ln)) !== null) {
            funcs[fn].calls += 1;
            if (/\/\/\s*2|>>\s*1|\[:mid\]|\[mid:\]/.test(m[1])) funcs[fn].divArgs += 1;
          }
        }
      });
    } else {
      lines.forEach((raw) => {
        const mH = raw.match(/\b(?:const|let|var|Set<.*>|Map<.*>|unordered_set<.*>)\s+([a-zA-Z_]\w*)\s*=\s*new\s+(?:Set|Map|HashSet|HashMap)/);
        if (mH) hashVars.add(mH[1]);
      });
    }

    const addHint = (line, code, severity, message) => {
      if (!hints.some((h) => h.line === line && h.code === code)) hints.push({ line, code, severity, message });
    };

    const loopBraceStack = [];
    lines.forEach((raw, idx) => {
      const lineNo = idx + 1;
      const trimmed = raw.trim();
      if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('//') || trimmed.startsWith('import ') || trimmed.startsWith('from ')) return;
      if (lang !== 'python' && /^[};]+$/.test(trimmed)) {
        const closes = (trimmed.match(/\}/g) || []).length;
        braceDepth = Math.max(0, braceDepth - closes);
        while (loopBraceStack.length > 0 && braceDepth < loopBraceStack[loopBraceStack.length - 1]) loopBraceStack.pop();
        return;
      }

      let loopDepth = 0;
      if (lang === 'python') {
        const indent = raw.search(/\S/);
        while (indentStack.length > 0 && indentStack[indentStack.length - 1].indent >= indent) indentStack.pop();
        loopDepth = indentStack.filter((s) => s.isLoop && !s.isConst).length;
      } else {
        loopDepth = loopBraceStack.length;
      }

      const vec = new Array(36).fill(0);
      if ((lang === 'python' && /^def\s+/.test(trimmed)) || (lang !== 'python' && /^(function\s+\w+|(?:int|void|long|double|boolean|String|auto)\s+\w+\s*\()/.test(trimmed))) {
        vec[0] = 1;
        curFunc = trimmed.match(/^def\s+([a-zA-Z_]\w*)/)?.[1];
        const info = funcs[curFunc] || { calls: 0, divArgs: 0 };
        if (info.calls >= 2) {
          if (info.divArgs >= 2) vec[29] = 1;
          else if (!hasMemo) {
            vec[30] = 1;
            addHint(lineNo, 'exp_rec', 'critical', `Branching recursion in \`${curFunc}\` without memoization scales exponentially (~O(2^n)).`);
          }
        } else if (info.calls === 1) {
          if (info.divArgs >= 1) vec[29] = 1; else vec[28] = 1;
        }
        if (hasMemo) vec[31] = 1;
      } else if (/^(for|for\s*\()\b/.test(trimmed)) {
        vec[1] = 1;
        const isConst = lang === 'python' && /range\(\s*\d+\s*\)/.test(trimmed);
        vec[13] = isConst ? 0 : 1; vec[14] = isConst ? 1 : 0; vec[35] = isConst ? 1 : 0;
        if (lang === 'python') indentStack.push({ indent: raw.search(/\S/), isLoop: true, isConst });
        else if (!isConst) loopBraceStack.push(braceDepth + 1);
        if (!isConst) maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1);
        if (!isConst && loopDepth + 1 >= 3) addHint(lineNo, 'triple', 'critical', 'Triple-nested loop detected (~O(n^3)).');
      } else if (/^while\s*[\s(]/.test(trimmed)) {
        vec[2] = 1;
        const ahead = lines.slice(idx + 1, idx + 8).join('\n');
        const halving = /\/\/=\s*2|>>=\s*1|\/\/\s*2|\/=\s*2/.test(ahead);
        if (halving) hasHalvingAny = true;
        vec[16] = halving ? 1 : 0; vec[17] = halving ? 0 : 1; vec[13] = halving ? 0 : 1;
        if (lang === 'python') indentStack.push({ indent: raw.search(/\S/), isLoop: true, isConst: halving });
        else if (!halving) loopBraceStack.push(braceDepth + 1);
        if (!halving) maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1);
      } else if (/^if[\s(]/.test(trimmed)) vec[4] = 1;
      else if (/^return\b/.test(trimmed)) vec[5] = 1;
      else if (/\+=/.test(trimmed)) {
        vec[8] = 1;
        const lhs = trimmed.split('+=')[0].trim();
        if (loopDepth > 0 && strVars.has(lhs)) {
          vec[22] = 1; vec[26] = 1;
          addHint(lineNo, 'str_add', 'warning', `String \`+=\` inside loop on \`${lhs}\` copies buffer repeatedly (~O(n^2)).`);
        }
      } else if (/=/.test(trimmed) && !/==|!=|<=|>=/.test(trimmed)) vec[6] = 1;

      if (lang !== 'python') {
        const opens = (trimmed.match(/\{/g) || []).length;
        const closes = (trimmed.match(/\}/g) || []).length;
        braceDepth += opens - closes;
        while (loopBraceStack.length > 0 && braceDepth < loopBraceStack[loopBraceStack.length - 1]) loopBraceStack.pop();
      }

      if (lang === 'python' && /\b(not\s+)?in\s+([a-zA-Z_]\w*)/.test(trimmed)) {
        vec[9] = 1;
        const cont = trimmed.match(/\bin\s+([a-zA-Z_]\w*)/)?.[1];
        if (hashVars.has(cont)) vec[24] = 1;
        else if (loopDepth > 0 && /^if\s+/.test(trimmed)) {
          vec[19] = 1;
          addHint(lineNo, 'in_list', 'critical', `Linear membership scan \`in ${cont}\` inside loop (~O(n^2)). Convert to a \`set\`.`);
        }
      }
      if (lang !== 'python' && /\.(includes|contains)\s*\(/.test(trimmed) && loopDepth > 0) {
        const cont = trimmed.match(/([a-zA-Z_]\w*)\.(includes|contains)\s*\(/)?.[1];
        if (!hashVars.has(cont)) {
          vec[9] = 1; vec[19] = 1;
          addHint(lineNo, 'in_list', 'critical', `Linear \`.includes()/.contains()\` scan on \`${cont}\` inside loop (~O(n^2)). Use a Set/HashSet.`);
        }
      }
      if (/\.(pop\(\s*0\s*\)|insert\(\s*0|shift\(\s*\))/.test(trimmed)) {
        vec[7] = 1; vec[20] = 1;
        if (loopDepth > 0) addHint(lineNo, 'pop0', 'critical', 'Front removal (`pop(0)` / `shift()`) shifts remaining items (O(n) per step). Use deque/head index.');
      }
      if (/\.(index|count|remove)\(/.test(trimmed)) {
        vec[7] = 1; vec[21] = 1;
        if (loopDepth > 0) addHint(lineNo, 'index', 'warning', 'Linear scan method inside loop (~O(n^2)). Prebuild a hash map.');
      }
      if (/\b(sorted\(|\.sort\(|std::sort|Arrays\.sort)/.test(trimmed)) {
        vec[7] = 1; vec[23] = 1;
        if (loopDepth > 0) addHint(lineNo, 'sort_loop', 'critical', 'Sorting inside a loop multiplies work to O(n^2 log n).');
      }
      if (loopDepth > 0 && /\.append\(|\.push\(|\.add\(|\.extend\(/.test(trimmed)) { vec[7] = 1; vec[26] = 1; }
      if (loopDepth > 0 && lang === 'python' && /\[[^\]]*:[^\]]*\]/.test(trimmed)) {
        vec[10] = 1; vec[27] = 1;
        addHint(lineNo, 'slice', 'warning', 'Slicing inside a loop allocates an O(n) copy each iteration.');
      }
      if (curFunc && new RegExp(`\\b${curFunc}\\s*\\(`).test(trimmed) && !/^def\s+/.test(trimmed)) {
        const info = funcs[curFunc] || { calls: 0, divArgs: 0 };
        vec[7] = 1;
        if (info.calls >= 2 && info.divArgs < 2 && !hasMemo) vec[30] = 1;
        else if (info.divArgs >= 1) vec[29] = 1;
        else vec[28] = 1;
        if (hasMemo) vec[31] = 1;
      }

      vec[11] = Math.min(1, loopDepth / 4);
      records.push({ vec, lineNo });
    });

    if (records.length === 0) records.push({ vec: new Array(36).fill(0), lineNo: 1 });
    const maxLdNorm = Math.min(1, maxLoopDepth / 4);
    const features = records.map((r, i) => {
      const v = r.vec.slice();
      v[12] = maxLdNorm; v[34] = i / Math.max(1, records.length - 1);
      return v;
    });
    return { features, lineNos: records.map((r) => r.lineNo), hints, maxLoopDepth, hasMemo, hasHalvingAny };
  }

  /* ---------- Static Code Metrics (CC, Cognitive, Halstead, MI) ---------- */
  function computeStaticMetrics(source) {
    const lines = source.split('\n');
    const sloc = Math.max(1, lines.filter((l) => l.trim() && !l.trim().startsWith('#') && !l.trim().startsWith('//')).length);
    let cc = 1, cog = 0, ops = 0;
    lines.forEach((raw) => {
      const t = raw.trim();
      const indent = Math.max(0, Math.floor(raw.search(/\S/) / 4));
      if (/\b(if|elif|for|while|except|case|catch)\b/.test(t)) { cc += 1; cog += 1 + indent; }
      if (/(&&|\|\||\band\b|\bor\b)/.test(t)) { cc += 1; cog += 1; }
      ops += (t.match(/[+\-*/=<>!&|]+|\b(return|if|for|while|def|function)\b/g) || []).length;
    });
    const tokens = (source.match(/[a-zA-Z_]\w*|\d+/g) || []);
    const vocab = Math.max(2, new Set(tokens).size + 6);
    const vol = Math.max(1, (ops + tokens.length) * Math.log2(vocab));
    const mi = Math.max(0, Math.min(100, ((171 - 5.2 * Math.log(vol) - 0.23 * cc - 16.2 * Math.log(sloc)) / 171) * 100));
    return {
      cc, ccGrade: cc <= 5 ? 'A' : cc <= 10 ? 'B' : cc <= 20 ? 'C' : 'D',
      cog, mi: mi.toFixed(1), miGrade: mi >= 80 ? 'A' : mi >= 60 ? 'B' : 'C',
      halstead: vol.toFixed(0)
    };
  }

  /* ---------- Python Auto-Optimizer ---------- */
  function autoOptimize(source, lang) {
    if (lang !== 'python') return { changed: false };
    let code = source;
    const fixes = [];
    const listM = code.match(/^(\s*)([a-zA-Z_]\w*)\s*=\s*\[\s*\]\s*$/m);
    if (listM && new RegExp(`\\b(?:not\\s+)?in\\s+${listM[2]}\\b`).test(code)) {
      const v = listM[2];
      code = code.replace(new RegExp(`^(\\s*)${v}\\s*=\\s*\\[\\s*\\]\\s*$`, 'm'), `$1${v} = set()`);
      code = code.replace(new RegExp(`\\b${v}\\.append\\(`, 'g'), `${v}.add(`);
      fixes.push(`Converted \`${v}\` from \`list\` to \`set\` for O(1) lookup.`);
    }
    const popM = code.match(/\b([a-zA-Z_]\w*)\.pop\(\s*0\s*\)/);
    if (popM) {
      const q = popM[1];
      if (!code.includes('from collections import deque')) code = 'from collections import deque\n' + code;
      code = code.replace(new RegExp(`(\\b${q}\\s*=\\s*)list\\(([^)]+)\\)`), '$1deque($2)');
      code = code.replace(new RegExp(`\\b${q}\\.pop\\(\\s*0\\s*\\)`, 'g'), `${q}.popleft()`);
      fixes.push(`Swapped \`${q}.pop(0)\` to \`deque.popleft()\`.`);
    }
    const sM = code.match(/^(\s*)([a-zA-Z_]\w*)\s*=\s*(['"])\3\s*$/m);
    if (sM && /\b(for|while)\b/.test(code) && new RegExp(`^\\s*${sM[2]}\\s*\\+=`, 'm').test(code)) {
      const sv = sM[2];
      code = code.replace(new RegExp(`^(\\s*)${sv}\\s*=\\s*(['"])\\2\\s*$`, 'm'), `$1${sv}_parts = []`);
      code = code.replace(new RegExp(`^(\\s*)${sv}\\s*\\+=\\s*(.+)$`, 'gm'), `$1${sv}_parts.append($2)`);
      code = code.replace(new RegExp(`\\blen\\(${sv}\\)`, 'g'), `len(''.join(${sv}_parts))`);
      code = code.replace(new RegExp(`(\\breturn\\s+)${sv}\\b`, 'g'), `$1''.join(${sv}_parts)`);
      fixes.push(`Replaced string \`+=\` loop on \`${sv}\` with list append + \`''.join()\`.`);
    }
    if (!code.includes('@lru_cache') && /def\s+(\w+)\([^)]+\):[\s\S]*\1\s*\([\s\S]*\1\s*\(/.test(code) && !code.includes('// 2')) {
      const fnM = code.match(/^(\s*)def\s+(\w+)\([^)]+\):/m);
      if (fnM) {
        const ind = fnM[1];
        code = code.replace(fnM[0], `${ind}@lru_cache(maxsize=None)\n${fnM[0]}`);
        if (!code.includes('from functools import lru_cache')) code = 'from functools import lru_cache\n' + code;
        fixes.push(`Added \`@lru_cache(maxsize=None)\` to remove exponential recomputation.`);
      }
    }
    if (fixes.length === 0 || code === source) return { changed: false };
    const aLines = source.split('\n'), bLines = code.split('\n');
    const diff = ['--- before.py', '+++ after.py'];
    const maxL = Math.max(aLines.length, bLines.length);
    for (let i = 0; i < maxL; i++) {
      if (aLines[i] === bLines[i]) diff.push(' ' + (aLines[i] ?? ''));
      else {
        if (i < aLines.length) diff.push('-' + aLines[i]);
        if (i < bLines.length) diff.push('+' + bLines[i]);
      }
    }
    return { changed: true, optimizedCode: code, fixes, diff };
  }

  const cliffN = (alpha, logC, budgetS) => alpha <= 0.08 ? null : (() => {
    const ln = (Math.log10(budgetS) - logC) / alpha;
    return ln > 12 ? 1e12 : ln < 0 ? 1 : Math.round(10 ** ln);
  })();
  const fmtN = (v) => v === null ? 'No cliff' : v >= 1e9 ? (v / 1e9).toFixed(1) + 'B' : v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(1) + 'K' : String(v);
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  function highlightCode(raw) {
    // Safe placeholder-based highlighter (escapes all HTML first — zero XSS)
    const tokens = [];
    const stash = (cls, txt) => {
      const id = `\x00T${tokens.length}\x00`;
      tokens.push(`<span class="${cls}">${esc(txt)}</span>`);
      return id;
    };
    let s = String(raw || '');
    s = s.replace(/(#.*$|\/\/.*$)/gm, (m) => stash('tok-cm', m));
    s = s.replace(/(['"])(?:\\.|(?!\1).)*\1/g, (m) => stash('tok-str', m));
    s = s.replace(/\b(def|return|for|while|if|elif|else|in|not|and|or|from|import|as|const|let|var|function|new|class|int|void|public|private|auto|true|false|True|False|None|null)\b/g, (m) => stash('tok-kw', m));
    s = s.replace(/\b(range|len|set|list|dict|deque|sorted|sum|min|max|lru_cache|print|ArrayList|HashSet|vector|unordered_set)\b/g, (m) => stash('tok-fn', m));
    s = s.replace(/\b\d+(?:\.\d+)?\b/g, (m) => stash('tok-num', m));
    s = esc(s);
    return s.replace(/\x00T(\d+)\x00/g, (_, idx) => tokens[Number(idx)] || '');
  }

  let activeSlaBudget = 1.0;

  function renderCurveSvg(alpha, loA, hiA, logC, budgetS) {
    const bS = Number.isFinite(budgetS) ? budgetS : activeSlaBudget;
    const bLbl = bS === 0.1 ? '100 ms' : bS === 10.0 ? '10 s' : '1 s';
    const bLog = Math.log10(bS);
    const W = 620, H = 250, padL = 56, padR = 30, padT = 22, padB = 38;
    const logNs = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7];
    const yMin = -6, yMax = 2;
    const xP = (lx) => padL + ((lx - 1) / 6) * (W - padL - padR);
    const yP = (ly) => H - padB - ((Math.max(yMin, Math.min(yMax, ly)) - yMin) / (yMax - yMin)) * (H - padT - padB);
    const upper = logNs.map((lx) => `${xP(lx).toFixed(1)},${yP(logC + hiA * lx).toFixed(1)}`);
    const lower = [...logNs].reverse().map((lx) => `${xP(lx).toFixed(1)},${yP(logC + loA * lx).toFixed(1)}`);
    const mid = logNs.map((lx) => `${xP(lx).toFixed(1)},${yP(logC + alpha * lx).toFixed(1)}`).join(' ');
    const nCliff = cliffN(alpha, logC, bS);
    const lxCliff = nCliff !== null ? Math.log10(Math.max(1, nCliff)) : null;
    const showCliff = lxCliff !== null && lxCliff >= 1.0 && lxCliff <= 7.0;
    const cx = showCliff ? xP(lxCliff) : 0;
    const cy = yP(bLog);
    const yTicks = [[-6, '1 µs'], [-4, '100 µs'], [-2, '10 ms'], [0, '1 s'], [2, '100 s']];
    const gridH = yTicks.map(([v, lbl]) => {
      const yy = yP(v).toFixed(1);
      return `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="rgba(255,255,255,0.06)"/>
        <text x="${padL - 8}" y="${(yP(v) + 3.5).toFixed(1)}" text-anchor="end" fill="#6b7a8c" font-size="9.5" font-family="JetBrains Mono,monospace">${lbl}</text>`;
    }).join('');
    const xTicks = [[1, '10'], [2, '100'], [3, '1K'], [4, '10K'], [5, '100K'], [6, '1M'], [7, '10M']];
    const gridV = xTicks.map(([lx, lbl]) => {
      const xx = xP(lx).toFixed(1);
      return `<line x1="${xx}" y1="${padT}" x2="${xx}" y2="${H - padB}" stroke="rgba(255,255,255,0.045)"/>
        <text x="${xx}" y="${H - 18}" text-anchor="middle" fill="#6b7a8c" font-size="9.5" font-family="JetBrains Mono,monospace">${lbl}</text>`;
    }).join('');
    const budLine = `<line x1="${padL}" y1="${cy.toFixed(1)}" x2="${W - padR}" y2="${cy.toFixed(1)}" stroke="#f87171" stroke-width="1.2" stroke-dasharray="4 4" stroke-opacity="0.85"/>
      <text x="${padL + 6}" y="${(cy - 6).toFixed(1)}" fill="#f87171" font-size="9.5" font-family="JetBrains Mono,monospace">timeout budget · ${bLbl}</text>`;
    const cliffMarker = showCliff
      ? `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${H - padB}" stroke="#f87171" stroke-dasharray="3 3" stroke-opacity="0.65"/>
         <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10" fill="rgba(248,113,113,0.22)" class="cliff-pulse"/>
         <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#f87171" stroke="#070a0d" stroke-width="1.8"/>
         <rect x="${Math.min(W - padR - 92, cx + 10).toFixed(1)}" y="${(cy - 24).toFixed(1)}" width="88" height="19" rx="4" fill="#070a0d" fill-opacity="0.88" stroke="#f87171" stroke-opacity="0.5"/>
         <text x="${(Math.min(W - padR - 92, cx + 10) + 44).toFixed(1)}" y="${(cy - 11.5).toFixed(1)}" text-anchor="middle" fill="#fda4af" font-size="10" font-weight="700" font-family="JetBrains Mono,monospace">N* ≈ ${fmtN(nCliff)}</text>
         <text x="${Math.min(W - padR - 4, cx + 10).toFixed(1)}" y="${(cy + 14).toFixed(1)}" text-anchor="${cx > W - 130 ? 'end' : 'start'}" fill="#94a3b8" font-size="9" font-family="JetBrains Mono,monospace">timeout cliff</text>`
      : '';
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Log-log runtime scaling curve">
      <text x="10" y="${padT - 8}" fill="#6b7a8c" font-size="8.5" font-family="JetBrains Mono,monospace">TIME</text>
      ${gridH}${gridV}${budLine}
      <polygon points="${upper.concat(lower).join(' ')}" fill="var(--accent-soft)"/>
      <polyline points="${mid}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      ${cliffMarker}
      <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="#6b7a8c" font-size="8.5" font-family="JetBrains Mono,monospace">INPUT SIZE N →</text>
    </svg>`;
  }

  let activeCode = '';
  const getCode = () => {
    const el = document.getElementById('codeInput');
    return el ? el.value : activeCode;
  };
  const setCode = (c) => {
    activeCode = c;
    const el = document.getElementById('codeInput');
    if (el) el.value = c;
  };

  function streamTokens(thinkStr, ansStr) {
    if (streamTimer) clearInterval(streamTimer);
    const tEl = document.getElementById('lmThinkText');
    const aEl = document.getElementById('lmAnswerText');
    const cur = document.getElementById('lmCursor');
    if (tEl) tEl.textContent = '';
    if (aEl) aEl.textContent = '';
    if (cur) cur.style.display = 'inline-block';
    const tWords = thinkStr ? thinkStr.split(' ') : [];
    const aWords = ansStr ? ansStr.split(' ') : [];
    const all = [...tWords.map((w) => ['t', w]), ...aWords.map((w) => ['a', w])];
    let i = 0;
    streamTimer = setInterval(() => {
      if (i >= all.length) {
        clearInterval(streamTimer);
        streamTimer = null;
        if (cur) cur.style.display = 'none';
        return;
      }
      const [kind, w] = all[i++];
      if (kind === 't' && tEl) tEl.textContent += (tEl.textContent ? ' ' : '') + w;
      else if (aEl) aEl.textContent += (aEl.textContent ? ' ' : '') + w;
    }, 24);
  }

  function analyzeAndRender() {
    if (!MODEL) return;
    const code = getCode();
    const t0 = performance.now();
    const ext = extractFeatures(code, currentLang);
    const out = forwardCliffNet(ext.features);

    const alpha = out.alpha;
    const logC = out.log10_c;

    const qA = MODEL.conformal.alpha_q90 || 0.097;
    const qB = MODEL.conformal.beta_q90 || 0.08;
    const loA = Math.max(0, alpha - qA), hiA = Math.min(3.8, alpha + qA);
    const loB = Math.max(0, out.beta - qB), hiB = Math.min(2.8, out.beta + qB);
    const risk = (out.bigO === 'O(2^n)' || out.bigO === 'O(n^3)' || alpha >= 2.5) ? 'critical'
      : (out.bigO === 'O(n^2)' || alpha >= 1.65) ? 'high'
      : (out.bigO === 'O(n log n)' || alpha >= 1.08) ? 'moderate' : 'low';

    const promptToks = buildLmPrompt({ ...out, alpha }, ext.hints, ext.hasMemo, ext.hasHalvingAny, risk);
    const tapeEl = document.getElementById('lmTokenTape');
    if (tapeEl) {
      tapeEl.innerHTML = promptToks.map((tk) => {
        const hi = tk.startsWith('CLS_') || tk.startsWith('TRAP_') || tk.startsWith('RISK_');
        return `<span class="tok-chip${hi ? ' tok-hi' : ''}">${esc(tk)}</span>`;
      }).join('');
    }
    const genToks = lmGenerate(promptToks, 44);
    const dt = performance.now() - t0;

    let mode = null; const tArr = [], aArr = [];
    genToks.forEach((tk) => {
      if (tk === '<think>') mode = 't';
      else if (tk === '</think>') mode = null;
      else if (tk === '<answer>') mode = 'a';
      else if (tk === '</answer>') mode = null;
      else if (mode === 't') tArr.push(tk);
      else if (mode === 'a') aArr.push(tk);
    });
    const clean = (arr) => arr.join(' ').replace(/ \./g, '.').replace(/ ,/g, ',').trim();
    streamTokens(clean(tArr), clean(aArr));

    const infEl = document.getElementById('inferTime');
    if (infEl) infEl.textContent = `${dt.toFixed(2)} ms`;
    const bigODisp = out.bigO.replace('^2', '²').replace('^3', '³').replace('^n', 'ⁿ');
    document.getElementById('kpiBigO').textContent = bigODisp;
    const confBar = document.getElementById('confMeterFill');
    if (confBar) confBar.style.width = `${Math.max(3, Math.min(100, out.conf * 100)).toFixed(1)}%`;
    document.getElementById('kpiAlpha').textContent = alpha.toFixed(2);
    document.getElementById('kpiAlphaBand').textContent = `90% CI [${loA.toFixed(2)}, ${hiA.toFixed(2)}]`;
    document.getElementById('kpiBeta').textContent = out.beta.toFixed(2);
    document.getElementById('kpiBetaBand').textContent = `90% CI [${loB.toFixed(2)}, ${hiB.toFixed(2)}]`;
    document.getElementById('trustConf').textContent = `${(out.conf * 100).toFixed(1)}%`;
    document.getElementById('trustEntropy').textContent = out.entropy.toFixed(2);
    const entFill = document.getElementById('entropyMeterFill');
    if (entFill) entFill.style.width = `${Math.max(3, Math.min(100, out.entropy * 100)).toFixed(1)}%`;
    const tt = document.getElementById('trustTier');
    tt.textContent = out.trust.toUpperCase();
    const badge = document.getElementById('trustBadgeBox');
    if (badge) {
      badge.dataset.tier = out.trust;
    }

    const slaLbl = activeSlaBudget === 0.1 ? '100 ms' : activeSlaBudget === 10.0 ? '10 s' : '1 s';
    const slaN = cliffN(alpha, logC, activeSlaBudget);
    const formulaEl = document.getElementById('curveFormula');
    if (formulaEl) {
      formulaEl.innerHTML = `<span><strong>N* ≈ ${slaN === null ? '∞' : slaN.toLocaleString()}</strong> inputs at ${slaLbl}</span>` +
        `<span style="color:var(--accent)">t(n) = 10<sup>${logC.toFixed(2)}</sup> · n<sup>${alpha.toFixed(2)}</sup></span>` +
        `<span>α ∈ [${loA.toFixed(2)}, ${hiA.toFixed(2)}] (90%)</span>`;
    }
    document.getElementById('chartBox').innerHTML = renderCurveSvg(alpha, loA, hiA, logC, activeSlaBudget);

    const hintInline = document.getElementById('verdictHint');
    if (hintInline) {
      if (ext.hints.length > 0) {
        hintInline.textContent = `L${ext.hints[0].line}: ${ext.hints[0].message}`;
      } else {
        hintInline.textContent = `No hidden quadratic or exponential trap detected.`;
      }
    }

    const nLines = code.split('\n').length;
    const fnM = code.match(/def\s+([a-zA-Z_]\w*)/);
    const srcMeta = document.getElementById('sourceFileMeta');
    if (srcMeta) srcMeta.textContent = `SOURCE · ${(fnM ? fnM[1] : 'snippet').toUpperCase()}.PY`;
    const srcSub = document.getElementById('sourceFileSub');
    if (srcSub) srcSub.textContent = `Python · ${nLines} lines · AST encoder`;

    const sm = computeStaticMetrics(code);
    const maxLoop = ext.hints.length && /triple/i.test(ext.hints[0].message) ? 3 : (ext.hints.length ? 2 : 1);
    document.getElementById('staticMetrics').innerHTML = [
      ['CYCLOMATIC', `${sm.cc}`, 'McCabe', 'var(--ink)'],
      ['COGNITIVE', `${sm.cog}`, `nesting depth ${maxLoop}`, 'var(--ink)'],
      ['MAINTAINABILITY', `${sm.mi}`, `grade ${sm.miGrade}`, 'var(--accent)'],
      ['HALSTEAD', `${sm.halstead}`, 'volume', 'var(--ink)']
    ].map(([l, v, sub, c]) => `<div class="metric-tile"><div class="kpi-label">${l}</div><div class="mval mono num" style="color:${c}">${v}</div><div class="msub">${sub}</div></div>`).join('');

    document.getElementById('probBars').innerHTML = MODEL.classes.map((cls, i) => {
      const disp = cls.replace('^2', '²').replace('^3', '³').replace('^n', 'ⁿ');
      const pct = out.probs[i] * 100;
      const win = i === out.bestIdx;
      return `<div class="bar-row">
        <span class="mono" style="font-weight:${win ? 700 : 400};color:${win ? 'var(--ink)' : 'var(--muted)'}">${disp}</span>
        <div class="bar-track"><div class="bar-fill${win ? ' win' : ''}" style="width:${Math.max(0.8, pct).toFixed(1)}%"></div></div>
        <span class="mono num" style="text-align:right;font-weight:${win ? 700 : 400};color:${win ? 'var(--accent)' : 'var(--muted)'}">${pct >= 1 ? pct.toFixed(1) : pct.toFixed(2)}%</span>
      </div>`;
    }).join('');

    const ls = {};
    ext.lineNos.forEach((ln, i) => { ls[ln] = (ls[ln] || 0) + out.attn[i]; });
    const maxS = Math.max(0.01, ...Object.values(ls));
    document.getElementById('heatView').innerHTML = code.split('\n').map((txt, idx) => {
      const ln = idx + 1, sc = ls[ln] || 0, ratio = sc / maxS, barW = Math.round(ratio * 100);
      const hot = ratio >= 0.72 && sc > 0.05;
      const bg = hot ? `rgba(93,242,168,0.12)` : (sc > 0.08 ? `rgba(93,242,168,${(ratio * 0.07).toFixed(3)})` : 'transparent');
      const edge = hot ? 'border-left:2px solid var(--accent);' : 'border-left:2px solid transparent;';
      return `<div class="heat-line" style="background:${bg};${edge}">
        <span class="heat-ln">${ln}</span>
        <span class="heat-code">${highlightCode(txt || ' ')}</span>
        <span class="heat-meter"><span class="heat-bar"><span style="width:${barW}%;background:${hot ? 'var(--accent)' : 'rgba(93,242,168,0.52)'}"></span></span><span class="heat-pct mono num" style="color:${hot ? 'var(--accent)' : 'var(--muted)'}">${Math.round(sc * 100)}%</span></span>
      </div>`;
    }).join('');

    const opt = autoOptimize(code, currentLang);
    const fixBar = document.getElementById('inlineAutoFix');
    if (fixBar) {
      if (opt.changed) {
        lastAutoFixCode = opt.optimizedCode;
        fixBar.style.display = 'block';
        document.getElementById('inlineFixDiff').innerHTML = opt.diff.map((ln) =>
          `<div class="${ln.startsWith('+') && !ln.startsWith('+++') ? 'diff-add' : ln.startsWith('-') && !ln.startsWith('---') ? 'diff-rem' : 'diff-hdr'}">${esc(ln)}</div>`
        ).join('');
      } else {
        lastAutoFixCode = null;
        fixBar.style.display = 'none';
      }
    }
  }

  function renderPresets() {
    const row = document.getElementById('presetRow');
    row.innerHTML = '';
    (PRESETS[currentLang] || []).forEach((pr, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'pill' + (idx === 0 ? ' active' : '');
      b.textContent = pr.label;
      b.addEventListener('click', () => {
        row.querySelectorAll('.pill').forEach((x) => x.classList.remove('active'));
        b.classList.add('active');
        setCode(pr.code);
        analyzeAndRender();
      });
      row.appendChild(b);
    });
    setCode(PRESETS[currentLang][0].code);
  }

  async function loadBenchmarks() {
    try {
      const [rRes, lRes, v4Res] = await Promise.all([fetch('./report_v2.json'), fetch('./lm_report.json'), fetch('./results_v4.json')]);
      const r = await rRes.json(), lm = await lRes.json();
      const v4 = v4Res.ok ? await v4Res.json() : null;
      const strip = document.getElementById('benchKpiStrip');
      if (strip) {
        const idF = r.in_distribution_test.CliffNet_Full;
        const oodF = r.ood_unseen_families.CliffNet_Full;
        const cc = r.conformal_calibration;
        const tiles = [
          ['BIG-O ACCURACY', `held-out · n = ${idF.n}`, `${(idF.big_o_acc * 100).toFixed(0)}%`, `Macro-F1 ${idF.macro_f1.toFixed(3)} · temperature-scaled class probabilities`, 100],
          ['MAE(<span style="text-transform:none">α</span>)', 'runtime exponent', idF.mae_alpha.toFixed(4), `R² ${idF.r2_alpha} · memory MAE(<span style="text-transform:none">β</span>) ${idF.mae_beta}`, 96],
          ['HOTSPOT ±1 LINE', 'attention blame', `${(idF.hotspot_top1_pm1 * 100).toFixed(0)}%`, `${(oodF.hotspot_top1_pm1 * 100).toFixed(1)}% on ${oodF.n} unseen-family programs`, 100],
          ['90% INTERVAL COVERAGE', 'conformal', `${(idF.conformal_cov_alpha90 * 100).toFixed(1)}%`, `${(oodF.conformal_cov_alpha90 * 100).toFixed(1)}% on unseen families — reported, not hidden`, 92],
          ['CALIBRATION · ECE', `temperature τ = ${cc.temperature}`, `${cc.ece_before.toFixed(4)} → ${cc.ece_after.toFixed(4)}`, 'expected calibration error before → after scaling', 100],
          ['CLIFFLM EXACT', `val · ${lm.parameters.toLocaleString()} params`, lm.val_exact_match.toFixed(3), `${lm.n_heads} heads · d_model ${lm.d_model} · ${lm.vocab_size}-token vocab`, 100],
          ['MEDIAN INFERENCE', 'per function', `${idF.median_infer_ms.toFixed(2)} ms`, 'CliffNet forward pass · pure NumPy · CPU', 94],
          ['UNSEEN-FAMILY MAE(<span style="text-transform:none">α</span>)', `OOD · n = ${oodF.n}`, oodF.mae_alpha.toFixed(4), `Big-O still ${(oodF.big_o_acc * 100).toFixed(0)}% on families held out of training`, 85],
        ];
        strip.innerHTML = tiles.map(([k, rlbl, v, s, p]) => `<div class="bstat"><div class="bstat-top"><span class="bstat-k">${k}</span><span class="bstat-r mono">${rlbl}</span></div><div class="bstat-v mono num">${v}</div><div class="bstat-rule"><span style="width:${p}%"></span></div><div class="bstat-s">${s}</div></div>`).join('');
        const hParams = document.getElementById('heroStatParams');
        const hAcc = document.getElementById('heroStatAcc');
        const hCov = document.getElementById('heroStatCov');
        if (hParams) hParams.textContent = (r.parameters + lm.parameters).toLocaleString();
        if (hAcc) hAcc.textContent = `${(idF.big_o_acc * 100).toFixed(0)}%`;
        if (hCov) hCov.textContent = `${(idF.conformal_cov_alpha90 * 100).toFixed(1)}%`;
        const bStatus = document.getElementById('benchLiveStatus');
        if (bStatus) bStatus.textContent = 'live · report_v2.json fetched from GitHub Pages';
      }
      const probFoot = document.getElementById('probEceFoot');
      if (probFoot) {
        const cc = r.conformal_calibration;
        probFoot.textContent = `ECE ${cc.ece_before.toFixed(4)} → ${cc.ece_after.toFixed(4)} after calibration`;
        const tEl = document.getElementById('probTauLabel');
        if (tEl) tEl.textContent = `τ = ${cc.temperature}`;
        const vEl = document.getElementById('verdictTauLabel');
        if (vEl) vEl.textContent = `temperature τ = ${cc.temperature}`;
      }
    } catch {
      const bStatus = document.getElementById('benchLiveStatus');
      if (bStatus) bStatus.textContent = 'offline · cached snapshot';
    }
  }

  async function init() {
    const [wRes, lmRes] = await Promise.all([fetch('./weights.json'), fetch('./lm_weights.json')]);
    MODEL = await wRes.json();
    LM = await lmRes.json();
    const lmm = document.getElementById('lmMeta');
    if (lmm) lmm.textContent = `${LM.n_heads}-head causal · ${(LM.vocab_size || (LM.vocab ? LM.vocab.length : 189))}-token vocab · greedy decode`;

    document.getElementById('runBtn')?.addEventListener('click', analyzeAndRender);
    document.querySelectorAll('.sla-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.sla-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activeSlaBudget = parseFloat(btn.dataset.sla) || 1.0;
        analyzeAndRender();
      });
    });

    const FLAG_DOCS = {
      cli: [
        ['--diff-fix', 'Rewrites the costliest hotspot when the transformation is semantics-preserving, and prints a unified diff.'],
        ['--calibrate-snippet', 'Measures this CPU once so model coefficients convert to seconds on your machine. Your target function is never executed.'],
      ],
      gate: [
        ['--scan', 'Encodes and ranks every Python file in the directory against your configured complexity limit.'],
        ['--fail-above', 'Exits 1 when any file exceeds the Big-O threshold (e.g. O(n^2)), failing CI automatically.'],
      ],
      gha: [
        ['pull_request', 'Runs on every pull request so quadratic or cubic regressions are caught before merging into main.'],
        ['--fail-above O(n^2)', 'Enforces the exact same threshold in CI as on your laptop.'],
      ],
      oracle: [
        ['--func / --n-arg', 'Selects the target Python function and designated size parameter for empirical probing.'],
        ['--budget 1s', 'Solves the exact SLA cliff N* where projected time crosses your budget and emits strict JSON.'],
      ],
    };
    const renderFlags = (tab) => {
      const box = document.getElementById('flagRefList');
      if (!box) return;
      box.innerHTML = (FLAG_DOCS[tab] || FLAG_DOCS.cli).map(([fl, desc]) => `<div class="flag-item"><code>${esc(fl)}</code><p>${esc(desc)}</p></div>`).join('');
    };
    renderFlags('cli');

    document.querySelectorAll('.ci-tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.ci-tab-btn').forEach((b) => b.classList.remove('active'));
        document.querySelectorAll('.ci-pane').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById('ci-pane-' + btn.dataset.citab)?.classList.add('active');
        renderFlags(btn.dataset.citab);
      });
    });

    document.querySelectorAll('[data-copy-target]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const el = document.getElementById(btn.dataset.copyTarget);
        if (!el) return;
        try {
          await navigator.clipboard.writeText(el.textContent);
          btn.textContent = 'Copied';
          setTimeout(() => { btn.textContent = 'Copy'; }, 1300);
        } catch {}
      });
    });

    renderPresets();
    analyzeAndRender();
    loadBenchmarks();
  }

  init().catch((err) => {
    console.error(err);
  });
})();
