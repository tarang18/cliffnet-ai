/* CliffNet AI v2 Studio — Runs BOTH CliffNet (AST Self-Attention) AND CliffLM (4-head causal Transformer) offline in JS */
(function () {
  const PRESETS = {
    python: [
      {
        label: 'triple_sum',
        code: `def triple_sum(arr):\n    n = len(arr)\n    total = 0\n    for i in range(n):\n        for j in range(n):\n            for k in range(n):\n                total += arr[i] * arr[j] * arr[k]\n    return total`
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
    const pushNode = (vec, lineNo) => {
      if (records.length < 64) records.push({ vec, lineNo });
    };
    const SORT_NAMES = new Set(['sort', 'sorted']);
    const LIN_METHODS = new Set(['index', 'count', 'remove']);
    const HASH_NAMES = new Set(['set', 'dict', 'Counter', 'defaultdict']);
    const LOG_NAMES = new Set(['bisect', 'bisect_left', 'bisect_right', 'insort', 'heappush', 'heappop', 'heapify']);
    const AGG_NAMES = new Set(['sum', 'min', 'max', 'any', 'all']);

    function emitPythonCalls(expr, lineNo, depthVal, inFn) {
      const re = /(?:([a-zA-Z_]\w*)\.)?([a-zA-Z_]\w*)\s*\(([^()]*)\)/g;
      let m;
      while ((m = re.exec(expr)) !== null) {
        const base = m[1] || '';
        const name = m[2];
        const args = m[3] || '';
        if (['if', 'for', 'while', 'elif', 'def', 'return', 'and', 'or', 'not'].includes(name)) continue;
        const cv = new Array(36).fill(0);
        cv[7] = 1;
        cv[11] = Math.min(1, depthVal / 4);
        if (SORT_NAMES.has(name)) {
          cv[23] = 1;
          if (depthVal > 0) addHint(lineNo, 'sort_loop', 'critical', 'Sorting inside a loop multiplies work to O(n^2 log n).');
        } else if (name === 'pop' && /^\s*0\s*$/.test(args)) {
          cv[20] = 1;
          if (depthVal > 0) addHint(lineNo, 'pop0', 'critical', 'list.pop(0) shifts remaining items (O(n) per step). Use collections.deque.popleft().');
        } else if (name === 'insert' && /^\s*0\s*,/.test(args)) {
          cv[20] = 1;
          if (depthVal > 0) addHint(lineNo, 'pop0', 'critical', 'list.insert(0, x) shifts the entire list (O(n)). Use collections.deque.appendleft().');
        } else if (LIN_METHODS.has(name)) {
          cv[21] = 1;
          if (depthVal > 0) addHint(lineNo, 'index', 'warning', `Calling .${name}() inside a loop scans linearly (~O(n^2)). Index values in a dict or set.`);
        } else if (HASH_NAMES.has(name)) {
          cv[24] = 1;
        } else if (LOG_NAMES.has(name)) {
          cv[25] = 1;
        } else if (AGG_NAMES.has(name)) {
          cv[32] = 1;
          if (depthVal > 0 && /\[/.test(args)) cv[27] = 1;
        } else if ((name === 'append' || name === 'extend' || name === 'join') && depthVal > 0) {
          cv[26] = 1;
        } else if (inFn && name === inFn && !base) {
          const info = funcs[inFn] || { calls: 0, divArgs: 0 };
          if (info.calls >= 2 && info.divArgs < 2) {
            if (hasMemo) cv[31] = 1; else cv[30] = 1;
          } else if (info.divArgs >= 1) {
            cv[29] = 1;
          } else {
            cv[28] = 1;
          }
          if (hasMemo) cv[31] = 1;
        }
        pushNode(cv, lineNo);
      }
    }

    const loopBraceStack = [];
    lines.forEach((raw, idx) => {
      const lineNo = idx + 1;
      const trimmed = raw.trim();
      if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('//') || trimmed.startsWith('@') || trimmed.startsWith('import ') || trimmed.startsWith('from ')) return;

      if (lang === 'python') {
        const indent = raw.search(/\S/);
        while (indentStack.length > 0 && indentStack[indentStack.length - 1].indent >= indent) indentStack.pop();
        const loopDepth = indentStack.filter((s) => s.isLoop && !s.isConst).length;

        if (/^def\s+/.test(trimmed)) {
          const v = new Array(36).fill(0);
          v[0] = 1;
          curFunc = trimmed.match(/^def\s+([a-zA-Z_]\w*)/)?.[1] || null;
          const info = funcs[curFunc] || { calls: 0, divArgs: 0 };
          if (info.calls >= 2) {
            if (info.divArgs >= 2) v[29] = 1;
            else if (!hasMemo) {
              v[30] = 1;
              addHint(lineNo, 'exp_rec', 'critical', `Branching recursion in \`${curFunc}\` without memoization scales exponentially (~O(2^n)).`);
            }
          } else if (info.calls === 1) {
            if (info.divArgs >= 1) v[29] = 1; else v[28] = 1;
          }
          if (hasMemo) v[31] = 1;
          v[11] = Math.min(1, loopDepth / 4);
          pushNode(v, lineNo);
          return;
        }
        if (/^for\b/.test(trimmed)) {
          const isConst = /range\(\s*\d+(?:\s*,\s*\d+){0,2}\s*\)/.test(trimmed);
          const nextDepth = isConst ? loopDepth : loopDepth + 1;
          if (!isConst) maxLoopDepth = Math.max(maxLoopDepth, nextDepth);
          const v = new Array(36).fill(0);
          v[1] = 1; v[13] = isConst ? 0 : 1; v[14] = isConst ? 1 : 0; v[35] = isConst ? 1 : 0;
          if (/\[[^\]]*:[^\]]*\]/.test(trimmed)) v[15] = 1;
          v[11] = Math.min(1, nextDepth / 4);
          indentStack.push({ indent, isLoop: true, isConst });
          pushNode(v, lineNo);
          if (!isConst && nextDepth >= 3) addHint(lineNo, 'triple', 'critical', 'Triple-nested loop detected (~O(n^3)).');
          const iterExpr = trimmed.replace(/^for\s+.*?\bin\s+/, '').replace(/:\s*$/, '');
          emitPythonCalls(iterExpr, lineNo, nextDepth, curFunc);
          return;
        }
        if (/^while\b/.test(trimmed)) {
          const bodyLines = [];
          for (let j = idx + 1; j < lines.length; j++) {
            const bt = lines[j].trim();
            if (!bt || bt.startsWith('#')) continue;
            if (lines[j].search(/\S/) <= indent) break;
            bodyLines.push(bt);
          }
          const bodyTxt = bodyLines.join('\n');
          const halving = /\/\/=\s*2|>>=\s*1|\/\/\s*2|\/=\s*2|<<=\s*1|\*=\s*2/.test(bodyTxt);
          const linear = !halving && (/[+\-]=|[+\-]\s*1\b/.test(bodyTxt));
          if (halving) hasHalvingAny = true;
          const nextDepth = halving ? loopDepth : loopDepth + 1;
          if (!halving) maxLoopDepth = Math.max(maxLoopDepth, nextDepth);
          const v = new Array(36).fill(0);
          v[2] = 1; v[16] = halving ? 1 : 0; v[17] = linear ? 1 : 0; v[13] = halving ? 0 : 1;
          v[11] = Math.min(1, nextDepth / 4);
          indentStack.push({ indent, isLoop: true, isConst: halving });
          pushNode(v, lineNo);
          const condExpr = trimmed.replace(/^while\s+/, '').replace(/:\s*$/, '');
          emitPythonCalls(condExpr, lineNo, nextDepth, curFunc);
          return;
        }
        if (/^if\b|^elif\b/.test(trimmed)) {
          const v = new Array(36).fill(0);
          v[4] = 1; v[11] = Math.min(1, loopDepth / 4);
          pushNode(v, lineNo);
          if (/\b(not\s+)?in\s+([a-zA-Z_]\w*)/.test(trimmed)) {
            const cv = new Array(36).fill(0);
            cv[9] = 1; cv[11] = Math.min(1, loopDepth / 4);
            const cont = trimmed.match(/\bin\s+([a-zA-Z_]\w*)/)?.[1];
            if (hashVars.has(cont)) cv[24] = 1;
            else if (loopDepth > 0 && !/\bin\s+[\[(][^\]\)]{0,20}[\])]/.test(trimmed)) {
              cv[19] = 1;
              addHint(lineNo, 'in_list', 'critical', `Linear membership scan \`in ${cont}\` inside loop (~O(n^2)). Convert \`${cont}\` to a \`set\`.`);
            }
            pushNode(cv, lineNo);
          }
          emitPythonCalls(trimmed, lineNo, loopDepth, curFunc);
          return;
        }
        if (/^return\b/.test(trimmed)) {
          const v = new Array(36).fill(0);
          v[5] = 1; v[11] = Math.min(1, loopDepth / 4);
          pushNode(v, lineNo);
          emitPythonCalls(trimmed.slice(6), lineNo, loopDepth, curFunc);
          return;
        }
        if (/\+=|-=|\*=|\/\/=|\/=/.test(trimmed)) {
          const v = new Array(36).fill(0);
          v[8] = 1; v[11] = Math.min(1, loopDepth / 4);
          const lhs = trimmed.split(/\+=|-=|\*=|\/\/=|\/=/)[0].trim();
          if (loopDepth > 0 && strVars.has(lhs) && /\+=/.test(trimmed)) {
            v[22] = 1; v[26] = 1;
            addHint(lineNo, 'str_add', 'warning', `String \`+=\` inside loop on \`${lhs}\` copies buffer repeatedly (~O(n^2)). Use list append and ''.join().`);
          }
          pushNode(v, lineNo);
          emitPythonCalls(trimmed.split(/\+=|-=|\*=|\/\/=|\/=/).slice(1).join('='), lineNo, loopDepth, curFunc);
          return;
        }
        if (/=/.test(trimmed) && !/==|!=|<=|>=/.test(trimmed)) {
          const v = new Array(36).fill(0);
          v[6] = 1; v[11] = Math.min(1, loopDepth / 4);
          const rhs = trimmed.split('=').slice(1).join('=').trim();
          if (loopDepth > 0 && /^[\[{]/.test(rhs)) v[26] = 1;
          if (loopDepth > 0 && /\[[^\]]*:[^\]]*\]/.test(rhs)) {
            v[27] = 1;
            addHint(lineNo, 'slice', 'warning', 'Slicing inside a loop allocates an O(n) copy each iteration.');
          }
          pushNode(v, lineNo);
          if (/\[[^\]]*:[^\]]*\]/.test(rhs)) {
            const sv = new Array(36).fill(0);
            sv[10] = 1; if (loopDepth > 0) sv[27] = 1; sv[11] = Math.min(1, loopDepth / 4);
            pushNode(sv, lineNo);
          }
          emitPythonCalls(rhs, lineNo, loopDepth, curFunc);
          return;
        }
        if (/\(/.test(trimmed)) {
          emitPythonCalls(trimmed, lineNo, loopDepth, curFunc);
        }
        return;
      }

      if (/^[};]+$/.test(trimmed)) {
        const closes = (trimmed.match(/\}/g) || []).length;
        braceDepth = Math.max(0, braceDepth - closes);
        while (loopBraceStack.length > 0 && braceDepth < loopBraceStack[loopBraceStack.length - 1]) loopBraceStack.pop();
        return;
      }
      const loopDepth = loopBraceStack.length;
      const vec = new Array(36).fill(0);
      if (/^(function\s+\w+|(?:int|void|long|double|boolean|String|auto)\s+\w+\s*\()/.test(trimmed)) vec[0] = 1;
      else if (/^for\s*\(/.test(trimmed)) { vec[1] = 1; vec[13] = 1; loopBraceStack.push(braceDepth + 1); maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1); }
      else if (/^while\s*\(/.test(trimmed)) { vec[2] = 1; vec[13] = 1; loopBraceStack.push(braceDepth + 1); maxLoopDepth = Math.max(maxLoopDepth, loopDepth + 1); }
      else if (/^if[\s(]/.test(trimmed)) vec[4] = 1;
      else if (/^return\b/.test(trimmed)) vec[5] = 1;
      else if (/\+=/.test(trimmed)) vec[8] = 1;
      else if (/=/.test(trimmed) && !/==|!=|<=|>=/.test(trimmed)) vec[6] = 1;
      braceDepth += (trimmed.match(/\{/g) || []).length - (trimmed.match(/\}/g) || []).length;
      while (loopBraceStack.length > 0 && braceDepth < loopBraceStack[loopBraceStack.length - 1]) loopBraceStack.pop();
      if (/\.(includes|contains)\s*\(/.test(trimmed) && loopDepth > 0) { vec[9] = 1; vec[19] = 1; }
      if (/\.(pop\(\s*0\s*\)|insert\(\s*0|shift\(\s*\))/.test(trimmed)) { vec[7] = 1; vec[20] = 1; }
      vec[11] = Math.min(1, loopDepth / 4);
      pushNode(vec, lineNo);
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
    const tokens = [];
    const stash = (cls, txt) => {
      const id = `\x00T${tokens.length}\x00`;
      tokens.push(`<span class="${cls}">${esc(txt)}</span>`);
      return id;
    };
    let s = String(raw || '');
    s = s.replace(/(#.*$)/gm, (m) => stash('py-c', m));
    s = s.replace(/(['"])(?:\\.|(?!\1).)*\1/g, (m) => stash('py-s', m));
    s = s.replace(/\b(def|return|for|while|if|elif|else|in|not|and|or|from|import|as|True|False|None)\b/g, (m) => stash('py-k', m));
    s = s.replace(/\b(range|len|set|list|dict|deque|sorted|sum|min|max|triple_sum|dedup|drain|lower_bound)\b/g, (m) => stash('py-f', m));
    s = s.replace(/\b\d+(?:\.\d+)?\b/g, (m) => stash('py-n', m));
    s = esc(s);
    return s.replace(/\x00T(\d+)\x00/g, (_, idx) => tokens[Number(idx)] || '');
  }

  let activeBudgetIdx = 1;
  const BUDGETS = [
    { s: 0.1, lbl: '100 ms' },
    { s: 1.0, lbl: '1 s' },
    { s: 10.0, lbl: '10 s' },
  ];
  let activeCode = '';
  let lastOpt = { changed: false };
  let undoState = null;
  let editing = false;

  const fmtBigO = (s) => String(s || '').replace('^2', '²').replace('^3', '³').replace('^n', 'ⁿ');

  function setEditorMode(on) {
    editing = on;
    const box = document.getElementById('codeBox');
    const ed = document.getElementById('codeEditor');
    const btn = document.getElementById('editBtn');
    if (!box || !ed || !btn) return;
    if (on) {
      ed.value = activeCode;
      box.hidden = true;
      ed.hidden = false;
      btn.setAttribute('aria-pressed', 'true');
      btn.textContent = 'Heatmap';
      ed.focus();
    } else {
      activeCode = ed.value || activeCode;
      ed.hidden = true;
      box.hidden = false;
      btn.setAttribute('aria-pressed', 'false');
      btn.textContent = 'Edit code';
    }
  }

  function encodeShareHash(code, budgetIdx) {
    try {
      const bytes = new TextEncoder().encode(code);
      let bin = '';
      bytes.forEach((b) => { bin += String.fromCharCode(b); });
      const b64 = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
      return `#c=${b64}&b=${budgetIdx}`;
    } catch { return ''; }
  }

  function decodeShareHash() {
    try {
      const h = location.hash || '';
      const cm = h.match(/(?:^|[#&])c=([A-Za-z0-9\-_]+)/);
      if (!cm) return null;
      const b64 = cm[1].replace(/-/g, '+').replace(/_/g, '/');
      const pad = b64 + '='.repeat((4 - (b64.length % 4)) % 4);
      const bin = atob(pad);
      const bytes = Uint8Array.from(bin, (ch) => ch.charCodeAt(0));
      const code = new TextDecoder().decode(bytes);
      const bm = h.match(/(?:^|[#&])b=([012])/);
      return { code, budgetIdx: bm ? Number(bm[1]) : 1 };
    } catch { return null; }
  }

  function renderCurveSvg(alpha, loA, hiA, logC, budgetIdx, fileName) {
    const b = BUDGETS[budgetIdx] || BUDGETS[1];
    const bLog = Math.log10(b.s);
    const W = 720, H = 292, pL = 60, pR = 22, pT = 24, pB = 38;
    const xMin = 1, xMax = 7, yMin = -6, yMax = 2;
    const xP = (lx) => pL + ((lx - xMin) / (xMax - xMin)) * (W - pL - pR);
    const yP = (ly) => H - pB - ((Math.max(yMin - 0.3, Math.min(yMax + 0.5, ly)) - yMin) / (yMax - yMin)) * (H - pT - pB);
    const steps = [];
    for (let i = 0; i <= 60; i++) steps.push(xMin + (i / 60) * (xMax - xMin));
    const upper = steps.map((lx) => `${xP(lx).toFixed(1)},${yP(logC + hiA * lx).toFixed(1)}`);
    const lower = [...steps].reverse().map((lx) => `${xP(lx).toFixed(1)},${yP(logC + loA * lx).toFixed(1)}`);
    const mid = steps.map((lx) => `${xP(lx).toFixed(1)},${yP(logC + alpha * lx).toFixed(1)}`).join(' ');
    const nCliff = cliffN(alpha, logC, b.s);
    const lxCliff = nCliff !== null ? Math.log10(Math.max(1, nCliff)) : null;
    const showCliff = lxCliff !== null && lxCliff >= xMin && lxCliff <= xMax;
    const cx = showCliff ? xP(lxCliff) : 0;
    const cy = yP(bLog);
    const yTicks = [[-6, '1 µs'], [-4, '100 µs'], [-2, '10 ms'], [0, '1 s']];
    const xTicks = [[1, '10'], [2, '100'], [3, '1K'], [4, '10K'], [5, '100K'], [6, '1M'], [7, '10M']];
    const yLines = yTicks.map(([v, l]) => `<line class="axis-line" x1="${pL}" x2="${W - pR}" y1="${yP(v).toFixed(1)}" y2="${yP(v).toFixed(1)}"></line><text class="axis-text" x="${pL - 10}" y="${(yP(v) + 3.5).toFixed(1)}" text-anchor="end">${l}</text>`).join('');
    const xLines = xTicks.map(([v, l]) => `<line class="axis-line" x1="${xP(v).toFixed(1)}" x2="${xP(v).toFixed(1)}" y1="${pT}" y2="${H - pB}" opacity=".6"></line><text class="axis-text" x="${xP(v).toFixed(1)}" y="${H - 11}" text-anchor="middle">${l}</text>`).join('');
    const sloLine = `<line class="axis-line slo" x1="${pL}" x2="${W - pR}" y1="${cy.toFixed(1)}" y2="${cy.toFixed(1)}"></line><text class="axis-label slo" x="${pL + 8}" y="${(cy - 7).toFixed(1)}" text-anchor="start">timeout budget · ${b.lbl}</text>`;
    let cliffG = '';
    if (showCliff) {
      const leftSide = cx > W - 150;
      const anchor = leftSide ? 'end' : 'start';
      const tx = leftSide ? cx - 14 : cx + 14;
      const lbl = `N* ≈ ${fmtN(nCliff)}`;
      const pillW = Math.max(82, lbl.length * 7.4 + 14);
      const pillX = leftSide ? tx - pillW + 6 : tx - 6;
      const pillY = Math.max(pT + 2, cy - 27);
      const subW = 86;
      const subX = leftSide ? tx - subW + 6 : tx - 6;
      const subY = Math.min(H - pB - 18, cy + 8);
      cliffG = `<g class="cliff-g"><line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" y2="${H - pB}" stroke="var(--red)" stroke-width="1" stroke-dasharray="2 4" opacity=".75"></line><circle class="cliff-halo" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10" fill="none" stroke="var(--red)" stroke-width="1.6" opacity=".45"></circle><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="var(--red)" opacity=".15"></circle><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5" fill="var(--red)" stroke="#0a0f14" stroke-width="1.6"></circle><rect x="${pillX.toFixed(1)}" y="${pillY.toFixed(1)}" width="${pillW.toFixed(1)}" height="19" rx="4" fill="#0b1116" fill-opacity="0.94" stroke="rgba(242,109,109,0.5)" stroke-width="0.9"></rect><text class="cliff-t1" x="${tx.toFixed(1)}" y="${(pillY + 13.5).toFixed(1)}" text-anchor="${anchor}">${lbl}</text><rect x="${subX.toFixed(1)}" y="${subY.toFixed(1)}" width="${subW}" height="15" rx="3" fill="#0b1116" fill-opacity="0.88"></rect><text class="cliff-t2" x="${tx.toFixed(1)}" y="${(subY + 11).toFixed(1)}" text-anchor="${anchor}">timeout cliff</text></g>`;
    }
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Log-log runtime curve for ${esc(fileName)} with a 90 percent prediction band and a timeout cliff at N*"><defs><clipPath id="plotClip"><rect x="${pL}" y="${pT}" width="${W - pL - pR}" height="${H - pT - pB}" rx="4"></rect></clipPath></defs>${yLines}${xLines}<text class="axis-text axis-cap" x="${pL - 10}" y="15" text-anchor="end">time</text><text class="axis-text axis-cap" x="${W - pR}" y="${H - 1}" text-anchor="end">input size N →</text>${sloLine}<g clip-path="url(#plotClip)"><polygon class="band" points="${upper.concat(lower).join(' ')}"></polygon><polyline class="curve" points="${mid}"></polyline></g>${cliffG}</svg>`;
  }

  function streamTokens(thinkStr, ansStr) {
    if (streamTimer) clearInterval(streamTimer);
    const tEl = document.getElementById('thinkText');
    const aEl = document.getElementById('answerText');
    if (tEl) tEl.innerHTML = '<span class="stream-caret"></span>';
    if (aEl) aEl.textContent = '';
    const tWords = thinkStr ? thinkStr.split(' ') : [];
    const aWords = ansStr ? ansStr.split(' ') : [];
    const all = [...tWords.map((w) => ['t', w]), ...aWords.map((w) => ['a', w])];
    let tBuilt = '', aBuilt = '';
    let i = 0;
    streamTimer = setInterval(() => {
      if (i >= all.length) {
        if (tEl) tEl.textContent = tBuilt;
        if (aEl) aEl.textContent = aBuilt;
        clearInterval(streamTimer);
        streamTimer = null;
        return;
      }
      const [kind, w] = all[i++];
      if (kind === 't') {
        tBuilt += (tBuilt ? ' ' : '') + w;
        if (tEl) tEl.innerHTML = esc(tBuilt) + '<span class="stream-caret"></span>';
      } else {
        if (tEl) tEl.textContent = tBuilt;
        aBuilt += (aBuilt ? ' ' : '') + w;
        if (aEl) aEl.innerHTML = esc(aBuilt) + '<span class="stream-caret"></span>';
      }
    }, 22);
  }

  function analyzeAndRender() {
    if (!MODEL) return;
    const code = activeCode;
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

    const fnM = code.match(/def\s+([a-zA-Z_]\w*)/);
    const fileName = `${fnM ? fnM[1] : 'snippet'}.py`;
    document.getElementById('srcFile').textContent = fileName;
    document.getElementById('srcNote').textContent = `Python · ${code.split('\n').length} lines · AST encoder`;

    const promptToks = buildLmPrompt({ ...out, alpha }, ext.hints, ext.hasMemo, ext.hasHalvingAny, risk);
    document.getElementById('promptRow').innerHTML = promptToks.map((tk, idx) => {
      const key = tk.startsWith('CLS_') || tk.startsWith('TRAP_') || tk.startsWith('ALP_');
      return `<span class="ptok${key ? ' key' : ''}" style="animation-delay:${idx * 28}ms">${esc(tk)}</span>`;
    }).join('');
    const genToks = lmGenerate(promptToks, 44);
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

    const bigODisp = out.bigO.replace('^2', '²').replace('^3', '³').replace('^n', 'ⁿ');
    document.getElementById('vBig').textContent = bigODisp;
    const tr = out.trust.toUpperCase();
    const vt = document.getElementById('vTrust');
    vt.textContent = tr;
    vt.dataset.tier = tr;
    document.getElementById('vConf').textContent = `${(out.conf * 100).toFixed(1)}%`;
    document.getElementById('vConfBar').style.setProperty('--w', `${(out.conf * 100).toFixed(1)}%`);
    document.getElementById('vEnt').textContent = out.entropy.toFixed(2);
    document.getElementById('vEntBar').style.setProperty('--w', `${Math.max(2, out.entropy * 100).toFixed(1)}%`);
    document.getElementById('vAlpha').innerHTML = `${alpha.toFixed(2)} <small class="ci">90% CI [${loA.toFixed(2)}, ${hiA.toFixed(2)}]</small>`;
    document.getElementById('vBeta').innerHTML = `${out.beta.toFixed(2)} <small class="ci">90% CI [${loB.toFixed(2)}, ${hiB.toFixed(2)}]</small>`;
    document.getElementById('vHint').textContent = ext.hints.length > 0
      ? `L${ext.hints[0].line}: ${String(ext.hints[0].message).replace(/`/g, '')}`
      : 'No hidden quadratic or exponential trap detected.';

    lastOpt = autoOptimize(code, currentLang);
    const fixBtn = document.getElementById('fixToggleBtn');
    const undoBtn = document.getElementById('undoFixBtn');
    const fixPanel = document.getElementById('fixDiffPanel');
    const fixDelta = document.getElementById('fixDelta');
    if (fixBtn && fixPanel) {
      if (lastOpt.changed) {
        fixBtn.hidden = false;
        const afterExt = extractFeatures(lastOpt.optimizedCode, currentLang);
        const afterOut = forwardCliffNet(afterExt.features);
        const cleanFix = String(lastOpt.fixes[0] || '').replace(/`/g, '');
        document.getElementById('fixSummary').textContent = `${cleanFix} (${fmtBigO(out.bigO)} -> ${fmtBigO(afterOut.bigO)})`;
        document.getElementById('fixDiffCode').innerHTML = lastOpt.diff.map((ln) => {
          const cls = ln.startsWith('+') && !ln.startsWith('+++') ? 'd-add' : ln.startsWith('-') && !ln.startsWith('---') ? 'd-del' : 'd-ctx';
          return `<span class="${cls}">${esc(ln)}</span>`;
        }).join('');
      } else {
        fixBtn.hidden = true;
        fixBtn.setAttribute('aria-expanded', 'false');
        fixBtn.textContent = 'View fix';
        fixPanel.hidden = true;
      }
    }
    if (undoBtn && fixDelta) {
      if (undoState && undoState.afterCode === code) {
        undoBtn.hidden = false;
        fixDelta.hidden = false;
        fixDelta.textContent = `Applied fix: ${fmtBigO(undoState.beforeBigO)} -> ${fmtBigO(out.bigO)} (α ${undoState.beforeAlpha.toFixed(2)} -> ${alpha.toFixed(2)})`;
      } else {
        undoBtn.hidden = true;
        fixDelta.hidden = true;
      }
    }

    const sm = computeStaticMetrics(code);
    const depth = ext.maxLoopDepth;
    document.getElementById('metrics').innerHTML = [
      ['Cyclomatic', `${sm.cc}`, 'McCabe'],
      ['Cognitive', `${sm.cog}`, `nesting depth ${depth}`],
      ['Maintainability', `${sm.mi}`, `grade ${sm.miGrade}`],
      ['Halstead', `${sm.halstead}`, 'volume'],
    ].map(([k, v, sub]) => `<div class="metric"><span>${k}</span><b>${v}</b><small>${sub}</small></div>`).join('');

    const ls = {};
    ext.lineNos.forEach((ln, i) => { ls[ln] = (ls[ln] || 0) + out.attn[i]; });
    const maxS = Math.max(0.01, ...Object.values(ls));
    document.getElementById('codeBox').innerHTML = code.split('\n').map((txt, idx) => {
      const ln = idx + 1, sc = ls[ln] || 0, ratio = sc / maxS;
      const cls = ratio >= 0.85 && sc > 0.08 ? 'code-row hot hot-top enter' : (ratio >= 0.6 && sc > 0.05 ? 'code-row hot enter' : 'code-row enter');
      return `<div class="${cls}" style="animation-delay:${idx * 26}ms"><span class="pm"></span><span class="ln">${ln}</span><span class="src">${highlightCode(txt || ' ')}</span><span class="heat" title="attention share"><i style="width:${Math.round(ratio * 100)}%"></i></span><span class="hp">${Math.round(sc * 100)}%</span></div>`;
    }).join('');

    const b = BUDGETS[activeBudgetIdx] || BUDGETS[1];
    const nCliff = cliffN(alpha, logC, b.s);
    document.getElementById('chartWrap').innerHTML = renderCurveSvg(alpha, loA, hiA, logC, activeBudgetIdx, fileName);
    document.getElementById('chartReadout').innerHTML =
      `<span><b>N*</b> ≈ ${nCliff === null ? '∞' : nCliff.toLocaleString()} inputs at ${b.lbl}</span>` +
      `<span><b>t(n)</b> = 10<sup>${logC.toFixed(2)}</sup> · n<sup>${alpha.toFixed(2)}</sup></span>` +
      `<span><b>α</b> ∈ [${loA.toFixed(2)}, ${hiA.toFixed(2)}] <i>(90%)</i></span>`;

    document.getElementById('distBars').innerHTML = MODEL.classes.map((cls, i) => {
      const disp = cls.replace('^2', '²').replace('^3', '³').replace('^n', 'ⁿ');
      const pct = out.probs[i] * 100;
      const top = i === out.bestIdx;
      return `<div class="dist-row${top ? ' top' : ''}"><span class="cls">${disp}</span><span class="track"><i style="--w:${Math.max(0.1, pct).toFixed(2)}%"></i></span><span class="pct">${pct >= 1 ? pct.toFixed(1) : pct.toFixed(3)}%</span></div>`;
    }).join('');
  }

  function renderPresets() {
    const row = document.getElementById('scnTabs');
    const titles = {
      triple_sum: 'triple nested loop · O(n³)',
      dedup: 'membership test on a list · O(n²)',
      drain: 'pop(0) queue trap · O(n²)',
      lower_bound: 'halving search · O(log n)',
    };
    row.innerHTML = '';
    PRESETS.python.forEach((pr, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'scn-tab';
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', idx === 0 ? 'true' : 'false');
      b.title = titles[pr.label] || pr.label;
      b.textContent = pr.label;
      b.addEventListener('click', () => {
        row.querySelectorAll('.scn-tab').forEach((x) => x.setAttribute('aria-selected', 'false'));
        b.setAttribute('aria-selected', 'true');
        undoState = null;
        if (editing) setEditorMode(false);
        activeCode = pr.code;
        analyzeAndRender();
      });
      row.appendChild(b);
    });
    activeCode = PRESETS.python[0].code;
  }

  async function loadBenchmarks() {
    try {
      const [rRes, lRes] = await Promise.all([fetch('./report_v2.json'), fetch('./lm_report.json')]);
      const r = await rRes.json(), lm = await lRes.json();
      const idF = r.in_distribution_test.CliffNet_Full;
      const oodF = r.ood_unseen_families.CliffNet_Full;
      const cc = r.conformal_calibration;

      document.getElementById('factParams').textContent = (r.parameters + lm.parameters).toLocaleString();
      document.getElementById('factAcc').innerHTML = `${(idF.big_o_acc * 100).toFixed(0)}<em>%</em>`;
      document.getElementById('factCov').innerHTML = `${(idF.conformal_cov_alpha90 * 100).toFixed(1)}<em>%</em>`;
      document.getElementById('vTau').textContent = `temperature τ = ${cc.temperature}`;
      document.getElementById('distTau').textContent = `τ = ${cc.temperature}`;
      document.getElementById('distEce').innerHTML = `ECE <b>${cc.ece_before.toFixed(4)} → ${cc.ece_after.toFixed(4)}</b> after calibration`;

      const cells = [
        { t: 'Big-O accuracy', s: `held-out · n = ${idF.n}`, v: `${(idF.big_o_acc * 100).toFixed(0)}<span>%</span>`, w: '100%', p: `<b>Macro-F1: ${idF.macro_f1.toFixed(3)}</b> · temperature-scaled class probabilities` },
        { t: 'MAE(<span style="text-transform:none">α</span>)', s: 'runtime exponent', v: idF.mae_alpha.toFixed(4), w: '99.7%', p: `<b>R² ${idF.r2_alpha}</b> · memory MAE(β) ${idF.mae_beta}` },
        { t: 'Hotspot ±1 line', s: 'attention blame', v: `${(idF.hotspot_top1_pm1 * 100).toFixed(0)}<span>%</span>`, w: '100%', p: `<b>${(oodF.hotspot_top1_pm1 * 100).toFixed(1)}%</b> on ${oodF.n} unseen-family programs` },
        { t: '90% interval coverage', s: 'conformal', v: `${(idF.conformal_cov_alpha90 * 100).toFixed(1)}<span>%</span>`, w: `${(idF.conformal_cov_alpha90 * 100).toFixed(1)}%`, p: `<b>${(oodF.conformal_cov_alpha90 * 100).toFixed(1)}%</b> on unseen families` },
        { t: 'Calibration · ECE', s: `temperature τ = ${cc.temperature}`, v: `${cc.ece_before.toFixed(4)} <em>→</em> ${cc.ece_after.toFixed(4)}`, sm: true, p: 'expected calibration error before → after scaling' },
        { t: 'CliffLM exact match', s: `val · ${lm.parameters.toLocaleString()} params`, v: lm.val_exact_match.toFixed(3), w: '100%', p: `<b>${lm.n_heads} heads</b> · d_model ${lm.d_model} · ${lm.vocab_size}-token vocab` },
        { t: 'Median inference', s: 'per function', v: `${idF.median_infer_ms.toFixed(2)}<small>ms</small>`, p: 'CliffNet forward pass · pure NumPy · CPU' },
        { t: 'Unseen-family MAE(<span style="text-transform:none">α</span>)', s: `OOD · n = ${oodF.n}`, v: oodF.mae_alpha.toFixed(4), p: `Big-O accuracy: <b>${(oodF.big_o_acc * 100).toFixed(0)}%</b> on unseen families` },
      ];
      document.getElementById('benchGrid').innerHTML = cells.map((c) =>
        `<div class="bcell"><div class="bcell-top"><span>${c.t}</span><em>${c.s}</em></div><div class="bcell-val${c.sm ? ' sm' : ''}">${c.v}</div>${c.w ? `<div class="bcell-bar"><i style="--w:${c.w}"></i></div>` : ''}<p>${c.p}</p></div>`
      ).join('');
      document.getElementById('benchGrid').setAttribute('aria-busy', 'false');
      document.getElementById('benchStatusText').textContent = 'Source: docs/report_v2.json';
    } catch {
      document.getElementById('benchStatusText').textContent = 'report_v2.json unavailable offline';
    }
  }

  const CLI_TABS = {
    fix: {
      file: 'terminal',
      note: 'example session',
      raw: '# Propose a rewrite for the costliest hotspot as a unified diff\n$ python -m cliffnet.cli src/dedup.py --diff-fix\n\n# One-shot CPU calibration — never runs your function\n$ python -m cliffnet.cli --calibrate-snippet',
      html: `<span class="tok-c"># Propose a rewrite for the costliest hotspot as a unified diff</span>\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-dim">-m</span> <span class="tok-k">cliffnet.cli</span> <span class="tok-s">src/dedup.py</span> <span class="tok-p">--diff-fix</span>\n\n<span class="tok-dim">--- before</span>\n<span class="tok-dim">+++ after</span>\n<span class="tok-fail">-    seen = []</span>\n<span class="tok-ok">+    seen = set()</span>\n<span class="tok-fail">-            seen.append(x)</span>\n<span class="tok-ok">+            seen.add(x)</span>\n\n<span class="tok-c"># One-shot CPU calibration — never runs your function</span>\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-dim">-m</span> <span class="tok-k">cliffnet.cli</span> <span class="tok-p">--calibrate-snippet</span>`,
      notes: [
        ['--diff-fix', 'Rewrites the costliest hotspot when the transformation is semantics-preserving, and prints a unified diff.'],
        ['--calibrate-snippet', 'Measures this CPU once so model coefficients convert to seconds on your machine. Your target function is never executed.'],
      ],
    },
    gate: {
      file: 'terminal',
      note: 'repository scan',
      raw: 'python -m cliffnet.cli --scan src/ --fail-above "O(n^2)"\npython -m cliffnet.cli --scan src/ --format sarif > cliffnet.sarif\npython -m cliffnet.cli --scan src/ --format speedscope > repo.speedscope.json',
      html: `<span class="tok-c"># Fail CI on any file exceeding O(n^2)</span>\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-dim">-m</span> <span class="tok-k">cliffnet.cli</span> <span class="tok-p">--scan</span> <span class="tok-s">src/</span> <span class="tok-p">--fail-above</span> <span class="tok-s">"O(n^2)"</span>\n\n<span class="tok-c"># Emit SARIF 2.1.0 &amp; Speedscope 0.1.0 flamegraph</span>\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-dim">-m</span> <span class="tok-k">cliffnet.cli</span> <span class="tok-p">--scan</span> <span class="tok-s">src/</span> <span class="tok-p">--format</span> <span class="tok-s">sarif</span> &gt; cliffnet.sarif\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-dim">-m</span> <span class="tok-k">cliffnet.cli</span> <span class="tok-p">--scan</span> <span class="tok-s">src/</span> <span class="tok-p">--format</span> <span class="tok-s">speedscope</span> &gt; repo.speedscope.json`,
      notes: [
        ['--scan', 'Encodes and ranks every Python file in the target directory against your complexity limit.'],
        ['--fail-above', 'Exits 1 when any file exceeds the Big-O threshold, failing pull-request checks cleanly.'],
      ],
    },
    ci: {
      file: '.github/workflows/complexity.yml',
      note: 'GitHub Actions',
      raw: 'name: CliffNet Complexity Gate\non: [pull_request]\njobs:\n  complexity:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v7\n      - uses: actions/setup-python@v7\n        with:\n          python-version: "3.13"\n      - run: pip install numpy\n      - run: python -m cliffnet.cli --scan src/ --fail-above "O(n^2)"',
      html: `<span class="tok-k">name</span>: CliffNet Complexity Gate\n<span class="tok-k">on</span>: [pull_request]\n<span class="tok-k">jobs</span>:\n  <span class="tok-f">complexity</span>:\n    <span class="tok-k">runs-on</span>: ubuntu-latest\n    <span class="tok-k">steps</span>:\n      - <span class="tok-k">uses</span>: actions/checkout@v7\n      - <span class="tok-k">uses</span>: actions/setup-python@v7\n        <span class="tok-k">with</span>:\n          <span class="tok-k">python-version</span>: <span class="tok-s">"3.13"</span>\n      - <span class="tok-k">run</span>: pip install numpy\n      - <span class="tok-k">run</span>: python -m cliffnet.cli --scan src/ --fail-above <span class="tok-s">"O(n^2)"</span>`,
      notes: [
        ['pull_request', 'Runs automatically on every pull request so quadratic regressions never slip onto main.'],
        ['--fail-above O(n^2)', 'Enforces the exact same threshold in CI as on your local machine.'],
      ],
    },
    oracle: {
      file: 'terminal',
      note: 'Python 3.12+ oracle',
      raw: 'python -m src.cli path/to/file.py --func f --n-arg n --budget 1s\npython scripts/reproduce.py --seed 42',
      html: `<span class="tok-c"># Strict Draft 2020-12 JSON output contract (offline, CPU-only)</span>\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-dim">-m</span> <span class="tok-k">src.cli</span> <span class="tok-s">path/to/file.py</span> <span class="tok-p">--func</span> f <span class="tok-p">--n-arg</span> n <span class="tok-p">--budget</span> 1s\n\n<span class="tok-c"># Regenerate dataset, models &amp; RESULTS.md from scratch</span>\n<span class="tok-p">$</span> <span class="tok-f">python</span> <span class="tok-s">scripts/reproduce.py</span> <span class="tok-p">--seed</span> 42`,
      notes: [
        ['--func / --n-arg', 'Selects the target Python function and designated size argument for scaling prediction.'],
        ['--budget 1s', 'Solves the exact SLA cliff N* where projected time crosses your budget and emits strict JSON.'],
      ],
    },
  };

  function setupModeToggle() {
    const cloud = document.getElementById('cloudPanel');
    const pillTxt = document.getElementById('flowPillText');
    const btns = document.querySelectorAll('#modeToggle button');
    const setMode = (mode) => {
      document.body.dataset.mode = mode;
      try { localStorage.setItem('cliffnet-mode', mode); } catch {}
      btns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
      const online = mode === 'online';
      if (cloud) cloud.setAttribute('aria-hidden', String(!online));
      if (pillTxt) pillTxt.textContent = online ? 'ONLINE · ADD-ONS' : 'OFFLINE · LOCAL';
    };
    const initMode = document.body.dataset.mode === 'online' ? 'online' : 'offline';
    setMode(initMode);
    btns.forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
    document.getElementById('cloudClose')?.addEventListener('click', () => cloud?.setAttribute('aria-hidden', 'true'));
    document.getElementById('cloudStay')?.addEventListener('click', () => cloud?.setAttribute('aria-hidden', 'true'));
    document.getElementById('cloudBack')?.addEventListener('click', () => setMode('offline'));
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') cloud?.setAttribute('aria-hidden', 'true'); });
  }

  /* ---------- Live Animated Circuit Grid Canvas Background ---------- */
  function startBackdropCanvas() {
    const canvas = document.getElementById('bgCanvas');
    if (!canvas) return;
    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const CELL = 52;
    let W = 0, H = 0, DPR = 1, rafId = 0, paused = false;
    const signals = [];
    const motes = [];
    let scanY = 0;

    function getRgb() {
      return document.body.dataset.mode === 'online' ? [144, 133, 245] : [148, 163, 184];
    }
    function getAccRgb() {
      return document.body.dataset.mode === 'online' ? [144, 133, 245] : [63, 217, 148];
    }

    function resize() {
      DPR = Math.min(2, window.devicePixelRatio || 1);
      W = window.innerWidth;
      H = window.innerHeight;
      canvas.width = Math.floor(W * DPR);
      canvas.height = Math.floor(H * DPR);
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    }

    function spawnSignal() {
      const horiz = Math.random() < 0.55;
      const dir = Math.random() < 0.5 ? 1 : -1;
      const cols = Math.max(2, Math.floor(W / CELL));
      const rows = Math.max(2, Math.floor(H / CELL));
      return {
        horiz,
        dir,
        x: horiz ? (dir > 0 ? -160 : W + 160) : (Math.floor(Math.random() * cols) * CELL),
        y: horiz ? (Math.floor(Math.random() * rows) * CELL) : (dir > 0 ? -160 : H + 160),
        len: 100 + Math.random() * 140,
        speed: 58 + Math.random() * 88,
        alpha: 0.25 + Math.random() * 0.35,
      };
    }

    function spawnMote(randY) {
      return {
        x: Math.random() * (W || 1280),
        y: randY ? Math.random() * (H || 800) : (H || 800) + 12,
        r: 0.8 + Math.random() * 1.4,
        vy: 8 + Math.random() * 16,
        vx: (Math.random() - 0.5) * 6,
        phase: Math.random() * Math.PI * 2,
        alpha: 0.14 + Math.random() * 0.26,
      };
    }

    resize();
    for (let i = 0; i < 6; i++) {
      const s = spawnSignal();
      if (s.horiz) s.x = Math.random() * W; else s.y = Math.random() * H;
      signals.push(s);
    }
    for (let i = 0; i < 18; i++) motes.push(spawnMote(true));

    let last = performance.now();
    function frame(now) {
      if (paused) return;
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const [r, g, b] = getRgb();
      const [ar, ag, ab] = getAccRgb();

      ctx.clearRect(0, 0, W, H);

      // Subtle architectural grid intersection ticks
      const cols = Math.ceil(W / CELL);
      const rows = Math.ceil(H / CELL);
      for (let gx = 0; gx <= cols; gx++) {
        for (let gy = 0; gy <= rows; gy++) {
          const px = gx * CELL, py = gy * CELL;
          const distScan = Math.abs(py - scanY);
          if (distScan < 95) {
            const boost = (1 - distScan / 95) * 0.20;
            ctx.fillStyle = `rgba(${ar},${ag},${ab},${(0.08 + boost).toFixed(3)})`;
            ctx.fillRect(px - 1, py - 1, 2, 2);
          } else if ((gx + gy) % 2 === 0) {
            ctx.fillStyle = `rgba(${r},${g},${b},0.10)`;
            ctx.fillRect(px - 0.5, py - 0.5, 1, 1);
          }
        }
      }

      // Quiet vertical scan sheen
      scanY += 28 * dt;
      if (scanY > H + 180) scanY = -140;
      const sg = ctx.createLinearGradient(0, scanY - 80, 0, scanY + 80);
      sg.addColorStop(0, `rgba(${ar},${ag},${ab},0)`);
      sg.addColorStop(0.5, `rgba(${ar},${ag},${ab},0.032)`);
      sg.addColorStop(1, `rgba(${ar},${ag},${ab},0)`);
      ctx.fillStyle = sg;
      ctx.fillRect(0, scanY - 80, W, 160);

      // Restrained trace pulses traveling along grid lines
      for (let i = 0; i < signals.length; i++) {
        const s = signals[i];
        const a = s.alpha * 0.55;
        if (s.horiz) {
          s.x += s.dir * s.speed * dt;
          const x0 = s.x - s.dir * s.len;
          const grad = ctx.createLinearGradient(x0, s.y, s.x, s.y);
          grad.addColorStop(0, `rgba(${ar},${ag},${ab},0)`);
          grad.addColorStop(1, `rgba(${ar},${ag},${ab},${a.toFixed(3)})`);
          ctx.strokeStyle = grad;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x0, s.y + 0.5);
          ctx.lineTo(s.x, s.y + 0.5);
          ctx.stroke();
          ctx.fillStyle = `rgba(${ar},${ag},${ab},${(a + 0.16).toFixed(3)})`;
          ctx.fillRect(s.x - 1, s.y - 0.5, 2, 2);
          if ((s.dir > 0 && s.x - s.len > W + 40) || (s.dir < 0 && s.x + s.len < -40)) signals[i] = spawnSignal();
        } else {
          s.y += s.dir * s.speed * dt;
          const y0 = s.y - s.dir * s.len;
          const grad = ctx.createLinearGradient(s.x, y0, s.x, s.y);
          grad.addColorStop(0, `rgba(${ar},${ag},${ab},0)`);
          grad.addColorStop(1, `rgba(${ar},${ag},${ab},${a.toFixed(3)})`);
          ctx.strokeStyle = grad;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(s.x + 0.5, y0);
          ctx.lineTo(s.x + 0.5, s.y);
          ctx.stroke();
          ctx.fillStyle = `rgba(${ar},${ag},${ab},${(a + 0.16).toFixed(3)})`;
          ctx.fillRect(s.x - 0.5, s.y - 1, 2, 2);
          if ((s.dir > 0 && s.y - s.len > H + 40) || (s.dir < 0 && s.y + s.len < -40)) signals[i] = spawnSignal();
        }
      }

      // Whisper-soft slate motes
      for (let i = 0; i < motes.length; i++) {
        const m = motes[i];
        m.y -= m.vy * dt;
        m.x += m.vx * dt + Math.sin(now * 0.0005 + m.phase) * 0.1;
        const twinkle = 0.65 + 0.35 * Math.sin(now * 0.0014 + m.phase);
        ctx.fillStyle = `rgba(${r},${g},${b},${(m.alpha * 0.6 * twinkle).toFixed(3)})`;
        ctx.fillRect(m.x, m.y, m.r, m.r);
        if (m.y < -12) motes[i] = spawnMote(false);
      }

      rafId = requestAnimationFrame(frame);
    }

    window.addEventListener('resize', resize, { passive: true });
    document.addEventListener('visibilitychange', () => {
      paused = document.hidden;
      if (!paused) { last = performance.now(); rafId = requestAnimationFrame(frame); }
      else cancelAnimationFrame(rafId);
    });
    rafId = requestAnimationFrame(frame);
  }

  function setupScrollReveals() {
    const els = Array.from(document.querySelectorAll('.reveal'));
    const revealVisible = () => {
      const vh = window.innerHeight || 800;
      els.forEach((el) => {
        if (!el.classList.contains('in') && el.getBoundingClientRect().top < vh + 24) {
          el.classList.add('in');
        }
      });
    };
    if (!('IntersectionObserver' in window) || els.length === 0) {
      els.forEach((el) => el.classList.add('in'));
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.01, rootMargin: '0px 0px -12px 0px' });
    els.forEach((el) => io.observe(el));
    window.addEventListener('scroll', revealVisible, { passive: true });
    window.addEventListener('hashchange', () => setTimeout(revealVisible, 60));
    setTimeout(revealVisible, 200);
  }

  async function init() {
    startBackdropCanvas();
    setupScrollReveals();
    setupModeToggle();
    let curCli = 'fix';
    const renderCli = (k) => {
      curCli = k;
      const d = CLI_TABS[k] || CLI_TABS.fix;
      document.getElementById('cliFile').textContent = d.file;
      document.getElementById('cliNote').textContent = d.note;
      document.getElementById('cliCode').innerHTML = d.html;
      document.getElementById('cliNotes').innerHTML = d.notes.map(([fl, tx]) => `<div class="note"><code>${esc(fl)}</code><p>${esc(tx)}</p></div>`).join('');
    };
    renderCli('fix');
    document.querySelectorAll('#cliTabs .tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#cliTabs .tab').forEach((b) => b.setAttribute('aria-selected', 'false'));
        btn.setAttribute('aria-selected', 'true');
        renderCli(btn.dataset.cli);
      });
    });
    document.getElementById('copyBtn')?.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(CLI_TABS[curCli].raw);
        const lb = document.getElementById('copyLabel');
        if (lb) { lb.textContent = 'Copied'; setTimeout(() => { lb.textContent = 'Copy'; }, 1300); }
      } catch {}
    });

    const [wRes, lmRes] = await Promise.all([fetch('./weights.json'), fetch('./lm_weights.json')]);
    MODEL = await wRes.json();
    LM = await lmRes.json();
    const lmm = document.getElementById('lmMeta');
    if (lmm) lmm.textContent = `${LM.n_heads}-head causal · ${(LM.vocab_size || (LM.vocab ? LM.vocab.length : 189))}-token vocab · greedy decode`;

    document.getElementById('runBtn')?.addEventListener('click', () => {
      if (editing) setEditorMode(false);
      analyzeAndRender();
    });
    document.getElementById('editBtn')?.addEventListener('click', () => {
      if (editing) { setEditorMode(false); analyzeAndRender(); }
      else setEditorMode(true);
    });
    document.getElementById('codeEditor')?.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') {
        e.preventDefault();
        const el = e.target;
        const start = el.selectionStart, end = el.selectionEnd;
        el.value = el.value.slice(0, start) + '    ' + el.value.slice(end);
        el.selectionStart = el.selectionEnd = start + 4;
      } else if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        setEditorMode(false);
        document.querySelectorAll('#scnTabs .scn-tab').forEach((x) => x.setAttribute('aria-selected', 'false'));
        undoState = null;
        analyzeAndRender();
      }
    });
    document.getElementById('codeEditor')?.addEventListener('input', () => {
      document.querySelectorAll('#scnTabs .scn-tab').forEach((x) => x.setAttribute('aria-selected', 'false'));
      undoState = null;
    });
    document.getElementById('shareBtn')?.addEventListener('click', async () => {
      const code = editing ? (document.getElementById('codeEditor')?.value || activeCode) : activeCode;
      const hash = encodeShareHash(code, activeBudgetIdx);
      if (!hash) return;
      const shareUrl = `${location.origin}${location.pathname}${hash}`;
      try { history.replaceState(null, '', hash); } catch {}
      try { await navigator.clipboard.writeText(shareUrl); } catch {}
      const btn = document.getElementById('shareBtn');
      if (btn) { btn.textContent = 'Link copied'; setTimeout(() => { btn.textContent = 'Share link'; }, 1400); }
    });
    document.getElementById('fixToggleBtn')?.addEventListener('click', () => {
      const panel = document.getElementById('fixDiffPanel');
      const btn = document.getElementById('fixToggleBtn');
      if (!panel || !btn) return;
      const open = panel.hidden;
      panel.hidden = !open;
      btn.setAttribute('aria-expanded', String(open));
      btn.textContent = open ? 'Hide fix' : 'View fix';
    });
    document.getElementById('applyFixBtn')?.addEventListener('click', () => {
      if (!lastOpt || !lastOpt.changed) return;
      const curBigO = document.getElementById('vBig')?.textContent || '';
      const curAlpha = parseFloat(document.getElementById('vAlpha')?.textContent || '0') || 0;
      undoState = { beforeCode: activeCode, afterCode: lastOpt.optimizedCode, beforeBigO: curBigO, beforeAlpha: curAlpha };
      activeCode = lastOpt.optimizedCode;
      if (editing) setEditorMode(false);
      document.getElementById('fixDiffPanel').hidden = true;
      analyzeAndRender();
    });
    document.getElementById('undoFixBtn')?.addEventListener('click', () => {
      if (!undoState) return;
      activeCode = undoState.beforeCode;
      undoState = null;
      if (editing) setEditorMode(false);
      analyzeAndRender();
    });
    document.querySelectorAll('#budgetTools button').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#budgetTools button').forEach((b) => b.setAttribute('aria-pressed', 'false'));
        btn.setAttribute('aria-pressed', 'true');
        activeBudgetIdx = Number(btn.dataset.b) || 0;
        analyzeAndRender();
      });
    });

    renderPresets();
    const shared = decodeShareHash();
    if (shared && shared.code.trim()) {
      activeCode = shared.code;
      activeBudgetIdx = shared.budgetIdx;
      document.querySelectorAll('#scnTabs .scn-tab').forEach((x) => x.setAttribute('aria-selected', 'false'));
      document.querySelectorAll('#budgetTools button').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.b) === activeBudgetIdx)));
    }
    analyzeAndRender();
    loadBenchmarks();
  }

  init().catch((err) => { console.error(err); });
})();
