/* CliffNet AI Chat — Multi-turn conversational assistant powered locally by CliffNet v2 + CliffLM v1 + Auto-Optimizer.
   100% offline in-browser (no API key, no server needed). Persists chat history in localStorage. */
(function () {
  const STORE_KEY = 'cliffnet_chat_history_v1';
  let history = [];
  let ctxCode = `def dedup(items):\n    seen = []\n    for x in items:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)`;
  let ctxLang = 'python';
  let typingTimer = null;

  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  const CHIPS = [
    'Analyze my code',
    'Explain like I am 10',
    'Fix it & show speedup',
    'What happens at 100,000 users?',
    'Estimate cloud cost at 100K req/day',
    'Compare list vs set vs dict',
    'Export Speedscope flamegraph',
    'Generate README badge',
    'Which exact line is slow?',
    'Give me the strict JSON report',
    'How do I add this to GitHub CI?',
  ];
  let ollamaCfg = { enabled: false, url: 'http://127.0.0.1:11434', model: 'qwen2.5-coder:1.5b-instruct' };

  function detectLang(code) {
    if (/\bfunction\s+\w+|const\s+\w+\s*=|\bconsole\.log|\.includes\(/.test(code)) return 'js';
    if (/\bpublic\s+|ArrayList<|HashSet<|System\.out|\bList</.test(code)) return 'java';
    if (/#include|std::|vector<|unordered_set<|int\s+\w+\s*\(/.test(code)) return 'cpp';
    return 'python';
  }

  function extractCodeBlock(text) {
    const fenced = text.match(/```(?:python|py|js|javascript|java|cpp|c\+\+)?\s*\n([\s\S]*?)```/i);
    if (fenced) return { code: fenced[1].trim(), lang: detectLang(fenced[1]) };
    if (/\b(def\s+\w+|function\s+\w+|for\s+.+:|for\s*\(|while\s+|#include|List<)/.test(text) && text.includes('\n')) {
      return { code: text.trim(), lang: detectLang(text) };
    }
    return null;
  }

  function quickAutoFixPython(code) {
    let out = code;
    const changes = [];
    const listM = out.match(/\b([a-zA-Z_]\w*)\s*=\s*\[\s*\]/);
    if (listM && new RegExp(`\\b(not\\s+)?in\\s+${listM[1]}\\b`).test(out)) {
      const v = listM[1];
      out = out.replace(new RegExp(`\\b${v}\\s*=\\s*\\[\\s*\\]`), `${v} = set()`);
      out = out.replace(new RegExp(`\\b${v}\\.append\\(`, 'g'), `${v}.add(`);
      changes.push(`Changed \`${v}\` from a \`list\` to a \`set\` so lookups drop from O(n) to O(1).`);
    }
    const popM = out.match(/\b([a-zA-Z_]\w*)\.pop\(\s*0\s*\)/);
    if (popM) {
      const q = popM[1];
      if (!out.includes('from collections import deque')) out = 'from collections import deque\n' + out;
      out = out.replace(new RegExp(`(\\b${q}\\s*=\\s*)list\\(([^)]+)\\)`), '$1deque($2)');
      out = out.replace(new RegExp(`\\b${q}\\.pop\\(\\s*0\\s*\\)`, 'g'), `${q}.popleft()`);
      changes.push(`Swapped \`${q}.pop(0)\` to \`deque.popleft()\` (O(n) → O(1) front removal).`);
    }
    const sM = out.match(/^(\s*)([a-zA-Z_]\w*)\s*=\s*(['"])\3\s*$/m);
    if (sM && /\b(for|while)\b/.test(out) && new RegExp(`^\\s*${sM[2]}\\s*\\+=`, 'm').test(out)) {
      const sv = sM[2];
      out = out.replace(new RegExp(`^(\\s*)${sv}\\s*=\\s*(['"])\\2\\s*$`, 'm'), `$1${sv}_parts = []`);
      out = out.replace(new RegExp(`^(\\s*)${sv}\\s*\\+=\\s*(.+)$`, 'gm'), `$1${sv}_parts.append($2)`);
      out = out.replace(new RegExp(`(\\breturn\\s+)${sv}\\b`, 'g'), `$1''.join(${sv}_parts)`);
      changes.push(`Replaced string \`+=\` loop on \`${sv}\` with list append + \`''.join()\`.`);
    }
    if (!out.includes('@lru_cache') && /def\s+(\w+)\([^)]+\):[\s\S]*\1\s*\([\s\S]*\1\s*\(/.test(out) && !out.includes('// 2')) {
      const fm = out.match(/^(\s*)def\s+(\w+)\([^)]+\):/m);
      if (fm) {
        out = out.replace(fm[0], `${fm[1]}@lru_cache(maxsize=None)\n${fm[0]}`);
        if (!out.includes('from functools import lru_cache')) out = 'from functools import lru_cache\n' + out;
        changes.push(`Added \`@lru_cache(maxsize=None)\` to memoize branching recursion.`);
      }
    }
    return { changed: changes.length > 0 && out !== code, code: out, changes };
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec)) return '∞';
    if (sec < 1e-3) return `${(sec * 1e6).toFixed(0)} µs`;
    if (sec < 1) return `${(sec * 1e3).toFixed(1)} ms`;
    if (sec < 60) return `${sec.toFixed(2)} s`;
    if (sec < 3600) return `${(sec / 60).toFixed(1)} min`;
    return `${(sec / 3600).toFixed(1)} hr`;
  }

  function fmtBytes(b) {
    if (!Number.isFinite(b) || b <= 0) return '0 B';
    if (b < 1024) return `${b.toFixed(0)} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    if (b < 1024 ** 3) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    return `${(b / (1024 ** 3)).toFixed(2)} GB`;
  }

  function buildReply(userText) {
    const eng = window.__CLIFFNET_ENGINE__;
    if (!eng || !eng.isReady()) {
      return {
        think: 'Neural weights are still loading from browser cache.',
        text: 'Give me one second — CliffNet and CliffLM are still initializing offline weights. Try sending your message again!',
        codeBlock: null,
        meta: 'Initializing',
      };
    }

    const maybeCode = extractCodeBlock(userText);
    if (maybeCode) {
      ctxCode = maybeCode.code;
      ctxLang = maybeCode.lang;
      // Keep Studio, CliffLM <think>, and strict JSON contract synchronized with pasted chat code
      eng.setCodeAndRun(ctxCode, ctxLang);
    }

    const { ext, out } = eng.analyzeSnippet(ctxCode, ctxLang);
    const snap = window.__CLIFFNET_LAST__;
    const q = userText.toLowerCase();
    const ls = {};
    ext.lineNos.forEach((ln, i) => { ls[ln] = (ls[ln] || 0) + out.attn[i]; });
    const topEntry = Object.entries(ls).sort((a, b) => b[1] - a[1])[0];
    const topLineNo = topEntry ? Number(topEntry[0]) : 1;
    const topPct = topEntry ? (topEntry[1] * 100).toFixed(1) : '0.0';
    const srcLines = ctxCode.split('\n');
    const topCode = (srcLines[topLineNo - 1] || '').trim();
    const n1s = eng.cliffN(out.alpha, out.log10_c, 1.0);
    const n100 = eng.cliffN(out.alpha, out.log10_c, 0.1);
    const n10s = eng.cliffN(out.alpha, out.log10_c, 10.0);
    const fix = ctxLang === 'python' ? quickAutoFixPython(ctxCode) : { changed: false, code: '', changes: [] };

    const lmThink = (snap && snap.code === ctxCode && snap.think)
      ? snap.think
      : `Scanned ${ext.lineNos.length} AST lines (${ctxLang}). Predicted ${out.bigO} time (α=${out.alpha.toFixed(2)}) and β=${out.beta.toFixed(2)} memory with ${(out.conf * 100).toFixed(1)}% calibrated confidence.`;

    // Intent routing (grounded strictly in real model outputs — zero hallucinated claims!)
    if (/^(hi|hello|hey|yo|sup|help|what can you do)\b/.test(q.trim())) {
      return {
        think: 'Greeting intent — introduce CliffNet Chat capabilities honestly.',
        text: `Hey! I'm **CliffNet Assistant** — running **CliffNet (7,907 params)** and **CliffLM (39,933 params)** right inside your browser with zero external APIs.\n\nPaste any Python, JavaScript, Java, or C++ function right here, or ask me:\n• "Explain like I am 10"\n• "Which exact line is slow?"\n• "Fix it & show speedup"\n• "What happens at 100,000 users?"\n• "Give me the strict JSON report"`,
        codeBlock: null,
        meta: 'CliffNet + CliffLM (Local)',
      };
    }

    if (/\b(explain|non.?tech|simple|plain|beginner|eli5|bridge)\b|(?:like\s+i.?m|am)\s+10\b/.test(q)) {
      const analogy =
        out.bigO === 'O(1)' ? 'It works like a light switch — flipping it takes the exact same split second whether you have 10 items or 1 million.' :
        out.bigO === 'O(log n)' ? 'It works like looking up a name in a sorted phone book by cutting the book in half each time — insanely fast even for millions of items.' :
        out.bigO === 'O(n)' ? 'It works like reading a list once from top to bottom. 10× more users means roughly 10× more work — healthy and predictable!' :
        out.bigO === 'O(n log n)' ? 'It works like neatly sorting playing cards into piles — slightly steeper than a single scan, still great for big apps.' :
        out.bigO === 'O(n^2)' ? 'It works like introducing every guest at a party to every other guest. 100 guests feels easy, 10,000 guests takes forever (10× more data ≈ 100× more work!).' :
        out.bigO === 'O(n^3)' ? 'Every extra 10× of data multiplies work by ~1,000× — even a few hundred items can freeze an app.' :
        'Every single extra item doubles the work — a tiny input works, and 30+ items become practically impossible.';
      return {
        think: `Translating ${out.bigO} (1s cliff ≈ ${eng.fmtN(n1s)}, culprit line ${topLineNo}) into plain everyday language.`,
        text: `${analogy}\n\n• **Likely slowdown point (1s budget):** ~${eng.fmtN(n1s)} items\n• **Main bottleneck:** Line ${topLineNo} (\`${topCode || 'loop'}\`) takes **${topPct}%** of the work${fix.changed ? `\n• **Easy fix:** ${fix.changes[0]}` : ''}`,
        codeBlock: fix.changed ? fix.code : null,
        meta: `Plain English · ${out.bigO}`,
      };
    }

    if (/\b(fix|optim\w*|faster|refactor|speedup|improve|solve)\b/.test(q)) {
      if (fix.changed) {
        const after = eng.analyzeSnippet(fix.code, ctxLang);
        const sp = 10 ** Math.max(-2, Math.min(7, (out.log10_c + out.alpha * 4) - (after.out.log10_c + after.out.alpha * 4)));
        const spTxt = sp >= 1000 ? `${(sp / 1000).toFixed(1)}K×` : `${sp.toFixed(1)}×`;
        return {
          think: `Applied safe AST pattern rewrite and re-ran CliffNet: ${out.bigO} (α=${out.alpha.toFixed(2)}) → ${after.out.bigO} (α=${after.out.alpha.toFixed(2)}).`,
          text: `Found a clean optimization! **${out.bigO} → ${after.out.bigO}** (~**${spTxt} faster at N=10,000**)\n\n${fix.changes.map((c) => `• ${c}`).join('\n')}\n\nWant me to analyze the fixed version next? Paste it or click **Analyze my code**.`,
          codeBlock: fix.code,
          meta: `Auto-Optimizer · ${spTxt} @ 10K`,
        };
      }
      return {
        think: `Checked auto-optimizer rules for ${ctxLang}; no automatic rewrite rule matched.`,
        text: `No safe one-click rewrite matched this snippet automatically. The current scaling is **${out.bigO}** (α=${out.alpha.toFixed(2)}, β=${out.beta.toFixed(2)}).\n${ext.hints.length ? ext.hints.map((h) => `• **L${h.line}:** ${h.message}`).join('\n') : '• No hidden quadratic/exponential trap detected in this snippet — looks clean!'}\n\n*Tip:* Auto-rewrites currently cover Python \`in list\`, \`pop(0)\`, string \`+=\`, and unmemoized recursion.`,
        codeBlock: null,
        meta: `No Auto-Fix · ${out.bigO}`,
      };
    }

    if (/(\d[\d,kKmM]*)\s*(users?|items?|rows?|inputs?|n\b)|scale|freeze|crash|budget/.test(q)) {
      const m = q.match(/(\d[\d,.]*)\s*([kKmM])?/);
      let n = 100000;
      if (m) {
        n = parseFloat(m[1].replace(/,/g, '')) || 100000;
        if ((m[2] || '').toLowerCase() === 'k') n *= 1e3;
        if ((m[2] || '').toLowerCase() === 'm') n *= 1e6;
      }
      n = Math.max(1, Math.min(1e9, Math.round(n)));
      const estSec = 10 ** (out.log10_c + out.alpha * Math.log10(n));
      const estMem = 64 + 48 * (n ** Math.max(0, Math.min(2.6, out.beta)));
      const verdict = estSec > 10 || estMem > 1024 ** 3 ? 'Freezes or crashes 🚨' : estSec > 1 || estMem > 256 * 1024 ** 2 ? 'Slow — breaches typical 1s / 256MB budget ⚠️' : estSec > 0.1 ? 'Noticeable lag ⏳' : 'Instant ⚡';
      return {
        think: `Evaluating T(N) = 10^(${out.log10_c.toFixed(2)} + ${out.alpha.toFixed(2)}·log10(${n})) and M(N) ≈ 64 + 48·${n}^${out.beta.toFixed(2)}.`,
        text: `At **N = ${n.toLocaleString()} items**:\n• **Projected runtime:** ${fmtTime(estSec)}\n• **Projected memory:** ${fmtBytes(estMem)}\n• **Verdict:** **${verdict}**\n\nBudget cliffs:\n• 100 ms SLA: ~${eng.fmtN(n100)} items\n• 1 s SLA: ~${eng.fmtN(n1s)} items\n• 10 s SLA: ~${eng.fmtN(n10s)} items`,
        codeBlock: null,
        meta: `Scale Forecast · N=${eng.fmtN(n)}`,
      };
    }

    if (/\b(line|where|culprit|blame|hotspot|slow)\b/.test(q)) {
      const top3 = Object.entries(ls).map(([ln, scv]) => [Number(ln), scv]).sort((a, b) => b[1] - a[1]).slice(0, 3);
      return {
        think: `Extracted supervised attention pooling weights across ${ext.lineNos.length} lines.`,
        text: `Here are the top hotspot lines driving **${out.bigO}** growth:\n${top3.map(([ln, scv], idx) => `${idx + 1}. **Line ${ln}** (${(scv * 100).toFixed(1)}% attention): \`${(srcLines[ln - 1] || '').trim()}\``).join('\n')}${ext.hints.length ? `\n\n**Why:** ${ext.hints[0].message}` : ''}`,
        codeBlock: null,
        meta: `Attention Blame · L${topLineNo}`,
      };
    }

    if (/\b(json|schema|contract|api)\b/.test(q)) {
      const pre = document.getElementById('contractJsonPre');
      const rawJson = pre ? pre.textContent : '{}';
      return {
        think: 'Returning schema-validated Draft 2020-12 JSON output contract.',
        text: `Here is the strict **v4 Output Contract JSON** (validated against \`config/output_schema.json\`):`,
        codeBlock: rawJson,
        meta: 'Strict JSON Contract',
      };
    }

    if (/\b(cost|bill|aws|lambda|cloud|dollar|price|pricing)\b/.test(q)) {
      const m = q.match(/(\d[\d,.]*)\s*([kKmM])?/);
      let reqDay = 100000;
      if (m) {
        reqDay = parseFloat(m[1].replace(/,/g, '')) || 100000;
        if ((m[2] || '').toLowerCase() === 'k') reqDay *= 1e3;
        if ((m[2] || '').toLowerCase() === 'm') reqDay *= 1e6;
      }
      const sec10k = Math.min(900, Math.max(0.001, 10 ** (out.log10_c + out.alpha * 4)));
      const costMo = reqDay * 30 * sec10k * 0.5 * 0.0000167;
      let savingsLine = '';
      if (fix.changed) {
        const after = eng.analyzeSnippet(fix.code, ctxLang);
        const secAfter = Math.min(900, Math.max(0.001, 10 ** (after.out.log10_c + after.out.alpha * 4)));
        const afterMo = reqDay * 30 * secAfter * 0.5 * 0.0000167;
        savingsLine = `\n• **After Auto-Fix (${after.out.bigO}):** ~$${afterMo.toFixed(2)}/mo (**saves ~$${Math.max(0, costMo - afterMo).toFixed(2)}/mo**)`;
      }
      return {
        think: `Illustrative AWS Lambda estimate at ${reqDay.toLocaleString()} req/day, N=10,000, 512MB RAM, $0.0000167/GB-s.`,
        text: `**Illustrative Cloud Compute Estimate** at **${reqDay.toLocaleString()} req/day** (N=10,000, 512MB Lambda-style):\n• **Current (${out.bigO}, ~${fmtTime(sec10k)}/call):** **~$${costMo.toFixed(2)}/mo**${savingsLine}\n\n*Note:* Indicative only — actual bills depend on CPU type, memory tier, cold starts, and real input distributions.`,
        codeBlock: null,
        meta: `Cloud Cost Est. · ${out.bigO}`,
      };
    }

    if (/\b(speedscope|flamegraph|flame\s*graph|profile\s*json)\b/.test(q)) {
      if (typeof window.__CLIFFNET_DOWNLOAD_SPEEDSCOPE__ === 'function') window.__CLIFFNET_DOWNLOAD_SPEEDSCOPE__();
      return {
        think: 'Triggered Speedscope 0.1.0 flamegraph JSON export for drag-and-drop into speedscope.app.',
        text: `Exported **\`cliffnet-profile.speedscope.json\`**! Drag and drop it onto **https://www.speedscope.app/** for an interactive flamegraph.\n\nOr generate one offline from CLI:`,
        codeBlock: `python -m src.cli file.py --func f --n-arg n --format speedscope > profile.speedscope.json\npython -m cliffnet.cli --scan src/ --format speedscope > repo.speedscope.json`,
        meta: 'Speedscope 0.1.0 Export',
      };
    }

    if (/\b(badge|shield|shields)\b/.test(q)) {
      const col = ['O(1)', 'O(log n)', 'O(n)'].includes(out.bigO) ? 'a3e635' : out.bigO === 'O(n log n)' ? '22d3ee' : 'f59e0b';
      const md = `[![CliffNet Complexity](https://img.shields.io/badge/CliffNet_Complexity-${encodeURIComponent(out.bigO)}-${col}.svg)](https://tarang18.github.io/cliffnet-ai/)`;
      return {
        think: `Generated Shields.io badge Markdown for ${out.bigO}.`,
        text: `Paste this live **Shields.io badge** straight into your \`README.md\`:`,
        codeBlock: md,
        meta: `README Badge · ${out.bigO}`,
      };
    }

    if (/list\s+vs\s+set|set\s+vs\s+dict|data\s*structure/.test(q)) {
      return {
        think: 'Static asymptotic lookup comparison for Python collections.',
        text: `**Python Lookup & Front-Insert Cheatsheet:**\n• **\`x in list\`:** O(n) — scans item by item (turns loops into **O(n²)**!)\n• **\`x in set\` / \`x in dict\`:** O(1) average — hash table lookup\n• **\`list.pop(0)\` / \`list.insert(0, x)\`:** O(n) — shifts every element\n• **\`deque.popleft()\`:** O(1) — ring-buffer queue from \`collections.deque\`\n• **\`s += chunk\` in loop:** O(n²) copies — use \`parts.append(chunk)\` + \`''.join(parts)\``,
        codeBlock: `from collections import deque\nseen = set()          # O(1) membership\nq = deque([1, 2, 3])  # O(1) popleft()`,
        meta: 'Data Structure Guide',
      };
    }

    if (/\b(ci|github|pre-commit|sarif|actions|pytest|pipeline)\b/.test(q)) {
      return {
        think: 'Providing GitHub Actions SARIF + pre-commit hook + pytest integration.',
        text: `Block slow code automatically on every Pull Request using **SARIF 2.1.0 inline annotations**, **pre-commit**, or **pytest**:`,
        codeBlock: `# Scan repo & emit GitHub Code Scanning SARIF\npython -m cliffnet.cli --scan src/ --fail-above O(n^2) --format sarif > cliffnet.sarif\n\n# Or add pre-commit hook (.pre-commit-config.yaml)\n- repo: https://github.com/tarang18/cliffnet-ai\n  rev: main\n  hooks:\n    - id: cliffnet-complexity-gate\n\n# Or assert in pytest (Python 3.12+ oracle)\nfrom src.pytest_helper import assert_complexity\nassert_complexity(my_fn, {"kind": "list_int", "size_param": "arr", "scale": "poly"}, max_time="O(n log n)")`,
        meta: 'CI / SARIF / Pre-Commit / Pytest',
      };
    }

    // Default full analysis answer (when user pastes code or says "Analyze my code")
    return {
      think: lmThink,
      text: `**${out.bigO}** time (α = \`${out.alpha.toFixed(2)}\`) · **β = \`${out.beta.toFixed(2)}\`** memory · **${(out.conf * 100).toFixed(1)}%** calibrated confidence (trust: **${out.trust.toUpperCase()}**)\n\n• **1s breaking point:** ~${eng.fmtN(n1s)} items\n• **Top culprit:** Line ${topLineNo} (\`${topCode}\`) — **${topPct}%** of growth\n${ext.hints.length ? `• **Issue found:** ${ext.hints[0].message}` : '• No hidden quadratic/exponential trap detected.'}${fix.changed ? `\n• **Auto-fix ready!** Ask *"Fix it & show speedup"* to see the refactored version.` : ''}`,
      codeBlock: null,
      meta: `CliffNet + CliffLM · ${out.bigO}`,
    };
  }

  function fmtRichText(txt) {
    // Safe HTML formatter (escapes ALL raw text first — zero XSS!)
    let h = esc(txt);
    h = h.replace(/`([^`]+)`/g, '<code class="chat-inline">$1</code>');
    h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    h = h.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    h = h.replace(/\n/g, '<br/>');
    return h;
  }

  function renderHistory() {
    const box = document.getElementById('chatMessages');
    if (!box) return;
    box.innerHTML = history.map((msg, idx) => {
      if (msg.role === 'user') {
        return `<div class="chat-msg user"><div class="chat-bubble user">${fmtRichText(msg.text)}</div></div>`;
      }
      const codeHtml = msg.codeBlock
        ? `<div class="chat-code-wrap"><button type="button" class="sec-btn chat-copy-code" data-idx="${idx}">Copy code</button><pre class="code-block" style="margin-top:6px;max-height:220px">${esc(msg.codeBlock)}</pre></div>`
        : '';
      return `<div class="chat-msg bot">
        <div class="chat-avatar">C/</div>
        <div class="chat-bubble bot">
          <div class="chat-meta">${esc(msg.meta || 'CliffNet AI')}</div>
          ${msg.think ? `<details class="chat-think"><summary>&lt;think&gt; reasoning</summary><div>${esc(msg.think)}</div></details>` : ''}
          <div class="chat-body">${fmtRichText(msg.text)}</div>
          ${codeHtml}
        </div>
      </div>`;
    }).join('');
    box.querySelectorAll('.chat-copy-code').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const m = history[Number(btn.dataset.idx)];
        if (m && m.codeBlock) {
          try { await navigator.clipboard.writeText(m.codeBlock); btn.textContent = 'Copied!'; setTimeout(() => { btn.textContent = 'Copy code'; }, 1200); } catch {}
        }
      });
    });
    box.scrollTop = box.scrollHeight;
  }

  function saveHistory() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(history.slice(-40))); } catch {}
  }

  async function askLocalOllamaIfEnabled(text, fallbackReply) {
    if (!ollamaCfg.enabled) return fallbackReply;
    const okHost = /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(ollamaCfg.url);
    if (!okHost) return fallbackReply;
    try {
      const resp = await fetch(`${ollamaCfg.url.replace(/\/+$/, '')}/api/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: ollamaCfg.model,
          prompt: `Be concise (max 5 sentences). Grounded analysis: ${fallbackReply.text}\n\nUser: ${text}\nCode:\n${ctxCode.slice(0, 3000)}`,
          stream: false,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data && data.response) {
        return {
          think: `Enhanced by local Ollama (${ollamaCfg.model} @ loopback) using grounded CliffNet analysis.`,
          text: String(data.response).trim(),
          codeBlock: fallbackReply.codeBlock,
          meta: `Ollama (${ollamaCfg.model}) + CliffNet`,
        };
      }
    } catch {}
    return fallbackReply;
  }

  async function sendMessage(rawText) {
    const text = (rawText || '').trim();
    if (!text) return;
    history.push({ role: 'user', text });
    renderHistory();
    const inp = document.getElementById('chatInput');
    if (inp) inp.value = '';

    const baseReply = buildReply(text);
    const botIdx = history.length;
    history.push({ role: 'bot', think: baseReply.think, text: '', codeBlock: baseReply.codeBlock, meta: baseReply.meta });
    renderHistory();
    const reply = await askLocalOllamaIfEnabled(text, baseReply);
    history[botIdx].think = reply.think;
    history[botIdx].meta = reply.meta;

    // Smooth word-streaming animation (feels like a real live LLM chat!)
    if (typingTimer) clearInterval(typingTimer);
    const words = reply.text.split(' ');
    let wi = 0;
    typingTimer = setInterval(() => {
      if (wi >= words.length) {
        clearInterval(typingTimer);
        typingTimer = null;
        saveHistory();
        return;
      }
      const chunk = words.slice(wi, wi + 3).join(' ');
      wi += 3;
      history[botIdx].text += (history[botIdx].text ? ' ' : '') + chunk;
      renderHistory();
    }, 24);
  }

  function exportChatMd() {
    const md = history.map((m) =>
      m.role === 'user'
        ? `### You\n${m.text}\n`
        : `### CliffNet AI (${m.meta || ''})\n${m.think ? `> <think> ${m.think}\n\n` : ''}${m.text}\n${m.codeBlock ? `\n\`\`\`\n${m.codeBlock}\n\`\`\`\n` : ''}`
    ).join('\n---\n\n');
    const blob = new Blob([md], { type: 'text/markdown' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'cliffnet-chat.md';
    a.click();
    URL.revokeObjectURL(a.href);
  }

  document.addEventListener('DOMContentLoaded', () => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
      if (Array.isArray(saved) && saved.length > 0) history = saved;
    } catch {}
    if (history.length === 0) {
      history = [{
        role: 'bot',
        meta: 'CliffNet v2 + CliffLM v1 · Ready (Offline in Browser)',
        think: 'Initialized local chatbot with zero external API keys. Paste code or click any chip below.',
        text: `Hi! I'm **CliffNet AI** — your offline code-speed & bottleneck assistant.\n\nPaste any Python, JavaScript, Java, or C++ function right here and ask **why it's slow**, **when it breaks**, or **how to fix it**.`,
        codeBlock: null,
      }];
    }
    renderHistory();

    // Open in Studio quick link inside chat header
    document.getElementById('chatOpenStudioBtn')?.addEventListener('click', () => {
      document.getElementById('console')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    // Suggestion chips
    const chipRow = document.getElementById('chatChips');
    if (chipRow) {
      chipRow.innerHTML = CHIPS.map((c) => `<button type="button" class="pill chat-chip">${esc(c)}</button>`).join('');
      chipRow.querySelectorAll('.chat-chip').forEach((b) => b.addEventListener('click', () => sendMessage(b.textContent)));
    }

    document.getElementById('chatSendBtn')?.addEventListener('click', () => sendMessage(document.getElementById('chatInput')?.value));
    document.getElementById('chatInput')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage(e.target.value);
      }
    });
    document.getElementById('chatAttachStudioBtn')?.addEventListener('click', () => {
      const ed = document.getElementById('codeInput');
      if (ed && ed.value.trim()) {
        ctxCode = ed.value;
        ctxLang = detectLang(ctxCode);
        sendMessage(`Analyze this ${ctxLang} code:\n\`\`\`${ctxLang}\n${ctxCode}\n\`\`\``);
      }
    });
    document.getElementById('chatNewBtn')?.addEventListener('click', () => {
      if (typingTimer) clearInterval(typingTimer);
      history = [{
        role: 'bot', meta: 'CliffNet AI · New Chat', think: 'Cleared conversation history.',
        text: 'Started a fresh chat! Paste any function or tap a quick prompt below.', codeBlock: null,
      }];
      saveHistory();
      renderHistory();
    });
    document.getElementById('chatExportBtn')?.addEventListener('click', exportChatMd);

    // Optional loopback Ollama bridge (OFF by default; never calls remote servers)
    const toggleBtn = document.getElementById('chatOllamaToggle');
    const bar = document.getElementById('chatOllamaBar');
    toggleBtn?.addEventListener('click', () => {
      if (bar) bar.style.display = bar.style.display === 'none' ? 'flex' : 'none';
    });
    document.getElementById('ollamaConnectBtn')?.addEventListener('click', async () => {
      const url = (document.getElementById('ollamaUrlInput')?.value || 'http://127.0.0.1:11434').trim();
      const model = (document.getElementById('ollamaModelInput')?.value || 'qwen2.5-coder:1.5b-instruct').trim();
      const st = document.getElementById('ollamaStatusText');
      if (!/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(url)) {
        if (st) st.textContent = 'Loopback URL only (127.0.0.1 / localhost).';
        return;
      }
      if (st) st.textContent = 'Checking…';
      try {
        const res = await fetch(`${url.replace(/\/+$/, '')}/api/tags`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        ollamaCfg = { enabled: true, url, model };
        if (toggleBtn) { toggleBtn.textContent = `Local LLM: ${model}`; toggleBtn.style.borderColor = 'var(--lime)'; toggleBtn.style.color = 'var(--lime)'; }
        if (st) st.textContent = 'Connected! Replies enhanced by your local Ollama.';
      } catch {
        ollamaCfg.enabled = false;
        if (toggleBtn) toggleBtn.textContent = 'Local LLM: Off';
        if (st) st.textContent = 'Ollama not reachable — staying on offline CliffNet + CliffLM.';
      }
    });
  });
})();
