/* Pure CommonJS multi-language function analyzer for the CliffNet AI VS Code extension.
   Zero external dependencies — 100% offline and directly unit-testable in Node.js. */
'use strict';

const RANK = { 'O(1)': 0, 'O(log n)': 1, 'O(n)': 2, 'O(n log n)': 3, 'O(n^2)': 4, 'O(n^3)': 5, 'O(2^n)': 6 };

function estKnee1s(bigO) {
  switch (bigO) {
    case 'O(1)': return 'No cliff';
    case 'O(log n)': return '>1B';
    case 'O(n)': return '~10M';
    case 'O(n log n)': return '~500K';
    case 'O(n^2)': return '~3K-10K';
    case 'O(n^3)': return '~200-500';
    case 'O(2^n)': return '~20-30';
    default: return '~10K';
  }
}

function analyzeSingleFunction(name, startLine, bodyLines, lang) {
  const full = bodyLines.join('\n');
  const hints = [];
  const indentStack = [];
  let maxLoop = 0;
  let braceDepth = 0;
  const loopBraces = [];
  let hasSort = false;
  let hasHalving = false;

  bodyLines.forEach((raw, idx) => {
    const lineNo = startLine + idx;
    const t = raw.trim();
    if (!t || t.startsWith('#') || t.startsWith('//')) return;

    let loopDepth = 0;
    if (lang === 'python') {
      const indent = raw.match(/^\s*/)[0].replace(/\t/g, '    ').length;
      while (indentStack.length > 0 && indent <= indentStack[indentStack.length - 1]) {
        indentStack.pop();
      }
      if (/^(for|while)\b/.test(t)) {
        indentStack.push(indent);
        maxLoop = Math.max(maxLoop, indentStack.length);
      }
      loopDepth = indentStack.length;
    } else {
      if (/\b(for|while)\s*\(/.test(t)) {
        loopBraces.push(braceDepth);
        maxLoop = Math.max(maxLoop, loopBraces.length);
      }
      loopDepth = loopBraces.length;
      const opens = (t.match(/\{/g) || []).length;
      const closes = (t.match(/\}/g) || []).length;
      braceDepth = Math.max(0, braceDepth + opens - closes);
      while (loopBraces.length > 0 && braceDepth <= loopBraces[loopBraces.length - 1]) {
        loopBraces.pop();
      }
    }

    if (/\bsorted\(|\.sort\(|Arrays\.sort|std::sort/.test(t)) hasSort = true;
    if (/\/\/\s*2|>>\s*1|Math\.floor\([^)]*\/\s*2/.test(t)) hasHalving = true;

    if (lang === 'python') {
      if (/\bnot\s+in\b|\bin\s+\w+/.test(t) && loopDepth > 0 && !/^(for|while)\b/.test(t) && !/set\(|dict\(|range\(/.test(full)) {
        hints.push({ line: lineNo, severity: 'warning', message: 'Potential O(n) list membership scan inside loop — use a set for O(1) lookups.', fix: 'set' });
      }
      if (/\.pop\(\s*0\s*\)|\.insert\(\s*0\b/.test(t) && loopDepth > 0) {
        hints.push({ line: lineNo, severity: 'error', message: 'O(n) front shift inside loop — use collections.deque (O(1) popleft/appendleft).', fix: 'deque' });
      }
      if (/\b\w+\s*\+=\s*['"f]/.test(t) && loopDepth > 0) {
        hints.push({ line: lineNo, severity: 'warning', message: 'Repeated string concatenation in loop — append to a list and use "".join().', fix: 'join' });
      }
    } else {
      if (/\.includes\(|\.indexOf\(|\.contains\(/.test(t) && loopDepth > 0 && !/new\s+(Set|HashSet)|unordered_set/.test(full)) {
        hints.push({ line: lineNo, severity: 'warning', message: 'Linear membership lookup inside loop — use a Set/HashSet for O(1) checks.', fix: 'set' });
      }
      if (/\.shift\(|\.unshift\(/.test(t) && loopDepth > 0) {
        hints.push({ line: lineNo, severity: 'error', message: 'O(n) front array shift inside loop — use a head pointer or deque.', fix: 'deque' });
      }
    }
  });

  // Detect unmemoized branching recursion
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const recMatches = full.match(new RegExp(`\\b${escaped}\\s*\\(`, 'g')) || [];
  const hasMemo = /@lru_cache|@cache|memo\b|dp\b|unordered_map|HashMap/.test(full);
  const branchingRec = recMatches.length >= 3 && !hasMemo;
  if (branchingRec) {
    hints.push({ line: startLine, severity: 'error', message: `Branching recursion in '${name}' without memoization (~O(2^n)). Add @lru_cache or DP table.`, fix: 'memo' });
  }

  let bigO = 'O(1)';
  if (branchingRec) bigO = 'O(2^n)';
  else if (maxLoop >= 3) bigO = 'O(n^3)';
  else if (maxLoop >= 2 || hints.some((h) => h.fix === 'set' || h.fix === 'deque')) bigO = 'O(n^2)';
  else if (maxLoop === 1 && hasSort) bigO = 'O(n log n)';
  else if (maxLoop === 1 && hasHalving) bigO = 'O(log n)';
  else if (maxLoop === 1) bigO = 'O(n)';
  else if (hasSort) bigO = 'O(n log n)';

  return {
    name,
    startLine,
    endLine: startLine + bodyLines.length - 1,
    bigO,
    rank: RANK[bigO] ?? 2,
    knee1s: estKnee1s(bigO),
    hints,
  };
}

function analyzeSource(source, lang = 'python') {
  const lines = String(source || '').split(/\r?\n/);
  const fns = [];

  if (lang === 'python') {
    for (let i = 0; i < lines.length; i++) {
      const m = lines[i].match(/^(\s*)def\s+([a-zA-Z_]\w*)\s*\(/);
      if (!m) continue;
      const baseIndent = m[1].replace(/\t/g, '    ').length;
      const body = [lines[i]];
      for (let j = i + 1; j < lines.length; j++) {
        const nxt = lines[j];
        if (!nxt.trim()) { body.push(nxt); continue; }
        const ind = nxt.match(/^\s*/)[0].replace(/\t/g, '    ').length;
        if (ind <= baseIndent) break;
        body.push(nxt);
      }
      fns.push(analyzeSingleFunction(m[2], i + 1, body, lang));
    }
  } else {
    for (let i = 0; i < lines.length; i++) {
      const m = lines[i].match(/\b(?:function\s+([a-zA-Z_]\w*)|(?:const|let|var)\s+([a-zA-Z_]\w*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>|(?:public|private|protected|static|int|void|auto|bool|double|String|List<[^>]+>)\s+([a-zA-Z_]\w*)\s*\()/);
      const name = m && (m[1] || m[2] || m[3]);
      if (!name || /^(if|for|while|switch|catch)$/.test(name)) continue;
      const body = [];
      let depth = 0;
      let seenOpen = false;
      for (let j = i; j < lines.length; j++) {
        body.push(lines[j]);
        const o = (lines[j].match(/\{/g) || []).length;
        const c = (lines[j].match(/\}/g) || []).length;
        if (o > 0) seenOpen = true;
        depth += o - c;
        if (seenOpen && depth <= 0) break;
        if (!seenOpen && j - i > 60) break;
      }
      fns.push(analyzeSingleFunction(name, i + 1, body, lang));
    }
  }

  return fns;
}

module.exports = { analyzeSource, RANK, estKnee1s };
