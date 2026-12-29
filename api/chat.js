// Optional Vercel Serverless Function: POST /api/chat
// Enables REST API access for teams who deploy this repo to Vercel (zero external API keys required).
module.exports = async function handler(req, res) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  if (req.method === 'OPTIONS') {
    res.setHeader('Allow', 'POST, OPTIONS');
    return res.status(204).end();
  }
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Use POST /api/chat with { "code": "...", "budget": "1s" }' });
  }
  try {
    const body = typeof req.body === 'string' ? JSON.parse(req.body) : (req.body || {});
    const code = String(body.code || '').slice(0, 65536);
    if (!code.trim()) {
      return res.status(400).json({ error: 'Missing `code` field.' });
    }
    const hints = [];
    const lines = code.split('\n');
    const indentStack = [];
    let maxLoop = 0;
    lines.forEach((raw, i) => {
      if (!raw.trim() || raw.trim().startsWith('#')) return;
      const indent = raw.match(/^\s*/)[0].replace(/\t/g, '    ').length;
      while (indentStack.length > 0 && indent <= indentStack[indentStack.length - 1]) {
        indentStack.pop();
      }
      const t = raw.trim();
      if (/^(for|while)\b/.test(t)) {
        indentStack.push(indent);
        maxLoop = Math.max(maxLoop, indentStack.length);
      }
      const loopDepth = indentStack.length;
      if (/\bnot\s+in\b|\bin\s+\w+/.test(t) && loopDepth > 0 && !/^(for|while)\b/.test(t) && !/set\(|dict\(/.test(code)) {
        hints.push({ line: i + 1, severity: 'critical', message: 'Potential linear membership scan inside loop (~O(n**2)). Use a set.' });
      }
      if (/\.pop\(\s*0\s*\)|\.insert\(\s*0\b/.test(t) && loopDepth > 0) {
        hints.push({ line: i + 1, severity: 'critical', message: 'Front list shift inside loop (~O(n**2)). Use collections.deque.' });
      }
    });
    const timeClass = maxLoop >= 3 ? 'O(n**3)' : maxLoop >= 2 || hints.length > 0 ? 'O(n**2)' : maxLoop === 1 ? 'O(n)' : 'O(1)';
    return res.status(200).json({
      engine: 'cliffnet-edge-heuristic-v1',
      note: 'For full neural AST + CliffLM inference, use the browser studio or Python CLI.',
      time_class: timeClass,
      hints,
    });
  } catch {
    return res.status(400).json({ error: 'Invalid JSON payload.' });
  }
}
