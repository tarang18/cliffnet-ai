# CliffNet AI — VS Code Extension

Inline **Big-O CodeLens**, **1s SLA knee estimates**, **culprit-line squiggly warnings**, and **one-click launch into CliffNet AI Studio** for Python, JavaScript, TypeScript, Java, and C++.

- **100% Offline** — zero API keys, zero network calls during editing.
- **Zero Dependencies** — pure CommonJS analyzer (`analyzer.js`).

## Install Locally
```bash
npm install -g @vscode/vsce
cd vscode-cliffnet
vsce package
code --install-extension cliffnet-ai-0.1.0.vsix
```

## Settings
- `cliffnet.warnAbove` (`O(n)` | `O(n log n)` | `O(n^2)` | `O(n^3)`, default `O(n log n)`)
- `cliffnet.enableCodeLens` (`true` / `false`)

## Verify Analyzer Standalone
```bash
node -e "const { analyzeSource } = require('./analyzer'); console.log(analyzeSource('def f(xs):\n  s=[]\n  for x in xs:\n    if x not in s:\n      s.append(x)', 'python'))"
```
