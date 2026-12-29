/* CliffNet AI VS Code Extension — Inline Big-O CodeLens, Hover Insights, Diagnostics & Studio Launcher. */
'use strict';

const vscode = require('vscode');
const { analyzeSource, RANK } = require('./analyzer');

const LANG_MAP = {
  python: 'python',
  javascript: 'js',
  typescript: 'js',
  java: 'java',
  cpp: 'cpp',
};

function encodeShareUrl(code, lang) {
  const b64 = Buffer.from(JSON.stringify({ code, lang }), 'utf8').toString('base64url');
  return `https://tarang18.github.io/cliffnet-ai/#s=${b64}`;
}

function activate(context) {
  const diagCollection = vscode.languages.createDiagnosticCollection('cliffnet-ai');
  context.subscriptions.push(diagCollection);

  function refreshDiagnostics(doc) {
    const lang = LANG_MAP[doc.languageId];
    if (!lang) return;
    const warnAbove = vscode.workspace.getConfiguration('cliffnet').get('warnAbove', 'O(n log n)');
    const maxAllowed = RANK[warnAbove] ?? 3;
    const fns = analyzeSource(doc.getText(), lang);
    const diags = [];

    for (const fn of fns) {
      if (fn.rank > maxAllowed) {
        const lineIdx = Math.max(0, fn.startLine - 1);
        const range = doc.lineAt(lineIdx).range;
        const sev = fn.rank >= 5 ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
        const d = new vscode.Diagnostic(
          range,
          `CliffNet AI: ${fn.name}() scales as ${fn.bigO} (1s knee ≈ ${fn.knee1s}). Exceeds '${warnAbove}'.`,
          sev
        );
        d.source = 'CliffNet AI';
        diags.push(d);
      }
      for (const h of fn.hints) {
        const lineIdx = Math.max(0, Math.min(doc.lineCount - 1, h.line - 1));
        const range = doc.lineAt(lineIdx).range;
        const sev = h.severity === 'error' ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
        const d = new vscode.Diagnostic(range, `CliffNet AI: ${h.message}`, sev);
        d.source = 'CliffNet AI';
        diags.push(d);
      }
    }
    diagCollection.set(doc.uri, diags);
  }

  const selector = Object.keys(LANG_MAP).map((language) => ({ language }));

  const codeLensProvider = {
    provideCodeLenses(doc) {
      if (!vscode.workspace.getConfiguration('cliffnet').get('enableCodeLens', true)) return [];
      const lang = LANG_MAP[doc.languageId];
      if (!lang) return [];
      const fns = analyzeSource(doc.getText(), lang);
      return fns.map((fn) => {
        const lineIdx = Math.max(0, fn.startLine - 1);
        const range = new vscode.Range(lineIdx, 0, lineIdx, 0);
        const snippet = doc.getText(new vscode.Range(
          Math.max(0, fn.startLine - 1), 0,
          Math.min(doc.lineCount - 1, fn.endLine - 1), doc.lineAt(Math.min(doc.lineCount - 1, fn.endLine - 1)).text.length
        ));
        const fixTag = fn.hints.length > 0 ? ` · ${fn.hints.length} fix hint(s)` : '';
        return new vscode.CodeLens(range, {
          title: `$(zap) CliffNet: ${fn.bigO} · 1s≈${fn.knee1s}${fixTag}`,
          command: 'cliffnet.openStudio',
          arguments: [snippet, lang],
          tooltip: 'Open this function in CliffNet AI Studio for full attention heatmap, auto-fix diff & JSON contract',
        });
      });
    },
  };

  const hoverProvider = {
    provideHover(doc, position) {
      const lang = LANG_MAP[doc.languageId];
      if (!lang) return null;
      const lineNo = position.line + 1;
      const fn = analyzeSource(doc.getText(), lang).find((f) => lineNo === f.startLine || f.hints.some((h) => h.line === lineNo));
      if (!fn) return null;
      const md = new vscode.MarkdownString(
        `**CliffNet AI** — \`${fn.name}()\`\n\n` +
        `- **Predicted time:** \`${fn.bigO}\`\n` +
        `- **Est. 1s knee:** \`${fn.knee1s}\`\n` +
        (fn.hints.length ? fn.hints.map((h) => `- **L${h.line}:** ${h.message}`).join('\n') : '- No hidden quadratic/exponential trap detected.')
      );
      return new vscode.Hover(md);
    },
  };

  context.subscriptions.push(
    vscode.languages.registerCodeLensProvider(selector, codeLensProvider),
    vscode.languages.registerHoverProvider(selector, hoverProvider),
    vscode.commands.registerCommand('cliffnet.analyzeFile', () => {
      const ed = vscode.window.activeTextEditor;
      if (ed) {
        refreshDiagnostics(ed.document);
        vscode.window.showInformationMessage('CliffNet AI refreshed inline complexity diagnostics.');
      }
    }),
    vscode.commands.registerCommand('cliffnet.openStudio', (code, lang) => {
      const ed = vscode.window.activeTextEditor;
      const src = code || (ed ? ed.document.getText() : '');
      const lg = lang || (ed ? LANG_MAP[ed.document.languageId] || 'python' : 'python');
      vscode.env.openExternal(vscode.Uri.parse(encodeShareUrl(src, lg)));
    }),
    vscode.workspace.onDidOpenTextDocument(refreshDiagnostics),
    vscode.workspace.onDidChangeTextDocument((e) => refreshDiagnostics(e.document)),
    vscode.workspace.onDidSaveTextDocument(refreshDiagnostics)
  );

  if (vscode.window.activeTextEditor) refreshDiagnostics(vscode.window.activeTextEditor.document);
}

function deactivate() {}

module.exports = { activate, deactivate };
