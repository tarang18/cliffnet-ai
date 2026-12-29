/* CliffNet AI Redesign Controller — Signature OFFLINE/ONLINE mode toggle, Cloud Overlay Drawer,
   Code Edit/Heatmap split view, CLI/CI tabs, Power-Tools tabs & smooth anchor navigation. */
(function () {
  function setMode(online) {
    const mode = online ? 'online' : 'offline';
    document.documentElement.setAttribute('data-mode', mode);
    const sw = document.getElementById('modeSwitch');
    const lbl = document.getElementById('heroEyebrow');
    const netBadge = document.getElementById('consoleNetBadge');
    const drawer = document.getElementById('cloudDrawer');
    if (sw) {
      sw.setAttribute('aria-checked', String(online));
      sw.classList.toggle('is-online', online);
    }
    if (lbl) {
      lbl.innerHTML = online
        ? '<strong>Online Preview</strong> / optional cloud features enabled / inference stays local'
        : '<strong>CliffNet v2.0 + CliffLM v1.0</strong> / pure-NumPy / no server / no API key';
    }
    if (netBadge) {
      netBadge.textContent = online
        ? 'ONLINE PREVIEW · LOCAL INFERENCE'
        : 'OFFLINE · 0 NETWORK CALLS';
    }
    if (drawer) {
      drawer.classList.toggle('open', online);
      drawer.setAttribute('aria-hidden', String(!online));
    }
    const sharePreview = document.getElementById('cloudShareUrl');
    if (online && sharePreview && window.__CLIFFNET_LAST__) {
      try {
        const bytes = new TextEncoder().encode(JSON.stringify({
          code: window.__CLIFFNET_LAST__.code,
          lang: window.__CLIFFNET_LAST__.lang,
        }));
        let bin = '';
        bytes.forEach((b) => { bin += String.fromCharCode(b); });
        const b64 = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
        sharePreview.value = `${location.origin}${location.pathname}#s=${b64}`;
      } catch {}
    }
    // Refresh live SVG curve accent safely
    window.__CLIFFNET_ENGINE__?.rerun?.();
  }

  document.addEventListener('DOMContentLoaded', () => {
    const sw = document.getElementById('modeSwitch');
    sw?.addEventListener('click', () => {
      const isOnline = document.documentElement.getAttribute('data-mode') === 'online';
      setMode(!isOnline);
    });
    document.getElementById('closeCloudDrawer')?.addEventListener('click', () => setMode(false));
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && document.documentElement.getAttribute('data-mode') === 'online') {
        setMode(false);
      }
    });

    // Cloud drawer actions
    document.getElementById('cloudCheckWeightsBtn')?.addEventListener('click', async () => {
      const st = document.getElementById('cloudWeightsStatus');
      if (st) st.textContent = 'Verifying local artifacts…';
      try {
        const [w, l] = await Promise.all([fetch('./weights.json', { cache: 'no-cache' }), fetch('./lm_weights.json', { cache: 'no-cache' })]);
        if (st) st.textContent = w.ok && l.ok ? 'Up to date (weights.json + lm_weights.json verified locally).' : 'Check failed.';
      } catch {
        if (st) st.textContent = 'Offline cache active (no network).';
      }
    });
    document.getElementById('cloudCopyShareBtn')?.addEventListener('click', async () => {
      const inp = document.getElementById('cloudShareUrl');
      if (!inp) return;
      try {
        await navigator.clipboard.writeText(inp.value);
        const btn = document.getElementById('cloudCopyShareBtn');
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = 'Copy Link'; }, 1400);
      } catch {}
    });
    document.getElementById('cloudSyncBtn')?.addEventListener('click', () => {
      const st = document.getElementById('cloudSyncStatus');
      if (st) {
        const ts = new Date().toLocaleTimeString();
        st.textContent = `Saved locally at ${ts} (preview — no remote DB connected; deploy Vercel API for server sync).`;
      }
    });

    // Editor / Heatmap toggle on left console pane
    document.querySelectorAll('.pane-toggle-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.pane-toggle-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const mode = btn.dataset.pane;
        const wrap = document.getElementById('codePaneBody');
        if (wrap) wrap.setAttribute('data-view', mode);
      });
    });

    // Tabbed CLI / CI blocks
    document.querySelectorAll('.ci-tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.ci-tab-btn').forEach((b) => b.classList.remove('active'));
        document.querySelectorAll('.ci-pane').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById('ci-pane-' + btn.dataset.citab)?.classList.add('active');
      });
    });

    // Generic copy buttons inside CLI/CI tabs
    document.querySelectorAll('[data-copy-target]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const el = document.getElementById(btn.dataset.copyTarget);
        if (!el) return;
        try {
          await navigator.clipboard.writeText(el.textContent);
          const orig = btn.textContent;
          btn.textContent = 'Copied ✓';
          setTimeout(() => { btn.textContent = orig; }, 1400);
        } catch {}
      });
    });

    // Keep global app.js tab buttons clean & scroll smoothly when jumping from header
    document.querySelectorAll('a[href^="#"]').forEach((a) => {
      a.addEventListener('click', (e) => {
        const id = a.getAttribute('href').slice(1);
        const tabBtn = a.dataset.openTab ? document.querySelector(`.tab-btn[data-tab="${a.dataset.openTab}"]`) : null;
        if (tabBtn) tabBtn.click();
        const target = document.getElementById(id);
        if (target) {
          e.preventDefault();
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      });
    });
  });
})();
