/* RETAIN project page: boot for the interactive demos and the deep-link router.
   Widgets live in demo-memory.js (+ demo-memory-views.js), demo-storage.js, demo-ksweep.js and
   demo-query.js; shared helpers in demo-core.js. Every widget loads its data only when its section
   scrolls into view, and each one is skipped if its script or data is missing.
   Deep links: #q-<qid> opens a query walkthrough, #s-<sid> opens a stream in the memory explorer. */
(function () {
  'use strict';
  const RD = window.RetainDemo;
  if (!RD) return;
  const doc = RD.doc;

  function sectionOf(node) { return node.closest('section') || node; }

  /** Scroll now and once more after the lazily built sections above have settled. */
  function settleScroll(node) {
    node.scrollIntoView({ block: 'start' });
    setTimeout(function () { node.scrollIntoView({ block: 'start' }); }, 450);
  }

  function boot() {
    const memBox = doc.getElementById('demo-memory'), stBox = doc.getElementById('demo-storage');
    const ksBox = doc.getElementById('demo-ksweep'), qBox = doc.getElementById('demo-query');
    let explorer = null, qw = null;
    if (memBox && RD.MemoryExplorer) { explorer = RD.MemoryExplorer(memBox); RD.onVisible(memBox, explorer.start); }
    if (stBox && RD.StorageChart) RD.onVisible(stBox, function () { RD.StorageChart(stBox); });
    if (ksBox && RD.KSweep) RD.KSweep(ksBox, sectionOf(ksBox)).start();   // small file: fetched at once; section stays hidden until it loads
    if (qBox && RD.QueryWalkthrough) {
      qw = RD.QueryWalkthrough(qBox, explorer);
      RD.onVisible(qBox, function () { qw.start(); if (explorer) explorer.start(); });
    }

    function route() {
      const h = RD.readHash();
      if (!h) return;
      const target = h.kind === 'q' ? qw : explorer, node = h.kind === 'q' ? qBox : memBox;
      if (!target || !node) return;
      target.openToken(h.tok).then(function (ok) { if (ok) settleScroll(sectionOf(node)); }, function (e) {
        console.error('RETAIN demo: deep link ' + location.hash, e);
      });
    }
    window.addEventListener('hashchange', route);
    route();
  }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', boot); else boot();
})();

/* Hero video: no autoplay for visitors who ask for reduced motion (it keeps its controls and poster). */
(function () {
  'use strict';
  const v = document.getElementById('hero-video');
  const mq = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)');
  if (!v || !mq) return;
  function apply() {
    if (!mq.matches) return;
    v.removeAttribute('autoplay');
    v.autoplay = false;
    v.pause();
  }
  apply();
  if (mq.addEventListener) mq.addEventListener('change', apply);
})();
