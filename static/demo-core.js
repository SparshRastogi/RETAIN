/* RETAIN project page: shared helpers for the demo widgets (window.RetainDemo).
   Vanilla JS, no dependencies. Load order (all defer): demo-core, demo-memory, demo-memory-views,
   demo-storage, demo-ksweep, demo-query, demo.js (boot). Data contract: CONTRACT.md v1-v3 (2026-11-28).
   The data root comes from the data-demo-root attribute (e.g. on <main>); default static/demo/. */
(function () {
  'use strict';
  const doc = document;
  const htmlEl = doc.documentElement;
  const rootHost = doc.querySelector('[data-demo-root]');
  const ROOT = ((rootHost && rootHost.getAttribute('data-demo-root')) || 'static/demo/').replace(/\/?$/, '/');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const SVGNS = 'http://www.w3.org/2000/svg';

  function el(tag, props, kids) {
    const n = doc.createElement(tag);
    for (const k in props || {}) {
      const v = props[k];
      if (v == null || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k === 'text') n.textContent = v;
      else if (k.slice(0, 2) === 'on') n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? '' : v);
    }
    (kids || []).forEach(function (c) { if (c != null) n.append(c); });
    return n;
  }
  function sv(tag, attrs, kids) {
    const n = doc.createElementNS(SVGNS, tag);
    for (const k in attrs || {}) if (attrs[k] != null) n.setAttribute(k, attrs[k]);
    (kids || []).forEach(function (c) { if (c != null) n.append(c); });
    return n;
  }
  const JSON_CACHE_MAX = 12;           // small LRU: index, a couple of streams, recent queries
  const IMG_CACHE_MAX = 48;            // sprite sheets + atlases of about two streams
  const IMG_RETRY_MS = 30000;          // a failed image is retried after this long
  /** Map-based LRU: touch moves a key to the newest end; trim drops the oldest keys beyond max. */
  function touch(map, key) { const v = map.get(key); map.delete(key); map.set(key, v); return v; }
  function trim(map, max) { while (map.size > max) map.delete(map.keys().next().value); }
  const jsonCache = new Map();
  function getJSON(path) {
    if (jsonCache.has(path)) return touch(jsonCache, path);
    jsonCache.set(path, fetch(ROOT + path).then(function (r) {
      if (!r.ok) { const err = new Error(r.status + ' for ' + path); err.status = r.status; throw err; }
      return r.json();
    }).catch(function (e) { jsonCache.delete(path); throw e; }));
    trim(jsonCache, JSON_CACHE_MAX);
    return jsonCache.get(path);
  }
  function dropJSON(path) { jsonCache.delete(path); }
  function fmtT(s) {
    if (s == null || !isFinite(s)) return '—';
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    const mm = h ? String(m).padStart(2, '0') : String(m);
    return (h ? h + ':' : '') + mm + ':' + String(sec).padStart(2, '0');
  }
  /** A duration in words: "8 s", "3 min 12 s", "1 h 5 min". */
  function fmtDur(s) {
    if (s == null || !isFinite(s)) return '—';
    s = Math.max(0, Math.round(s));
    if (s < 60) return s + ' s';
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    if (h) return h + ' h' + (m ? ' ' + m + ' min' : '');
    return m + ' min' + (sec ? ' ' + sec + ' s' : '');
  }
  const nf = new Intl.NumberFormat('en-US');
  function fmtN(n) { return nf.format(n); }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  /** Number of entries of the sorted array `a` that are <= t. */
  function upper(a, t) {
    let lo = 0, hi = a.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] <= t) lo = mid + 1; else hi = mid; }
    return lo;
  }
  function onVisible(node, fn) {
    if (!('IntersectionObserver' in window)) { fn(); return; }
    const io = new IntersectionObserver(function (entries) {
      if (entries.some(function (e) { return e.isIntersecting; })) { io.disconnect(); fn(); }
    }, { rootMargin: '300px 0px' });
    io.observe(node);
  }
  function cssVar(name) { return getComputedStyle(htmlEl).getPropertyValue(name).trim(); }
  function toRgb(c) {
    if (c[0] === '#') {
      const h = c.length === 4 ? c.slice(1).split('').map(function (x) { return x + x; }).join('') : c.slice(1, 7);
      return [0, 2, 4].map(function (i) { return parseInt(h.slice(i, i + 2), 16); });
    }
    const m = c.match(/[\d.]+/g);
    return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }

  /* Theme: colours are read from CSS tokens once and re-read after a theme change. */
  let colors = null;
  const themeFns = [function () { colors = null; }];
  function onTheme(fn) { themeFns.push(fn); }
  function fireTheme() { themeFns.forEach(function (f) { f(); }); }
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', fireTheme);
  new MutationObserver(fireTheme).observe(htmlEl, { attributes: true, attributeFilter: ['data-theme', 'class'] });
  function palette() {
    if (colors) return colors;
    const fresh = toRgb(cssVar('--d-fresh')), old = toRgb(cssVar('--d-old')), ramp = [];
    for (let i = 0; i < 32; i++) {
      const f = i / 31;
      ramp.push('rgb(' + fresh.map(function (c, j) { return Math.round(c + (old[j] - c) * f); }).join(',') + ')');
    }
    colors = { ramp: ramp, empty: cssVar('--d-empty'), add: cssVar('--d-add'), update: cssVar('--d-update'),
      evict: cssVar('--d-evict'), fg: cssVar('--fg'), accent: cssVar('--accent'), muted: cssVar('--muted'),
      rule: cssVar('--rule'), memory: cssVar('--memory'), surface: cssVar('--surface'), bg: cssVar('--bg') };
    return colors;
  }

  function fail(container, err) {
    container.removeAttribute('aria-busy');
    container.replaceChildren(el('p', { class: 'd-error', text: 'The demo data could not be loaded (' + err.message + ').' }));
  }
  function scrollTo(node) {
    node.scrollIntoView({ behavior: reduceMotion.matches ? 'auto' : 'smooth', block: 'start' });
  }
  /** Match the canvas backing store to its CSS size; maxPx caps the device-pixel height. */
  function sizeCanvas(c, maxPx) {
    const r = c.getBoundingClientRect();
    let dpr = window.devicePixelRatio || 1;
    if (maxPx && r.height * dpr > maxPx) dpr = Math.max(0.5, maxPx / Math.max(1, r.height));
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return dpr;
  }

  /* Sprite sheets (contract v2): one cached Image per sheet file; draw a cell with a source rect. */
  /* A failed entry stays cached (failed: time) so callers do not refetch it every frame. */
  const imgCache = new Map();
  function loadImg(src) {
    let e = imgCache.get(src);
    if (e && e.failed && Date.now() - e.failed > IMG_RETRY_MS) { imgCache.delete(src); e = null; }
    if (e) return touch(imgCache, src);
    const im = new Image();
    im.decoding = 'async';
    const entry = { img: im, failed: 0 };
    entry.ready = new Promise(function (res, rej) { im.onload = res; im.onerror = function () { rej(new Error('image ' + src)); }; });
    entry.ready.catch(function (err) { entry.failed = Date.now(); console.error('RETAIN demo:', err.message); });
    im.src = src;
    imgCache.set(src, entry);
    trim(imgCache, IMG_CACHE_MAX);
    return entry;
  }
  /** Forget every cached image whose URL starts with prefix (e.g. the previous stream's folder). */
  function dropImages(prefix) {
    Array.from(imgCache.keys()).forEach(function (k) { if (k.indexOf(prefix) === 0) imgCache.delete(k); });
  }
  function isLoaded(e) { return e.img.complete && e.img.naturalWidth > 0; }
  function isFailed(e) { return !!e.failed; }
  /** Draw cell `cell` of a cols-wide sheet (cells cw x ch px) into canvas c; v1 refs without a sheet draw the whole image.
      isCurrent() guards late paints on a reused canvas; onError runs (if still current) when the image fails. */
  function drawCell(c, src, cell, cols, cw, ch, isCurrent, onError) {
    const e = loadImg(src);
    const current = function () { return !isCurrent || isCurrent(); };
    const paint = function () {
      if (!current()) return;
      const ctx = c.getContext('2d');
      ctx.clearRect(0, 0, c.width, c.height);
      if (cell == null) ctx.drawImage(e.img, 0, 0, c.width, c.height);
      else ctx.drawImage(e.img, (cell % cols) * cw, Math.floor(cell / cols) * ch, cw, ch, 0, 0, c.width, c.height);
    };
    const broken = function () {
      if (!current()) return;
      c.getContext('2d').clearRect(0, 0, c.width, c.height);
      if (onError) onError();
    };
    if (isLoaded(e)) paint(); else if (isFailed(e)) broken(); else e.ready.then(paint, broken);
  }
  /** Draw a slot crop ({sheet, cell} or a v1 file path) into canvas c. */
  function drawCrop(c, base, atlas, ref, isCurrent, onError) {
    const ca = atlas || {}, size = ca.size || 64;
    if (typeof ref === 'string') drawCell(c, base + ref, null, 1, size, size, isCurrent, onError);
    else drawCell(c, base + ref.sheet, ref.cell, ca.cols || 32, size, size, isCurrent, onError);
  }

  /* Deep links: plain "#q-<qid>" and "#s-<sid>" tokens (letters, digits, dashes). */
  function token(id) { return String(id).replace(/[^A-Za-z0-9-]+/g, '-'); }
  function findByToken(list, key, tok) {
    return (list || []).find(function (x) { return token(x[key]) === tok; }) || null;
  }
  function setHash(prefix, id) {
    const h = '#' + prefix + '-' + token(id);
    if (location.hash === h || !window.history || !history.replaceState) return;
    try { history.replaceState(null, '', h); } catch (e) { /* sandboxed frames may refuse; the link still works */ }
  }
  function readHash() {
    const m = /^#([qs])-([A-Za-z0-9-]+)$/.exec(location.hash || '');
    return m ? { kind: m[1], tok: m[2] } : null;
  }

  window.RetainDemo = {
    doc: doc, ROOT: ROOT, reduceMotion: reduceMotion, el: el, sv: sv, getJSON: getJSON, fmtT: fmtT, fmtDur: fmtDur,
    fmtN: fmtN, clamp: clamp, upper: upper, onVisible: onVisible, cssVar: cssVar, onTheme: onTheme, palette: palette,
    fail: fail, scrollTo: scrollTo, sizeCanvas: sizeCanvas, loadImg: loadImg, isLoaded: isLoaded, isFailed: isFailed,
    drawCell: drawCell, dropImages: dropImages, dropJSON: dropJSON,
    drawCrop: drawCrop, token: token, findByToken: findByToken, setHash: setHash, readHash: readHash,
    KIND: { add: 0, update: 1, evict: 2 }, KIND_NAME: ['add', 'update', 'evict'], COLS: 64
  };
})();
