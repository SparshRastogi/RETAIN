/* RETAIN project page: memory explorer (replay of the slot memory over one stream).
   Hosts the extra views from demo-memory-views.js (mosaic, write log, lifetimes) through a small api. */
(function () {
  'use strict';
  const RD = window.RetainDemo;
  const el = RD.el, sv = RD.sv, fmtT = RD.fmtT, fmtN = RD.fmtN, clamp = RD.clamp, upper = RD.upper;
  const KIND = RD.KIND, KIND_NAME = RD.KIND_NAME, COLS = RD.COLS;

  function MemoryExplorer(box) {
    let index = null, S = null, D = null, base = '', token = 0;
    let fi = 0, timer = 0, playing = false, pinned = -1, hover = -1, cursor = -1, gridFocused = false;
    let sparkBase = null, lastInfoKey = '', peekState = null, flash = new Map(), tab = 'map';

    const streamSel = el('select', { class: 'd-select', id: 'mx-stream' });
    const streamNote = el('p', { class: 'd-note' });
    const img = el('canvas', { width: 384, height: 216, role: 'img', 'aria-label': 'Video frame' });
    const boxes = sv('svg', { viewBox: '0 0 1 1', preserveAspectRatio: 'none', class: 'mx-boxes', 'aria-hidden': 'true' });
    const frameCap = el('figcaption');
    const grid = el('canvas', { class: 'mx-grid', tabindex: 0, role: 'application', 'aria-roledescription': 'memory slot grid',
      'aria-label': 'Memory slots. Arrow keys move between slots, Enter pins a slot, Escape unpins.' });
    const info = el('div', { class: 'mx-info empty', 'aria-live': 'polite' });
    const playBtn = el('button', { type: 'button', class: 'd-btn', 'aria-label': 'Play' });
    const range = el('input', { type: 'range', min: 0, max: 0, step: 1, value: 0, 'aria-label': 'Time in the video' });
    const timeOut = el('output', { class: 'mx-time', 'aria-hidden': 'true' });
    const speedSel = el('select', { class: 'd-select', 'aria-label': 'Playback speed' },
      [1, 4, 16, 64].map(function (s) { return el('option', { value: s, text: s + '×' }); }));
    const spark = el('canvas', { class: 'mx-spark', 'aria-hidden': 'true' });
    const sparkCap = el('div', { class: 'mx-spark-cap' });
    const stat = {};
    const stats = el('div', { class: 'd-stats' }, [['used', 'slots used'], ['adds', 'objects added'],
      ['updates', 'slot refreshes'], ['evictions', 'evictions']].map(function (p) {
      stat[p[0]] = el('b', { text: '0' });
      return el('div', { class: 'd-stat' }, [stat[p[0]], el('span', { text: p[1] + ' so far' })]);
    }));
    const swatch = function (v, label) {
      return el('span', {}, [el('span', { class: 'd-swatch', style: 'background:var(' + v + ')' }), label]);
    };
    const legend = el('div', { class: 'mx-legend' }, [swatch('--d-empty', 'empty'),
      el('span', {}, ['written now', el('span', { class: 'mx-ramp' }), el('span', { class: 'mx-age' })]),
      swatch('--d-add', 'added'), swatch('--d-update', 'refreshed'), swatch('--d-evict', 'evicted')]);
    const mapPane = el('div', { class: 'mx-pane', id: 'mx-pane-map', role: 'tabpanel' }, [grid, legend]);
    const tabs = el('div', { class: 'mx-tabs', role: 'tablist', 'aria-label': 'Memory view' });
    const views = [];

    function setPlayIcon() {
      playBtn.textContent = playing ? '❚❚ Pause' : '▶ Play';
      playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    }
    setPlayIcon();

    /* --- views api (demo-memory-views.js) --- */
    const api = {
      ctx: function () {
        return { S: S, D: D, fi: fi, t: D ? D.ft[fi] : 0, pinned: pinned, subject: subject(), base: base,
          flash: flash, playing: playing };
      },
      setHover: function (s, peekIt) {
        if (!D) return;
        hover = s;
        if (peekIt && s >= 0) peekSlot(s); else unpeek();
        drawGrid(); renderInfo(); renderViews('subject');
      },
      pin: function (s) { pin(s); },
      stop: function () { stop(); },
      seekT: function (t) { stop(); seek(upper(D.ft, t) - 1); },
      peekEvent: function (i, label) { if (D) peekAt(D.et[i], i, label); },
      unpeek: unpeek,
      bySlot: bySlot,
      incAt: incAt,
      sheetSize: sheetSize
    };

    function makeTab(key, label, pane) {
      const b = el('button', { type: 'button', role: 'tab', class: 'mx-tab', id: 'mx-tab-' + key,
        'aria-controls': pane.id, text: label });
      b.addEventListener('click', function () { showTab(key); });
      pane.setAttribute('aria-labelledby', b.id);
      return b;
    }
    function showTab(key) {
      tab = key;
      tabs.querySelectorAll('[role="tab"]').forEach(function (b) {
        const on = b.id === 'mx-tab-' + key;
        b.setAttribute('aria-selected', String(on));
        b.tabIndex = on ? 0 : -1;
      });
      mapPane.hidden = key !== 'map';
      views.forEach(function (v) { if (v.pane) { v.pane.hidden = v.key !== key; if (v.setVisible) v.setVisible(v.key === key); } });
      if (D) { if (key === 'map') drawGrid(); renderViews('frame'); }
    }

    function build() {
      box.removeAttribute('aria-busy');
      const memCol = el('div', { class: 'mx-memory' }, [tabs, mapPane]);
      const lower = el('div', { class: 'mx-lower' });
      tabs.append(makeTab('map', 'Slot map', mapPane));
      [RD.Mosaic, RD.WriteLog, RD.Lifetimes].forEach(function (make) {
        if (typeof make !== 'function') return;
        const v = make(api);
        views.push(v);
        if (v.pane) { tabs.append(makeTab(v.key, v.label, v.pane)); memCol.append(v.pane); } else lower.append(v.node);
      });
      if (tabs.children.length < 2) tabs.hidden = true;
      memCol.append(info);
      box.replaceChildren(
        el('div', { class: 'd-row' }, [el('label', { for: 'mx-stream', text: 'Video' }), streamSel]),
        streamNote,
        el('div', { class: 'mx-layout' }, [
          el('figure', { class: 'mx-frame' }, [el('div', { class: 'mx-frame-inner' }, [img, boxes]), frameCap]),
          memCol]),
        el('div', { class: 'mx-timeline' }, [
          el('div', { class: 'mx-time-row' }, [playBtn, range, timeOut, speedSel]), spark, sparkCap]),
        stats, lower.children.length ? lower : null);
      index.streams.forEach(function (s) { streamSel.append(el('option', { value: s.sid, text: s.label })); });
      streamSel.addEventListener('change', function () {
        const sid = streamSel.value;
        loadStream(sid).then(function (ok) { if (ok) RD.setHash('s', sid); }, report);
      });
      range.addEventListener('input', function () { stop(); seek(+range.value); });
      playBtn.addEventListener('click', toggle);
      speedSel.addEventListener('change', function () { if (playing) { stop(); play(); } });
      tabs.addEventListener('keydown', onTabKey);
      wireGrid();
      wireSpark();
      const ro = new ResizeObserver(function () { if (D) { drawSparkBase(); render(); } });
      ro.observe(grid);
      ro.observe(spark);
      RD.onTheme(function () { if (D) { drawSparkBase(); render(); } });
      showTab('map');
    }
    function onTabKey(ev) {
      const list = Array.prototype.slice.call(tabs.querySelectorAll('[role="tab"]'));
      const i = list.indexOf(RD.doc.activeElement);
      if (i < 0 || (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight')) return;
      const j = (i + (ev.key === 'ArrowRight' ? 1 : list.length - 1)) % list.length;
      list[j].focus(); list[j].click(); ev.preventDefault();
    }

    /* --- data --- */
    function derive(s) {
      const n = s.events.length, et = new Float64Array(n), ek = new Uint8Array(n), es = new Int32Array(n), ei = new Int32Array(n);
      s.events.forEach(function (e, i) { et[i] = e[0]; ek[i] = KIND[e[1]]; es[i] = e[2]; ei[i] = e[3]; });
      const K = s.K || index.K || 2048;
      return { n: n, et: et, ek: ek, es: es, ei: ei, K: K, rows: Math.ceil(K / COLS),
        ft: Float64Array.from(s.frames, function (f) { return f.t; }),
        ot: Float64Array.from(s.occupancy, function (o) { return o[0]; }),
        on: Float64Array.from(s.occupancy, function (o) { return o[1]; }),
        last: new Float64Array(K).fill(-1), ci: 0, cnt: [0, 0, 0], used: 0, t: -Infinity, bySlot: null,
        ageMax: clamp((s.duration_s || 600) / 2, 60, 1800) };
    }
    function bySlot() {
      if (!D.bySlot) {
        const b = new Map();
        for (let i = 0; i < D.n; i++) { const s = D.es[i]; if (!b.has(s)) b.set(s, []); b.get(s).push(i); }
        D.bySlot = b;
      }
      return D.bySlot;
    }
    function applyTo(t) {
      if (t < D.t) { D.last.fill(-1); D.ci = 0; D.cnt = [0, 0, 0]; D.used = 0; }
      while (D.ci < D.n && D.et[D.ci] <= t) {
        const i = D.ci, s = D.es[i], k = D.ek[i];
        if (k === 2) { if (D.last[s] >= 0) D.used--; D.last[s] = -1; }
        else { if (D.last[s] < 0) D.used++; D.last[s] = D.et[i]; }
        D.cnt[k]++;
        D.ci++;
      }
      D.t = t;
    }
    /** Event index range [lo, hi) written in the current display-frame window (t_prev, t]. */
    function windowRange() {
      const lo = fi === 0 ? 0 : upper(D.et, D.ft[fi - 1]);
      return [lo, upper(D.et, D.ft[fi])];
    }
    function incAt(slot, t) {
      const list = (S.slots && S.slots[String(slot)]) || [];
      let cur = null;
      list.forEach(function (inc) { if (inc.t_add <= t) cur = inc; });
      return { cur: cur, list: list };
    }
    /** Index of the last add/update event of (slot, inc) at or before t, or -1. */
    function lastWriteEvent(s, inc, t) {
      const list = bySlot().get(s) || [];
      for (let j = list.length - 1; j >= 0; j--) {
        const i = list[j];
        if (D.et[i] <= t && D.ei[i] === inc && D.ek[i] !== 2) return i;
      }
      return -1;
    }

    function streamMeta(sid) { return index.streams.find(function (s) { return s.sid === sid; }) || {}; }
    function showNote(sid) {
      const meta = streamMeta(sid);
      streamNote.textContent = (meta.note || '') + ' ' + fmtN(meta.n_frames_display || 0) + ' frames at 2 fps.';
    }
    function streamPath(sid) { return 'streams/' + encodeURIComponent(sid) + '/stream.json'; }
    function report(e) { console.error('RETAIN demo:', e); }
    /** Load and show a stream. Resolves true when shown, false when superseded or failed (the old stream stays).
        Rejects only when the very first stream fails, so the caller can replace the widget with an error. */
    async function loadStream(sid) {
      const my = ++token, prev = S;
      stop();
      streamSel.value = sid;
      showNote(sid);
      frameCap.textContent = 'Loading…';
      let data;
      try { data = await RD.getJSON(streamPath(sid)); } catch (e) {
        if (my !== token) return false;
        report(e);
        if (!prev) throw e;
        streamSel.value = prev.sid;
        render();
        streamNote.textContent = 'This video could not be loaded (' + e.message + '). Still showing ' +
          (streamMeta(prev.sid).label || prev.sid) + '.';
        return false;
      }
      if (my !== token) return false;
      if (prev && prev.sid !== sid) { RD.dropImages(base); RD.dropJSON(streamPath(prev.sid)); }
      S = data; D = derive(S); base = RD.ROOT + 'streams/' + encodeURIComponent(sid) + '/';
      pinned = -1; hover = -1; cursor = -1; lastInfoKey = ''; peekState = null;
      range.max = String(S.frames.length - 1);
      const g = sheetGeom();
      img.width = g.w; img.height = g.h;
      grid.style.aspectRatio = COLS + ' / ' + D.rows;
      legend.querySelector('.mx-age').textContent = fmtT(D.ageMax) + '+ ago';
      views.forEach(function (v) { if (v.reset) v.reset(api.ctx()); });
      drawSparkBase();
      seek(0);
      return true;
    }

    /* --- frames: sheet geometry and letterbox --- */
    function sheetGeom() {
      const fs = S.frame_sheet || {};
      return { cols: fs.cols || 1, rows: fs.rows || 1, w: fs.w || 384, h: fs.h || 216 };
    }
    function sheetSize() { const g = sheetGeom(); return S.frame_sheet ? g.cols * g.rows : 1; }
    function frameSrc(f) { const src = base + (f.sheet || f.img); RD.loadImg(src); return src; }
    /** Map a box normalised to the original frame into cell coordinates through the letterbox. */
    function mapBox(x0, y0, x1, y1) {
      const g = sheetGeom(), a = S.frame_aspect || g.w / g.h;
      let cw = g.w, ch = g.h;
      if (a > g.w / g.h) ch = g.w / a; else cw = g.h * a;
      const ox = (g.w - cw) / 2 / g.w, oy = (g.h - ch) / 2 / g.h, sx = cw / g.w, sy = ch / g.h;
      return [ox + x0 * sx, oy + y0 * sy, ox + x1 * sx, oy + y1 * sy];
    }
    function boxRect(e, cls) {
      const b = mapBox(e[4], e[5], e[6], e[7]);
      return sv('rect', { x: b[0], y: b[1], width: Math.max(0, b[2] - b[0]), height: Math.max(0, b[3] - b[1]), class: cls });
    }

    /* --- time --- */
    function seek(i) {
      if (!D || !S.frames.length) return;
      fi = clamp(i | 0, 0, S.frames.length - 1);
      applyTo(D.ft[fi]);
      if (peekState && peekState.slot != null) peekSlot(peekState.slot);
      render();
    }
    function stop() { playing = false; clearTimeout(timer); setPlayIcon(); info.setAttribute('aria-live', 'polite'); }
    function play() {
      if (!D) return;
      if (fi >= S.frames.length - 1) seek(0);
      playing = true; setPlayIcon();
      info.setAttribute('aria-live', 'off');
      const speed = +speedSel.value || 1, every = Math.max(100, 500 / speed);
      const step = Math.max(1, Math.round(speed * every / 500));
      (function tick() {
        if (!playing) return;
        if (fi >= S.frames.length - 1) { stop(); return; }
        seek(fi + step);
        const next = S.frames[Math.min(fi + step, S.frames.length - 1)];
        if (next) frameSrc(next);                                   // warm the cache
        const nextSheet = S.frames[Math.min(fi + sheetSize(), S.frames.length - 1)];
        if (nextSheet) frameSrc(nextSheet);
        timer = setTimeout(tick, every);
      })();
    }
    function toggle() { if (playing) stop(); else play(); }

    /* --- preview of an earlier frame (hovering a mosaic crop or a log line) --- */
    function peekAt(t, ev, label, slot) {
      const pfi = clamp(upper(D.ft, t) - 1, 0, S.frames.length - 1);
      peekState = { fi: pfi, ev: ev, label: label, slot: slot };
      renderFrame();
    }
    function peekSlot(s) {
      const cur = incAt(s, D.ft[fi]).cur, i = cur ? lastWriteEvent(s, cur.inc, D.ft[fi]) : -1;
      if (i < 0) { unpeek(); return; }
      peekAt(D.et[i], i, 'Preview: slot ' + s + ' last written at ' + fmtT(D.et[i]) + '.', s);
    }
    function unpeek() { if (peekState) { peekState = null; renderFrame(); } }

    /* --- rendering --- */
    function renderFrame() {
      const showFi = peekState ? peekState.fi : fi, t = D.ft[showFi];
      img.setAttribute('aria-label', 'Video frame at ' + fmtT(t));
      if (img.parentNode) img.parentNode.classList.toggle('peek', !!peekState);
      boxes.replaceChildren();
      if (peekState) {
        const e = peekState.ev != null ? S.events[peekState.ev] : null;
        if (e && e[4] != null) boxes.append(boxRect(e, 'peek'));
        frameCap.textContent = peekState.label;
      } else frameCap.textContent = writeBoxes();
      paintFrame(showFi);                                  // last, so an image error can replace the caption
    }
    /** Boxes of the objects written in the current frame window; returns the caption. */
    function writeBoxes() {
      const w = windowRange();
      let nAdd = 0, nUpd = 0;
      for (let i = w[0]; i < w[1]; i++) {
        const k = D.ek[i], s = D.es[i];
        if (k === 2) continue;
        if (k === 0) nAdd++; else nUpd++;
        const e = S.events[i];
        if (e[4] != null) boxes.append(boxRect(e, KIND_NAME[k] + (s === pinned ? ' pin' : '')));
      }
      return 'Written at ' + fmtT(D.ft[fi]) + ': ' + nAdd + ' new, ' + nUpd + ' refreshed.';
    }
    function paintFrame(showFi) {
      const f = S.frames[showFi], fs = sheetGeom(), want = S;
      RD.drawCell(img, frameSrc(f), f.sheet ? f.cell : null, fs.cols, fs.w, fs.h, function () {
        return S === want && (peekState ? peekState.fi : fi) === showFi;
      }, function () { frameCap.textContent = 'This frame could not be loaded.'; });
    }
    function render() {
      const t = D.ft[fi];
      range.value = String(fi);
      range.setAttribute('aria-valuetext', fmtT(t) + ' of ' + fmtT(S.duration_s));
      timeOut.textContent = fmtT(t) + ' / ' + fmtT(S.duration_s);
      const w = windowRange();
      flash = new Map();
      for (let i = w[0]; i < w[1]; i++) flash.set(D.es[i], D.ek[i]);
      renderFrame();
      stat.used.textContent = fmtN(D.used) + ' / ' + fmtN(D.K);
      stat.adds.textContent = fmtN(D.cnt[0]);
      stat.updates.textContent = fmtN(D.cnt[1]);
      stat.evictions.textContent = fmtN(D.cnt[2]);
      if (tab === 'map') drawGrid();
      drawSpark();
      renderInfo();
      renderViews('frame');
    }
    function renderViews(why) {
      if (!D) return;
      const c = api.ctx();
      views.forEach(function (v) { if (v.render) v.render(c, why); });
    }
    function drawGrid() {
      if (tab !== 'map') return;
      const dpr = RD.sizeCanvas(grid), c = RD.palette(), ctx = grid.getContext('2d');
      const cw = grid.width / COLS, ch = grid.height / D.rows, gap = cw > 4 * dpr ? dpr : 0, t = D.ft[fi];
      const lmax = Math.log1p(D.ageMax);
      ctx.fillStyle = c.surface;
      ctx.fillRect(0, 0, grid.width, grid.height);
      for (let s = 0; s < D.K; s++) {
        const k = flash.get(s), last = D.last[s];
        let col;
        if (k === 0) col = c.add; else if (k === 1) col = c.update; else if (k === 2) col = c.evict;
        else if (last < 0) col = c.empty;
        else col = c.ramp[Math.round(31 * Math.min(1, Math.log1p(t - last) / lmax))];
        ctx.fillStyle = col;
        ctx.fillRect((s % COLS) * cw + gap / 2, Math.floor(s / COLS) * ch + gap / 2, cw - gap, ch - gap);
      }
      const mark = function (s, color, wpx) {
        if (s < 0) return;
        ctx.strokeStyle = color; ctx.lineWidth = wpx * dpr;
        ctx.strokeRect((s % COLS) * cw - dpr, Math.floor(s / COLS) * ch - dpr, cw + 2 * dpr, ch + 2 * dpr);
      };
      mark(pinned, c.fg, 2);
      if (hover >= 0 && hover !== pinned) mark(hover, c.fg, 1);
      if (gridFocused && cursor >= 0) mark(cursor, c.accent, 2);
    }
    function sparkX(t, w) { return (t / Math.max(1e-9, S.duration_s || D.ft[D.ft.length - 1] || 1)) * w; }
    function drawSparkBase() {
      const dpr = RD.sizeCanvas(spark), c = RD.palette(), w = spark.width, h = spark.height;
      const off = sparkBase || RD.doc.createElement('canvas');
      off.width = w; off.height = h;
      const ctx = off.getContext('2d'), top = 12 * dpr, y = function (v) { return h - 2 * dpr - (v / D.K) * (h - top - 4 * dpr); };
      ctx.clearRect(0, 0, w, h);
      ctx.beginPath(); ctx.moveTo(0, y(0));
      for (let i = 0; i < D.ot.length; i++) ctx.lineTo(sparkX(D.ot[i], w), y(D.on[i]));
      ctx.lineTo(sparkX(D.ot[D.ot.length - 1] || 0, w), y(0)); ctx.closePath();
      ctx.fillStyle = c.memory; ctx.fill();
      ctx.strokeStyle = c.ramp[0]; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
      ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.strokeStyle = c.muted; ctx.lineWidth = dpr;
      ctx.beginPath(); ctx.moveTo(0, y(D.K)); ctx.lineTo(w, y(D.K)); ctx.stroke();
      const full = S.stats && S.stats.first_full_t;
      if (full != null) {
        const x = sparkX(full, w);
        ctx.strokeStyle = c.evict; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      }
      ctx.setLineDash([]);
      if (pinned >= 0) {
        (bySlot().get(pinned) || []).forEach(function (i) {
          const k = D.ek[i];
          ctx.fillStyle = k === 0 ? c.add : k === 1 ? c.update : c.evict;
          ctx.fillRect(sparkX(D.et[i], w) - dpr, 0, 2 * dpr, (k === 1 ? 6 : 10) * dpr);
        });
      }
      sparkBase = off;
      const maxUsed = D.on.reduce(function (a, b) { return Math.max(a, b); }, 0);
      sparkCap.replaceChildren.apply(sparkCap, [
        el('span', { text: 'Slots in use over time (dashed line: K = ' + fmtN(D.K) + ')' }),
        el('span', { text: full != null ? 'Memory first full at ' + fmtT(full) + ' (red line)'
          : 'Never full: at most ' + fmtN(maxUsed) + ' slots used' }),
        pinned >= 0 ? el('span', { text: 'Ticks: writes to slot ' + pinned }) : null].filter(Boolean));
    }
    function drawSpark() {
      if (!sparkBase) return;
      const ctx = spark.getContext('2d'), dpr = window.devicePixelRatio || 1, x = sparkX(D.ft[fi], spark.width);
      ctx.clearRect(0, 0, spark.width, spark.height);
      ctx.drawImage(sparkBase, 0, 0);
      ctx.fillStyle = RD.palette().accent;
      ctx.fillRect(x - dpr, 0, 2 * dpr, spark.height);
    }

    /* --- slot details --- */
    function subject() {
      if (hover >= 0) return hover;
      if (gridFocused && cursor >= 0) return cursor;
      return pinned;
    }
    function renderInfo() {
      const s = subject(), t = D.ft[fi];
      const key = s + '|' + fi + '|' + pinned;
      if (key === lastInfoKey) return;
      lastInfoKey = key;
      if (s < 0) {
        info.className = 'mx-info empty';
        info.textContent = 'Hover over a slot or a stored crop, or focus the grid and use the arrow keys, to see what it holds. Click or press Enter to pin it.';
        return;
      }
      const r = incAt(s, t), cur = r.cur;
      const live = cur && (cur.t_evict == null || cur.t_evict > t);
      let soFar = 0;
      if (cur) (bySlot().get(s) || []).forEach(function (i) {
        if (D.ei[i] === cur.inc && D.ek[i] !== 2 && D.et[i] <= t) soFar++;
      });
      const head = el('div', {}, [el('b', { text: 'Slot ' + s }),
        ' (row ' + (Math.floor(s / COLS) + 1) + ', column ' + (s % COLS + 1) + ')',
        s === pinned ? el('span', { class: 'qw-badge', text: 'pinned' }) : null]);
      let state;
      if (!cur) state = r.list.length ? 'Empty; first used at ' + fmtT(r.list[0].t_add) + '.' : 'Never used in this video.';
      else if (live) state = 'Holds an object last written ' + fmtT(t - lastWriteBefore(s, cur.inc, t)) + ' ago.';
      else state = 'Empty since its object was evicted at ' + fmtT(cur.t_evict) + '.';
      const kids = [head, el('div', { text: state })];
      if (cur) {
        kids.push(el('dl', {}, [
          el('dt', { text: 'Object' }), el('dd', { text: (cur.inc + 1) + ' of ' + r.list.length + ' held by this slot' }),
          el('dt', { text: 'Added at' }), el('dd', { text: fmtT(cur.t_add) }),
          el('dt', { text: 'Writes' }), el('dd', { text: soFar + ' so far, ' + cur.n_writes + ' in total' }),
          el('dt', { text: 'Last write' }), el('dd', { text: fmtT(cur.t_last) + (cur.t_last > t ? ' (later)' : '') }),
          el('dt', { text: 'Evicted at' }), el('dd', { text: cur.t_evict == null ? 'never' : fmtT(cur.t_evict) })]));
      }
      info.className = 'mx-info';
      let crop = el('div', { class: 'crop', 'aria-hidden': 'true' });
      if (cur && cur.crop) {
        const size = (S.crop_atlas || {}).size || 64;
        crop = el('canvas', { class: 'crop', width: size, height: size, role: 'img', 'aria-label': 'Stored crop of the object in slot ' + s });
        RD.drawCrop(crop, base, S.crop_atlas, cur.crop);
      }
      info.replaceChildren(crop, el('div', {}, kids));
    }
    function lastWriteBefore(s, inc, t) {
      const i = lastWriteEvent(s, inc, t);
      return i < 0 ? t : D.et[i];
    }
    function pin(s) {
      pinned = s;
      lastInfoKey = '';
      drawSparkBase();
      render();
    }

    /* --- input --- */
    function cellAt(ev) {
      const r = grid.getBoundingClientRect();
      const col = Math.floor((ev.clientX - r.left) / r.width * COLS), row = Math.floor((ev.clientY - r.top) / r.height * D.rows);
      const s = row * COLS + col;
      return col >= 0 && col < COLS && row >= 0 && s < D.K ? s : -1;
    }
    function refreshSubject() { drawGrid(); renderInfo(); renderViews('subject'); }
    function wireGrid() {
      grid.addEventListener('mousemove', function (ev) {
        if (!D) return;
        const s = cellAt(ev);
        if (s !== hover) { hover = s; refreshSubject(); }
      });
      grid.addEventListener('mouseleave', function () { if (D) { hover = -1; refreshSubject(); } });
      grid.addEventListener('click', function (ev) {
        if (!D) return;
        const s = cellAt(ev);
        if (s >= 0) { cursor = s; pin(s === pinned ? -1 : s); }
      });
      grid.addEventListener('focus', function () {
        gridFocused = true;
        if (cursor < 0) cursor = pinned >= 0 ? pinned : 0;
        if (D) refreshSubject();
      });
      grid.addEventListener('blur', function () { gridFocused = false; if (D) refreshSubject(); });
      grid.addEventListener('keydown', function (ev) {
        if (!D) return;
        const moves = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -COLS, ArrowDown: COLS, PageUp: -8 * COLS, PageDown: 8 * COLS };
        if (ev.key in moves) cursor = clamp(cursor + moves[ev.key], 0, D.K - 1);
        else if (ev.key === 'Home') cursor = cursor - (cursor % COLS);
        else if (ev.key === 'End') cursor = Math.min(D.K - 1, cursor - (cursor % COLS) + COLS - 1);
        else if (ev.key === 'Enter' || ev.key === ' ') { pin(cursor === pinned ? -1 : cursor); ev.preventDefault(); return; }
        else if (ev.key === 'Escape') { pin(-1); return; }
        else return;
        ev.preventDefault();
        hover = -1;
        refreshSubject();
      });
    }
    function wireSpark() {
      let dragging = false;
      const at = function (ev) {
        const r = spark.getBoundingClientRect(), t = clamp((ev.clientX - r.left) / r.width, 0, 1) * (S.duration_s || 0);
        stop();
        seek(upper(D.ft, t) - 1);
      };
      spark.addEventListener('pointerdown', function (ev) { if (D) { dragging = true; spark.setPointerCapture(ev.pointerId); at(ev); } });
      spark.addEventListener('pointermove', function (ev) { if (dragging) at(ev); });
      spark.addEventListener('pointerup', function () { dragging = false; });
    }

    /* --- public --- */
    let started = null, wantSid = null;
    function start() {
      if (!started) {
        started = RD.getJSON('index.json').then(function (ix) {
          index = ix;
          if (!ix.streams || !ix.streams.length) throw new Error('no streams in index.json');
          build();
          const want = wantSid && ix.streams.some(function (s) { return s.sid === wantSid; }) ? wantSid : ix.streams[0].sid;
          return loadStream(want);
        }).catch(function (e) { started = null; RD.fail(box, e); throw e; });
      }
      return started;
    }
    async function jump(sid, t, slot) {
      try {
        await start();
        if ((!S || S.sid !== sid) && !(await loadStream(sid))) return false;
      } catch (e) { report(e); return false; }
      if (!S || S.sid !== sid) return false;          // another stream was chosen while loading
      stop();
      fi = clamp(upper(D.ft, t) - 1, 0, S.frames.length - 1);
      applyTo(D.ft[fi]);
      cursor = slot != null ? slot : -1;
      pin(slot != null ? slot : -1);
      RD.setHash('s', sid);
      RD.scrollTo(box.closest('section') || box);
      grid.focus({ preventScroll: true });
      return true;
    }
    /** Deep link: open a stream by its hash token. Returns false when no stream has that token. */
    async function openToken(tok) {
      const ix = await RD.getJSON('index.json');
      const s = RD.findByToken(ix.streams, 'sid', tok);
      if (!s) return false;
      wantSid = s.sid;
      await start();
      if ((!S || S.sid !== s.sid) && !(await loadStream(s.sid))) return false;
      return S && S.sid === s.sid;
    }
    return { start: function () { start().catch(function () {}); }, jump: jump, openToken: openToken };
  }

  RD.MemoryExplorer = MemoryExplorer;
})();
