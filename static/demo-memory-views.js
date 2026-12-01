/* RETAIN project page: extra views for the memory explorer (demo-memory.js).
   Mosaic: crops of the slots that are live at time t, newest write first.
   WriteLog: the last few writes and evictions up to time t.
   Lifetimes: one slot's objects along the timeline, and how long objects stay before eviction.
   Each view gets the explorer api and returns {node | pane+key+label, reset(ctx), render(ctx, why)}. */
(function () {
  'use strict';
  const RD = window.RetainDemo;
  const el = RD.el, sv = RD.sv, fmtT = RD.fmtT, fmtN = RD.fmtN, fmtDur = RD.fmtDur, clamp = RD.clamp;
  const HIST_EDGES = [0, 5, 15, 30, 60, 120, 300, 600, 1200];     // same bins as ksweep.json lifetime_hist
  const HIST_LABELS = ['<5 s', '5–15 s', '15–30 s', '30 s–1 min', '1–2 min', '2–5 min', '5–10 min', '10–20 min', '20 min+'];
  const HIST_SHORT = ['<5s', '5–15s', '15–30s', '30s–1m', '1–2m', '2–5m', '5–10m', '10–20m', '20m+'];
  const MOSAIC_SIZES = [[60, '60 newest'], [240, '240 newest'], [0, 'all']];
  const MOSAIC_CELL = 44;            // target css px per crop
  const MOSAIC_VIEW = 380;           // css px of the mosaic scroll viewport (matches .mx-mosaic-scroll max-height)
  const LOG_LINES = 8;
  const LOG_SCAN = 60000;            // events scanned back per render, at most

  /** Index of the lifetime bin for a duration in seconds (last bin = overflow). */
  function histBin(d) {
    for (let b = HIST_EDGES.length - 1; b >= 1; b--) if (d >= HIST_EDGES[b]) return b;
    return 0;
  }
  RD.HIST_LABELS = HIST_LABELS;

  /* ------------------------------------------------------------------ mosaic */
  /* Virtualised: the canvas is only as tall as the scroll viewport (sticky inside a full-height sizer),
     and only the rows in view are drawn; scrolling redraws. */
  function Mosaic(api) {
    const canvas = el('canvas', { class: 'mx-mosaic-canvas', tabindex: 0, role: 'application', 'aria-roledescription': 'crop mosaic',
      'aria-label': 'Crops of the objects in memory, newest first. Arrow keys move, Enter pins, Escape unpins.' });
    const count = el('span', { class: 'mx-mosaic-count', 'aria-live': 'off' });
    const sizeSel = el('select', { class: 'd-select', 'aria-label': 'How many crops to show' },
      MOSAIC_SIZES.map(function (p) { return el('option', { value: p[0], text: p[1] }); }));
    const sizer = el('div', { class: 'mx-mosaic-sizer' }, [canvas]);
    const scroller = el('div', { class: 'mx-mosaic-scroll' }, [sizer]);
    const pane = el('div', { class: 'mx-pane mx-mosaic', id: 'mx-pane-mosaic', role: 'tabpanel', hidden: true }, [
      el('div', { class: 'mx-mosaic-head' }, [count, sizeSel]), scroller,
      el('div', { class: 'mx-legend' }, [el('span', { text: 'Outline:' }),
        el('span', {}, [el('span', { class: 'd-swatch', style: 'background:var(--d-add)' }), 'added now']),
        el('span', {}, [el('span', { class: 'd-swatch', style: 'background:var(--d-update)' }), 'refreshed now'])])]);
    let visible = false, order = [], orderKey = '', cols = 1, cell = MOSAIC_CELL, cur = -1, over = -1, ctx0 = null, waiting = false;

    function liveOrder(c) {
      const D = c.D, out = [];
      for (let s = 0; s < D.K; s++) if (D.last[s] >= 0) out.push(s);
      out.sort(function (a, b) { return D.last[b] - D.last[a] || a - b; });
      return out;
    }
    function shownCount() { return Math.min(+sizeSel.value || order.length, order.length); }
    /** Size the sizer to all rows and the canvas to the visible part; returns the scroll viewport height. */
    function layout(n) {
      const w = scroller.clientWidth || 300;
      cols = Math.max(4, Math.floor(w / MOSAIC_CELL));
      cell = w / cols;
      const total = Math.max(cell, Math.ceil(n / cols) * cell), view = Math.min(total, MOSAIC_VIEW);
      sizer.style.height = total + 'px';
      canvas.style.height = view + 'px';
      return view;
    }
    function draw() {
      const c = ctx0;
      if (!visible || !c || !c.D) return;
      const n = shownCount(), view = layout(n), top = scroller.scrollTop || 0;
      const dpr = RD.sizeCanvas(canvas), p = RD.palette(), g = canvas.getContext('2d');
      const ca = c.S.crop_atlas || {}, size = ca.size || 64, acols = ca.cols || 32, px = cell * dpr, gap = Math.max(1, dpr);
      g.fillStyle = p.surface;
      g.fillRect(0, 0, canvas.width, canvas.height);
      const r0 = Math.floor(top / cell), r1 = Math.min(Math.ceil(n / cols), Math.ceil((top + view) / cell));
      let failed = 0;
      for (let k = r0 * cols; k < Math.min(n, r1 * cols); k++) {
        const s = order[k], x = (k % cols) * px, y = (Math.floor(k / cols) * cell - top) * dpr, inc = api.incAt(s, c.t).cur;
        g.fillStyle = p.empty;
        g.fillRect(x + gap, y + gap, px - 2 * gap, px - 2 * gap);
        const ref = inc && inc.crop;
        if (ref && typeof ref === 'object') {
          const e = RD.loadImg(c.base + ref.sheet);
          if (RD.isLoaded(e)) g.drawImage(e.img, (ref.cell % acols) * size, Math.floor(ref.cell / acols) * size, size, size,
            x + gap, y + gap, px - 2 * gap, px - 2 * gap);
          else if (RD.isFailed(e)) failed++;
          else e.ready.then(redrawSoon, redrawSoon);
        }
        outline(g, p, c, s, k, x, y, px, gap, dpr);
      }
      count.textContent = fmtN(order.length) + ' objects in memory at ' + fmtT(c.t) +
        (n < order.length ? '; showing the ' + fmtN(n) + ' written most recently.' : ', newest write first.') +
        (failed ? ' Some crops could not be loaded.' : '');
    }
    function outline(g, p, c, s, k, x, y, px, gap, dpr) {
      const k2 = c.flash.get(s), focus = s === over || k === cur;
      const lw = s === c.pinned ? 3 : focus || k2 != null ? 2 : 0;
      if (!lw) return;
      g.strokeStyle = s === c.pinned || focus ? p.fg : k2 === 0 ? p.add : p.update;
      g.lineWidth = lw * dpr;
      g.strokeRect(x + gap + lw * dpr / 2, y + gap + lw * dpr / 2, px - 2 * gap - lw * dpr, px - 2 * gap - lw * dpr);
    }
    function redrawSoon() {
      if (waiting) return;
      waiting = true;
      requestAnimationFrame(function () { waiting = false; draw(); });
    }
    function slotAt(ev) {
      const r = sizer.getBoundingClientRect(), col = Math.floor((ev.clientX - r.left) / cell), row = Math.floor((ev.clientY - r.top) / cell);
      const k = row * cols + col;
      return col >= 0 && col < cols && row >= 0 && k < shownCount() ? k : -1;
    }
    /** Keep the keyboard cursor's row inside the scroll viewport. */
    function revealCursor() {
      const y = Math.floor(cur / cols) * cell, view = scroller.clientHeight || MOSAIC_VIEW;
      if (y < scroller.scrollTop) scroller.scrollTop = y;
      else if (y + cell > scroller.scrollTop + view) scroller.scrollTop = y + cell - view;
    }
    canvas.addEventListener('mousemove', function (ev) {
      const k = slotAt(ev), s = k >= 0 ? order[k] : -1;
      if (s !== over) { over = s; api.setHover(s, true); }
    });
    canvas.addEventListener('mouseleave', function () { if (over >= 0) { over = -1; api.setHover(-1); } });
    canvas.addEventListener('click', function (ev) {
      const k = slotAt(ev);
      if (k < 0 || !ctx0) return;
      cur = k;
      api.pin(order[k] === ctx0.pinned ? -1 : order[k]);
    });
    canvas.addEventListener('blur', function () { if (cur >= 0) { cur = -1; api.setHover(-1); } });
    canvas.addEventListener('keydown', function (ev) {
      if (!ctx0 || !order.length) return;
      const n = shownCount();
      const moves = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols };
      if (ev.key in moves) cur = clamp((cur < 0 ? 0 : cur + moves[ev.key]), 0, n - 1);
      else if (ev.key === 'Home') cur = 0;
      else if (ev.key === 'End') cur = n - 1;
      else if ((ev.key === 'Enter' || ev.key === ' ') && cur >= 0) { api.pin(order[cur] === ctx0.pinned ? -1 : order[cur]); ev.preventDefault(); return; }
      else if (ev.key === 'Escape') { api.pin(-1); return; }
      else return;
      ev.preventDefault();
      revealCursor();
      api.setHover(order[cur], true);
    });
    scroller.addEventListener('scroll', redrawSoon, { passive: true });
    sizeSel.addEventListener('change', draw);
    new ResizeObserver(function () { if (visible) draw(); }).observe(scroller);
    RD.onTheme(function () { if (visible) draw(); });

    return {
      key: 'mosaic', label: 'What it holds', pane: pane,
      setVisible: function (v) { visible = v; },
      reset: function () { order = []; orderKey = ''; cur = -1; over = -1; scroller.scrollTop = 0; },
      render: function (c) {
        ctx0 = c;
        if (!visible) return;
        const key = c.S.sid + '|' + c.D.ci + '|' + c.fi;      // re-sort only when the memory state moved
        if (key !== orderKey) { orderKey = key; order = liveOrder(c); }
        draw();
      }
    };
  }

  /* ------------------------------------------------------------------ write log */
  function WriteLog(api) {
    const FILTERS = [['all', 'All', null], ['add', 'New', 0], ['update', 'Refreshed', 1], ['evict', 'Evicted', 2]];
    let filter = null, ctx0 = null, lastKey = '';
    const btns = FILTERS.map(function (f) {
      const b = el('button', { type: 'button', class: 'd-chip', 'aria-pressed': String(f[2] === null), text: f[1] });
      b.addEventListener('click', function () {
        filter = f[2];
        btns.forEach(function (x) { x.setAttribute('aria-pressed', String(x === b)); });
        lastKey = '';
        if (ctx0) render(ctx0, 'frame');
      });
      return b;
    });
    const empty = el('p', { class: 'd-note', hidden: true });
    const lines = [];
    const list = el('ol', { class: 'mx-log-list', 'aria-label': 'Most recent memory writes' });
    for (let j = 0; j < LOG_LINES; j++) {
      const thumb = el('canvas', { width: 64, height: 64, class: 'mx-log-crop', 'aria-hidden': 'true' });
      const time = el('span', { class: 'd-num mx-log-t' }), text = el('span', { class: 'mx-log-text' });
      const b = el('button', { type: 'button', class: 'mx-log-line' }, [time, thumb, text]);
      const line = { b: b, thumb: thumb, time: time, text: text, i: -1, cropKey: '' };
      b.addEventListener('click', function () { if (line.i >= 0) { api.stop(); api.pin(ctx0.D.es[line.i]); } });
      b.addEventListener('mouseenter', function () { hoverLine(line); });
      b.addEventListener('focus', function () { hoverLine(line); });
      b.addEventListener('mouseleave', function () { api.setHover(-1); });
      b.addEventListener('blur', function () { api.setHover(-1); });
      lines.push(line);
      list.append(el('li', {}, [b]));
    }
    const node = el('div', { class: 'mx-log' }, [el('h4', { text: 'Write log' }),
      el('div', { class: 'mx-chips', role: 'group', 'aria-label': 'Show events' }, btns), list, empty,
      el('p', { class: 'd-note', text: 'The latest events up to the current time. Click a line to pin its slot.' })]);

    function hoverLine(line) {
      if (line.i < 0 || !ctx0) return;
      const D = ctx0.D, i = line.i;
      api.setHover(D.es[i], false);
      if (D.ek[i] !== 2) api.peekEvent(i, 'Preview: slot ' + D.es[i] + (D.ek[i] === 0 ? ' added' : ' refreshed') + ' at ' + fmtT(D.et[i]) + '.');
    }
    function collect(D) {
      const out = [];
      for (let i = D.ci - 1, seen = 0; i >= 0 && out.length < LOG_LINES && seen < LOG_SCAN; i--, seen++) {
        if (filter == null || D.ek[i] === filter) out.push(i);
      }
      return out;
    }
    function describe(c, i) {
      const D = c.D, s = D.es[i], k = D.ek[i], e = c.S.events[i];
      if (k === 1) return 'Slot ' + s + ' refreshed' + (e[8] != null ? ' (cos ' + (+e[8]).toFixed(2) + ')' : '');
      if (k === 0) return 'Slot ' + s + ' takes a new object';
      const inc = ((c.S.slots[String(s)] || [])[D.ei[i]]) || null;
      if (!inc) return 'Slot ' + s + ' evicted';
      return 'Slot ' + s + ' evicted after ' + fmtDur(inc.t_evict - inc.t_add) + ', idle ' + fmtDur(inc.t_evict - inc.t_last);
    }
    function render(c, why) {
      ctx0 = c;
      const D = c.D;
      if (why === 'frame') {
        const idx = collect(D), key = filter + '|' + idx.join(',');
        if (key !== lastKey) {
          lastKey = key;
          lines.forEach(function (line, j) { fill(c, line, j < idx.length ? idx[j] : -1); });
          empty.hidden = idx.length > 0;
          empty.textContent = filter === 2 ? 'No evictions yet: the memory still has free slots.' : 'Nothing written yet.';
        }
      }
      lines.forEach(function (line) { line.b.classList.toggle('pin', line.i >= 0 && D.es[line.i] === c.pinned); });
    }
    function fill(c, line, i) {
      line.i = i;
      line.b.parentNode.hidden = i < 0;
      if (i < 0) return;
      const D = c.D, k = D.ek[i], inc = ((c.S.slots[String(D.es[i])] || [])[D.ei[i]]) || null;
      line.b.className = 'mx-log-line ' + RD.KIND_NAME[k];
      line.time.textContent = fmtT(D.et[i]);
      line.text.textContent = describe(c, i);
      const ref = inc && inc.crop, ck = ref ? c.base + JSON.stringify(ref) : '';
      if (ck !== line.cropKey) {
        line.cropKey = ck;
        if (ref) RD.drawCrop(line.thumb, c.base, c.S.crop_atlas, ref, function () { return line.cropKey === ck; });
        else line.thumb.getContext('2d').clearRect(0, 0, 64, 64);
      }
    }
    return { node: node, reset: function () { lastKey = ''; }, render: render };
  }

  /* ------------------------------------------------------------------ lifetimes */
  function Lifetimes(api) {
    const life = el('div', { class: 'mx-lifeline' });
    const lifeNote = el('p', { class: 'd-note' });
    const hist = el('div', { class: 'mx-hist', role: 'img' });
    const histNote = el('p', { class: 'd-note' });
    const node = el('div', { class: 'mx-life' }, [el('h4', { text: 'Slot lifetime' }), life, lifeNote,
      el('h4', { text: 'How long objects stay' }), hist, histNote]);
    let H = null, shownSlot = null, cursor = null, dur = 1, binEls = [];

    function computeHist(S) {
      const counts = HIST_LABELS.map(function () { return 0; });
      let alive = 0, n = 0;
      Object.keys(S.slots || {}).forEach(function (k) {
        S.slots[k].forEach(function (inc) {
          if (inc.t_evict == null) { alive++; return; }
          counts[histBin(inc.t_evict - inc.t_add)]++;
          n++;
        });
      });
      return { counts: counts, alive: alive, n: n };
    }
    function drawHist() {
      const max = Math.max.apply(null, H.counts.concat([1]));
      binEls = H.counts.map(function (n, b) {
        const bar = el('div', { class: 'mx-hist-bar', style: 'height:' + (100 * n / max).toFixed(1) + '%' });
        return el('div', { class: 'mx-hist-col', title: HIST_LABELS[b] + ': ' + fmtN(n) }, [
          el('span', { class: 'd-num mx-hist-n', text: n ? fmtN(n) : '' }), el('div', { class: 'mx-hist-track' }, [bar]),
          el('span', { class: 'mx-hist-lbl', 'aria-hidden': 'true', text: HIST_SHORT[b] })]);
      });
      hist.replaceChildren.apply(hist, binEls);
      hist.setAttribute('aria-label', 'Time in memory before eviction: ' + HIST_LABELS.map(function (l, b) {
        return l + ' ' + H.counts[b];
      }).join(', '));
      histNote.textContent = H.n ? 'Time from being added to being evicted, for the ' + fmtN(H.n) +
        ' objects evicted in this video. ' + fmtN(H.alive) + ' objects are still in memory at the end.'
        : 'No object is evicted in this video: the memory never fills.';
    }
    function drawLife(c, s) {
      shownSlot = s;
      if (s < 0) {
        life.replaceChildren();
        lifeNote.textContent = 'Pin or hover a slot to see the objects it held over the video.';
        cursor = null;
        return;
      }
      const incs = (c.S.slots[String(s)] || []), W = 1000, x = function (t) { return clamp(t / dur, 0, 1) * W; };
      const svg = sv('svg', { viewBox: '0 0 ' + W + ' 34', preserveAspectRatio: 'none', role: 'group',
        'aria-label': 'Objects held by slot ' + s });
      svg.append(sv('rect', { x: 0, y: 14, width: W, height: 14, class: 'track' }));
      incs.forEach(function (inc, j) {
        const end = inc.t_evict == null ? dur : inc.t_evict;
        const what = 'Object ' + (j + 1) + ': ' + fmtT(inc.t_add) + '–' + (inc.t_evict == null ? 'end' : fmtT(inc.t_evict)) +
          ', ' + inc.n_writes + ' writes';
        const r = sv('rect', { x: x(inc.t_add), y: 14, width: Math.max(2, x(end) - x(inc.t_add)), height: 14,
          class: 'inc ' + (j % 2 ? 'b' : 'a'), tabindex: 0, role: 'button',
          'aria-label': what + '. Jump to its last write at ' + fmtT(inc.t_last) }, [sv('title', {}, [what])]);
        r.addEventListener('click', function () { api.seekT(inc.t_last); });
        r.addEventListener('keydown', function (ev) {
          if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); api.seekT(inc.t_last); }
        });
        svg.append(r);
        if (inc.t_evict != null) svg.append(sv('rect', { x: x(inc.t_evict) - 1.5, y: 10, width: 3, height: 22, class: 'ev' }));
      });
      (api.bySlot().get(s) || []).forEach(function (i) {
        if (c.D.ek[i] !== 2) svg.append(sv('rect', { x: x(c.D.et[i]) - 1.5, y: 0, width: 3, height: c.D.ek[i] === 0 ? 11 : 7,
          class: c.D.ek[i] === 0 ? 'wa' : 'wu' }));
      });
      cursor = sv('rect', { x: 0, y: 0, width: 3, height: 34, class: 'cur' });
      svg.append(cursor);
      life.replaceChildren(svg, el('div', { class: 'mx-lifeline-axis' }, [el('span', { text: '0:00' }), el('span', { text: fmtT(dur) })]));
      const spans = incs.slice(0, 5).map(function (inc) {
        return fmtT(inc.t_add) + '–' + (inc.t_evict == null ? 'end' : fmtT(inc.t_evict));
      }).join(', ') + (incs.length > 5 ? ', …' : '');
      lifeNote.textContent = incs.length ? 'Slot ' + s + ' held ' + incs.length + (incs.length === 1 ? ' object' : ' objects') +
        ': ' + spans + '. Ticks mark its writes; red marks evictions. Click a bar to jump to that object’s last write.'
        : 'Slot ' + s + ' is never used in this video.';
    }
    function markBin(c, s) {
      binEls.forEach(function (b) { b.classList.remove('hit'); });
      if (s < 0) return;
      const inc = api.incAt(s, c.t).cur;
      if (inc && inc.t_evict != null && inc.t_evict <= c.t) binEls[histBin(inc.t_evict - inc.t_add)].classList.add('hit');
    }
    return {
      node: node,
      reset: function (c) { dur = Math.max(1e-6, c.S.duration_s || 1); H = computeHist(c.S); drawHist(); shownSlot = null; },
      render: function (c) {
        if (!H) return;
        if (c.subject !== shownSlot) drawLife(c, c.subject);
        if (cursor) cursor.setAttribute('x', (clamp(c.t / dur, 0, 1) * 1000 - 1.5).toFixed(1));
        markBin(c, c.subject);
      }
    };
  }

  RD.Mosaic = Mosaic;
  RD.WriteLog = WriteLog;
  RD.Lifetimes = Lifetimes;
})();
