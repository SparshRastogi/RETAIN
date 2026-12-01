/* RETAIN project page: "What if K were smaller?" panel. Reads the optional static/demo/ksweep.json
   (contract v3 item 2). If the file is missing or empty, the whole section is hidden. */
(function () {
  'use strict';
  const RD = window.RetainDemo;
  const el = RD.el, sv = RD.sv, fmtT = RD.fmtT, fmtN = RD.fmtN, clamp = RD.clamp;
  const Y_MIN = 64;                  // lower end of the log-scale occupancy axis
  const LABEL_GAP = 13;              // min px between K labels at the right edge

  function KSweep(box, section) {
    let X = null, index = null, sid = null, selK = null, lastW = 0;
    const streamSel = el('select', { class: 'd-select', id: 'ks-stream' });
    const kChips = el('div', { class: 'mx-chips', role: 'group', 'aria-label': 'Memory size to highlight' });
    const chart = el('div', { class: 'st-chart ks-chart' });
    const chartCap = el('p', { class: 'd-note' });
    const bars = el('div', { class: 'ks-bars' });
    const matrix = el('div', { class: 'ks-matrix-wrap' });

    function Ks() { return (X.Ks || []).map(Number).filter(function (k) { return k > 0; }).sort(function (a, b) { return a - b; }); }
    function headK() { return +X.headline_K || 2048; }
    function runs() { return (X.streams && X.streams[sid]) || {}; }
    function label(list, key, id) {
      const m = (list || []).find(function (x) { return x[key] === id; });
      return m ? m.label : id;
    }

    function build() {
      box.removeAttribute('aria-busy');
      const sids = Object.keys(X.streams || {});
      sids.forEach(function (s) { streamSel.append(el('option', { value: s, text: label(index && index.streams, 'sid', s) })); });
      Ks().forEach(function (k) {
        const b = el('button', { type: 'button', class: 'd-chip', 'aria-pressed': 'false', 'data-k': k,
          text: 'K = ' + fmtN(k) + (k === headK() ? ' (paper)' : '') });
        b.addEventListener('click', function () { selK = k; render(); });
        kChips.append(b);
      });
      const hasQ = X.queries && Object.keys(X.queries).length;
      box.replaceChildren(
        el('div', { class: 'd-row' }, [el('label', { for: 'ks-stream', text: 'Video' }), streamSel]),
        el('div', { class: 'd-row ks-krow' }, [el('span', { class: 'd-label', text: 'Highlight' }), kChips]),
        el('h4', { class: 'ks-h', text: 'Slots in use over time' }), chart, chartCap,
        el('h4', { class: 'ks-h', text: 'Evictions over the whole video' }), bars,
        hasQ ? el('h4', { class: 'ks-h', text: 'Is the queried object still in memory?' }) : null, hasQ ? matrix : null,
        el('p', { class: 'd-note' }, ['Accuracy at each memory size is in the ',
          el('a', { href: '#ksweep-fig', text: 'memory size figure' }), ' under Results.']));
      streamSel.addEventListener('change', function () { sid = streamSel.value; render(); });
      new ResizeObserver(function () {
        const w = Math.round(chart.getBoundingClientRect().width);
        if (w !== lastW) { lastW = w; drawChart(); }
      }).observe(chart);
      RD.onTheme(drawChart);
      sid = sids[0];
      selK = headK();
      render();
    }
    function render() {
      streamSel.value = sid;
      kChips.querySelectorAll('button').forEach(function (b) { b.setAttribute('aria-pressed', String(+b.dataset.k === selK)); });
      drawChart();
      drawBars();
      drawMatrix();
    }

    /* --- occupancy curves, one per K, on a log-scale slot axis --- */
    function drawChart() {
      if (!X || !sid) return;
      const R = runs(), ks = Ks().filter(function (k) { return R[k] && (R[k].occupancy || []).length; });
      const W = Math.max(280, Math.round(chart.getBoundingClientRect().width || 640)), narrow = W < 520;
      const H = narrow ? 220 : 260, m = { l: 50, r: narrow ? 70 : 84, t: 10, b: 28 };
      const pw = W - m.l - m.r, ph = H - m.t - m.b;
      let T = 1;
      ks.forEach(function (k) { const o = R[k].occupancy; T = Math.max(T, o[o.length - 1][0]); });
      const meta = index && (index.streams || []).find(function (s) { return s.sid === sid; });
      if (meta && meta.duration_s) T = Math.max(T, meta.duration_s);
      const Y1 = Math.max(Y_MIN * 2, ks.length ? ks[ks.length - 1] * 1.25 : 4096);
      const x = function (t) { return m.l + pw * clamp(t / T, 0, 1); };
      const y = function (v) { return m.t + ph * (1 - Math.log(clamp(v, Y_MIN, Y1) / Y_MIN) / Math.log(Y1 / Y_MIN)); };
      const svg = sv('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img',
        'aria-label': 'Slots in use over time for each memory size. ' + ks.map(function (k) {
          const f = R[k].first_full_t;
          return 'K ' + k + (f != null ? ' full at ' + fmtT(f) : ' never full');
        }).join('; ') });
      ks.forEach(function (k) {
        svg.append(sv('line', { class: 'grid', x1: m.l, x2: m.l + pw, y1: y(k), y2: y(k) }),
          sv('text', { x: m.l - 6, y: y(k) + 4, 'text-anchor': 'end' }, [fmtN(k)]));
      });
      const nt = narrow ? 3 : 5;
      for (let i = 0; i <= nt; i++) {
        const t = T * i / nt;
        svg.append(sv('text', { x: x(t), y: H - 8, 'text-anchor': i === 0 ? 'start' : i === nt ? 'end' : 'middle' }, [fmtT(t)]));
      }
      const ly = labelYs(ks.map(function (k) { const o = R[k].occupancy; return y(o[o.length - 1][1]); }), m.t, m.t + ph);
      ks.map(function (k, j) { return [k, j]; }).sort(function (a, b) { return (a[0] === selK) - (b[0] === selK); }).forEach(function (p) {
        const k = p[0], o = R[k].occupancy, cls = k === selK ? 'ours' : k === headK() ? 'b2' : 'b1';
        svg.append(sv('polyline', { class: 'line ks-line ' + cls + (k === selK ? ' sel' : ''),
          points: o.map(function (q) { return x(q[0]).toFixed(1) + ',' + y(q[1]).toFixed(1); }).join(' ') }));
        const f = R[k].first_full_t;
        if (f != null) svg.append(sv('circle', { class: cls, cx: x(f), cy: y(k), r: k === selK ? 4.5 : 3 }));
        svg.append(sv('text', { class: 'lbl ' + cls, x: m.l + pw + 6, y: ly[p[1]] + 4 }, ['K = ' + fmtN(k)]));
      });
      chart.replaceChildren(svg);
      const r = R[selK];
      chartCap.textContent = r ? 'With K = ' + fmtN(selK) + ', the memory ' + (r.first_full_t != null
        ? 'is full after ' + fmtT(r.first_full_t) + '; from then on every new object evicts the least recently updated one.'
        : 'never fills in this video, so nothing is evicted.') + ' Dots mark when each size first fills.' : '';
    }

    /** Spread end-of-line label positions so they sit at least LABEL_GAP px apart inside [top, bottom]. */
    function labelYs(ys, top, bottom) {
      const idx = ys.map(function (v, i) { return i; }).sort(function (a, b) { return ys[b] - ys[a]; });
      const out = ys.slice();
      idx.forEach(function (i, n) { if (n) out[i] = Math.min(out[i], out[idx[n - 1]] - LABEL_GAP); });
      const lo = Math.min.apply(null, out.concat([top + 8]));
      if (lo < top + 8) idx.forEach(function (i) { out[i] += top + 8 - lo; });
      return out.map(function (v) { return Math.min(v, bottom); });
    }

    /* --- evictions per K --- */
    function drawBars() {
      const R = runs(), ks = Ks().filter(function (k) { return R[k]; });
      const max = Math.max.apply(null, ks.map(function (k) { return R[k].evictions || 0; }).concat([1]));
      bars.replaceChildren.apply(bars, ks.map(function (k) {
        const r = R[k], cls = k === selK ? ' sel' : '';
        return el('button', { type: 'button', class: 'ks-bar' + cls, 'aria-pressed': String(k === selK),
          onclick: function () { selK = k; render(); } }, [
          el('span', { class: 'd-num ks-k', text: 'K = ' + fmtN(k) }),
          el('span', { class: 'qw-track' }, [el('span', { class: 'qw-fill', style: 'width:' + (100 * (r.evictions || 0) / max).toFixed(1) + '%' })]),
          el('span', { class: 'd-num ks-v', text: fmtN(r.evictions || 0) }),
          el('span', { class: 'ks-sub', text: (r.first_full_t != null ? 'full at ' + fmtT(r.first_full_t) : 'never full') +
            (r.alive_at_end != null ? ' · ' + fmtN(r.alive_at_end) + ' held at the end' : '') })]);
      }));
    }

    /* --- per-query matrix: slots written during the object's last sighting that survive until the query --- */
    function drawMatrix() {
      const Q = X.queries || {}, qids = Object.keys(Q), ks = Ks();
      if (!qids.length) return;
      const order = ((index && index.queries) || []).map(function (q) { return q.qid; }).filter(function (q) { return Q[q]; });
      qids.forEach(function (q) { if (order.indexOf(q) < 0) order.push(q); });
      const head = el('tr', {}, [el('th', { scope: 'col', text: 'Query' })].concat(ks.map(function (k) {
        return el('th', { scope: 'col', class: k === selK ? 'sel' : null, text: fmtN(k) });
      })));
      const rows = order.map(function (qid) {
        const meta = ((index && index.queries) || []).find(function (q) { return q.qid === qid; });
        return el('tr', {}, [el('th', { scope: 'row' }, [el('a', { href: '#q-' + RD.token(qid), text: meta ? meta.label : qid })])]
          .concat(ks.map(function (k) { return cell(Q[qid][k], k); })));
      });
      matrix.replaceChildren(
        el('div', { class: 'table-scroll' }, [el('table', { class: 'ks-matrix' }, [el('thead', {}, [head]), el('tbody', {}, rows)])]),
        el('p', { class: 'd-note' }, ['Each cell: slots still in memory when the query arrives / slots written while the object was last visible. ',
          el('span', { class: 'ks-key alive', text: 'kept' }), ' ', el('span', { class: 'ks-key lost', text: 'forgotten' }),
          ' ✓ marks queries whose top cosine match is correct. Click a query to step through it.']));
    }
    function cell(c, k) {
      const sel = k === selK ? ' sel' : '';
      if (!c || c.gt_slots_written == null) return el('td', { class: 'na' + sel, text: '–' });
      const w = c.gt_slots_written, a = c.gt_slots_alive_at_query || 0;
      const cls = w === 0 ? 'na' : a > 0 ? 'alive' : 'lost';
      return el('td', { class: cls + sel, title: a + ' of ' + w + ' slots kept with K = ' + k +
        (c.top1_cos_correct == null ? '' : c.top1_cos_correct ? '; top cosine match correct' : '; top cosine match wrong') },
        [a + '/' + w, c.top1_cos_correct ? el('span', { class: 'ks-top1', 'aria-label': 'top cosine match correct', text: ' ✓' }) : null]);
    }

    /* The section ships hidden (page.html) and is revealed only once ksweep.json has loaded, so it never
       appears and then vanishes. A missing file (404) keeps it hidden; any other error is shown and logged. */
    function reveal() { (section || box).hidden = false; }
    function start() {
      Promise.all([RD.getJSON('ksweep.json'), RD.getJSON('index.json').catch(function () { return null; })]).then(function (r) {
        X = r[0]; index = r[1];
        if (!X || !Object.keys(X.streams || {}).length || !Ks().length) return;     // empty file: stay hidden
        reveal();
        build();
      }).catch(function (e) {
        if (e && e.status === 404) return;
        console.error('RETAIN demo: ksweep.json', e);
        reveal();
        RD.fail(box, e);
      });
    }
    return { start: start };
  }

  RD.KSweep = KSweep;
})();
