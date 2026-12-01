/* RETAIN project page: storage against video length (moved unchanged from demo.js). */
(function () {
  'use strict';
  const RD = window.RetainDemo;
  const el = RD.el, sv = RD.sv, fmtN = RD.fmtN, clamp = RD.clamp;

  function StorageChart(box) {
    // Linear through the paper's 5 min and 1 h points (Table: storage); RETAIN is constant.
    const line = function (p5, p60) { const b = (p60 - p5) / 55; return function (m) { return Math.max(0.001, p5 + b * (m - 5)); }; };
    const methods = [
      { name: 'RELOCATE', f: line(31.8, 382), cls: 'b2' },
      { name: 'VQLoC', f: line(0.62, 7.5), cls: 'b1' },
      { name: 'PRVQL', f: line(0.62, 7.5), cls: 'b1', dash: '6 5' },
      { name: 'RETAIN', f: function () { return 0.37; }, cls: 'ours' }];
    const X0 = 1, X1 = 600, Y0 = 0.05, Y1 = 5000;
    const chart = el('div', { class: 'st-chart' });
    const slider = el('input', { type: 'range', min: 0, max: 1000, step: 1, id: 'st-len', 'aria-label': 'Video length' });
    const lenOut = el('output', { for: 'st-len', class: 'd-num' });
    const readout = el('div', { class: 'st-readout' });
    const toV = function (m) { return Math.round(1000 * Math.log(m / X0) / Math.log(X1 / X0)); };
    const toM = function (v) { return X0 * Math.pow(X1 / X0, v / 1000); };
    slider.value = String(toV(60));
    const fmtLen = function (m) {
      if (m < 60) return Math.round(m) + ' min';
      const h = Math.floor(m / 60), r = Math.round(m - 60 * h);
      return r === 60 ? h + 1 + ' h' : h + ' h' + (r ? ' ' + r + ' min' : '');
    };
    const fmtGB = function (g) {
      return (g < 1 ? g.toFixed(2) : g < 10 ? g.toFixed(1) : fmtN(Math.round(g))) + ' GB';
    };
    box.removeAttribute('aria-busy');
    box.replaceChildren(chart,
      el('div', { class: 'st-controls' }, [el('label', { for: 'st-len', class: 'd-label', text: 'Video length' }), slider, lenOut]),
      readout);

    function draw() {
      const W = Math.max(280, Math.round(chart.getBoundingClientRect().width || 640)), narrow = W < 520;
      const H = narrow ? 240 : 300, m = { l: narrow ? 50 : 58, r: narrow ? 94 : 104, t: 12, b: 30 };
      const pw = W - m.l - m.r, ph = H - m.t - m.b;
      const x = function (v) { return m.l + pw * Math.log(v / X0) / Math.log(X1 / X0); };
      const y = function (v) { return m.t + ph * (1 - Math.log(clamp(v, Y0, Y1) / Y0) / Math.log(Y1 / Y0)); };
      const len = toM(+slider.value);
      const svg = sv('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img',
        'aria-label': 'Storage against video length on log axes. Offline methods grow linearly with length; RETAIN stays at 0.37 GB.' });
      [0.1, 1, 10, 100, 1000].forEach(function (g) {
        svg.append(sv('line', { class: 'grid', x1: m.l, x2: m.l + pw, y1: y(g), y2: y(g) }),
          sv('text', { x: m.l - 6, y: y(g) + 4, 'text-anchor': 'end' }, [g >= 1000 ? '1 TB' : g + ' GB']));
      });
      (narrow ? [1, 5, 60, 600] : [1, 5, 15, 60, 180, 600]).forEach(function (v) {
        svg.append(sv('line', { class: 'grid', x1: x(v), x2: x(v), y1: m.t, y2: m.t + ph }),
          sv('text', { x: x(v), y: H - 10, 'text-anchor': 'middle' }, [v < 60 ? v + ' min' : v / 60 + ' h']));
      });
      methods.forEach(function (me) {
        const pts = [];
        for (let i = 0; i <= 80; i++) { const v = X0 * Math.pow(X1 / X0, i / 80); pts.push(x(v).toFixed(1) + ',' + y(me.f(v)).toFixed(1)); }
        svg.append(sv('polyline', { class: 'line ' + me.cls, points: pts.join(' '), 'stroke-dasharray': me.dash }));
      });
      const labels = [['RELOCATE', 'b2'], ['VQLoC, PRVQL', 'b1'], ['RETAIN', 'ours']];
      labels.forEach(function (l) {
        svg.append(sv('text', { class: 'lbl ' + l[1], x: m.l + pw + 8, y: y(methods.find(function (q) {
          return q.cls === l[1];
        }).f(X1)) + 4 }, [l[0]]));
      });
      svg.append(sv('line', { class: 'cursor', x1: x(len), x2: x(len), y1: m.t, y2: m.t + ph }));
      methods.forEach(function (me) {
        if (me.name !== 'PRVQL') svg.append(sv('circle', { class: me.cls, cx: x(len), cy: y(me.f(len)), r: 4.5 }));
      });
      svg.addEventListener('pointermove', function (ev) {
        if (ev.pointerType === 'mouse' && ev.buttons === 0) return;
        const r = svg.getBoundingClientRect(), v = X0 * Math.pow(X1 / X0, clamp((ev.clientX - r.left - m.l) / pw, 0, 1));
        slider.value = String(toV(v));
        update();
      });
      chart.replaceChildren(svg);
      lenOut.textContent = fmtLen(len);
      readout.replaceChildren.apply(readout, methods.map(function (me) {
        const g = me.f(len), ratio = g / 0.37;
        return el('div', { class: 'd-stat' }, [el('b', { class: me.cls === 'ours' ? 'ours-num' : null, text: fmtGB(g) }),
          el('span', { text: me.name + (me.cls === 'ours' ? ', any length' : ', ' + (ratio >= 1 ? (ratio < 10 ? ratio.toFixed(1) : fmtN(Math.round(ratio))) + '× RETAIN' : 'below RETAIN')) })]);
      }));
    }
    function update() { draw(); }
    let lastW = 0;
    slider.addEventListener('input', update);
    new ResizeObserver(function () {
      const w = Math.round(chart.getBoundingClientRect().width);
      if (w !== lastW) { lastW = w; draw(); }
    }).observe(chart);
    RD.onTheme(draw);
    draw();
  }

  RD.StorageChart = StorageChart;
})();
