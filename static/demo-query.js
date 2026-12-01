/* RETAIN project page: query walkthrough (retrieve, re-rank, verify, choose, answer).
   Optional per-query fields: "baselines" (contract v3 item 3) and "memory" (slots of the last sighting). */
(function () {
  'use strict';
  const RD = window.RetainDemo;
  const el = RD.el, sv = RD.sv, fmtT = RD.fmtT, fmtN = RD.fmtN, clamp = RD.clamp;
  const getJSON = RD.getJSON, fail = RD.fail, ROOT = RD.ROOT;

  const CASES = [['success', 'Successes'], ['distractor', 'Look-alike distractors'], ['old', 'Objects seen long ago'],
    ['small', 'Small objects'], ['evicted', 'Evicted objects'], ['failure', 'Failures']];
  const STEPS = [
    ['Query', 'The user shows a crop of the object. The video before this moment is gone; only the memory is left.'],
    ['Retrieve', 'The query is compared with every slot by cosine similarity, and the most similar slots are kept as candidates.'],
    ['Re-rank', 'A lightweight learned re-ranker scores the candidates again; the top three go on.'],
    ['Verify', 'Each remaining candidate is checked against the crops stored in its slot.'],
    ['Choose', 'RETAIN picks one candidate and estimates how confident it is.'],
    ['Answer', 'The chosen slot’s track gives when and where the object was last seen; its box is refined.']];

  function QueryWalkthrough(box, explorer) {
    let index = null, Q = null, qbase = '', step = 0, all = false, token = 0;
    const sel = el('select', { class: 'd-select', id: 'qw-query' });
    const note = el('p', { class: 'd-note' });
    const stepList = el('ol', { class: 'qw-steps', 'aria-label': 'Steps' });
    const back = el('button', { type: 'button', class: 'd-btn', text: '← Back' });
    const next = el('button', { type: 'button', class: 'd-btn', text: 'Next →' });
    const allBtn = el('button', { type: 'button', class: 'd-btn', 'aria-pressed': 'false', text: 'All steps' });
    const memBtn = el('button', { type: 'button', class: 'd-btn primary', hidden: true });
    const cards = el('div', { class: 'qw-cards', 'aria-live': 'polite' });

    function build() {
      box.removeAttribute('aria-busy');
      CASES.forEach(function (c) {
        const qs = index.queries.filter(function (q) { return q.case === c[0]; });
        if (qs.length) sel.append(el('optgroup', { label: c[1] }, qs.map(function (q) { return el('option', { value: q.qid, text: q.label }); })));
      });
      const other = index.queries.filter(function (q) { return !CASES.some(function (c) { return c[0] === q.case; }); });
      if (other.length) sel.append(el('optgroup', { label: 'Other' }, other.map(function (q) { return el('option', { value: q.qid, text: q.label }); })));
      STEPS.forEach(function (s, i) {
        stepList.append(el('li', {}, [el('button', { type: 'button', text: (i + 1) + '. ' + s[0], onclick: function () { all = false; go(i); } })]));
      });
      box.replaceChildren(el('div', { class: 'd-row' }, [el('label', { for: 'qw-query', text: 'Query' }), sel]), note, stepList,
        el('div', { class: 'qw-nav' }, [back, next, allBtn, memBtn]), cards);
      sel.addEventListener('change', function () { load(sel.value); RD.setHash('q', sel.value); });
      back.addEventListener('click', function () { go(step - 1); });
      next.addEventListener('click', function () { go(step + 1); });
      allBtn.addEventListener('click', function () { all = !all; render(); });
      memBtn.addEventListener('click', function () {
        if (Q && explorer) explorer.jump(Q.sid, Q.t_query, Q.steps && Q.steps.chosen);
      });
    }
    async function load(qid) {
      const my = ++token, meta = index.queries.find(function (q) { return q.qid === qid; }) || {};
      sel.value = qid;
      note.replaceChildren(el('span', { class: 'qw-badge', text: meta.case || '' }), ' ', meta.note || '');
      cards.replaceChildren(el('p', { class: 'd-status', text: 'Loading…' }));
      let q;
      try { q = await getJSON('queries/' + encodeURIComponent(qid) + '.json'); } catch (e) { if (my === token) fail(cards, e); return; }
      if (my !== token) return;
      Q = q; qbase = ROOT + 'queries/' + encodeURIComponent(qid) + '/'; step = 0;
      const linked = Q.sid != null && !!explorer && (index.streams || []).some(function (s) { return s.sid === Q.sid; });
      memBtn.hidden = !linked;
      if (linked) memBtn.textContent = Q.steps && Q.steps.chosen != null ? 'Show slot ' + Q.steps.chosen + ' in the memory' : 'Show in the memory';
      render();
    }
    function go(i) { step = clamp(i, 0, STEPS.length - 1); render(); }
    function render() {
      allBtn.setAttribute('aria-pressed', String(all));
      back.disabled = all || step === 0;
      next.disabled = all || step === STEPS.length - 1;
      stepList.querySelectorAll('button').forEach(function (b, i) {
        if (!all && i === step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
      });
      if (!Q) return;
      const idx = all ? STEPS.map(function (_, i) { return i; }) : [step];
      cards.replaceChildren.apply(cards, idx.map(card));
    }
    function card(i) {
      const st = Q.steps || {};
      const body = [renderQuery, renderRetrieve, renderRerank, renderVerify, renderChoose, renderAnswer][i](st);
      return el('div', { class: 'qw-card' }, [el('h4', { text: (i + 1) + '. ' + STEPS[i][0] }), el('p', { text: STEPS[i][1] }), body]);
    }
    function retrieved(slot) { return ((Q.steps || {}).retrieve || []).find(function (r) { return r.slot === slot; }); }
    function thumb(slot) {
      const r = retrieved(slot);
      return r && r.crop ? el('img', { src: qbase + r.crop, alt: '', width: 40, height: 40, loading: 'lazy' }) : el('span', { class: 'ph' });
    }
    function bar(frac, diverging) {
      const fill = el('div', { class: 'qw-fill' });
      if (diverging) {
        const w = Math.abs(frac) * 50;
        fill.style.left = (frac >= 0 ? 50 : 50 - w) + '%';
        fill.style.width = w + '%';
      } else fill.style.width = clamp(frac, 0, 1) * 100 + '%';
      return el('div', { class: 'qw-track' + (diverging ? ' div' : '') }, [fill]);
    }
    function row(slot, label, frac, val, diverging) {
      const r = retrieved(slot), target = !!(r && r.correct);
      return el('div', { class: 'qw-item' + (target ? ' target' : '') }, [thumb(slot),
        el('div', {}, [el('div', {}, ['Slot ' + slot, label ? ' · ' + label : '',
          target ? el('span', { class: 'qw-badge ok', text: 'target' }) : null]), bar(frac, diverging)]),
        el('span', { class: 'val', text: val })]);
    }
    function renderQuery() {
      return el('div', { class: 'd-row' }, [
        el('img', { class: 'qw-qcrop', src: qbase + Q.query_crop, alt: 'Query crop', width: 128, height: 128 }),
        el('div', {}, [el('div', { text: 'Asked at ' + fmtT(Q.t_query) + ' into the video.' }),
          el('div', { class: 'd-note', text: Q.sid ? 'Video: ' + streamLabel(Q.sid) : 'This query has no replayable memory stream.' }),
          memoryLine()])]);
    }
    /** Optional "memory" block: how many slots of the object's last sighting survive until the query. */
    function memoryLine() {
      const m = Q.memory;
      if (!m || m.gt_slots_written == null) return null;
      const w = m.gt_slots_written, a = m.gt_slots_alive_at_query;
      let txt = w === 0 ? 'The object was not written to memory during its last sighting.'
        : 'During its last sighting the object was written to ' + w + (w === 1 ? ' slot' : ' slots') +
          (a == null ? '.' : '; ' + (a === 0 ? 'none is' : a + ' ' + (a === 1 ? 'is' : 'are')) + ' still in memory at the query.');
      if (m.gap_s != null) txt += ' Last seen ' + RD.fmtDur(m.gap_s) + ' before the query' +
        (m.evictions_before_query != null ? ', ' + fmtN(m.evictions_before_query) + ' evictions so far.' : '.');
      return el('div', { class: 'qw-memline' + (w > 0 && a === 0 ? ' lost' : '') , text: txt });
    }
    function streamLabel(sid) {
      const s = index.streams && index.streams.find(function (x) { return x.sid === sid; });
      return s ? s.label : sid;
    }
    function renderRetrieve(st) {
      const list = st.retrieve || [];
      const hasTarget = list.some(function (r) { return r.correct; });
      return el('div', {}, [el('div', { class: 'qw-list' }, list.map(function (r) {
        return row(r.slot, 'last seen ' + fmtT(r.t_last), r.cos, r.cos.toFixed(2));
      })), hasTarget ? null : el('p', { class: 'd-note', text: 'The target object is not among the retrieved slots.' })]);
    }
    function renderRerank(st) {
      const list = st.rerank || [], max = Math.max.apply(null, list.map(function (r) { return Math.abs(r.score); }).concat([1e-9]));
      return el('div', { class: 'qw-list' }, list.map(function (r) { return row(r.slot, null, r.score / max, r.score.toFixed(2)); }));
    }
    function renderVerify(st) {
      const list = st.verify || [], max = Math.max.apply(null, list.map(function (r) { return Math.abs(r.logit); }).concat([1e-9]));
      return el('div', {}, [el('div', { class: 'qw-list' }, list.map(function (r) {
        return row(r.slot, null, r.logit / max, (r.logit > 0 ? '+' : '') + r.logit.toFixed(2), true);
      })), el('p', { class: 'd-note', text: 'Verifier logit: right of the centre line means the candidate looks like the query object.' })]);
    }
    function renderChoose(st) {
      if (st.chosen == null) return el('p', { text: 'RETAIN gives no answer for this query.' });
      const r = retrieved(st.chosen), conf = st.confidence;
      return el('div', { class: 'd-row' }, [
        r && r.crop ? el('img', { class: 'qw-qcrop', src: qbase + r.crop, alt: 'Stored crop of slot ' + st.chosen, width: 128, height: 128 }) : null,
        el('div', {}, [el('div', {}, ['Chosen: ', el('b', { text: 'slot ' + st.chosen }),
          r ? el('span', { class: 'qw-badge ' + (r.correct ? 'ok' : 'bad'), text: r.correct ? 'target' : 'not the target' }) : null]),
          conf != null ? el('div', {}, ['Confidence ', el('span', { class: 'd-num', text: conf.toFixed(2) })]) : null,
          conf != null ? el('div', { style: 'width:180px;max-width:100%' }, [bar(conf)]) : null])]);
    }
    function frameFig(src, caption, layers) {
      const svgEl = sv('svg', { viewBox: '0 0 1 1', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
      layers.forEach(function (l) {
        if (l[1]) svgEl.append(sv('g', { class: l[0] }, [sv('rect', { x: l[1][0], y: l[1][1],
          width: Math.max(0, l[1][2] - l[1][0]), height: Math.max(0, l[1][3] - l[1][1]) })]));
      });
      return el('figure', {}, [el('div', { class: 'mx-frame-inner' }, [el('img', { src: qbase + src, alt: '' }), svgEl]),
        el('figcaption', { text: caption })]);
    }
    function renderAnswer(st) {
      const a = st.answer, gt = Q.gt || {};
      if (!a) return el('p', { text: 'RETAIN gives no answer for this query.' });
      const figs = el('div', { class: 'qw-answer' }, [
        frameFig(a.frame, 'RETAIN, ' + fmtT(a.t0) + '–' + fmtT(a.t1) + ': refined box solid, raw box dotted',
          [['raw', a.box], ['ref', a.box_refined]]),
        frameFig(gt.frame, 'Ground truth, ' + fmtT(gt.t0) + '–' + fmtT(gt.t1) + ' (dashed)', [['gt', gt.box]])]);
      const lat = Q.latency_ms, bl = baselines();
      return el('div', {}, [figs, bl.length ? baselineFigs(bl) : null, timeBar(a, gt, bl),
        el('div', { class: 'qw-meta' }, [
          el('span', {}, ['stIoU ', el('b', { class: 'd-num', text: a.stiou != null ? a.stiou.toFixed(2) : '—' })]),
          el('span', { class: 'qw-badge ' + (a.success ? 'ok' : 'bad'), text: a.success ? 'success' : 'failure' })]),
        lat ? el('div', { class: 'qw-lat', text: 'Latency: ' + ['encode', 'retrieve', 'rerank', 'verify', 'refine', 'total']
          .filter(function (k) { return lat[k] != null; }).map(function (k) { return k + ' ' + lat[k] + ' ms'; }).join(' · ') }) : null]);
    }
    function baselines() {
      const b = Array.isArray(Q.baselines) ? Q.baselines : Q.steps && Array.isArray(Q.steps.baselines) ? Q.steps.baselines : [];
      return b.filter(function (x) { return x && x.method; });
    }
    function baselineFigs(bl) {
      return el('div', { class: 'qw-base' }, [el('h5', { text: 'Offline baselines on the same query' }),
        el('div', { class: 'qw-base-grid' }, bl.map(function (b) {
          const when = b.t0 != null && b.t1 != null ? fmtT(b.t0) + '–' + fmtT(b.t1) : 'no answer';
          const cap = el('figcaption', {}, [el('b', { text: b.method }), ', ' + when + ' · stIoU ',
            el('span', { class: 'd-num', text: b.stiou != null ? (+b.stiou).toFixed(2) : '—' }),
            b.success != null ? el('span', { class: 'qw-badge ' + (b.success ? 'ok' : 'bad'), text: b.success ? 'success' : 'failure' }) : null]);
          if (!b.frame) return el('figure', { class: 'noframe' }, [el('div', { class: 'qw-noframe', text: 'No frame stored' }), cap]);
          const f = frameFig(b.frame, '', [['base', b.box]]);
          f.replaceChild(cap, f.querySelector('figcaption'));
          return f;
        }))]);
    }
    function timeBar(a, gt, bl) {
      const segs = [a, gt].concat((bl || []).filter(function (b) { return b.t0 != null && b.t1 != null; }));
      const lo = Math.min.apply(null, segs.map(function (x) { return x.t0; }));
      const hi = Math.max.apply(null, segs.map(function (x) { return x.t1; })), pad = Math.max(1, (hi - lo) * 0.25);
      const t0 = Math.max(0, lo - pad), t1 = hi + pad;
      const pct = function (t) { return (100 * (t - t0) / Math.max(1e-9, t1 - t0)).toFixed(2) + '%'; };
      const band = function (seg, cls, label) {
        return el('div', { class: 'qw-tb-row' }, [el('span', { text: label }), el('div', { class: 'qw-tb-track' }, [
          el('div', { class: 'qw-tb-band ' + cls, style: 'left:' + pct(seg.t0) + ';width:calc(' + pct(seg.t1) + ' - ' + pct(seg.t0) + ')' })])]);
      };
      return el('div', { class: 'qw-timebar', role: 'img', 'aria-label': 'Answer interval ' + fmtT(a.t0) + ' to ' + fmtT(a.t1)
        + '; ground truth ' + fmtT(gt.t0) + ' to ' + fmtT(gt.t1) }, [band(gt, 'gt', 'Ground truth'), band(a, 'ours', 'RETAIN')]
        .concat((bl || []).filter(function (b) { return b.t0 != null && b.t1 != null; }).map(function (b) { return band(b, 'base', b.method); }))
        .concat([
        el('div', { class: 'qw-tb-axis' }, [el('span', { text: fmtT(t0) }), el('span', { text: fmtT(t1) })])]));
    }

    let started = null, wantQid = null;
    function start() {
      if (!started) {
        started = getJSON('index.json').then(function (ix) {
          index = ix;
          if (!ix.queries || !ix.queries.length) throw new Error('no queries in index.json');
          build();
          const want = wantQid && ix.queries.some(function (q) { return q.qid === wantQid; }) ? wantQid : ix.queries[0].qid;
          return load(want);
        }).catch(function (e) { started = null; fail(box, e); });
      }
      return started;
    }
    /** Deep link: open a query by its hash token. Returns false when no query has that token. */
    async function openToken(tok) {
      const ix = await getJSON('index.json');
      const q = RD.findByToken(ix.queries, 'qid', tok);
      if (!q) return false;
      wantQid = q.qid;
      await start();
      if (!Q || Q.qid !== q.qid) await load(q.qid);
      return true;
    }
    return { start: function () { start(); }, openToken: openToken };
  }

  RD.QueryWalkthrough = QueryWalkthrough;
})();
