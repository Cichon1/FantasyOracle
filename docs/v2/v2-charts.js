// Fantasy Oracle v2 — Research › Charts. Nine interactive d3 charts over the files the pipeline already writes.
// Each chart draws only while the Charts page is open, redraws on resize, on new data and on a league change.
(() => {
  const root = document.getElementById('charts');
  if (!root || !window.d3 || !window.dash) return;
  const POS_C = { QB: 'var(--nf-pos-QB)', RB: 'var(--nf-pos-RB)', WR: 'var(--nf-pos-WR)', TE: 'var(--nf-pos-TE)' };
  const num = (v) => (v === '' || v == null ? NaN : +v);
  const f1 = d3.format('.1f'), pct = d3.format('.0%'), pct1 = d3.format('.1%'), sgn1 = d3.format('+.1f'), sgn2 = d3.format('+.2f');
  const esc = (t) => String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const visible = () => !root.hidden && root.offsetWidth > 0;
  const extra = {};                                     // files that are not in datasets.json
  const loadExtra = (file) => extra[file] || (extra[file] = d3.csv('../data/' + file + '?v=' + Date.now()).then((rows) => { extra[file].rows = rows; draw(); return rows; }).catch(() => []));

  // ---------- shared state
  const leagueId = () => (window.foLeagueSel && window.foLeagueSel.get()) || (document.getElementById('fo-league') || {}).value || '';
  function mine() {
    const RO = dash.data('league_rosters'); if (RO.status !== 'ok') return new Set();
    const id = String(leagueId());
    return new Set(RO.data.filter((p) => String(p.is_me) === '1' && (!id || String(p.league_id) === id)).map((p) => p.ros_key));
  }
  function week() {
    if (window.nfWeek) { const w = +window.nfWeek(); if (w) return w; }
    const P = dash.data('projections'); return P.status === 'ok' ? d3.max(P.data, (r) => +r.week) : NaN;
  }
  const seg = (card, name) => { const b = card.querySelector('.v2-seg[data-name="' + name + '"] [aria-pressed="true"]'); return b ? b.dataset.v : null; };
  root.addEventListener('click', (ev) => {
    const b = ev.target.closest('.v2-seg button'); if (!b) return;
    b.parentElement.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', x === b));
    const card = b.closest('.v2-chart'); if (card) { card._pin = null; drawOne(card.id); }
  });

  // ---------- plumbing: svg, axes, tooltip
  function frame(plot, m = { t: 12, r: 16, b: 44, l: 52 }) {
    const W = Math.max(280, plot.clientWidth), H = +plot.dataset.h || 360;
    const h = Math.min(H, Math.max(240, W * 0.75));
    plot.replaceChildren();
    const svg = d3.select(plot).append('svg').attr('viewBox', [0, 0, W, h]).attr('height', h);
    const tip = document.createElement('div'); tip.className = 'v2-tip'; plot.appendChild(tip);
    return { svg, W, H: h, m, iw: W - m.l - m.r, ih: h - m.t - m.b, tip, plot };
  }
  function showTip(f, html, x, y) {
    f.tip.innerHTML = html; f.tip.classList.add('on');
    const tw = f.tip.offsetWidth, th = f.tip.offsetHeight;
    let left = x + 14, top = y - th - 10;
    if (left + tw > f.W) left = x - tw - 14;
    if (top < 0) top = y + 14;
    f.tip.style.left = left + 'px'; f.tip.style.top = top + 'px';
  }
  const hideTip = (f) => f.tip.classList.remove('on');
  const row = (k, v) => '<span>' + esc(k) + '<i>' + v + '</i></span>';
  function axes(f, x, y, o = {}) {
    const g = f.svg.append('g').attr('transform', `translate(${f.m.l},${f.m.t})`);
    g.append('g').attr('class', 'grid').attr('transform', `translate(0,${f.ih})`).call(d3.axisBottom(x).ticks(o.xt || 6, o.xf).tickSize(-f.ih).tickPadding(8)).call((a) => a.selectAll('.tick line').attr('stroke', 'var(--cds-chart-grid)'));
    g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(o.yt || 5, o.yf).tickSize(-f.iw).tickPadding(8)).call((a) => a.selectAll('.tick line').attr('stroke', 'var(--cds-chart-grid)'));
    if (o.xTitle) g.append('text').attr('class', 'axis-title').attr('x', f.iw).attr('y', f.ih + 36).attr('text-anchor', 'end').text(o.xTitle);
    if (o.yTitle) g.append('text').attr('class', 'axis-title').attr('x', 0).attr('y', -2).attr('transform', `translate(${-f.m.l + 12},0) rotate(-90)`).attr('text-anchor', 'end').text(o.yTitle);
    return g;
  }
  function quads(g, f, list) {
    list.forEach(([pos, text]) => {
      const right = pos.includes('r'), bottom = pos.includes('b');
      g.append('text').attr('class', 'quad').attr('x', right ? f.iw - 6 : 6).attr('y', bottom ? f.ih - 8 : 14).attr('text-anchor', right ? 'end' : 'start').text(text);
    });
  }
  // hide labels that would overlap one already placed (your players and strong labels get placed first)
  function declutter(labs, f) {
    const nodes = labs.nodes().map((n) => ({ n, d: d3.select(n).datum(), b: n.getBBox() }));
    nodes.sort((a, b) => (b.d.mine || b.d.strong ? 1 : 0) - (a.d.mine || a.d.strong ? 1 : 0));
    const kept = [];
    nodes.forEach((o) => {
      const b = o.b, hit = kept.some((k) => b.x < k.x + k.width + 4 && b.x + b.width + 4 > k.x && b.y < k.y + k.height && b.y + b.height > k.y);
      const out = b.x + b.width > f.iw + f.m.r - 2;
      if (hit) o.n.style.display = 'none';
      else { if (out) { d3.select(o.n).attr('x', o.d.x - (o.d.r || 5) - 4).attr('text-anchor', 'end'); o.b = o.n.getBBox(); } kept.push(o.b); }
    });
  }
  // generic scatter with hover, pin and optional labels
  function scatter(card, f, g, pts, o) {
    pts = pts.slice().sort((a, b) => (a.mine ? 1 : 0) - (b.mine ? 1 : 0));          // your players on top
    const sel = g.append('g').selectAll('circle').data(pts, (d) => d.id).join('circle')
      .attr('class', (d) => 'dot' + (d.mine ? ' mine' : ''))
      .attr('cx', (d) => d.x).attr('cy', (d) => d.y).attr('r', (d) => d.r || 5)
      .attr('fill', (d) => d.c).attr('fill-opacity', (d) => d.fo ?? 0.85).attr('stroke', (d) => (d.mine ? null : 'var(--color-panel)')).attr('stroke-width', (d) => (d.mine ? 2 : 1));
    const labs = g.append('g').selectAll('text').data(pts.filter((d) => d.label)).join('text')
      .attr('class', (d) => 'lab' + (d.mine || d.strong ? ' strong' : '')).attr('x', (d) => d.x + (d.r || 5) + 4).attr('y', (d) => d.y + 4).text((d) => d.label);
    declutter(labs, f);
    const focus = (d) => { sel.classed('dim', (p) => d && p.id !== d.id && !(card._pin && p.id === card._pin)); };
    sel.on('mousemove', (ev, d) => { const [mx, my] = d3.pointer(ev, f.plot); showTip(f, o.tip(d), mx, my); focus(d); })
      .on('mouseleave', () => { hideTip(f); focus(card._pin ? pts.find((p) => p.id === card._pin) : null); })
      .on('click', (ev, d) => { card._pin = card._pin === d.id ? null : d.id; if (o.pick) o.pick(card._pin ? d : null); focus(card._pin ? d : null); });
    if (card._pin) { const d = pts.find((p) => p.id === card._pin); if (d) { focus(d); if (o.pick) o.pick(d); } else card._pin = null; }
    return { sel, labs };
  }

  // ========== 1. Defense map
  const DEF_M = {
    man_rate: ['Man coverage', pct], blitz_rate: ['Blitz rate', pct], pressure_rate: ['Pressure rate', pct], two_high_rate: ['Two-high safeties', pct],
    cover3_rate: ['Cover 3', pct], light_box_rate: ['Light boxes', pct], epa_in_man: ['Passer EPA vs their man', sgn2], epa_in_zone: ['Passer EPA vs their zone', sgn2],
    epa_per_rush: ['Rush EPA allowed', sgn2], explosive_runs_allowed: ['Explosive runs allowed', pct1], stuff_rate: ['Run stuff rate', pct], plays_allowed_pg: ['Plays allowed / game', f1],
  };
  function defense(card) {
    const D = dash.data('defense'), P = dash.data('projections'); if (D.status !== 'ok') return;
    const xs = card.querySelector('[data-axis="x"]'), ys = card.querySelector('[data-axis="y"]');
    if (!xs.options.length) {
      [xs, ys].forEach((s, i) => { Object.entries(DEF_M).forEach(([k, [t]]) => s.add(new Option(t, k))); s.value = i ? 'pressure_rate' : 'man_rate'; s.addEventListener('change', () => defense(card)); });
    }
    const kx = xs.value, ky = ys.value, plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 16, r: 24, b: 48, l: 56 });
    const rows = D.data.filter((r) => !isNaN(num(r[kx])) && !isNaN(num(r[ky])));
    const x = d3.scaleLinear().domain(d3.extent(rows, (r) => +r[kx])).nice().range([0, f.iw]);
    const y = d3.scaleLinear().domain(d3.extent(rows, (r) => +r[ky])).nice().range([f.ih, 0]);
    const g = axes(f, x, y, { xTitle: DEF_M[kx][0] + ' →', yTitle: DEF_M[ky][0] + ' →', xf: kx.startsWith('epa') ? '+.2f' : DEF_M[kx][1] === pct || DEF_M[kx][1] === pct1 ? '.0%' : '.0f', yf: ky.startsWith('epa') ? '+.2f' : DEF_M[ky][1] === pct || DEF_M[ky][1] === pct1 ? '.0%' : '.0f' });
    g.append('line').attr('class', 'ref').attr('x1', x(d3.median(rows, (r) => +r[kx]))).attr('x2', x(d3.median(rows, (r) => +r[kx]))).attr('y1', 0).attr('y2', f.ih);
    g.append('line').attr('class', 'ref').attr('y1', y(d3.median(rows, (r) => +r[ky]))).attr('y2', y(d3.median(rows, (r) => +r[ky]))).attr('x1', 0).attr('x2', f.iw);
    const wk = week(), my = mine();
    const facing = new Map();
    if (P.status === 'ok') P.data.filter((r) => +r.week === wk && my.has(r.key)).forEach((r) => { if (!facing.has(r.opp)) facing.set(r.opp, []); facing.get(r.opp).push(r); });
    const pts = rows.map((r) => ({ id: r.defense, r: 15, x: x(+r[kx]), y: y(+r[ky]), c: facing.has(r.defense) ? 'var(--v2-raised-2)' : 'var(--v2-raised)', fo: 1, mine: facing.has(r.defense), d: r }));
    const s = scatter(card, f, g, pts, {
      tip: (p) => '<b>' + esc(p.d.defense) + ' defense</b>' + row('Faces', esc(p.d.faces)) + row(DEF_M[kx][0], DEF_M[kx][1](+p.d[kx])) + row(DEF_M[ky][0], DEF_M[ky][1](+p.d[ky])) + (facing.has(p.id) ? row('Your players', facing.get(p.id).length) : ''),
      pick: (p) => paint(p),
    });
    g.append('g').selectAll('text').data(pts).join('text').attr('x', (p) => p.x).attr('y', (p) => p.y + 4).attr('text-anchor', 'middle')
      .style('fill', (p) => (p.mine ? 'var(--color-fg)' : 'var(--v2-fg-2)')).style('font-size', '10.5px').style('font-weight', 500).style('pointer-events', 'none').text((p) => p.id);
    function paint(p) {
      if (!p) {
        const list = [...facing.entries()].sort((a, b) => b[1].length - a[1].length);
        side.innerHTML = '<h3>Your Week ' + wk + ' matchups</h3>' + (list.length ? '<ul>' + list.map(([d, ps]) => '<li>' + esc(d) + ' defense<i>' + ps.map((r) => esc(r.player)).join(', ') + '</i></li>').join('') + '</ul>' : '<p class="muted">No roster loaded for this league.</p>') + '<p class="muted">Ringed defenses face at least one of your players. Click one for its full profile.</p>';
        return;
      }
      const r = p.d, ps = facing.get(r.defense) || [];
      side.innerHTML = '<h3>' + esc(r.defense) + ' defense</h3><p class="muted">Faces ' + esc(r.faces) + ' in Week ' + esc(r.week) + '</p>'
        + (ps.length ? '<ul>' + ps.map((q) => '<li>' + esc(q.player) + ' <span class="muted">' + esc(q.pos) + '</span><i>' + f1(+q.proj_ppr) + ' proj</i></li>').join('') + '</ul>' : '<p class="muted">None of your players face them.</p>')
        + '<ul>' + Object.entries(DEF_M).map(([k, [t, fm]]) => '<li>' + t + '<i>' + (isNaN(num(r[k])) ? '—' : fm(+r[k])) + '</i></li>').join('') + '</ul>';
    }
    if (!card._pin) paint(null);
  }

  // ========== 2. Receiver quadrant
  function receivers(card) {
    const R = dash.data('receivers'); if (R.status !== 'ok') return;
    const pos = seg(card, 'pos'), mode = seg(card, 'color'), my = mine();
    const rows = R.data.filter((r) => (pos === 'all' || r.pos === pos) && num(r.adot) >= 0 && !isNaN(num(r.tprr)) && num(r.route_participation) > 0.15);
    const plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 16, r: 24, b: 48, l: 56 });
    const x = d3.scaleLinear().domain([0, d3.max(rows, (r) => +r.adot) * 1.05]).nice().range([0, f.iw]);
    const y = d3.scaleLinear().domain([0, d3.max(rows, (r) => +r.tprr) * 1.05]).nice().range([f.ih, 0]);
    const rr = d3.scaleSqrt().domain([0, 1]).range([2, 11]);
    const luck = d3.scaleDiverging([1.5, 0, -1.5], d3.interpolateRgbBasis(['#e5484d', '#3a4152', '#4cc38a'])).clamp(true);
    const g = axes(f, x, y, { xTitle: 'Average target depth (yards) →', yTitle: 'Targets per route run →', yf: '.0%' });
    g.append('line').attr('class', 'ref').attr('x1', x(d3.median(rows, (r) => +r.adot))).attr('x2', x(d3.median(rows, (r) => +r.adot))).attr('y1', 0).attr('y2', f.ih);
    g.append('line').attr('class', 'ref').attr('y1', y(d3.median(rows, (r) => +r.tprr))).attr('y2', y(d3.median(rows, (r) => +r.tprr))).attr('x1', 0).attr('x2', f.iw);
    quads(g, f, [['tr', 'Deep and busy'], ['tl', 'Short-area volume'], ['br', 'Deep shots only'], ['bl', 'Low usage']]);
    const top = new Set(rows.slice().sort((a, b) => +b.xfp - +a.xfp).slice(0, 8).map((r) => r.key));
    const pts = rows.map((r) => ({ id: r.key, x: x(+r.adot), y: y(+r.tprr), r: rr(+r.route_participation), mine: my.has(r.key), d: r,
      c: mode === 'luck' ? luck(num(r.td_luck) || 0) : POS_C[r.pos] || 'var(--color-fg-muted)', fo: 0.8,
      label: top.has(r.key) || my.has(r.key) ? r.key.replace(/ \(.+\)$/, '') : null }));
    pts.sort((a, b) => b.r - a.r);
    scatter(card, f, g, pts, {
      tip: (p) => '<b>' + esc(p.d.key) + '</b>' + row('Opponent', esc(p.d.opp)) + row('Routes run', pct(+p.d.route_participation)) + row('Targets / route', pct(+p.d.tprr)) + row('Yards / route', f1(+p.d.yprr))
        + row('Target depth', f1(+p.d.adot) + ' yd') + row('First-read share', pct(+p.d.first_read_share)) + row('Expected PPR', f1(+p.d.xfp)) + row('TD luck', sgn2(num(p.d.td_luck) || 0)) + row('Proj. rec yds', f1(+p.d.proj_rec_yds)),
      pick: (p) => paint(p),
    });
    function paint(p) {
      if (p) { side.innerHTML = '<h3>' + esc(p.d.key) + '</h3><p class="muted">' + esc(p.d.pos) + ' · vs ' + esc(p.d.opp) + '</p><div class="v2-big">' + f1(+p.d.xfp) + '</div><p class="muted">expected PPR from his usage</p><ul>'
        + [['Targets / route', pct(+p.d.tprr)], ['Target depth', f1(+p.d.adot) + ' yd'], ['Routes run', pct(+p.d.route_participation)], ['First-read share', pct(+p.d.first_read_share)], ['TD luck', sgn2(num(p.d.td_luck) || 0)], ['Proj. rec yds', f1(+p.d.proj_rec_yds)]]
          .map(([a, b]) => '<li>' + a + '<i>' + b + '</i></li>').join('') + '</ul>'; return; }
      const lucky = rows.slice().sort((a, b) => num(b.td_luck) - num(a.td_luck));
      side.innerHTML = (mode === 'luck'
        ? '<div class="v2-legend"><span><i style="background:#4cc38a"></i>Due more TDs</span><span><i style="background:#e5484d"></i>Scored above his usage</span></div>' : '<div class="v2-legend">' + Object.entries(POS_C).filter(([k]) => k !== 'QB').map(([k, c]) => '<span><i style="background:' + c + '"></i>' + k + '</span>').join('') + '</div>')
        + '<h3>Due for more touchdowns</h3><ul>' + lucky.slice(-5).reverse().map((r) => '<li>' + esc(r.key.replace(/ \(.+\)$/, '')) + '<i>' + sgn2(+r.td_luck) + '</i></li>').join('') + '</ul>'
        + '<h3>Running hot</h3><ul>' + lucky.slice(0, 5).map((r) => '<li>' + esc(r.key.replace(/ \(.+\)$/, '')) + '<i>' + sgn2(+r.td_luck) + '</i></li>').join('') + '</ul>';
    }
    if (!card._pin) paint(null);
  }

  // ========== 3. Rank river
  function river(card) {
    const H = dash.data('ros_history'); if (H.status !== 'ok') return;
    const pos = seg(card, 'pos'), N = +seg(card, 'top'), my = mine(), q = (card.querySelector('.v2-find').value || '').trim().toLowerCase();
    const byWeek = d3.group(H.data.filter((r) => r.pos === pos && !isNaN(num(r.ros_rank))), (r) => +r.week);
    const weeks = [...byWeek.keys()].sort((a, b) => a - b);
    const ranks = new Map();                                     // key -> [{week, rank, r}]
    weeks.forEach((w) => {
      const rs = byWeek.get(w).slice().sort((a, b) => +a.ros_rank - +b.ros_rank);
      const seen = new Set();
      rs.filter((r) => !seen.has(r.key) && seen.add(r.key)).forEach((r, i) => { if (!ranks.has(r.key)) ranks.set(r.key, []); ranks.get(r.key).push({ week: w, rank: i + 1, r }); });
    });
    const last = weeks[weeks.length - 1];
    const keys = [...ranks.keys()].filter((k) => { const s = ranks.get(k); return s.some((p) => p.week === last && p.rank <= N) || (my.has(k) && s.some((p) => p.rank <= N + 12)); });
    const plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 12, r: 150, b: 40, l: 40 });
    const x = d3.scalePoint().domain(weeks).range([0, f.iw]).padding(0.1);
    const floor = N + 8, y = d3.scaleLinear().domain([1, floor]).range([0, f.ih]).clamp(true);
    const g = f.svg.append('g').attr('transform', `translate(${f.m.l},${f.m.t})`);
    g.append('g').attr('class', 'grid').attr('transform', `translate(0,${f.ih})`).call(d3.axisBottom(x).tickFormat((w) => 'Wk ' + w).tickSize(-f.ih).tickPadding(8)).call((a) => a.selectAll('.tick line').attr('stroke', 'var(--cds-chart-grid)'));
    g.append('g').attr('class', 'grid').call(d3.axisLeft(y).tickValues([1, 6, 12, 18, 24, 30, 36].filter((t) => t <= floor)).tickSize(0).tickPadding(10)).call((a) => a.selectAll('.tick text').text((t) => pos + t));
    g.append('rect').attr('x', 0).attr('width', f.iw).attr('y', y(N + 0.5)).attr('height', f.ih - y(N + 0.5)).attr('fill', 'rgba(7,8,13,0.45)');
    g.append('text').attr('class', 'quad').attr('x', 6).attr('y', f.ih - 8).text('Outside the top ' + N);
    const line = d3.line().defined((p) => p.rank <= floor).x((p) => x(p.week)).y((p) => y(p.rank)).curve(d3.curveMonotoneX);
    const series = keys.map((k) => { const s = ranks.get(k); const now = s[s.length - 1], back = s.find((p) => p.week >= last - 4) || s[0];
      return { id: k, s, name: now.r.player, now: now.rank, nowWeek: now.week, move: back.rank - now.rank, mine: my.has(k), hit: q && now.r.player.toLowerCase().includes(q) }; });
    const color = (d) => (d.mine ? 'var(--fo-accent)' : d.hit ? 'var(--color-fg)' : d.move >= 4 ? 'var(--color-ok)' : d.move <= -4 ? 'var(--color-warn)' : 'rgba(238,240,245,0.22)');
    const paths = g.append('g').attr('fill', 'none').selectAll('path').data(series.sort((a, b) => (a.mine || a.hit) - (b.mine || b.hit))).join('path')
      .attr('d', (d) => line(d.s)).attr('stroke', color).attr('stroke-width', (d) => (d.mine || d.hit ? 2.5 : 1.5)).attr('stroke-linecap', 'round').style('cursor', 'pointer');
    const ends = g.append('g').selectAll('g').data(series.filter((d) => d.nowWeek === last && d.now <= floor)).join('g').attr('transform', (d) => `translate(${x(last)},${y(d.now)})`);
    ends.append('circle').attr('r', 3).attr('fill', color);
    // labels on the right, nudged apart so they don't overlap
    const labs = series.filter((d) => d.nowWeek === last && d.now <= N).sort((a, b) => a.now - b.now).map((d) => ({ d, y: y(d.now) }));
    for (let i = 1; i < labs.length; i++) labs[i].y = Math.max(labs[i].y, labs[i - 1].y + 12);
    const lt = g.append('g').selectAll('text').data(labs).join('text').attr('class', (l) => 'lab' + (l.d.mine || l.d.hit ? ' strong' : '')).attr('x', f.iw + 10).attr('y', (l) => l.y + 4)
      .style('font-size', '11px').text((l) => l.d.now + ' ' + l.d.name + (l.d.move ? ' ' + (l.d.move > 0 ? '▲' : '▼') + Math.abs(l.d.move) : ''));
    const focus = (d) => { paths.classed('dim', (p) => d && p !== d); lt.classed('dim', (l) => d && l.d !== d); ends.classed('dim', (p) => d && p !== d); if (d) paths.filter((p) => p === d).raise(); };
    const hover = g.append('g').style('pointer-events', 'none');
    paths.on('mousemove', (ev, d) => {
      const [mx] = d3.pointer(ev, g.node()); const w = weeks.reduce((a, b) => (Math.abs(x(b) - mx) < Math.abs(x(a) - mx) ? b : a));
      const p = d.s.find((z) => z.week === w) || d.s[d.s.length - 1];
      hover.selectAll('*').remove(); hover.append('circle').attr('cx', x(p.week)).attr('cy', y(p.rank)).attr('r', 4).attr('fill', color(d));
      const [px, py] = d3.pointer(ev, f.plot);
      showTip(f, '<b>' + esc(d.name) + '</b>' + row('Week ' + p.week, pos + p.rank) + row('ROS points', f1(+p.r.ros_ppr)) + row('Now', pos + d.now) + row('Last 4 weeks', d.move > 0 ? '▲ ' + d.move : d.move < 0 ? '▼ ' + -d.move : 'level'), px, py);
      focus(d);
    }).on('mouseleave', () => { hideTip(f); hover.selectAll('*').remove(); focus(card._pinS || null); })
      .on('click', (ev, d) => { card._pinS = card._pinS === d ? null : d; focus(card._pinS); });
    if (card._pinS) { const d = series.find((s) => s.id === card._pinS.id); card._pinS = d || null; focus(d || null); }
    const shown = series.filter((d) => d.s.length > 1 && d.nowWeek === last);
    const up = shown.slice().sort((a, b) => b.move - a.move).slice(0, 5), down = shown.slice().sort((a, b) => a.move - b.move).slice(0, 5);
    side.innerHTML = '<div class="v2-legend"><span><i style="background:var(--fo-accent)"></i>Your players</span><span><i style="background:var(--color-ok)"></i>Up 4+</span><span><i style="background:var(--color-warn)"></i>Down 4+</span></div>'
      + '<h3>Climbing</h3><ul>' + up.map((d) => '<li>' + esc(d.name) + '<i>▲ ' + d.move + ' to ' + pos + d.now + '</i></li>').join('') + '</ul>'
      + '<h3>Sliding</h3><ul>' + down.map((d) => '<li>' + esc(d.name) + '<i>▼ ' + -d.move + ' to ' + pos + d.now + '</i></li>').join('') + '</ul><p class="muted">Moves over the last four weeks of saved rankings.</p>';
  }

  // ========== 4. Model vs Vegas
  function vegas(card) {
    const rowsAll = (loadExtra('props_model_v5.csv').rows) || null; if (!rowsAll) return;
    const mk = seg(card, 'market'), ws = card.querySelector('[data-name="week"]');
    const weeks = [...new Set(rowsAll.map((r) => +r.week))].sort((a, b) => a - b);
    if (ws.options.length !== weeks.length + 1) { const v = ws.value; ws.replaceChildren(new Option('All', 'all'), ...weeks.map((w) => new Option(w, w))); ws.value = v || 'all'; ws.onchange = () => vegas(card); }
    const wsel = ws.value || 'all', my = mine();
    const rows = rowsAll.filter((r) => r.market === mk && (wsel === 'all' || +r.week === +wsel) && !isNaN(num(r.line)) && !isNaN(num(r.model)));
    const plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 12, r: 16, b: 48, l: 56 });
    const hi = d3.max(rows, (r) => Math.max(+r.line, +r.model)) || 100, lo = d3.min(rows, (r) => Math.min(+r.line, +r.model)) || 0;
    const x = d3.scaleLinear().domain([lo, hi]).nice().range([0, f.iw]), y = d3.scaleLinear().domain(x.domain()).range([f.ih, 0]);
    const g = axes(f, x, y, { xTitle: 'Sportsbook line (yards) →', yTitle: 'Model projection (yards) →' });
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('y1', f.ih).attr('x2', f.iw).attr('y2', 0);
    quads(g, f, [['tl', 'Model says over'], ['br', 'Model says under']]);
    const res = (r) => { const a = num(r.actual); if (isNaN(a) || r.actual === '') return null; const call = +r.model > +r.line ? 1 : +r.model < +r.line ? -1 : 0, out = a > +r.line ? 1 : a < +r.line ? -1 : 0; return !call || !out ? 0 : call === out ? 1 : -1; };
    const pts = rows.map((r, i) => { const z = res(r); return { id: r.key + r.week + r.market, x: x(+r.line), y: y(+r.model), r: 4.5, mine: my.has(r.key), d: r, z,
      c: z === 1 ? 'var(--color-ok)' : z === -1 ? 'var(--color-bad)' : 'var(--color-fg-muted)', fo: 0.75 }; });
    scatter(card, f, g, pts, { tip: (p) => '<b>' + esc(p.d.player) + '</b>' + row('Week ' + p.d.week, esc(p.d.game)) + row('Line', f1(+p.d.line)) + row('Model', f1(+p.d.model)) + row('Gap', sgn1(+p.d.model - +p.d.line))
      + row('Actual', p.d.actual === '' ? 'not played' : f1(+p.d.actual)) + (p.z == null ? '' : row('Model side', p.z === 1 ? 'right' : p.z === -1 ? 'wrong' : 'push')) });
    const done = rows.filter((r) => res(r) !== null && res(r) !== 0), right = done.filter((r) => res(r) === 1);
    const big = done.filter((r) => Math.abs(+r.model - +r.line) >= (mk === 'pass_yds' ? 20 : 12)), bigR = big.filter((r) => res(r) === 1);
    const mae = (fn) => d3.mean(rows.filter((r) => r.actual !== '' && !isNaN(num(r.actual))), fn);
    const mM = mae((r) => Math.abs(+r.model - +r.actual)), mL = mae((r) => Math.abs(+r.line - +r.actual));
    side.innerHTML = '<div><span class="muted">Model on the right side</span><span class="v2-big">' + (done.length ? pct(right.length / done.length) : '—') + '</span><span class="muted">' + done.length + ' graded lines</span></div>'
      + '<div><span class="muted">When it disagreed by ' + (mk === 'pass_yds' ? 20 : 12) + '+ yds</span><span class="v2-big">' + (big.length ? pct(bigR.length / big.length) : '—') + '</span><span class="muted">' + big.length + ' lines</span></div>'
      + '<div><span class="muted">Average miss, model vs line</span><span class="v2-big">' + (mM ? f1(mM) + ' / ' + f1(mL) : '—') + '</span><span class="muted">yards from the actual</span></div>'
      + '<p class="muted">Green: the model picked the right side of the line. Red: the wrong side. Grey: not played yet or a push. 52.4% beats the usual −110 price.</p>';
  }

  // ========== 5. Hype vs value
  function hype(card) {
    const T = dash.data('trending'), R = dash.data('ros'); if (T.status !== 'ok' || R.status !== 'ok') return;
    const pos = seg(card, 'pos'), my = mine(), ros = new Map(R.data.map((r) => [r.key, r]));
    const rows = T.data.filter((r) => ['QB', 'RB', 'WR', 'TE'].includes(r.pos) && (pos === 'all' || r.pos === pos) && +r.adds_24h > 0 && ros.has(r.key) && !isNaN(num(ros.get(r.key).ros_ppg)));
    const plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 12, r: 24, b: 48, l: 52 });
    const x = d3.scaleLog().domain(d3.extent(rows, (r) => +r.adds_24h)).nice().range([0, f.iw]);
    const y = d3.scaleLinear().domain([0, d3.max(rows, (r) => +ros.get(r.key).ros_ppg) * 1.08 || 10]).nice().range([f.ih, 0]);
    const g = axes(f, x, y, { xTitle: 'Sleeper adds, last 24 hours →', yTitle: 'Model ROS points per game →', xt: 5, xf: '~s' });
    const mx = d3.median(rows, (r) => +r.adds_24h), my2 = d3.median(rows, (r) => +ros.get(r.key).ros_ppg);
    g.append('line').attr('class', 'ref').attr('x1', x(mx)).attr('x2', x(mx)).attr('y1', 0).attr('y2', f.ih);
    g.append('line').attr('class', 'ref').attr('y1', y(my2)).attr('y2', y(my2)).attr('x1', 0).attr('x2', f.iw);
    quads(g, f, [['tl', 'Quiet value'], ['tr', 'Worth the hype'], ['br', 'Hype, little value'], ['bl', 'Ignore']]);
    const pts = rows.map((r) => { const o = ros.get(r.key); return { id: r.key, x: x(+r.adds_24h), y: y(+o.ros_ppg), r: 5.5, c: POS_C[r.pos], mine: my.has(r.key), d: r, o, label: null }; });
    const score = (p) => (+p.o.ros_ppg - my2) / (my2 || 1) - Math.log10(+p.d.adds_24h / mx);
    pts.slice().sort((a, b) => score(b) - score(a)).slice(0, 4).forEach((p) => { p.label = p.d.player; p.strong = true; });
    pts.slice().sort((a, b) => +b.d.adds_24h - +a.d.adds_24h).slice(0, 4).forEach((p) => { p.label = p.label || p.d.player; });
    scatter(card, f, g, pts, { tip: (p) => '<b>' + esc(p.d.player) + '</b>' + row(p.d.pos + ' · ' + p.d.team, '') + row('Adds (24 h)', d3.format(',')(+p.d.adds_24h)) + row('Drops (24 h)', d3.format(',')(+p.d.drops_24h || 0))
      + row('ROS pts / game', f1(+p.o.ros_ppg)) + row('ROS rank', esc(p.o.ros_rank)) + row('Market', esc(p.o.value || '—')) });
    const quiet = pts.filter((p) => +p.d.adds_24h < mx).sort((a, b) => +b.o.ros_ppg - +a.o.ros_ppg).slice(0, 5);
    const hot = pts.filter((p) => +p.o.ros_ppg < my2).sort((a, b) => +b.d.adds_24h - +a.d.adds_24h).slice(0, 5);
    side.innerHTML = '<h3>Quiet value</h3><ul>' + quiet.map((p) => '<li>' + esc(p.d.player) + ' <span class="muted">' + p.d.pos + '</span><i>' + f1(+p.o.ros_ppg) + ' / g</i></li>').join('') + '</ul>'
      + '<h3>Hype to fade</h3><ul>' + hot.map((p) => '<li>' + esc(p.d.player) + ' <span class="muted">' + p.d.pos + '</span><i>' + d3.format('.2~s')(+p.d.adds_24h) + ' adds</i></li>').join('') + '</ul>';
  }

  // ========== 6. Coach tendencies
  function coach(card) {
    const C = dash.data('coaches'); if (C.status !== 'ok') return;
    const rows = C.data.filter((r) => !isNaN(num(r.proe)) && !isNaN(num(r.plays_pg)));
    const plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 12, r: 24, b: 48, l: 52 });
    const x = d3.scaleLinear().domain(d3.extent(rows, (r) => +r.plays_pg)).nice().range([0, f.iw]);
    const y = d3.scaleLinear().domain(d3.extent(rows, (r) => +r.proe)).nice().range([f.ih, 0]);
    const g = axes(f, x, y, { xTitle: 'Plays per game (pace) →', yTitle: 'Pass rate over expected (pts) →', yf: '+.0f' });
    g.append('line').attr('class', 'ref').attr('x1', x(d3.mean(rows, (r) => +r.plays_pg))).attr('x2', x(d3.mean(rows, (r) => +r.plays_pg))).attr('y1', 0).attr('y2', f.ih);
    g.append('line').attr('class', 'ref').attr('y1', y(0)).attr('y2', y(0)).attr('x1', 0).attr('x2', f.iw);
    quads(g, f, [['tr', 'Fast, pass-first'], ['tl', 'Slow, pass-first'], ['br', 'Fast, run-first'], ['bl', 'Slow, run-first']]);
    const zx = d3.deviation(rows, (r) => +r.plays_pg) || 1, zy = d3.deviation(rows, (r) => +r.proe) || 1, mxp = d3.mean(rows, (r) => +r.plays_pg);
    const sc = (r) => (+r.plays_pg - mxp) / zx + +r.proe / zy;
    const pts = rows.map((r) => ({ id: r.team, x: x(+r.plays_pg), y: y(+r.proe), r: 6, d: r, c: sc(r) > 1.2 ? 'var(--color-ok)' : sc(r) < -1.2 ? 'var(--color-bad)' : 'var(--v2-fg-2)', fo: 0.85, label: r.team }));
    scatter(card, f, g, pts, { tip: (p) => '<b>' + esc(p.d.team) + ' · ' + esc(p.d.coach) + '</b>' + row('Week ' + p.d.week + ' opponent', esc(p.d.opp)) + row('Pass rate over expected', sgn1(+p.d.proe))
      + row('…vs light boxes', isNaN(num(p.d.proe_light_box)) ? '—' : sgn1(+p.d.proe_light_box)) + row('…vs heavy boxes', isNaN(num(p.d.proe_heavy_box)) ? '—' : sgn1(+p.d.proe_heavy_box)) + row('Plays / game', f1(+p.d.plays_pg)) + row('Seconds / play', f1(+p.d.sec_per_play)) });
    const best = rows.slice().sort((a, b) => sc(b) - sc(a));
    side.innerHTML = '<h3>Best environments</h3><ul>' + best.slice(0, 5).map((r) => '<li>' + esc(r.team) + ' <span class="muted">' + esc(r.coach) + '</span><i>' + sgn1(+r.proe) + ' · ' + f1(+r.plays_pg) + '</i></li>').join('') + '</ul>'
      + '<h3>Toughest</h3><ul>' + best.slice(-3).reverse().map((r) => '<li>' + esc(r.team) + ' <span class="muted">' + esc(r.coach) + '</span><i>' + sgn1(+r.proe) + ' · ' + f1(+r.plays_pg) + '</i></li>').join('') + '</ul>';
  }

  // ========== 7. Run game
  function run(card) {
    const R = dash.data('rb_profiles'), B = dash.data('runs_by_box'); if (R.status !== 'ok') return;
    const my = mine(), rows = R.data.filter((r) => !isNaN(num(r.stuff_rate)) && !isNaN(num(r.explosive_rate)));
    const [plot, plot2] = card.querySelectorAll('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 12, r: 24, b: 48, l: 52 });
    const x = d3.scaleLinear().domain(d3.extent(rows, (r) => +r.stuff_rate)).nice().range([0, f.iw]);
    const y = d3.scaleLinear().domain(d3.extent(rows, (r) => +r.explosive_rate)).nice().range([f.ih, 0]);
    const g = axes(f, x, y, { xTitle: 'Stuffed at or behind the line →', yTitle: 'Explosive runs (10+ yds) →', xf: '.0%', yf: '.0%' });
    g.append('line').attr('class', 'ref').attr('x1', x(d3.median(rows, (r) => +r.stuff_rate))).attr('x2', x(d3.median(rows, (r) => +r.stuff_rate))).attr('y1', 0).attr('y2', f.ih);
    g.append('line').attr('class', 'ref').attr('y1', y(d3.median(rows, (r) => +r.explosive_rate))).attr('y2', y(d3.median(rows, (r) => +r.explosive_rate))).attr('x1', 0).attr('x2', f.iw);
    quads(g, f, [['tl', 'Big plays, rarely stuffed'], ['br', 'Grinding']]);
    const rr = d3.scaleSqrt().domain([0, d3.max(rows, (r) => +r.proj_rush_yds) || 100]).range([3, 11]);
    const best = new Set(rows.slice().sort((a, b) => (+b.explosive_rate - +b.stuff_rate) - (+a.explosive_rate - +a.stuff_rate)).slice(0, 6).map((r) => r.key));
    const pts = rows.map((r) => ({ id: r.key, x: x(+r.stuff_rate), y: y(+r.explosive_rate), r: rr(+r.proj_rush_yds || 0), c: 'var(--nf-pos-RB)', fo: 0.75, mine: my.has(r.key), d: r,
      label: best.has(r.key) || my.has(r.key) ? r.key.replace(/ \(.+\)$/, '') : null }));
    scatter(card, f, g, pts, { tip: (p) => '<b>' + esc(p.d.key) + '</b>' + row('Opponent', esc(p.d.opp)) + row('Yards / carry', f1(+p.d.ypc)) + row('Explosive', pct(+p.d.explosive_rate)) + row('Stuffed', pct(+p.d.stuff_rate))
      + row('EPA / carry', sgn2(+p.d.epa_per_carry)) + row('Goal-line share', pct(+p.d.goal_line_share)) + row('Opp. explosive allowed', pct(+p.d.opp_explosive_allowed)) + row('Proj. rush yds', f1(+p.d.proj_rush_yds)) });
    if (B.status === 'ok' && plot2) {
      const f2 = frame(plot2, { t: 8, r: 16, b: 28, l: 84 }), b = B.data;
      const yb = d3.scaleBand().domain(b.map((r) => r.box_bucket)).range([0, f2.ih]).padding(0.28);
      const xb = d3.scaleLinear().domain([0, d3.max(b, (r) => +r.ypc) * 1.15]).range([0, f2.iw]);
      const g2 = f2.svg.append('g').attr('transform', `translate(${f2.m.l},${f2.m.t})`);
      g2.append('g').call(d3.axisLeft(yb).tickSize(0).tickPadding(10).tickFormat((t) => t + ' in box')).call((a) => a.select('.domain').remove());
      const bars = g2.selectAll('rect').data(b).join('rect').attr('x', 0).attr('y', (r) => yb(r.box_bucket)).attr('height', yb.bandwidth()).attr('width', (r) => xb(+r.ypc)).attr('rx', 3)
        .attr('fill', (r, i) => (i === 0 ? 'var(--nf-pos-RB)' : 'rgba(238,240,245,' + (0.5 - i * 0.07) + ')')).style('cursor', 'default');
      g2.selectAll('text.v').data(b).join('text').attr('class', 'lab strong').attr('x', (r) => xb(+r.ypc) + 6).attr('y', (r) => yb(r.box_bucket) + yb.bandwidth() / 2 + 4).text((r) => f1(+r.ypc) + ' yds / carry');
      bars.on('mousemove', (ev, r) => { const [px, py] = d3.pointer(ev, f2.plot); showTip(f2, '<b>' + esc(r.box_bucket) + ' defenders in the box</b>' + row('Runs', d3.format(',')(+r.runs)) + row('Yards / carry', f1(+r.ypc)) + row('Explosive', pct(+r.explosive_rate)) + row('Stuffed', pct(+r.stuff_rate)) + row('EPA / run', sgn2(+r.epa_per_run)), px, py); })
        .on('mouseleave', () => hideTip(f2));
    }
    side.innerHTML = '<p class="muted">Dot size is this week\'s projected rushing yards. League-wide runs since 2017 below: every extra defender in the box costs about half a yard a carry.</p>';
  }

  // ========== 8. Weather
  function weather(card) {
    const W = dash.data('weather_players'); if (W.status !== 'ok') return;
    const type = seg(card, 'type'), rows = W.data.filter((r) => r.condition_type === type && ['QB', 'RB', 'WR', 'TE'].includes(r.position));
    const conds = [...new Set(rows.map((r) => r.condition))];
    const order = { Wind: (c) => parseInt(c), Temperature: (c) => parseInt(c), Precipitation: (c) => ['Dome / closed roof', 'Rain', 'Snow'].indexOf(c) };
    conds.sort((a, b) => (order[type] || (() => 0))(a) - (order[type] || (() => 0))(b));
    const sl = card.querySelector('input[type="range"]'), ticks = card.querySelector('.v2-ticks');
    if (sl.max != conds.length - 1 || card._wType !== type) { sl.max = conds.length - 1; sl.value = card._wType !== type ? (type === 'Precipitation' ? Math.max(0, conds.indexOf('Rain')) : conds.length - 1) : sl.value; card._wType = type; }
    sl.oninput = () => weather(card);
    const cur = conds[+sl.value] || conds[0];
    ticks.innerHTML = conds.map((c) => '<span aria-current="' + (c === cur) + '">' + esc(c) + '</span>').join('');
    const data = ['QB', 'RB', 'WR', 'TE'].map((p) => rows.find((r) => r.position === p && r.condition === cur)).filter(Boolean);
    const plot = card.querySelector('.v2-plot'), f = frame(plot, { t: 8, r: 64, b: 48, l: 44 });
    const lim = Math.max(2, d3.max(rows, (r) => Math.abs(+r.vs_model_no_weather) + 1.96 * (+r.vs_model_no_weather_se || 0)));
    const x = d3.scaleLinear().domain([-lim, lim]).nice().range([0, f.iw]), y = d3.scaleBand().domain(['QB', 'RB', 'WR', 'TE']).range([0, f.ih]).padding(0.35);
    const g = f.svg.append('g').attr('transform', `translate(${f.m.l},${f.m.t})`);
    g.append('g').attr('class', 'grid').attr('transform', `translate(0,${f.ih})`).call(d3.axisBottom(x).ticks(6, '+.0f').tickSize(-f.ih).tickPadding(8)).call((a) => a.selectAll('.tick line').attr('stroke', 'var(--cds-chart-grid)'));
    g.append('g').call(d3.axisLeft(y).tickSize(0).tickPadding(12)).call((a) => a.select('.domain').remove()).selectAll('text').style('fill', 'var(--color-fg)').style('font-size', '13px');
    g.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', 0).attr('y2', f.ih).attr('stroke', 'rgba(238,240,245,0.4)');
    g.append('text').attr('class', 'axis-title').attr('x', f.iw).attr('y', f.ih + 40).attr('text-anchor', 'end').text('PPR vs the model without weather →');
    const bars = g.selectAll('g.b').data(data, (d) => d.position).join('g').attr('class', 'b');
    bars.append('rect').attr('y', (d) => y(d.position)).attr('height', y.bandwidth()).attr('rx', 3)
      .attr('x', (d) => x(Math.min(0, +d.vs_model_no_weather))).attr('width', (d) => Math.abs(x(+d.vs_model_no_weather) - x(0)))
      .attr('fill', (d) => POS_C[d.position]).attr('fill-opacity', 0.85);
    bars.append('line').attr('y1', (d) => y(d.position) + y.bandwidth() / 2).attr('y2', (d) => y(d.position) + y.bandwidth() / 2)
      .attr('x1', (d) => x(+d.vs_model_no_weather - 1.96 * +d.vs_model_no_weather_se)).attr('x2', (d) => x(+d.vs_model_no_weather + 1.96 * +d.vs_model_no_weather_se)).attr('stroke', 'var(--color-fg)').attr('stroke-width', 1.5);
    bars.append('text').attr('class', 'lab strong').attr('x', (d) => x(Math.max(0, +d.vs_model_no_weather + 1.96 * +d.vs_model_no_weather_se)) + 8).attr('y', (d) => y(d.position) + y.bandwidth() / 2 + 4)
      .text((d) => sgn1(+d.vs_model_no_weather) + ' · ' + d3.format(',')(+d.player_games) + ' games');
    bars.on('mousemove', (ev, d) => { const [px, py] = d3.pointer(ev, f.plot); showTip(f, '<b>' + d.position + ' · ' + esc(d.condition) + '</b>' + row('Average PPR', f1(+d.avg_ppr)) + row('vs model without weather', sgn1(+d.vs_model_no_weather)) + row('vs recent form', sgn1(+d.vs_recent_form)) + row('Player games', d3.format(',')(+d.player_games)), px, py); })
      .on('mouseleave', () => hideTip(f));
  }

  // ========== 9. League luck
  function luck(card) {
    const L = dash.data('leagues'), S = dash.data('league_schedule'), ST = dash.data('league_standings'); if ([L, S, ST].some((d) => d.status !== 'ok')) return;
    const sel = card.querySelector('[data-name="league"]');
    if (sel.options.length !== L.data.length) { sel.replaceChildren(...L.data.map((l) => new Option(l.league, l.league_id))); sel.onchange = () => { card._userPick = true; luck(card); }; }
    if (!card._userPick) sel.value = String(leagueId() || L.data[0].league_id);
    const lid = sel.value, lg = L.data.find((l) => String(l.league_id) === lid) || L.data[0];
    const games = S.data.filter((r) => String(r.league_id) === lid && r.status === 'final');
    const teams = ST.data.filter((r) => String(r.league_id) === lid), name = new Map(teams.map((t) => [String(t.team_id), t.team]));
    const exp = new Map(), byW = d3.group(games, (r) => +r.week);
    byW.forEach((gs) => {
      const sc = []; gs.forEach((m) => { sc.push([String(m.team1), +m.points1], [String(m.team2), +m.points2]); });
      sc.forEach(([t, p]) => { const beat = sc.filter(([u, q]) => u !== t && q < p).length + 0.5 * sc.filter(([u, q]) => u !== t && q === p).length; exp.set(t, (exp.get(t) || 0) + beat / (sc.length - 1)); });
    });
    const pts0 = teams.map((t) => ({ t, ex: exp.get(String(t.team_id)) || 0, w: +t.wins + 0.5 * (+t.ties || 0) }));
    const plot = card.querySelector('.v2-plot'), side = card.querySelector('.v2-side');
    const f = frame(plot, { t: 12, r: 24, b: 48, l: 48 });
    const hi = Math.ceil(d3.max(pts0, (p) => Math.max(p.ex, p.w)) + 0.5);
    const x = d3.scaleLinear().domain([0, hi]).range([0, f.iw]), y = d3.scaleLinear().domain([0, hi]).range([f.ih, 0]);
    const g = axes(f, x, y, { xTitle: 'Wins if you played everyone every week →', yTitle: 'Actual wins →' });
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('y1', f.ih).attr('x2', f.iw).attr('y2', 0);
    quads(g, f, [['tl', 'Lucky'], ['br', 'Robbed']]);
    const me = String(lg.my_team);
    const pts = pts0.map((p) => ({ id: String(p.t.team_id), x: x(p.ex), y: y(p.w), r: 7, d: p, mine: String(p.t.team_id) === me, c: p.w - p.ex > 1 ? 'var(--color-ok)' : p.w - p.ex < -1 ? 'var(--color-bad)' : 'var(--v2-fg-2)', fo: 0.85, label: p.t.team }));
    scatter(card, f, g, pts, { tip: (p) => '<b>' + esc(p.d.t.team) + '</b>' + row('Record', p.d.t.wins + '-' + p.d.t.losses + (+p.d.t.ties ? '-' + p.d.t.ties : '')) + row('All-play wins', f1(p.d.ex)) + row('Luck', sgn1(p.d.w - p.d.ex) + ' wins')
      + row('Points for', f1(+p.d.t.points_for)) + row('Points against', f1(+p.d.t.points_against)) });
    const sorted = pts0.slice().sort((a, b) => (b.w - b.ex) - (a.w - a.ex)), mine1 = pts0.find((p) => String(p.t.team_id) === me);
    side.innerHTML = (mine1 ? '<h3>' + esc(mine1.t.team) + '</h3><div class="v2-big">' + sgn1(mine1.w - mine1.ex) + ' wins</div><p class="muted">' + (mine1.w - mine1.ex >= 0 ? 'more than your scoring earned' : 'fewer than your scoring earned') + ' over ' + byW.size + ' weeks</p>' : '')
      + '<h3>Luckiest</h3><ul>' + sorted.slice(0, 3).map((p) => '<li>' + esc(p.t.team) + '<i>' + sgn1(p.w - p.ex) + '</i></li>').join('') + '</ul>'
      + '<h3>Most robbed</h3><ul>' + sorted.slice(-3).reverse().map((p) => '<li>' + esc(p.t.team) + '<i>' + sgn1(p.w - p.ex) + '</i></li>').join('') + '</ul>';
  }

  // ---------- drawing
  const DRAW = { 'ch-defense': defense, 'ch-receivers': receivers, 'ch-river': river, 'ch-vegas': vegas, 'ch-hype': hype, 'ch-coach': coach, 'ch-run': run, 'ch-weather': weather, 'ch-luck': luck };
  function drawOne(id) { const card = document.getElementById(id); if (!card || !visible()) return; try { DRAW[id](card); } catch (e) { console.error(id, e); } }
  function draw() { if (visible()) Object.keys(DRAW).forEach(drawOne); }
  let t = null; const soon = () => { clearTimeout(t); t = setTimeout(draw, 60); };
  window.addEventListener('resize', soon);
  dash.onData(soon);
  document.addEventListener('change', (ev) => { if (ev.target && ev.target.id === 'fo-league') soon(); });
  window.addEventListener('fo:league', soon);
  root.querySelector('#ch-river .v2-find').addEventListener('input', () => drawOne('ch-river'));
  loadExtra('props_model_v5.csv');
  window.v2Charts = { draw };
})();
