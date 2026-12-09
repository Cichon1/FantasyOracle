// Fantasy Oracle v2 (Broadcast preview): the wire ticker along the bottom.
// Trending adds come from Sleeper (trending.csv), injury lines from the injury news file the pipeline keeps.
(() => {
  const track = document.getElementById('v2-ticker-track');
  if (!track || !window.dash) return;
  const esc = (t) => String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const big = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'K' : String(n));
  let sig = '';
  function draw() {
    const T = dash.data('trending'), N = dash.data('injury_news');
    if (T.status !== 'ok' && N.status !== 'ok') return;
    const items = [];
    if (T.status === 'ok') {
      T.data.filter((r) => ['QB', 'RB', 'WR', 'TE'].includes(r.pos)).sort((a, b) => +b.adds_24h - +a.adds_24h).slice(0, 10)
        .forEach((r) => items.push({ k: 'add', html: '<b>' + esc(r.player) + '</b><span class="tag">' + esc(r.pos + ' ' + r.team) + '</span><em class="up">+' + big(+r.adds_24h) + ' adds</em>' }));
    }
    if (N.status === 'ok') {
      N.data.slice().sort((a, b) => String(b.news_date).localeCompare(String(a.news_date))).slice(0, 10).forEach((r) => {
        const st = String(r.status || ''), cls = /out|reserve|ir\b|suspend/i.test(st) ? 'out' : 'q';
        const back = +r.out_through_week ? ' · out through Wk ' + Math.round(+r.out_through_week) : '';
        items.push({ k: 'inj', html: '<b>' + esc(r.player) + '</b><span class="tag">' + esc(r.position + ' ' + r.team) + '</span><em class="' + cls + '">' + esc(st) + back + '</em>' });
      });
    }
    // alternate adds and injuries so the wire reads as one feed
    const a = items.filter((x) => x.k === 'add'), b = items.filter((x) => x.k === 'inj'), mix = [];
    for (let i = 0; i < Math.max(a.length, b.length); i++) { if (a[i]) mix.push(a[i]); if (b[i]) mix.push(b[i]); }
    const html = mix.map((x) => '<span>' + x.html + '</span>').join('');
    if (html === sig) return; sig = html;
    track.innerHTML = html + html.replace(/<span>/g, '<span aria-hidden="true">');   // doubled for a seamless loop
    requestAnimationFrame(() => { track.style.setProperty('--v2-dur', Math.max(40, track.scrollWidth / 2 / 60) + 's'); });
  }
  dash.onData(draw); draw();
})();
