import { lapTime, paramsAt } from './strategist.js'

const $ = s => document.querySelector(s)
const app = $('#app')
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))
const TYRE = { S: 'var(--soft)', M: 'var(--medium)', H: 'var(--hard)', I: 'var(--inter)', W: 'var(--wet)', '?': '#555' }
const FULL = { SOFT: 'S', MEDIUM: 'M', HARD: 'H', INTERMEDIATE: 'I', WET: 'W' }
const CLASS_LABEL = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9+', 'DNF']
const fmt = (x, d = 1) => x === null || x === undefined || Number.isNaN(x) ? '–' : Number(x).toFixed(d)
const pct = x => Math.round(x * 100) + '%'

let seasons = null, season = null              // every season's summary, and the one on screen
const latest = () => seasons.at(-1).year
const cache = new Map()
let view = { race: null, lap: 1, sel: null, playing: false, speed: 1, live: true, chat: [], timer: null, reqId: 0, worker: null }

async function getJSON(url) {
  if (cache.has(url)) return cache.get(url)
  const res = await fetch(url)
  if (!res.ok) throw Error(`Could not load ${url}`)
  const data = await res.json()
  cache.set(url, data)
  return data
}

async function useSeason(year) {
  seasons = seasons || await getJSON('data/seasons.json')
  const y = seasons.some(s => s.year === +year) ? +year : latest()
  season = await getJSON(`data/${y}/season.json`)
}
const span = ([a, b]) => a === b ? String(a) : `${a}–${String(b).slice(2)}`
const yearTabs = page => `<nav class="years" aria-label="Season">${[...seasons].reverse().map(s => `<a href="#/${page}/${s.year}" ${s.year === season.year ? 'class="on" aria-current="page"' : ''}>${s.year}</a>`).join('')}</nav>`

function navOn(name) { document.querySelectorAll('[data-nav]').forEach(a => a.classList.toggle('on', a.dataset.nav === name)) }

async function route() {
  stop()
  const h = location.hash || '#/'
  try {
    const m = h.match(/^#\/race\/(?:(\d{4})\/)?(\d{1,2})(?:\/(\w+))?(?:\/(\d+))?/)
    if (m) { await useSeason(m[1] || 2025); return await raceView(m[2], m[3], m[4] && +m[4]) }   // links from before other seasons existed mean 2025
    await useSeason(h.match(/^#\/(?:season|model)\/(\d{4})/)?.[1])
    if (h.startsWith('#/model')) return await modelView()
    if (h.startsWith('#/cards')) return await cardsView(h.split('/')[2])
    if (h.startsWith('#/types')) return await typesView()
    if (h.startsWith('#/drivers')) return await driversView(h.split('/')[2])
    seasonView()
  } catch (err) {
    app.innerHTML = `<div class="empty">${esc(err.message)}</div>`
  }
  window.scrollTo(0, 0)
}
window.addEventListener('hashchange', route)

/* ---------------- season ---------------- */
function avg(rows, k) { return rows.length ? rows.reduce((a, b) => a + b[k], 0) / rows.length : NaN }

const row = k => season.board.find(b => b.key === k)

function seasonView() {
  navOn('season')
  const e = row('ensemble'), v1 = row('v1'), base = row('persist10'), n = season.perRace.length, fin = season.finish
  app.innerHTML = `
  <section class="hero">
    <div>${yearTabs('season')}<h3>${season.year} season · ${season.races.length} races</h3>
      <h1>${season.crossFitted ? `Every ${season.year} race, forecast by a model that never saw it.` : `Every ${season.year} race, forecast before the model saw it.`}</h1>
      <p class="lead">A neural network that watches all ${season.cars} cars at once, ${season.crossFitted ? `trained here on other ${season.year} races, because this is the first season in the data` : `trained on ${span([seasons[0].year, season.year - 1])} and then walked through ${season.year} one race at a time`}. Open any race, scrub to any lap, and see who it thinks will win, where each car will be in ten laps, and when to pit.</p>
    </div>
    <div class="kpis">
      <div class="kpi"><small>Beats v1 in</small><b>${v1.racesWon} of ${n}</b><span>unseen races, on log loss</span></div>
      <div class="kpi"><small>Log loss, 10 laps ahead</small><b>${fmt(e.logLoss, 3)}</b><span>v1 ${fmt(v1.logLoss, 3)} · nobody moves ${fmt(base.logLoss, 3)}</span></div>
      <div class="kpi"><small>Right position, 10 laps ahead</small><b>${pct(e.accuracy)}</b><span>P1 to P8 each, P9 and below as one group</span></div>
      <div class="kpi"><small>Halfway favourite wins</small><b>${pct(fin.favouriteWins[2])}</b><span>the car leading at halfway wins ${pct(fin.leaderWins[2])}</span></div>
    </div>
  </section>
  <section class="section"><div class="head"><h2>Races</h2><span class="muted">Open a race, scrub to any lap, click a driver</span></div>
    <div class="cards">${season.races.map(card).join('')}</div>
    ${season.year === 2021 ? '<p class="note">Belgium is left out: it ran only a few laps behind the safety car, so there is nothing to forecast.</p>' : ''}
  </section>
  <section class="section"><div class="head"><h2>All seasons</h2><span class="muted">Position 10 laps ahead · log loss, lower is better</span></div>
    <div class="panel" style="overflow:auto"><table class="tbl seasons"><tr><th>Season</th><th>Races</th><th>Laps driven</th><th>This engine</th><th>v1</th><th>Nobody moves</th><th>Beats v1 in</th></tr>${[...seasons].reverse().map(s => `<tr><td><a href="#/season/${s.year}">${s.year}</a></td><td>${s.races}</td><td>${s.laps.toLocaleString('en')}</td><td class="win">${fmt(s.logLoss, 3)}</td><td>${fmt(s.v1, 3)}</td><td>${fmt(s.still, 3)}</td><td>${s.beatsV1} of ${s.scored}</td></tr>`).join('')}</table></div>
  </section>`
}

function card(r) {
  const w = r.winner
  return `<a class="card" href="#/race/${season.year}/${r.slug}">
    <div class="tags">${r.wet ? '<span class="tag wet">WET</span>' : ''}${r.sc ? `<span class="tag sc">SC ${r.sc}</span>` : ''}</div>
    <div class="rd">R${String(r.round).padStart(2, '0')} · ${new Date(r.date + 'T12:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}</div>
    <div class="nm">${esc(r.name)}</div><div class="loc">${esc(r.location)}, ${esc(r.country)} · ${r.laps} laps</div>
    ${w ? `<div class="win"><i style="background:${esc(w.color)}"></i>${esc(w.name)}<span class="muted">${esc(w.team)}</span></div>` : ''}
  </a>`
}

/* ---------------- race ---------------- */
function rowsAt(lap) { return view.race.laps[lap] || [] }
function driver(code) { return view.race.drivers.find(d => d.code === code) }
function color(code) { return driver(code)?.color || '#888' }

async function raceView(slug, code, lap) {
  navOn('season')
  app.innerHTML = '<div class="spin">Loading race…</div>'
  const race = await getJSON(`data/${season.year}/races/${slug}.json`)
  view.race = race
  view.slug = slug
  view.lap = Math.min(lap || Math.max(...Object.keys(race.params).map(Number).filter(k => k <= Math.round(race.totalLaps * 0.4)), 3), race.lastLap)
  view.sel = code || rowsAt(view.lap)[0]?.[0]
  view.worker = view.worker || new Worker('js/worker.js', { type: 'module' })
  view.worker.postMessage({ type: 'behaviour', behaviour: await getJSON(`data/${season.year}/behaviour.json`) })   // learned from other seasons only
  view.worker.postMessage({ type: 'race', race })
  view.chat = []
  view.worker.onmessage = e => {
    if (e.data.type === 'answer') return showAnswer(e.data)
    if (e.data.id === view.reqId) renderAdvice(e.data.res)
  }
  const winner = race.drivers.find(d => d.finish === 1)
  app.innerHTML = `
  <div class="racehead"><div><a class="back" href="#/season/${season.year}">← ${season.year} season</a><h1 style="font-size:clamp(28px,3.6vw,44px);margin-top:6px">${esc(race.name)}</h1>
    <div class="meta">Round ${race.round} · ${esc(race.location)}, ${esc(race.country)} · ${esc(race.date)} · ${race.totalLaps} laps${race.lastLap < race.totalLaps - 2 ? `<span class="spoiler">, cut short after ${race.lastLap}</span>` : ''}${winner ? `<span class="spoiler"> · Won by ${esc(winner.name)}</span>` : ''}</div></div>
  </div>
  <div class="controls">
    <button class="play" id="play" aria-label="Play replay">${icon('play')}</button>
    <div class="lapno" id="lapno"></div>
    <input type="range" id="lap" min="1" max="${race.lastLap}" value="${view.lap}" aria-label="Lap">
    <div class="speed" id="speed">${[1, 2, 4].map(s => `<button data-s="${s}" class="${s === view.speed ? 'on' : ''}">${s}×</button>`).join('')}</div>
    <label class="live" title="Hide everything after this lap"><input type="checkbox" id="live" ${view.live ? 'checked' : ''}>Hide the future</label>
    <span id="state"></span><span id="wx"></span>
  </div>
  <div class="racegrid">
    <div class="panel tower" id="tower"></div>
    <div class="charts">
      <div class="panel chart"><h3>Chance of winning, lap by lap</h3><div id="winChart"></div><p class="note">Each point uses only laps already driven, from a model that had not seen this race.</p></div>
      <div class="panel chart"><h3>Positions</h3><div id="posChart"></div><div class="legend"><span><i style="background:rgba(255,176,32,.25)"></i>Safety Car</span><span><i style="background:rgba(212,160,23,.13)"></i>Virtual Safety Car</span><span><i style="background:rgba(45,140,255,.25)"></i>Rain</span></div></div>
      <div class="panel chart"><h3 id="paceTitle">Lap times vs pace model</h3><div id="paceChart"></div><div class="legend"><span><i style="background:var(--text)"></i>Actual lap</span><span><i style="background:var(--accent)"></i>Model, fitted on laps so far</span></div></div>
      <div class="panel chart"><h3>Tyre strategies</h3><div id="tyreChart"></div><div class="legend">${['SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET'].map(c => `<span><i style="background:${TYRE[FULL[c]]}"></i>${c[0] + c.slice(1).toLowerCase()}</span>`).join('')}</div></div>
      <div class="panel chart"><h3>Weather</h3><div id="wxChart"></div><div class="legend"><span><i style="background:var(--accent)"></i>Track °C</span><span><i style="background:#8fa3b8"></i>Air °C</span><span><i style="background:rgba(45,140,255,.5)"></i>Field on wet tyres</span></div></div>
    </div>
    <div class="side">
      <div class="panel ask" id="ask"><h3>Ask the pit wall</h3>
        <div id="log" aria-live="polite"></div>
        <div class="chips" id="chips"></div>
        <form id="askform"><input id="q" autocomplete="off" maxlength="200" aria-label="Ask about strategy"><button aria-label="Ask">Ask</button></form>
      </div>
      <div class="panel" id="strat"></div>
      <div class="panel" id="fc"></div>
    </div>
  </div>`
  $('#lap').oninput = e => { stop(); setLap(+e.target.value) }
  $('#live').onchange = e => { view.live = e.target.checked; document.body.classList.toggle('livemode', view.live); drawStatic(); drawCursor(); renderForecast(); requestAdvice() }
  document.body.classList.toggle('livemode', view.live)
  $('#askform').onsubmit = e => { e.preventDefault(); const t = $('#q').value.trim(); if (t) ask(t); $('#q').value = '' }
  $('#chips').onclick = e => { const b = e.target.closest('button'); if (b) ask(b.textContent) }
  $('#play').onclick = () => view.playing ? stop() : play()
  $('#speed').onclick = e => { const b = e.target.closest('button'); if (!b) return; view.speed = +b.dataset.s; document.querySelectorAll('#speed button').forEach(x => x.classList.toggle('on', x === b)); if (view.playing) { stop(); play() } }
  document.onkeydown = e => {
    if (!view.race || e.target.matches('input,textarea')) return
    if (e.key === 'ArrowRight') { stop(); setLap(view.lap + 1) }
    if (e.key === 'ArrowLeft') { stop(); setLap(view.lap - 1) }
    if (e.key === ' ') { e.preventDefault(); view.playing ? stop() : play() }
  }
  drawStatic()
  setLap(view.lap, true)
}

function icon(n) {
  return n === 'play' ? '<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 1.5v11l9-5.5z" fill="currentColor"/></svg>'
    : '<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 2h3v10H3zM8 2h3v10H8z" fill="currentColor"/></svg>'
}

function play() {
  if (view.lap >= view.race.lastLap) setLap(1)
  view.playing = true
  $('#play').innerHTML = icon('pause')
  view.timer = setInterval(() => {
    if (view.lap >= view.race.lastLap) return stop()
    setLap(view.lap + 1)
  }, 700 / view.speed)
  renderStrat(null, true)
}
function stop() {
  if (view.timer) clearInterval(view.timer)
  view.timer = null
  if (view.playing) { view.playing = false; const b = $('#play'); if (b) b.innerHTML = icon('play'); requestAdvice() }
}

function setLap(lap, first = false) {
  const race = view.race
  lap = Math.max(1, Math.min(race.lastLap, lap))
  view.lap = lap
  $('#lap').value = lap
  $('#lapno').textContent = `Lap ${lap} / ${race.totalLaps}`
  const st = race.state[lap] || 'GREEN'
  $('#state').innerHTML = `<span class="chip ${st}">${st === 'GREEN' ? 'Green flag' : st === 'SC' ? 'Safety Car' : st === 'VSC' ? 'Virtual SC' : st === 'RED' ? 'Red flag' : 'Yellow'}</span>`
  const w = race.weather.find(x => x.lap === lap)
  $('#wx').innerHTML = w ? `<span class="chip ${w.rain ? 'rain' : ''}">${w.rain ? 'Rain · ' : ''}Track ${fmt(w.track, 0)}° · Air ${fmt(w.air, 0)}°</span>` : ''
  if (!rowsAt(lap).some(r => r[0] === view.sel)) view.sel = view.sel || rowsAt(lap)[0]?.[0]
  history.replaceState(null, '', `#/race/${season.year}/${view.slug}/${view.sel}/${lap}`)
  if (view.live) drawStatic()
  renderTower(); drawCursor(); renderForecast(); renderChips()
  if (!view.playing) requestAdvice(first)
}

function select(code) {
  view.sel = code
  history.replaceState(null, '', `#/race/${season.year}/${view.slug}/${code}/${view.lap}`)
  renderTower(); drawStatic(); drawCursor(); renderForecast(); renderChips(); requestAdvice()
}

function renderTower() {
  const rows = rowsAt(view.lap)
  const running = new Set(rows.map(r => r[0]))
  const out = view.race.drivers.filter(d => !running.has(d.code)).sort((a, b) => a.code < b.code ? -1 : 1)
  $('#tower').innerHTML = rows.map(r => {
    const [code, pos, gap, , , tyre, age, pin, , stops] = r
    const g = pos === 1 ? 'Leader' : gap === null ? '' : '+' + fmt(gap, 1)
    return `<button class="row ${code === view.sel ? 'sel' : ''}" data-code="${code}"><span class="p">${pos ?? '–'}</span><i style="background:${esc(color(code))}"></i><span class="c">${esc(code)}${pin ? '<span class="pitflag">PIT</span>' : ''}</span><span class="g">${g}</span><span class="ty"><span class="tyre ${tyre}">${tyre}</span>${age ?? ''}</span></button>`
  }).join('') + out.map(d => `<div class="row out"><span class="p">–</span><i style="background:${esc(d.color)}"></i><span class="c">${esc(d.code)}</span><span class="g">OUT</span><span></span></div>`).join('')
  $('#tower').querySelectorAll('button.row').forEach(b => b.onclick = () => select(b.dataset.code))
}

/* charts */
const W = 900
const limit = () => view.live ? view.lap : view.race.lastLap      // last lap the page may show
function shade(x, y0, h) {
  const race = view.race, parts = []
  for (let l = 1; l <= limit(); l++) {
    const s = race.state[l]
    if (s === 'SC' || s === 'VSC') parts.push(`<rect x="${x(l - 0.5)}" y="${y0}" width="${x(l + 0.5) - x(l - 0.5)}" height="${h}" fill="${s === 'SC' ? 'rgba(255,176,32,.16)' : 'rgba(212,160,23,.08)'}"/>`)
    const w = race.weather.find(z => z.lap === l)
    if (w?.rain) parts.push(`<rect x="${x(l - 0.5)}" y="${y0}" width="${x(l + 0.5) - x(l - 0.5)}" height="4" fill="rgba(45,140,255,.7)"/>`)
  }
  return parts.join('')
}

function drawStatic() {
  const race = view.race, T = race.totalLaps, n = race.drivers.length, E = limit()
  // Positions
  {
    const H = 340, L = 34, R = 44, top = 10, bot = 24
    const x = l => L + (l - 1) / (T - 1) * (W - L - R), y = p => top + (p - 1) / (n - 1) * (H - top - bot)
    const lines = race.drivers.map(d => {
      const pts = []
      for (let l = 1; l <= E; l++) { const r = rowsAt(l).find(z => z[0] === d.code); if (r && r[1]) pts.push(`${x(l).toFixed(1)},${y(r[1]).toFixed(1)}`) }
      const sel = d.code === view.sel
      return `<polyline data-code="${d.code}" points="${pts.join(' ')}" fill="none" stroke="${esc(d.color)}" stroke-width="${sel ? 3.2 : 1.4}" opacity="${sel ? 1 : 0.55}" style="cursor:pointer"/>`
    })
    const selIdx = race.drivers.findIndex(d => d.code === view.sel)
    if (selIdx >= 0) lines.push(lines.splice(selIdx, 1)[0])
    const ticks = [1, 5, 10, 15, 20].filter(p => p <= n).map(p => `<text x="${L - 8}" y="${y(p) + 4}" text-anchor="end">P${p}</text>`).join('')
    const xt = []; for (let l = 10; l <= T; l += 10) xt.push(`<text x="${x(l)}" y="${H - 6}" text-anchor="middle">${l}</text>`)
    const ends = race.drivers.map(d => { const r = rowsAt(E).find(z => z[0] === d.code); return r && r[1] ? `<text x="${W - R + 6}" y="${y(r[1]) + 4}" fill="${esc(d.color)}" style="fill:${esc(d.color)}">${d.code}</text>` : '' }).join('')
    $('#posChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" id="posSvg">${shade(x, top, H - top - bot)}${ticks}${xt.join('')}${lines.join('')}${ends}<line id="cur1" y1="${top}" y2="${H - bot}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
    $('#posSvg').querySelectorAll('polyline').forEach(p => p.onclick = () => select(p.dataset.code))
  }
  drawWin()
  // Tyres
  {
    const spot = c => rowsAt(E).find(z => z[0] === c)?.[1] ?? 99
    const order = [...race.drivers].sort((a, b) => view.live ? spot(a.code) - spot(b.code) || (a.code < b.code ? -1 : 1) : (a.finish ?? 99) - (b.finish ?? 99))
    const rh = 15, H = order.length * rh + 26, L = 44, R = 10
    const x = l => L + (l - 1) / T * (W - L - R)
    const bars = order.map((d, i) => {
      const st = race.stints.filter(s => s.Driver === d.code && s.Start <= E).map(s => ({ ...s, End: Math.min(s.End, E) }))
      return `<text x="${L - 6}" y="${i * rh + 12}" text-anchor="end" style="${d.code === view.sel ? 'fill:#fff;font-weight:700' : ''}">${d.code}</text>` + st.map(s =>
        `<rect x="${x(s.Start)}" y="${i * rh + 2}" width="${Math.max(1, x(s.End + 1) - x(s.Start) - 1.5)}" height="${rh - 4}" rx="3" fill="${TYRE[FULL[s.Compound]] || '#555'}" opacity="${d.code === view.sel ? 1 : 0.75}"><title>${d.code} ${s.Compound} laps ${s.Start}–${s.End}</title></rect>`).join('')
    }).join('')
    const xt = []; for (let l = 10; l <= T; l += 10) xt.push(`<text x="${x(l)}" y="${H - 4}" text-anchor="middle">${l}</text>`)
    $('#tyreChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}${xt.join('')}<line id="cur2" y1="0" y2="${H - 18}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
  }
  // Weather
  {
    const H = 150, L = 34, R = 10, top = 10, bot = 22
    const w = race.weather.filter(z => z.lap <= E)
    const temps = w.flatMap(z => [z.track, z.air]).filter(v => v !== null)
    const lo = Math.floor(Math.min(...temps) - 2), hi = Math.ceil(Math.max(...temps) + 2)
    const x = l => L + (l - 1) / (T - 1) * (W - L - R), y = v => top + (hi - v) / (hi - lo) * (H - top - bot)
    const line = k => w.filter(z => z[k] !== null).map(z => `${x(z.lap).toFixed(1)},${y(z[k]).toFixed(1)}`).join(' ')
    const wet = Object.entries(race.wetShare).map(([l, v]) => v > 0 && +l <= E ? `<rect x="${x(+l - 0.5)}" y="${H - bot - v * (H - top - bot)}" width="${x(2) - x(1)}" height="${v * (H - top - bot)}" fill="rgba(45,140,255,.35)"/>` : '').join('')
    const yt = [lo, Math.round((lo + hi) / 2), hi].map(v => `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}°</text>`).join('')
    $('#wxChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${shade(x, top, H - top - bot)}${wet}${yt}<polyline points="${line('air')}" fill="none" stroke="#8fa3b8" stroke-width="1.6"/><polyline points="${line('track')}" fill="none" stroke="var(--accent)" stroke-width="2"/><line id="cur3" y1="${top}" y2="${H - bot}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
  }
  drawPace()
}

function drawWin() {
  const race = view.race, T = race.totalLaps, H = 260, L = 40, R = 44, top = 10, bot = 24
  const x = l => L + (l - 1) / (T - 1) * (W - L - R), y = v => top + (1 - v) * (H - top - bot)
  const at = (l, c) => race.outlook[l]?.[c]?.[0]
  const laps = Object.keys(race.outlook).map(Number).filter(l => l <= limit())
  const peak = race.drivers.map(d => [d, Math.max(...laps.map(l => at(l, d.code) ?? 0))])
  const shown = peak.filter(([d, m]) => m >= 0.06 || d.code === view.sel).map(p => p[0])
  shown.sort((a, b) => (a.code === view.sel) - (b.code === view.sel))
  const seen = {}
  const lines = shown.map(d => {
    const mate = seen[d.color]; seen[d.color] = true       // team mates share a colour: dash the second
    const pts = laps.filter(l => at(l, d.code) !== undefined).map(l => `${x(l).toFixed(1)},${y(at(l, d.code)).toFixed(1)}`)
    return `<polyline data-code="${d.code}" points="${pts.join(' ')}" fill="none" stroke="${esc(d.color)}" stroke-width="${d.code === view.sel ? 3.4 : 2}" ${mate ? 'stroke-dasharray="6 4"' : ''} opacity="${d.code === view.sel ? 1 : 0.8}" style="cursor:pointer"><title>${d.code}</title></polyline>`
  })
  const ends = shown.map(d => [d, at(Math.max(...laps), d.code)]).filter(e => e[1] !== undefined && (e[1] > 0.04 || e[0].code === view.sel)).sort((a, b) => b[1] - a[1])
  let last = -99
  const labels = ends.map(([d, v]) => { last = Math.max(y(v) + 4, last + 12); return `<text x="${W - R + 6}" y="${last}" style="fill:${esc(d.color)}">${d.code}</text>` }).join('')
  const yt = [0, 0.5, 1].map(v => `<text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v * 100}%</text><line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/>`).join('')
  const xt = []; for (let l = 10; l <= T; l += 10) xt.push(`<text x="${x(l)}" y="${H - 6}" text-anchor="middle">${l}</text>`)
  $('#winChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${shade(x, top, H - top - bot)}${yt}${xt.join('')}${lines.join('')}${labels}<line id="cur5" y1="${top}" y2="${H - bot}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
  $('#winChart').querySelectorAll('polyline').forEach(p => p.onclick = () => select(p.dataset.code))
}

function drawPace() {
  const race = view.race, T = race.totalLaps, code = view.sel
  const H = 210, L = 44, R = 10, top = 10, bot = 22
  const actual = [], model = []
  for (let l = 2; l <= limit(); l++) {
    const r = rowsAt(l).find(z => z[0] === code)
    if (!r || r[4] === null) continue
    const p = paramsAt(race, l - 1)
    const clean = !r[7] && !r[8] && race.state[l] === 'GREEN'
    if (clean) actual.push([l, r[4]])
    if (p && clean) {
      const comp = { S: 'SOFT', M: 'MEDIUM', H: 'HARD', I: 'INTERMEDIATE', W: 'WET' }[r[5]]
      model.push([l, lapTime(p, code, comp, r[6] ?? 1, l, race.wetShare[l] ?? 0)])
    }
  }
  if (!actual.length) { $('#paceChart').innerHTML = '<div class="empty">No clean laps for this driver.</div>'; return }
  const vals = [...actual, ...model].map(z => z[1]).sort((a, b) => a - b)
  const lo = vals[Math.floor(vals.length * 0.02)] - 0.5, hi = vals[Math.floor(vals.length * 0.98)] + 0.5
  const x = l => L + (l - 1) / (T - 1) * (W - L - R), y = v => top + (hi - Math.min(hi, Math.max(lo, v))) / (hi - lo) * (H - top - bot)
  const pts = a => a.map(([l, v]) => `${x(l).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  const dots = actual.map(([l, v]) => `<circle cx="${x(l).toFixed(1)}" cy="${y(v).toFixed(1)}" r="2.3" fill="#e9eef3"/>`).join('')
  const err = model.length ? model.map(([l, v]) => { const a = actual.find(z => z[0] === l); return a ? Math.abs(a[1] - v) : null }).filter(v => v !== null) : []
  const mae = err.length ? err.reduce((a, b) => a + b, 0) / err.length : null
  const yt = [lo + 0.5, (lo + hi) / 2, hi - 0.5].map(v => `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v, 1)}</text>`).join('')
  $('#paceTitle').textContent = `${code} lap times vs pace model${mae !== null ? ` · mean error ${fmt(mae, 2)}s` : ''}`
  $('#paceChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${shade(x, top, H - top - bot)}${yt}<polyline points="${pts(model)}" fill="none" stroke="var(--accent)" stroke-width="2"/>${dots}<line id="cur4" y1="${top}" y2="${H - bot}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
}

function drawCursor() {
  const T = view.race.totalLaps, l = view.lap
  const set = (id, L, R, off = 0) => { const e = document.getElementById(id); if (e) { const v = L + (l - 1 + off) / (T - 1 + off * 0) * (W - L - R); e.setAttribute('x1', v); e.setAttribute('x2', v) } }
  set('cur1', 34, 44); set('cur3', 34, 10); set('cur4', 44, 10); set('cur5', 40, 44)
  const e = document.getElementById('cur2'); if (e) { const v = 44 + (l - 0.5) / T * (W - 54); e.setAttribute('x1', v); e.setAttribute('x2', v) }
}

function renderForecast() {
  const race = view.race, code = view.sel, lap = view.lap
  const raw = race.forecast?.[lap]?.[code], o = race.outlook?.[lap]?.[code]
  const probs = o ? `<h3>Race result, from here</h3><div class="probs"><div><small>Win</small><b>${pct(o[0])}</b></div><div><small>Podium</small><b>${pct(o[1])}</b></div><div><small>Points</small><b>${pct(o[2])}</b></div><div><small>Retire</small><b>${pct(o[3])}</b></div></div>
    <p class="note">Chance of stopping in the next 3 laps: ${pct(o[4])}</p>` : ''
  if (!raw) { $('#fc').innerHTML = probs + `<p class="note">${o ? 'Fewer than 10 laps left, so there is no 10-lap forecast.' : 'This driver is not running.'}</p>`; return }
  const later = (race.laps[lap + 10] || []).find(r => r[0] === code)
  const outcome = view.live ? null : later && later[1] ? Math.min(later[1], 9) : driver(code)?.status === 'Retired' ? 10 : null
  const p = raw.slice(0, 10), set = raw[10], mx = Math.max(...p), top = p.indexOf(mx)
  const range = CLASS_LABEL.filter((_, i) => set >> i & 1)
  $('#fc').innerHTML = probs + `<h3 style="margin-top:18px">Position on lap ${lap + 10}</h3>
    <div class="fc">${p.map((v, i) => `<div class="${outcome === i + 1 ? 'hit' : ''} ${set >> i & 1 ? '' : 'faint'}" title="${CLASS_LABEL[i]} ${pct(v)}"><small>${v >= 0.05 ? pct(v) : ''}</small><i style="height:${Math.max(2, v / mx * 60)}px"></i><small>${CLASS_LABEL[i]}</small></div>`).join('')}</div>
    <p class="note">90% range: ${range.join(', ')}. ${outcome ? `Actual: <b style="color:var(--good)">${CLASS_LABEL[outcome - 1]}</b>.` : ''}</p>`
}

/* pit wall assistant */
function renderChips() {
  if (!$('#chips')) return
  const last = driver(view.sel)?.name.split(' ').at(-1) || view.sel
  $('#chips').innerHTML = [`Best strategy for ${last}`, 'What if there is a safety car?', 'Should we stop now?', 'Who can undercut us?'].map(t => `<button type="button">${esc(t)}</button>`).join('')
  $('#q').placeholder = `Paused on lap ${view.lap}. Ask about any driver`
}

function ask(text) {
  if (view.playing) stop()
  const id = view.chat.length
  view.chat.push({ text, lap: view.lap, code: view.sel, res: null })
  view.worker.postMessage({ type: 'ask', lap: view.lap, code: view.sel, text, id })
  renderChat()
}

function showAnswer({ id, res }) { if (view.chat[id]) { view.chat[id].res = res; renderChat() } }

function renderChat() {
  const box = $('#log')
  box.innerHTML = view.chat.map(m => `<div class="msg me"><small>Lap ${m.lap}</small>${esc(m.text)}</div>` + (m.res ? `<div class="msg"><b>${esc(m.res.lead)}</b>${(m.res.lines || []).map(l => `<p>${esc(l)}</p>`).join('')}
    ${(m.res.options || []).map(o => `<div class="opt ${o.tag === 'Best' ? 'top' : ''}"><div><strong>${esc(o.title)}</strong>${o.tag ? `<em>${esc(o.tag)}</em>` : ''}<span>P${fmt(o.expected)}</span></div><p>${esc(o.why)}</p><small>Usually P${o.good}${o.bad !== o.good ? `–P${o.bad}` : ''} · gains places ${pct(o.pGain)} · loses places ${pct(o.pLoss)}</small></div>`).join('')}
    ${m.res.foot ? `<small class="foot">${esc(m.res.foot)}</small>` : ''}</div>` : '<div class="spin">Running the simulations…</div>')).join('')
  const lastQ = box.querySelectorAll('.me'); if (lastQ.length) box.scrollTop = lastQ[lastQ.length - 1].offsetTop - box.offsetTop
}

/* strategist */
let adviseTimer = null
function requestAdvice(now = false) {
  clearTimeout(adviseTimer)
  renderStrat(null)
  adviseTimer = setTimeout(() => {
    view.reqId++
    view.worker.postMessage({ type: 'advise', lap: view.lap, code: view.sel, id: view.reqId })
  }, now ? 0 : 250)
}

function renderStrat(res, paused = false) {
  const d = driver(view.sel)
  const r = rowsAt(view.lap).find(z => z[0] === view.sel)
  const head = `<h3>Pitlane Strategist</h3><div class="driverhead"><i style="background:${esc(d?.color)}"></i><div><b>${esc(d?.name || view.sel)}</b><small>${esc(d?.team || '')}${r ? ` · P${r[1]} · ${{ S: 'Softs', M: 'Mediums', H: 'Hards', I: 'Inters', W: 'Wets' }[r[5]] || ''} ${r[6] ?? ''} laps old` : ''}</small></div></div>`
  if (paused) { $('#strat').innerHTML = head + '<p class="note">Replay running. Pause to get the strategist’s call for this lap.</p>'; return }
  if (!res) { $('#strat').innerHTML = head + '<div class="spin">Simulating the rest of the race…</div>'; return }
  if (res.error) { $('#strat').innerHTML = head + `<p class="note">${esc(res.error)}</p>`; return }
  renderAdvice(res)
}

function planLane(label, stops, lap, total, compound) {
  let segs = [], start = lap, comp = compound
  for (const s of stops) { segs.push([start, s.lap, comp]); start = s.lap; comp = s.compound }
  segs.push([start, total, comp])
  const x = l => (l - lap) / (total - lap) * 100
  return `<div class="lane"><span>${label}</span><div class="track">${segs.map(([a, b, c]) => `<i style="left:${x(a)}%;width:${x(b) - x(a)}%;background:${TYRE[FULL[c]]}" title="${c} to lap ${b}"></i>`).join('')}</div></div>`
}

function renderAdvice(res) {
  if (res.error) return renderStrat(res)
  if (res.lap !== view.lap || res.code !== view.sel) return
  const d = driver(view.sel), b = res.best
  const r = rowsAt(view.lap).find(z => z[0] === view.sel)
  const comp = { S: 'SOFT', M: 'MEDIUM', H: 'HARD', I: 'INTERMEDIATE', W: 'WET' }[r?.[5]] || 'MEDIUM'
  const stay = !b.stops.length
  $('#strat').innerHTML = `<h3>Pitlane Strategist</h3>
  <div class="driverhead"><i style="background:${esc(d?.color)}"></i><div><b>${esc(d?.name)}</b><small>${esc(d?.team)} · P${res.now} on lap ${res.lap}</small></div></div>
  <div class="call ${stay ? 'stay' : ''}"><div class="act">${esc(res.call.action)}</div><div class="det">${esc(res.call.detail)} · expected finish P${fmt(b.expected)}</div></div>
  <div class="probs"><div><small>Gain places</small><b>${pct(b.pGain)}</b></div><div><small>Lose places</small><b>${pct(b.pLoss)}</b></div><div><small>Points</small><b>${pct(b.pPoints)}</b></div><div><small>Podium</small><b>${pct(b.pPodium)}</b></div></div>
  <div class="plan">${planLane('Strategist', b.stops, res.lap, res.total, comp)}${res.actualPlan && !view.live ? planLane('Team actual', res.actualPlan, res.lap, res.total, comp) : ''}</div>
  <ul class="why">${res.why.map(w => `<li>${esc(w)}</li>`).join('')}</ul>
  <table class="opts"><tr><th>Plan from here</th><th style="text-align:right">Exp.</th><th style="text-align:right">Gain</th><th>Finish spread</th></tr>
  ${res.options.slice(0, 7).map((o, i) => `<tr class="${i === 0 ? 'best' : ''}"><td>${esc(o.label)}</td><td class="n">P${fmt(o.expected)}</td><td class="n">${pct(o.pGain)}</td><td><div class="dist">${o.dist.map((v, j) => `<i style="height:${Math.max(1, v / Math.max(...o.dist) * 22)}px;${j + 1 === res.now ? 'background:#fff' : ''}"></i>`).join('')}</div></td></tr>`).join('')}
  </table>
  <p class="note">${res.options.length} shortlisted plans × 300 simulated races each, with safety cars, weather drift and lap-time noise. Rivals pit and pass the way teams did in ${span(season.learnedFrom)}. Retirements are not simulated. Pace, degradation and pit loss use only laps finished when this driver completed lap ${res.lap}.</p>`
}

/* ---------------- drivers ---------------- */
const signed = (v, d = 2) => `${v >= 0 ? '+' : '−'}${fmt(Math.abs(v), d)}`

async function driversView(code) {
  navOn('drivers')
  const list = await getJSON('data/drivers.json')
  const me = list.find(z => z.code === (code || '').toUpperCase()) || list[0]
  const M = Math.max(...list.map(z => Math.abs(z.pace) + z.range)) * 1.04, at = v => (v + M) / (2 * M) * 100
  const group = z => z.pace - z.range > 0 ? 0 : z.pace + z.range < 0 ? 2 : 1
  const names = ['Clearly faster than average', 'Too close to call', 'Clearly slower than average']
  const line = z => `<a class="rate ${z === me ? 'on' : ''}" href="#/drivers/${z.code}" style="--c:${esc(z.color)}" aria-label="${esc(z.name)}, ${signed(z.pace)} percent, give or take ${fmt(z.range, 2)}">
    <b>${z.code}</b><span class="band"><i class="zero"></i><i class="bar" style="left:${at(z.pace - z.range)}%;width:${at(z.pace + z.range) - at(z.pace - z.range)}%"></i><i class="dot" style="left:${at(z.pace)}%"></i></span><span class="num">${signed(z.pace)}%</span></a>`
  const groups = names.map((n, g) => { const k = list.filter(z => group(z) === g); return k.length ? `<h4>${n}</h4>${k.map(line).join('')}` : '' }).join('')

  app.innerHTML = `<section class="hero" style="grid-template-columns:1fr;padding-bottom:10px"><div><h3>After the ${season.year} season</h3><h1>Driver or car?</h1>
    <p class="lead">Team mates drive the same car, so the gap between them says something about the driver. This page estimates how much pace each driver adds, from ${seasons[0].year} to ${season.year}. Pick a driver to see the evidence.</p></div></section>
  <section class="section two drivers">
    <div class="panel"><h3>Pace the driver adds</h3>${groups}
      <p class="note">The dot is the best estimate and the bar is the 90% range. If two bars overlap a lot, the order between them means little. 0.1% is about 0.09s on a 90 second lap.</p></div>
    <div class="panel" id="why">${whyDriver(me, group(me), c => list.find(k => k.code === c)?.name.split(' ').at(-1) || c)}</div>
  </section>
  <section class="section"><div class="head"><h2>Driver and car together</h2><span class="muted">Up is a faster driver, right is a faster car</span></div><div class="panel chart">${driverMap(list, me)}</div></section>
  <section class="section prose"><h2>What this can and can't say</h2>
    <p>It covers qualifying and race pace since ${seasons[0].year} only. Titles and seasons before that are not in the data. It does not measure overtaking, starts, tyre management, wet-weather skill or experience.</p>
    <p>Everything is relative. A driver who loses to a very quick team mate is marked down less than one who loses to a slow one, but the link between teams depends on drivers who have switched, so comparing across teams is less certain than comparing team mates.</p>
    <p>The filter treats driver pace as nearly constant, so it reacts slowly when someone improves, declines or needs time to adapt to a new car.</p></section>`
  if (code && innerWidth < 900) $('#why').scrollIntoView({ block: 'start' })
}

function whyDriver(z, g, surname) {
  const last = z.name.split(' ').at(-1), sec = Math.abs(z.pace) * 0.9
  const verdict = g === 1 ? `Too close to call. The best guess is ${fmt(sec, 2)}s a lap ${z.pace >= 0 ? 'faster' : 'slower'} than the average driver on this grid, but the range includes zero.`
    : `About ${fmt(sec, 2)}s a lap ${g ? 'slower' : 'faster'} than the average driver on this grid, and the range agrees.`
  const recent = z.mates.filter(m => m.year === season.year).at(-1)
  const story = recent ? `<p>In ${recent.year}, ${esc(last)} out-qualified ${esc(surname(recent.mate))} ${recent.quali.ahead} times in ${recent.quali.n}, and had the better race pace ${recent.race.ahead} times in ${recent.race.n}.</p>` : ''
  const cell = k => k.n ? `<td class="${k.gap > 0 ? 'win' : ''}">${signed(k.gap)}% <span class="muted">${k.ahead}/${k.n}</span></td>` : '<td class="muted">–</td>'
  const H = 210, L = 46, R = 14, top = 12, bot = 26, n = z.history.length
  const lo = Math.min(0, ...z.history.map(h => h[2] - h[3])) - 0.03, hi = Math.max(0, ...z.history.map(h => h[2] + h[3])) + 0.03
  const x = i => L + i / Math.max(1, n - 1) * (560 - L - R), y = v => top + (hi - v) / (hi - lo) * (H - top - bot)
  const area = [...z.history.map((h, i) => `${x(i)},${y(h[2] + h[3])}`), ...z.history.map((h, i) => `${x(i)},${y(h[2] - h[3])}`).reverse()].join(' ')
  const years = z.history.map((h, i) => i === 0 || h[0] !== z.history[i - 1][0] ? `<text x="${x(i)}" y="${H - 6}">${h[0]}</text><line x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${H - bot}" stroke="var(--line)"/>` : '').join('')
  const chart = n > 1 ? `<h3 style="margin-top:22px">How the estimate moved</h3><svg viewBox="0 0 560 ${H}">${years}<line x1="${L}" x2="${560 - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line2)"/><text x="${L - 6}" y="${y(0) + 4}" text-anchor="end">avg</text>
    <polygon points="${area}" fill="${esc(z.color)}" opacity=".18"/><polyline points="${z.history.map((h, i) => `${x(i)},${y(h[2])}`).join(' ')}" fill="none" stroke="${esc(z.color)}" stroke-width="2.5"/></svg>` : ''
  return `<div class="dwho" style="--c:${esc(z.color)}"><b>${esc(z.name)}</b><span>${esc(z.team)}</span></div>
    <p class="verdict">${verdict}</p>${story}
    <h3 style="margin-top:22px">Against each team mate</h3><table class="tbl"><tr><th>Season</th><th>Qualifying</th><th>Race pace</th></tr>
    ${z.mates.map(m => `<tr><td>${m.year} vs ${m.mate} <span class="muted">${esc(m.team)}</span></td>${cell(m.quali)}${cell(m.race)}</tr>`).join('')}</table>
    <p class="note">Typical gap (plus means ${esc(last)} was faster), then how often ${esc(last)} was ahead.</p>${chart}`
}

function driverMap(list, me) {
  const H = 470, L = 60, R = 40, top = 24, bot = 46
  const pad = a => [Math.min(...a) - 0.12, Math.max(...a) + 0.12], [x0, x1] = pad(list.map(z => z.car)), [y0, y1] = pad(list.map(z => z.pace))
  const x = v => L + (v - x0) / (x1 - x0) * (W - L - R), y = v => top + (y1 - v) / (y1 - y0) * (H - top - bot)
  const taken = []                                   // label boxes already placed, so names never collide
  const dots = [me, ...list.filter(z => z !== me)].map(z => {
    const px = x(z.car), py = y(z.pace)
    const free = l => ![...taken, ...list.filter(k => k !== z).map(k => [x(k.car) - 7, y(k.pace) - 7, x(k.car) + 7, y(k.pace) + 7])].some(t => l < t[2] && l + 30 > t[0] && py - 7 < t[3] && py + 7 > t[1])
    const side = !free(px + 11) && free(px - 41), l = side ? px - 41 : px + 11
    taken.push([l, py - 7, l + 30, py + 7])
    return `<a href="#/drivers/${z.code}"><circle cx="${x(z.car)}" cy="${y(z.pace)}" r="${z === me ? 8 : 6}" fill="${esc(z.color)}" ${z === me ? 'stroke="#fff" stroke-width="2"' : ''}><title>${esc(z.name)} · ${esc(z.team)}</title></circle><text x="${x(z.car) + (side ? -11 : 11)}" y="${y(z.pace) + 4}" ${side ? 'text-anchor="end"' : ''} style="fill:var(--text)${z === me ? ';font-weight:700' : ''}">${z.code}</text></a>`
  }).reverse().join('')
  return `<svg viewBox="0 0 ${W} ${H}"><line x1="${x(0)}" x2="${x(0)}" y1="${top}" y2="${H - bot}" stroke="var(--line2)"/><line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line2)"/>
    <text x="${W - R}" y="${H - 14}" text-anchor="end">faster car →</text><text x="${L}" y="${H - 14}">← slower car</text><text x="${L - 50}" y="${top}">faster driver ↑</text>${dots}</svg>`
}

/* ---------------- driver types (k-means) ---------------- */
const lastName = d => d.name.replace(/ Jr\.$/, '').split(' ').at(-1)
const nth = n => n + (n % 100 > 10 && n % 100 < 14 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th')
const GROUP_COLOR = ['#ff6a2b', '#4da3ff', '#35c48d', '#c58bff']

async function typesView() {
  navOn('types')
  const data = await getJSON('data/cards.json'), used = data.skills.filter(k => k.used), ds = data.drivers
  const shade = z => `background:${z >= 0 ? `rgba(53,196,141,${Math.min(0.85, z / 2.5 * 0.85).toFixed(2)})` : `rgba(240,90,90,${Math.min(0.7, -z / 2.5 * 0.7).toFixed(2)})`}`
  const rowOf = d => `<tr><th scope="row"><a href="#/cards/${d.code}">${esc(lastName(d))}</a></th>${used.map(k => { const v = d.skills[k.key]; return v ? `<td style="${shade(v[0])}" title="${esc(d.name)}, ${esc(k.name)}: ${nth(v[1])}">${v[1]}</td>` : '<td class="muted">–</td>' }).join('')}</tr>`
  const table = data.groups.map((g, i) => { const m = ds.filter(d => d.group === i).sort((a, b) => b.xy[0] - a.xy[0])
    return `<tbody><tr class="ghead"><td colspan="${used.length + 1}"><b style="color:${GROUP_COLOR[i]}">${esc(g.name)}</b><span>${esc(g.about)}</span></td></tr>${m.map(rowOf).join('')}</tbody>` }).join('')
  // Skill ranks far better than the same driver's usual rank.
  const hidden = ds.flatMap(d => { const r = used.filter(k => d.skills[k.key]).map(k => [k, d.skills[k.key][1]]); return r.map(([k, n]) => ({ d, k, n, usual: r.filter(z => z[0] !== k).reduce((a, z) => a + z[1], 0) / (r.length - 1) })) })
    .filter(h => h.n <= 5).sort((a, b) => (b.usual - b.n) - (a.usual - a.n))
  const seen = new Set(), special = hidden.filter(h => !seen.has(h.d.code) && seen.add(h.d.code)).slice(0, 5)
  const H = 440, P = 50, xs = ds.map(d => d.xy[0]), ys = ds.map(d => d.xy[1])
  const x = v => P + (v - Math.min(...xs)) / (Math.max(...xs) - Math.min(...xs)) * (W - 2 * P - 40), y = v => H - 40 - (v - Math.min(...ys)) / (Math.max(...ys) - Math.min(...ys)) * (H - 80)
  const left = d => ds.some(o => o !== d && x(o.xy[0]) > x(d.xy[0]) && x(o.xy[0]) - x(d.xy[0]) < 62 && Math.abs(y(o.xy[1]) - y(d.xy[1])) < 17)   // label would hit a neighbour
  const f = data.fit
  app.innerHTML = `<section class="hero" style="grid-template-columns:1fr;padding-bottom:10px"><div><h3>K-means on ${data.races} races</h3><h1>Four types of driver</h1>
    <p class="lead">Six skills, measured so the car matters as little as possible. The computer then sorted the grid into groups without being told who anyone is. One driver got a group to himself.</p></div></section>
  <section class="section two types">
    <div class="panel" style="overflow:auto"><h3>Rank out of ${ds.length} on each skill</h3><table class="heat"><thead><tr><th></th>${used.map(k => `<th title="${esc(k.how)}">${esc(k.name)}</th>`).join('')}</tr></thead>${table}</table>
      <p class="note">Green is better than average, red is worse. A dash means too few laps to judge. Drivers with fewer than eight Grands Prix are left out.</p></div>
    <div><div class="panel"><h3>Hidden strengths</h3>${special.map(h => `<div class="hid"><b>${esc(lastName(h.d))}</b><span>${nth(h.n)} ${h.k.key === 'rain' ? 'in the <em>rain</em>' : `at <em>${esc(h.k.name.toLowerCase())}</em>`}, about ${nth(Math.round(h.usual))} at everything else</span></div>`).join('')}
      <p class="note">Rain rests on only ${data.wetRaces} wet races, so read it as a hint.</p></div>
    <div class="panel chart" style="margin-top:14px"><h3>Map of the grid</h3><svg viewBox="0 0 ${W} ${H}">${ds.map(d => `<a href="#/cards/${d.code}"><circle cx="${x(d.xy[0])}" cy="${y(d.xy[1])}" r="9" fill="${GROUP_COLOR[d.group]}"/><text x="${x(d.xy[0]) + (left(d) ? -14 : 14)}" y="${y(d.xy[1]) + 6}" ${left(d) ? 'text-anchor="end"' : ''} style="fill:var(--text);font-size:17px">${d.code}</text></a>`).join('')}</svg>
      <p class="note">Close together means similar across all six skills. Colours are the four groups.</p></div></div>
  </section>
  <section class="section two"><div class="panel"><h3>Which skills are real?</h3><table class="tbl"><tr><th>Skill</th><th>Repeats?</th></tr>${data.skills.map(k => `<tr><td>${esc(k.name)} <span class="muted">${esc(k.how)}</span></td><td class="${k.used ? 'win' : 'muted'}">${fmt(k.repeat, 2)}</td></tr>`).join('')}</table>
    <p class="note">Split the races in half at random and rank drivers in each half. 1 means the two halves agree perfectly, 0 means the skill is luck. The six in green were used. Being <em>extra</em> good in the rain compared with your own dry pace scored about zero when tested on 2022–25, so “rain specialist” is not something this data can prove. Being fast in the rain does repeat.</p></div>
    <div class="panel"><h3>How solid are the groups?</h3><p>Reasonable, not perfect. Drivers in the same group stay together in ${pct(f.together)} of reruns on resampled races. Drivers in different groups end up together in ${pct(f.apart)}.</p>
    <p style="margin-top:10px">Shuffling the skills between drivers gives groups this clean about ${Math.max(1, Math.round(f.p * 100))} times in 100. Four groups separate more cleanly than two, three, five or six. The group names are ours, not the algorithm's.</p></div></section>`
}

/* ---------------- collection cards ---------------- */
async function cardsView(code) {
  navOn('cards')
  const data = await getJSON('data/cards.json'), used = data.skills.filter(k => k.used), want = (code || '').toUpperCase()
  const stat = (v, l) => `<span><b>${v}</b>${l}</span>`
  const card = d => {
    const c = d.career, g = data.groups[d.group]
    return `<div class="tc" id="card-${d.code}" data-group="${d.group}" style="--c:${esc(d.color)}"><div class="tcin">
      <div class="face front"><div class="tctop"><span>${esc(d.team)}</span><span>${d.code}</span></div><div class="cnum" aria-hidden="true">${esc(d.number)}</div>
        <h2>${esc(d.name)}</h2><div class="kind">${esc(g.name)}</div>
        <div class="bars">${used.map(k => { const v = d.skills[k.key]; return `<div><span>${esc(k.name)}</span><i><u style="width:${v ? (data.drivers.length + 1 - v[1]) / data.drivers.length * 100 : 0}%"></u></i><b>${v ? nth(v[1]) : '–'}</b></div>` }).join('')}</div>
        <div class="stats">${stat(c.starts, 'starts')}${stat(c.wins, 'wins')}${stat(c.podiums, 'podiums')}${stat(c.lapsLed.toLocaleString('en'), 'laps led')}</div></div>
      <div class="face back"><div class="tctop"><span>${esc(d.name)}</span><span>#${esc(d.number)}</span></div>
        <div class="facts">${d.facts.map(f => `<div><b>${esc(f.title)}</b><p>${esc(f.text)}</p></div>`).join('')}</div>
        <div class="stats six">${stat(c.passes, 'overtakes')}${stat(c.topTen, 'top tens')}${stat(c.best ? 'P' + c.best : '–', 'best')}${stat(fmt(c.avgGrid, 1), 'avg grid')}${stat(fmt(c.avgFinish, 1), 'avg finish')}${stat(c.retired, 'retired')}</div></div>
      </div><button class="flip" aria-pressed="false" aria-label="Flip ${esc(d.name)}'s card"></button></div>`
  }
  const order = [...data.drivers].sort((a, b) => a.group - b.group || b.xy[0] - a.xy[0])
  app.innerHTML = `<section class="hero" style="grid-template-columns:1fr;padding-bottom:10px"><div><h3>${data.year} grid · Grands Prix since ${data.since}</h3><h1>Collect the grid</h1>
    <p class="lead">Tap a card to flip it. The facts on the back are worked out from every lap in this engine and the odds its own models gave.</p></div></section>
  <section class="section"><div class="chips tabs"><button data-g="" class="on">All ${data.drivers.length}</button>${data.groups.map((g, i) => `<button data-g="${i}">${esc(g.name)}</button>`).join('')}<button id="flipall">Flip all</button></div>
    <div class="deck">${order.map(card).join('')}</div>
    <p class="note">Skill ranks are out of the ${data.drivers.length} drivers. Sprints are not counted. Drivers with fewer than eight Grands Prix are left out. An overtake here is a place gained on track under green between lap 4 and the flag, with no pit stop or car trouble involved. “Against the odds” covers ${data.oddsSince} onward, using forecasts made before the model had seen that race.</p></section>`
  const flip = (el, on = !el.classList.contains('flipped')) => {
    el.classList.toggle('flipped', on); el.querySelector('.flip').setAttribute('aria-pressed', on)
    el.querySelector('.front').setAttribute('aria-hidden', on); el.querySelector('.back').setAttribute('aria-hidden', !on)
  }
  document.querySelectorAll('.tc').forEach(el => { flip(el, false); el.querySelector('.flip').onclick = () => { flip(el); history.replaceState(null, '', '#/cards/' + el.id.slice(5)) } })
  document.querySelectorAll('.tabs [data-g]').forEach(b => b.onclick = () => {
    document.querySelectorAll('.tabs [data-g]').forEach(z => z.classList.toggle('on', z === b))
    document.querySelectorAll('.tc').forEach(el => { el.hidden = b.dataset.g !== '' && el.dataset.group !== b.dataset.g })
  })
  $('#flipall').onclick = () => { const all = [...document.querySelectorAll('.tc:not([hidden])')], on = all.some(e => !e.classList.contains('flipped')); all.forEach(e => flip(e, on)) }
  const el = want && document.getElementById('card-' + want)
  if (el) { flip(el, true); el.scrollIntoView({ block: 'center' }) }
}

/* ---------------- model ---------------- */
async function modelView() {
  navOn('model')
  const b = [...season.board].sort((x, y) => x.logLoss - y.logLoss), worst = Math.max(...b.map(x => x.logLoss)), v1 = row('v1'), n = season.perRace.length
  let bt = null
  try { bt = await getJSON(`data/${season.year}/backtest.json`) } catch { }
  const rel = season.reliability, S = 300, m = 34, q = v => m + v * (S - m - 24), qy = v => S - m - v * (S - m - 24)
  const beh = season.behaviour, circuits = Object.entries(season.passCircuits).sort((x, y) => x[1] - y[1])
  const best = k => Math.min(...['ensemble', 'v1', 'persist10'].map(z => k[z].logLoss))
  app.innerHTML = `<section class="hero" style="grid-template-columns:1fr"><div>${yearTabs('model')}<h3>Model and results</h3><h1>${v1.racesWon} of ${n}.</h1>
  <p class="lead">That is how many unseen ${season.year} races the new engine forecast better than v1. ${season.crossFitted ? `This is the first season in the data, so each race was forecast by models trained on other ${season.year} races.` : `Training used only races that came earlier. The ensemble weights come from ${season.weightsFrom}.`}</p></div></section>

  <section class="section"><div class="head"><h2>Leaderboard</h2><span class="muted">Position 10 laps ahead · same rows for every model · lower is better</span></div>
  <div class="panel">${b.map(x => `<div class="lead-row ${x.key === 'ensemble' ? 'on' : ''}"><div><b>${esc(x.name)}</b><small>${esc(x.note)}</small></div><div class="track"><i style="width:${x.logLoss / worst * 100}%"></i></div><span class="num">${fmt(x.logLoss, 3)}</span><span class="num muted">${pct(x.accuracy)} exact</span></div>`).join('')}
  <p class="note">Log loss punishes confident wrong answers. v1 loses to assuming nobody moves. Few races is a big part of why: limited to the same ${season.year} races, boosting with the new inputs scores ${fmt(row('gbmseason').logLoss, 3)}. The ensemble's lead over v1 is ${fmt(v1.gap[0], 2)} to ${fmt(v1.gap[1], 2)} (95% interval, resampling races).</p></div></section>

  <section class="section two"><div class="panel chart"><h3>When it says 70%, is it 70%?</h3><svg viewBox="0 0 ${S} ${S}" style="max-width:420px">
    <line x1="${q(0)}" y1="${qy(0)}" x2="${q(1)}" y2="${qy(1)}" stroke="var(--line2)" stroke-dasharray="4 4"/>
    <polyline fill="none" stroke="var(--accent)" stroke-width="2.4" points="${rel.map(r => `${q(r.p)},${qy(r.rate)}`).join(' ')}"/>${rel.map(r => `<circle cx="${q(r.p)}" cy="${qy(r.rate)}" r="3.6" fill="var(--accent)"/>`).join('')}
    ${[0, 0.5, 1].map(v => `<text x="${q(v)}" y="${S - 14}" text-anchor="middle">${v * 100}%</text><text x="${m - 6}" y="${qy(v) + 4}" text-anchor="end">${v * 100}</text>`).join('')}</svg><p class="note">Across: what it said. Up: how often it happened. The dashed line is perfect.</p></div>
   <div class="panel"><h3>Ranges you can trust</h3><p>The 90% range on each race page contained the real result <b>${(season.coverage * 100).toFixed(1)}%</b> of the time, using ${fmt(season.setSize, 1)} positions on average. The method is adaptive conformal prediction: after each race it widens or narrows itself based on its misses.</p>
   ${season.ablation ? `<h3 style="margin-top:24px">What each part of the network adds</h3><table class="tbl"><tr><th>Scored on 2024</th><th>10 laps ahead</th><th>Final result</th></tr>${season.ablation.map((a, i) => `<tr><td>${i ? esc(a.name[0].toUpperCase() + a.name.slice(1)) : 'Full RaceNet'}</td><td>${fmt(a.pos10, 3)}</td><td>${fmt(a.finish, 3)}</td></tr>`).join('')}</table>` : ''}</div></section>

  ${bt ? backtestBlock(bt) : ''}

  <section class="section two"><div class="panel"><h3>Hardest and easiest places to pass</h3><table class="tbl"><tr><th>Learned from ${span(season.learnedFrom)}</th><th>Odds of a pass</th></tr>${[...circuits.slice(0, 5), ...circuits.slice(-5)].map(([c, v]) => `<tr><td>${esc(c)}</td><td>× ${fmt(Math.exp(v), 2)}</td></tr>`).join('')}</table><p class="note">Against an average circuit, for the same pace and gap. On ${season.year} races the pass model scores AUC ${fmt(beh.pass.auc, 2)} and the pit-stop model ${fmt(beh.pit.auc, 2)} (0.5 is guessing, 1 is perfect).</p></div>
  <div class="panel" style="overflow:auto;max-height:520px"><h3>Race by race</h3><table class="tbl"><tr><th>Race</th><th>New</th><th>v1</th><th>Nobody moves</th></tr>${season.perRace.map(k => `<tr><td>${esc(k.race)}</td>${['ensemble', 'v1', 'persist10'].map(z => `<td class="${k[z].logLoss === best(k) ? 'win' : ''}">${fmt(k[z].logLoss, 3)}</td>`).join('')}</tr>`).join('')}</table></div></section>

  <section class="section prose">
  <h2>How it works</h2>
  <p><b>RaceNet</b> gives each car a memory of its own race (a GRU), then lets all the cars look at each other on every lap (self-attention). It learns three things together: position in 10 laps, final result, and whether a stop is coming. After each race it trains briefly on what just happened, then forecasts the next one.</p>
  <p><b>Gradient boosting</b> reads the same inputs in a different way. The two are combined with weights chosen on the season before. A Sinkhorn step then makes the finish table consistent, so no place is given to two cars.</p>
  <p><b>The pace model</b> is refitted every lap on that race's clean laps, so tyre wear, fuel and pit loss are live estimates.</p>
  <p><b>The Pitlane Strategist</b> plays out the rest of the race hundreds of times for each plan, with safety cars, noise, and rivals who stop and pass as real teams did.</p>
  <p><b>The pit wall assistant</b> is not a chatbot. It works out what you asked, runs those simulations and reports the numbers. It is handed a frozen copy of the race holding only what was timed before your driver crossed the line, so it cannot see ahead. An automated test scrambles everything after that moment and checks that no answer changes.</p>
  <h2>Limits</h2>
  <p>Fresh tyres of every type are assumed available. Maximum stint lengths and the cost of stopping under a safety car are set by hand. The strategist does not simulate retirements. Tyre types for laps 1–24 of Miami 2025 are missing from the source, so they show as “?”.</p>
  </section>`
}

function backtestBlock(bt) {
  const a = bt.learned, f = bt.fixed
  const td = (k, label) => `<tr><td>${label}</td><td>${pct(a[k])}</td><td>${pct(f[k])}</td></tr>`
  return `<section class="section"><div class="head"><h2>Strategist against real pit walls</h2><span class="muted">${a.decisions} moments in dry races, ${a.stops} of them just before a stop</span></div>
  <div class="panel"><table class="tbl"><tr><th>Stop in the next ${bt.soon} laps, or stay out?</th><th>Learned rivals</th><th>Fixed rules</th></tr>
  ${td('right', `Agreed with the team (always saying “stay out” gets ${pct(a.alwaysStay)})`)}${td('caught', 'When the team stopped, it said stop')}${td('quiet', 'When the team stayed out, it said stay out')}${td('compound', 'Same tyre, when both stopped')}
  <tr><td>Finish-order error, simulating the whole field (lower is better)</td><td>${fmt(bt.field.learned, 2)}</td><td>${fmt(bt.field.fixed, 2)}</td></tr>
  <tr><td>Same, if everyone just held position</td><td>${fmt(bt.field.hold, 2)}</td><td></td></tr></table>
  <p class="note">Matching the team is not the same as being right: teams have data this engine does not, and they also make mistakes. ${season.year === 2025 ? 'The tyre wear shape was picked with half of these races, so this is not a fully blind test.' : ''}</p></div></section>`
}

route()
