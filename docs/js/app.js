import { lapTime, paramsAt } from './strategist.js'

const $ = s => document.querySelector(s)
const app = $('#app')
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))
const TYRE = { S: 'var(--soft)', M: 'var(--medium)', H: 'var(--hard)', I: 'var(--inter)', W: 'var(--wet)', '?': '#555' }
const FULL = { SOFT: 'S', MEDIUM: 'M', HARD: 'H', INTERMEDIATE: 'I', WET: 'W' }
const CLASS_LABEL = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9+', 'DNF']
const fmt = (x, d = 1) => x === null || x === undefined || Number.isNaN(x) ? '–' : Number(x).toFixed(d)
const pct = x => Math.round(x * 100) + '%'

let season = null
const cache = new Map()
let view = { race: null, lap: 1, sel: null, playing: false, speed: 1, timer: null, reqId: 0, worker: null }

async function getJSON(url) {
  if (cache.has(url)) return cache.get(url)
  const res = await fetch(url)
  if (!res.ok) throw Error(`Could not load ${url}`)
  const data = await res.json()
  cache.set(url, data)
  return data
}

function navOn(name) { document.querySelectorAll('[data-nav]').forEach(a => a.classList.toggle('on', a.dataset.nav === name)) }

async function route() {
  stop()
  const h = location.hash || '#/'
  try {
    season = season || await getJSON('data/season.json')
    const m = h.match(/^#\/race\/(\d+)(?:\/(\w+))?(?:\/(\d+))?/)
    if (m) return raceView(m[1], m[2], m[3] && +m[3])
    if (h.startsWith('#/model')) return modelView()
    seasonView()
  } catch (err) {
    app.innerHTML = `<div class="empty">${esc(err.message)}</div>`
  }
  window.scrollTo(0, 0)
}
window.addEventListener('hashchange', route)

/* ---------------- season ---------------- */
function avg(rows, k) { return rows.length ? rows.reduce((a, b) => a + b[k], 0) / rows.length : NaN }

function seasonView() {
  navOn('season')
  const v = season.validation || [], v1 = season.v1 || []
  const laps = season.races.reduce((a, r) => a + r.laps, 0)
  app.innerHTML = `
  <section class="hero">
    <div><h3>${season.year} season · ${season.races.length} races</h3>
      <h1>Every lap of the ${season.year} season, modelled.</h1>
      <p class="lead">A lap-by-lap race engine built on live timing data. It refits tyre degradation, pace, pit loss and weather effects as each race unfolds, forecasts where every driver will be ten laps later, and runs a Monte Carlo strategist that calls the pit stop for any driver you pick.</p>
    </div>
    <div class="kpis">
      <div class="kpi"><small>Laps modelled</small><b>${laps.toLocaleString()}</b><span>pace model refitted every lap</span></div>
      <div class="kpi"><small>Forecast log loss</small><b>${fmt(avg(v, 'logLoss'), 3)}</b><span>vs ${fmt(avg(v, 'baselineLogLoss'), 3)} persistence baseline</span></div>
      <div class="kpi"><small>Exact class, 10 laps out</small><b>${pct(avg(v, 'accuracy'))}</b><span>${pct(avg(v, 'within1'))} within one place</span></div>
      <div class="kpi"><small>Wet races · SC laps</small><b>${season.races.filter(r => r.wet).length} · ${season.races.reduce((a, r) => a + r.sc, 0)}</b><span>weather and safety cars in the model</span></div>
    </div>
  </section>
  <section class="section"><div class="head"><h2>Races</h2><span class="muted">Open a race, scrub to any lap, click a driver</span></div>
    <div class="cards">${season.races.map(card).join('')}</div>
  </section>
  <section class="section"><div class="head"><h2>Forecast accuracy</h2><a class="muted" href="#/model">Full validation →</a></div>
    <div class="compare">
      <div class="metric ${bestOf(v, v1) === 'v2' ? 'best' : ''}"><small>v2 · gradient boosting + weather and pace</small><div class="v">${fmt(avg(v, 'logLoss'), 3)}</div><small>log loss · ${pct(avg(v, 'accuracy'))} exact</small></div>
      <div class="metric ${bestOf(v, v1) === 'v1' ? 'best' : ''}"><small>v1 · calibrated random forest</small><div class="v">${v1.length ? fmt(avg(v1, 'logLoss'), 3) : '–'}</div><small>log loss · ${v1.length ? pct(avg(v1, 'accuracy')) : '–'} exact</small></div>
      <div class="metric ${bestOf(v, v1) === 'base' ? 'best' : ''}"><small>Baseline · position persists</small><div class="v">${fmt(avg(v, 'baselineLogLoss'), 3)}</div><small>log loss · ${pct(avg(v, 'baselineAccuracy'))} exact</small></div>
    </div>
    <p class="note">Each race scored by a model trained only on the races before it (rounds 3–${season.races.length}). Lower log loss is better.</p>
  </section>`
}

function bestOf(v, v1) {
  const s = { v2: avg(v, 'logLoss'), v1: v1.length ? avg(v1, 'logLoss') : Infinity, base: avg(v, 'baselineLogLoss') }
  return Object.entries(s).sort((a, b) => a[1] - b[1])[0][0]
}

function card(r) {
  const w = r.winner
  return `<a class="card" href="#/race/${r.slug}">
    <div class="tags">${r.wet ? '<span class="tag wet">WET</span>' : ''}${r.sc ? `<span class="tag sc">SC ${r.sc}</span>` : ''}</div>
    <div class="rd">R${String(r.round).padStart(2, '0')} · ${esc(r.date)}</div>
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
  const race = await getJSON(`data/races/${slug}.json`)
  view.race = race
  view.slug = slug
  view.lap = Math.min(lap || Math.max(...Object.keys(race.params).map(Number).filter(k => k <= Math.round(race.totalLaps * 0.4)), 3), race.totalLaps)
  view.sel = code || rowsAt(view.lap)[0]?.[0]
  if (!view.worker) view.worker = new Worker('js/worker.js', { type: 'module' })
  view.worker.postMessage({ type: 'race', race })
  view.worker.onmessage = e => { if (e.data.id === view.reqId) renderAdvice(e.data.res) }
  const winner = race.drivers.find(d => d.finish === 1)
  app.innerHTML = `
  <div class="racehead"><div><a class="back" href="#/">← Season</a><h1 style="font-size:clamp(28px,3.6vw,44px);margin-top:6px">${esc(race.name)}</h1>
    <div class="meta">Round ${race.round} · ${esc(race.location)}, ${esc(race.country)} · ${esc(race.date)} · ${race.totalLaps} laps${winner ? ` · Won by ${esc(winner.name)}` : ''}</div></div>
  </div>
  <div class="controls">
    <button class="play" id="play" aria-label="Play replay">${icon('play')}</button>
    <div class="lapno" id="lapno"></div>
    <input type="range" id="lap" min="1" max="${race.totalLaps}" value="${view.lap}" aria-label="Lap">
    <div class="speed" id="speed">${[1, 2, 4].map(s => `<button data-s="${s}" class="${s === view.speed ? 'on' : ''}">${s}×</button>`).join('')}</div>
    <span id="state"></span><span id="wx"></span>
  </div>
  <div class="racegrid">
    <div class="panel tower" id="tower"></div>
    <div class="charts">
      <div class="panel chart"><h3>Positions</h3><div id="posChart"></div><div class="legend"><span><i style="background:rgba(255,176,32,.25)"></i>Safety Car</span><span><i style="background:rgba(212,160,23,.13)"></i>Virtual Safety Car</span><span><i style="background:rgba(45,140,255,.25)"></i>Rain</span></div></div>
      <div class="panel chart"><h3 id="paceTitle">Lap times vs pace model</h3><div id="paceChart"></div><div class="legend"><span><i style="background:var(--text)"></i>Actual lap</span><span><i style="background:var(--accent)"></i>Model, fitted on laps so far</span></div></div>
      <div class="panel chart"><h3>Tyre strategies</h3><div id="tyreChart"></div><div class="legend">${['SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET'].map(c => `<span><i style="background:${TYRE[FULL[c]]}"></i>${c[0] + c.slice(1).toLowerCase()}</span>`).join('')}</div></div>
      <div class="panel chart"><h3>Weather</h3><div id="wxChart"></div><div class="legend"><span><i style="background:var(--accent)"></i>Track °C</span><span><i style="background:#8fa3b8"></i>Air °C</span><span><i style="background:rgba(45,140,255,.5)"></i>Field on wet tyres</span></div></div>
    </div>
    <div class="side">
      <div class="panel" id="strat"></div>
      <div class="panel" id="fc"></div>
    </div>
  </div>`
  $('#lap').oninput = e => { stop(); setLap(+e.target.value) }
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
  if (view.lap >= view.race.totalLaps) setLap(1)
  view.playing = true
  $('#play').innerHTML = icon('pause')
  view.timer = setInterval(() => {
    if (view.lap >= view.race.totalLaps) return stop()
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
  lap = Math.max(1, Math.min(race.totalLaps, lap))
  view.lap = lap
  $('#lap').value = lap
  $('#lapno').textContent = `Lap ${lap} / ${race.totalLaps}`
  const st = race.state[lap] || 'GREEN'
  $('#state').innerHTML = `<span class="chip ${st}">${st === 'GREEN' ? 'Green flag' : st === 'SC' ? 'Safety Car' : st === 'VSC' ? 'Virtual SC' : st === 'RED' ? 'Red flag' : 'Yellow'}</span>`
  const w = race.weather.find(x => x.lap === lap)
  $('#wx').innerHTML = w ? `<span class="chip ${w.rain ? 'rain' : ''}">${w.rain ? 'Rain · ' : ''}Track ${fmt(w.track, 0)}° · Air ${fmt(w.air, 0)}°</span>` : ''
  if (!rowsAt(lap).some(r => r[0] === view.sel)) view.sel = view.sel || rowsAt(lap)[0]?.[0]
  history.replaceState(null, '', `#/race/${view.slug}/${view.sel}/${lap}`)
  renderTower(); drawCursor(); renderForecast()
  if (!view.playing) requestAdvice(first)
}

function select(code) {
  view.sel = code
  history.replaceState(null, '', `#/race/${view.slug}/${code}/${view.lap}`)
  renderTower(); drawStatic(); drawCursor(); renderForecast(); requestAdvice()
}

function renderTower() {
  const rows = rowsAt(view.lap)
  const running = new Set(rows.map(r => r[0]))
  const out = view.race.drivers.filter(d => !running.has(d.code))
  $('#tower').innerHTML = rows.map(r => {
    const [code, pos, gap, , , tyre, age, pin, , stops] = r
    const g = pos === 1 ? 'Leader' : gap === null ? '' : '+' + fmt(gap, 1)
    return `<button class="row ${code === view.sel ? 'sel' : ''}" data-code="${code}"><span class="p">${pos ?? '–'}</span><i style="background:${esc(color(code))}"></i><span class="c">${esc(code)}${pin ? '<span class="pitflag">PIT</span>' : ''}</span><span class="g">${g}</span><span class="ty"><span class="tyre ${tyre}">${tyre}</span>${age ?? ''}</span></button>`
  }).join('') + out.map(d => `<div class="row out"><span class="p">–</span><i style="background:${esc(d.color)}"></i><span class="c">${esc(d.code)}</span><span class="g">OUT</span><span></span></div>`).join('')
  $('#tower').querySelectorAll('button.row').forEach(b => b.onclick = () => select(b.dataset.code))
}

/* charts */
const W = 900
function shade(x, y0, h) {
  const race = view.race, parts = []
  for (let l = 1; l <= race.totalLaps; l++) {
    const s = race.state[l]
    if (s === 'SC' || s === 'VSC') parts.push(`<rect x="${x(l - 0.5)}" y="${y0}" width="${x(l + 0.5) - x(l - 0.5)}" height="${h}" fill="${s === 'SC' ? 'rgba(255,176,32,.16)' : 'rgba(212,160,23,.08)'}"/>`)
    const w = race.weather.find(z => z.lap === l)
    if (w?.rain) parts.push(`<rect x="${x(l - 0.5)}" y="${y0}" width="${x(l + 0.5) - x(l - 0.5)}" height="4" fill="rgba(45,140,255,.7)"/>`)
  }
  return parts.join('')
}

function drawStatic() {
  const race = view.race, T = race.totalLaps, n = race.drivers.length
  // Positions
  {
    const H = 340, L = 34, R = 44, top = 10, bot = 24
    const x = l => L + (l - 1) / (T - 1) * (W - L - R), y = p => top + (p - 1) / (n - 1) * (H - top - bot)
    const lines = race.drivers.map(d => {
      const pts = []
      for (let l = 1; l <= T; l++) { const r = rowsAt(l).find(z => z[0] === d.code); if (r && r[1]) pts.push(`${x(l).toFixed(1)},${y(r[1]).toFixed(1)}`) }
      const sel = d.code === view.sel
      return `<polyline data-code="${d.code}" points="${pts.join(' ')}" fill="none" stroke="${esc(d.color)}" stroke-width="${sel ? 3.2 : 1.4}" opacity="${sel ? 1 : 0.55}" style="cursor:pointer"/>`
    })
    const selIdx = race.drivers.findIndex(d => d.code === view.sel)
    if (selIdx >= 0) lines.push(lines.splice(selIdx, 1)[0])
    const ticks = [1, 5, 10, 15, 20].filter(p => p <= n).map(p => `<text x="${L - 8}" y="${y(p) + 4}" text-anchor="end">P${p}</text>`).join('')
    const xt = []; for (let l = 10; l <= T; l += 10) xt.push(`<text x="${x(l)}" y="${H - 6}" text-anchor="middle">${l}</text>`)
    const ends = race.drivers.map(d => { const r = rowsAt(T).find(z => z[0] === d.code); return r && r[1] ? `<text x="${W - R + 6}" y="${y(r[1]) + 4}" fill="${esc(d.color)}" style="fill:${esc(d.color)}">${d.code}</text>` : '' }).join('')
    $('#posChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" id="posSvg">${shade(x, top, H - top - bot)}${ticks}${xt.join('')}${lines.join('')}${ends}<line id="cur1" y1="${top}" y2="${H - bot}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
    $('#posSvg').querySelectorAll('polyline').forEach(p => p.onclick = () => select(p.dataset.code))
  }
  // Tyres
  {
    const order = [...race.drivers].sort((a, b) => (a.finish ?? 99) - (b.finish ?? 99))
    const rh = 15, H = order.length * rh + 26, L = 44, R = 10
    const x = l => L + (l - 1) / T * (W - L - R)
    const bars = order.map((d, i) => {
      const st = race.stints.filter(s => s.Driver === d.code)
      return `<text x="${L - 6}" y="${i * rh + 12}" text-anchor="end" style="${d.code === view.sel ? 'fill:#fff;font-weight:700' : ''}">${d.code}</text>` + st.map(s =>
        `<rect x="${x(s.Start)}" y="${i * rh + 2}" width="${Math.max(1, x(s.End + 1) - x(s.Start) - 1.5)}" height="${rh - 4}" rx="3" fill="${TYRE[FULL[s.Compound]] || '#555'}" opacity="${d.code === view.sel ? 1 : 0.75}"><title>${d.code} ${s.Compound} laps ${s.Start}–${s.End}</title></rect>`).join('')
    }).join('')
    const xt = []; for (let l = 10; l <= T; l += 10) xt.push(`<text x="${x(l)}" y="${H - 4}" text-anchor="middle">${l}</text>`)
    $('#tyreChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}${xt.join('')}<line id="cur2" y1="0" y2="${H - 18}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
  }
  // Weather
  {
    const H = 150, L = 34, R = 10, top = 10, bot = 22
    const w = race.weather
    const temps = w.flatMap(z => [z.track, z.air]).filter(v => v !== null)
    const lo = Math.floor(Math.min(...temps) - 2), hi = Math.ceil(Math.max(...temps) + 2)
    const x = l => L + (l - 1) / (T - 1) * (W - L - R), y = v => top + (hi - v) / (hi - lo) * (H - top - bot)
    const line = k => w.filter(z => z[k] !== null).map(z => `${x(z.lap).toFixed(1)},${y(z[k]).toFixed(1)}`).join(' ')
    const wet = Object.entries(race.wetShare).map(([l, v]) => v > 0 ? `<rect x="${x(+l - 0.5)}" y="${H - bot - v * (H - top - bot)}" width="${x(2) - x(1)}" height="${v * (H - top - bot)}" fill="rgba(45,140,255,.35)"/>` : '').join('')
    const yt = [lo, Math.round((lo + hi) / 2), hi].map(v => `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}°</text>`).join('')
    $('#wxChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}">${shade(x, top, H - top - bot)}${wet}${yt}<polyline points="${line('air')}" fill="none" stroke="#8fa3b8" stroke-width="1.6"/><polyline points="${line('track')}" fill="none" stroke="var(--accent)" stroke-width="2"/><line id="cur3" y1="${top}" y2="${H - bot}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="3 3"/></svg>`
  }
  drawPace()
}

function drawPace() {
  const race = view.race, T = race.totalLaps, code = view.sel
  const H = 210, L = 44, R = 10, top = 10, bot = 22
  const actual = [], model = []
  for (let l = 2; l <= T; l++) {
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
  set('cur1', 34, 44); set('cur3', 34, 10); set('cur4', 44, 10)
  const e = document.getElementById('cur2'); if (e) { const v = 44 + (l - 0.5) / T * (W - 54); e.setAttribute('x1', v); e.setAttribute('x2', v) }
}

function renderForecast() {
  const race = view.race, code = view.sel, lap = view.lap
  const p = race.forecast?.[lap]?.[code]
  const later = (race.laps[lap + 10] || []).find(r => r[0] === code)
  let outcome = null
  if (lap + 10 <= race.totalLaps) {
    if (later && later[1]) outcome = Math.min(later[1], 9)
    else if (driver(code)?.status && !/finish|lapped|\+/i.test(driver(code).status)) outcome = 10
  }
  if (!p) { $('#fc').innerHTML = `<h3>Position in 10 laps</h3><p class="muted">No forecast at this lap (fewer than 10 laps left, or the driver is not running).</p>`; return }
  const mx = Math.max(...p)
  const top = p.indexOf(mx)
  $('#fc').innerHTML = `<h3>Position in 10 laps · lap ${lap + 10}</h3>
    <div class="fc">${p.map((v, i) => `<div class="${outcome === i + 1 ? 'hit' : ''}" title="${CLASS_LABEL[i]} ${pct(v)}"><small>${v >= 0.05 ? pct(v) : ''}</small><i style="height:${Math.max(2, v / mx * 70)}px"></i><small>${CLASS_LABEL[i]}</small></div>`).join('')}</div>
    <p class="note">Most likely ${CLASS_LABEL[top]} (${pct(mx)}).${outcome ? ` Actual: <b style="color:var(--good)">${CLASS_LABEL[outcome - 1]}</b>.` : ''} Model trained on the other ${season.races.length - 1} races.</p>`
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
  const actual = res.options.find(o => o.isActual)
  $('#strat').innerHTML = `<h3>Pitlane Strategist</h3>
  <div class="driverhead"><i style="background:${esc(d?.color)}"></i><div><b>${esc(d?.name)}</b><small>${esc(d?.team)} · P${res.now} on lap ${res.lap}</small></div></div>
  <div class="call ${stay ? 'stay' : ''}"><div class="act">${esc(res.call.action)}</div><div class="det">${esc(res.call.detail)} · expected finish P${fmt(b.expected)}</div></div>
  <div class="probs"><div><small>Gain places</small><b>${pct(b.pGain)}</b></div><div><small>Lose places</small><b>${pct(b.pLoss)}</b></div><div><small>Points</small><b>${pct(b.pPoints)}</b></div><div><small>Podium</small><b>${pct(b.pPodium)}</b></div></div>
  <div class="plan">${planLane('Strategist', b.stops, res.lap, res.total, comp)}${res.actualPlan ? planLane('Team actual', res.actualPlan, res.lap, res.total, comp) : ''}</div>
  <ul class="why">${res.why.map(w => `<li>${esc(w)}</li>`).join('')}</ul>
  <table class="opts"><tr><th>Plan from here</th><th style="text-align:right">Exp.</th><th style="text-align:right">Gain</th><th>Finish spread</th></tr>
  ${res.options.slice(0, 7).concat(actual && res.options.indexOf(actual) >= 7 ? [actual] : []).map((o, i) => `<tr class="${i === 0 ? 'best' : ''}"><td>${esc(o.label)}${o.isActual ? '<span class="act">TEAM</span>' : ''}</td><td class="n">P${fmt(o.expected)}</td><td class="n">${pct(o.pGain)}</td><td><div class="dist">${o.dist.map((v, j) => `<i style="height:${Math.max(1, v / Math.max(...o.dist) * 22)}px;${j + 1 === res.now ? 'background:#fff' : ''}"></i>`).join('')}</div></td></tr>`).join('')}
  </table>
  <p class="note">${res.options.length} shortlisted plans × 300 simulated races each, with safety cars, weather drift and lap-time noise. Rivals follow their cheapest legal plan. Pace, degradation and pit loss are fitted on laps 1–${res.lap} only.</p>`
}

/* ---------------- model ---------------- */
async function modelView() {
  navOn('model')
  const v = season.validation || [], v1 = season.v1 || [], imp = season.importance || []
  let bt = null
  try { bt = await getJSON('data/backtest.json') } catch { }
  const v1by = Object.fromEntries(v1.map(x => [x.race, x]))
  const maxImp = Math.max(...imp.map(x => x.importance), 1e-9)
  app.innerHTML = `<section class="hero" style="grid-template-columns:1fr"><div><h3>How the engine works</h3><h1>Model and validation</h1>
  <p class="lead">Every number on this site is computed from FastF1 timing data with no look-ahead: within a race, the pace model at lap N only sees laps 1 to N; across races, chronological scores only use earlier races.</p></div></section>
  <section class="section"><div class="head"><h2>Forecast: position 10 laps ahead</h2></div>
  <div class="compare">
    <div class="metric best"><small>v2 log loss</small><div class="v">${fmt(avg(v, 'logLoss'), 3)}</div><small>${pct(avg(v, 'accuracy'))} exact · ${pct(avg(v, 'within1'))} within one place</small></div>
    <div class="metric"><small>v1 log loss</small><div class="v">${v1.length ? fmt(avg(v1, 'logLoss'), 3) : '–'}</div><small>${v1.length ? pct(avg(v1, 'accuracy')) + ' exact' : ''}</small></div>
    <div class="metric"><small>Persistence baseline</small><div class="v">${fmt(avg(v, 'baselineLogLoss'), 3)}</div><small>${pct(avg(v, 'baselineAccuracy'))} exact</small></div>
  </div>
  <div class="panel" style="margin-top:14px;overflow:auto"><table class="tbl"><tr><th>Race (trained on earlier rounds)</th><th>Samples</th><th>v2 log loss</th><th>v1 log loss</th><th>Baseline</th><th>v2 exact</th><th>Within 1</th></tr>
  ${v.map(x => { const o = v1by[x.race]; const best = Math.min(x.logLoss, o?.logLoss ?? 9, x.baselineLogLoss); return `<tr><td>${esc(x.race)}</td><td>${x.samples}</td><td class="${x.logLoss === best ? 'win' : ''}">${fmt(x.logLoss, 3)}</td><td class="${o && o.logLoss === best ? 'win' : ''}">${o ? fmt(o.logLoss, 3) : '–'}</td><td class="${x.baselineLogLoss === best ? 'win' : ''}">${fmt(x.baselineLogLoss, 3)}</td><td>${pct(x.accuracy)}</td><td>${pct(x.within1)}</td></tr>` }).join('')}
  </table></div></section>
  ${imp.length ? `<section class="section"><div class="head"><h2>What drives the forecast</h2><span class="muted">Permutation importance on the last three races</span></div><div class="panel">${imp.slice(0, 16).map(x => `<div class="imp"><span>${esc(x.feature)}</span><div class="b" style="width:${Math.max(0.5, x.importance / maxImp * 100)}%"></div><span class="num">${fmt(x.importance, 3)}</span></div>`).join('')}</div></section>` : ''}
  ${bt ? backtestBlock(bt) : ''}
  <section class="section prose">
  <h2>Pace model</h2>
  <p>At every lap the engine refits one ridge regression on that race's clean laps so far (green flag, no pit in or out lap, accurate timing):</p>
  <pre>lap time = base + driver pace + compound offset
          + degradation × tyre age + curvature × tyre age²
          + lap slope × lap number          (fuel burn and track evolution)
          + slick penalty × field wet share
          + wet-tyre penalty × (1 − field wet share)</pre>
  <p>The fit is pulled toward priors learned from earlier races, so a compound nobody has used yet starts from season experience and moves to this race's data as laps arrive. Pit loss is measured from green-flag stops in the race so far (in-lap plus out-lap against two predicted laps) and shrunk toward the season prior.</p>
  <h2>Weather</h2>
  <p>Air and track temperature, humidity, wind and rainfall are aligned to each lap at the moment the leader completed it. The share of the field on intermediates or wets is the engine's read of how wet the track is: it drives the slick and wet-tyre penalties in the pace model and the tyre choices the strategist considers.</p>
  <h2>Position forecast</h2>
  <p>A gradient-boosted classifier predicts each driver's position class ten laps later (P1–P8, P9 or lower, DNF), the same target as v1. v2 adds live pace from the lap-by-lap fit, projected tyre degradation over the next ten laps, teammate pace gap, gaps ahead and behind, the two-compound rule, safety-car state and weather. Race pages show leave-one-race-out forecasts; the table above is strictly chronological.</p>
  <h2>Pitlane Strategist</h2>
  <p>Pick any driver at any lap. The strategist plans every rival's cheapest legal strategy, enumerates the driver's one- and two-stop options, scores all of them in a deterministic race, then runs the shortlist through 300 Monte Carlo races each. Each race samples safety cars and virtual safety cars from hazards learned on earlier races, lap-time noise from the fit's residuals, and drift in track wetness. Cars cannot pass on track without a circuit-specific pace advantage; pit stops under a safety car cost 55% of a green-flag stop. Every plan uses the same random draws, so differences come from the strategy rather than luck.</p>
  <h2>Assumptions</h2>
  <p>Fresh sets of each compound are assumed available. Overtaking thresholds per circuit and maximum stint lengths are set by hand. Pit loss under a safety car is a fixed fraction. Retirements are not simulated. Driver Elo ratings come from an external table.</p>
  </section>`
}

function backtestBlock(bt) {
  return `<section class="section"><div class="head"><h2>Strategist backtest</h2><span class="muted">${bt.decisions} pit decisions across ${bt.races} races</span></div>
  <div class="compare">
    <div class="metric best"><small>Matched the team's stop within ±2 laps</small><div class="v">${pct(bt.within2)}</div><small>${pct(bt.within5)} within ±5 laps</small></div>
    <div class="metric"><small>Matched the compound fitted</small><div class="v">${pct(bt.compound)}</div><small>for the next stop</small></div>
    <div class="metric"><small>Said "stop soon" five laps out</small><div class="v">${pct(bt.stopSoon)}</div><small>recommended a stop within 10 laps</small></div>
  </div><p class="note">${esc(bt.method)}</p></section>`
}

route()
