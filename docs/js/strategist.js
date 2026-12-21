// Pitlane Strategist: a lap-by-lap Monte Carlo race simulator and strategy search.
// Runs in the browser and in Node (tests and backtests). Every input comes from the
// race JSON exported by src/v2/build.py, fitted only on laps up to the chosen lap.

export const DRY = ['SOFT', 'MEDIUM', 'HARD']
export const WET = ['INTERMEDIATE', 'WET']
const LETTER = { S: 'SOFT', M: 'MEDIUM', H: 'HARD', I: 'INTERMEDIATE', W: 'WET' }
// Longest sensible stint on each compound before the tyre is beyond use (assumption).
export const LIFE = { SOFT: 28, MEDIUM: 40, HARD: 52, INTERMEDIATE: 40, WET: 40 }
const SC_PIT_FACTOR = 0.55, VSC_PIT_FACTOR = 0.7, SC_GAP = 0.9, DIRTY_AIR = 0.25

export function rng(seed) {
  let a = seed >>> 0
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  let spare = null
  next.normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s }
    let u = 0, v = 0
    while (u === 0) u = next()
    v = next()
    const m = Math.sqrt(-2 * Math.log(u))
    spare = m * Math.sin(2 * Math.PI * v)
    return m * Math.cos(2 * Math.PI * v)
  }
  return next
}

export function paramsAt(race, lap) {
  let best = null
  for (const k of Object.keys(race.params)) if (+k <= lap && (best === null || +k > best)) best = +k
  return best === null ? null : race.params[best]
}

export function lapTime(p, code, compound, age, lap, wet) {
  const slick = !WET.includes(compound)
  return p.base + (p.driver[code] ?? 0) + (p.offset[compound] ?? 0) + (p.deg[compound] ?? 0) * age +
    (p.quad[compound] ?? 0) * age * age + p.lapSlope * lap + (slick ? p.slickWet * wet : p.wetDry * (1 - wet))
}

// Race state at the end of `lap`: who is running, where, on what.
export function stateAt(race, lap) {
  const rows = race.laps[lap] || []
  const p = paramsAt(race, lap)
  const cars = rows.filter(r => r[1] !== null && r[2] !== null).map(r => ({
    code: r[0], pos: r[1], t: r[2], compound: LETTER[r[5]] || 'MEDIUM', age: r[6] ?? 1,
    stops: r[9], rule: r[10], pitting: r[7],
  }))
  // A car entering the pits at the end of this lap already has its stop under way.
  const next = new Map((race.laps[lap + 1] || []).map(r => [r[0], r]))
  for (const c of cars) if (c.pitting && next.has(c.code)) {
    c.compound = LETTER[next.get(c.code)[5]] || c.compound
    c.age = 0; c.stops += 1; c.inPit = true
  }
  cars.sort((a, b) => a.pos - b.pos)
  const wet = race.wetShare?.[lap] ?? 0
  return { lap, total: race.totalLaps, cars, p, wet, hazard: race.hazard, passDelta: race.passDelta, state: race.state?.[lap] || 'GREEN' }
}

const dryRace = s => s.cars.every(c => !WET.includes(c.compound)) && s.wet < 0.3

// Deterministic total time of a single car's plan, ignoring traffic: used to plan rivals.
function planCost(s, car, stops) {
  let t = 0, comp = car.compound, age = car.age
  const p = s.p
  for (let n = s.lap + 1; n <= s.total; n++) {
    const stop = stops.find(x => x.lap === n)
    t += lapTime(p, car.code, comp, age + 1, n, s.wet)
    age++
    if (stop) { t += p.pitLoss; comp = stop.compound; age = 0 }
  }
  return t
}

function legal(s, car, stops) {
  const used = new Set([car.compound, ...stops.map(x => x.compound)])
  if (car.rule || !dryRace(s)) return true
  return DRY.filter(c => used.has(c)).length >= 2
}

function lifeOk(s, car, stops) {
  let comp = car.compound, start = s.lap - car.age
  const seq = [...stops].sort((a, b) => a.lap - b.lap)
  for (const st of seq) {
    if (st.lap - start > LIFE[comp]) return false
    comp = st.compound; start = st.lap
  }
  return s.total - start <= LIFE[comp]
}

function tyreChoices(s) {
  if (s.wet > 0.6) return ['INTERMEDIATE', 'WET']
  if (s.wet > 0.3) return ['INTERMEDIATE', 'MEDIUM', 'SOFT']
  return DRY
}

// Rival expectation: each other car follows its cheapest legal plan of up to two stops.
export function rivalPlan(s, car) {
  const R = s.total - s.lap
  const options = [[]]
  const choices = tyreChoices(s)
  for (let a = s.lap + 1; a <= s.total - 2; a++) for (const c of choices) options.push([{ lap: a, compound: c }])
  if (R > 24) for (let a = s.lap + 4; a <= s.total - 8; a += 3) for (let b = a + 6; b <= s.total - 3; b += 3)
    for (const c1 of choices) for (const c2 of choices) options.push([{ lap: a, compound: c1 }, { lap: b, compound: c2 }])
  let best = null, bestT = Infinity
  for (const o of options) {
    if (!legal(s, car, o) || !lifeOk(s, car, o)) continue
    const t = planCost(s, car, o)
    if (t < bestT) { bestT = t; best = o }
  }
  return best || [{ lap: Math.min(s.lap + 1, s.total - 1), compound: car.compound === 'HARD' ? 'MEDIUM' : 'HARD' }]
}

// One Monte Carlo race from lap s.lap to the flag. plans: code -> [{lap, compound}].
export function simulate(s, plans, rand, opts = {}) {
  const p = s.p, sigma = p.sigma
  const cars = s.cars.map(c => ({ ...c, plan: plans[c.code] || [], done: 0, t: c.t + (c.inPit ? 0.6 * p.pitLoss : 0) }))
  let sc = 0, vsc = 0, wet = s.wet
  const events = []
  for (let n = s.lap + 1; n <= s.total; n++) {
    if (!opts.calm && sc === 0 && vsc === 0) {
      const u = rand()
      if (u < s.hazard.sc) { sc = Math.max(2, Math.round(s.hazard.scLaps + rand.normal())); events.push(['SC', n]) }
      else if (u < s.hazard.sc + s.hazard.vsc) { vsc = Math.max(1, Math.round(s.hazard.vscLaps + 0.5 * rand.normal())); events.push(['VSC', n]) }
    }
    if (!opts.calm) wet = Math.min(1, Math.max(0, wet + (opts.wetDrift || 0) + 0.02 * rand.normal()))
    const order = [...cars].sort((a, b) => a.t - b.t)
    const pace = new Map()
    for (const c of order) {
      const stop = c.plan.find(x => x.lap === n)
      let lt = lapTime(p, c.code, c.compound, c.age + 1, n, wet) + (opts.calm ? 0 : sigma * rand.normal())
      if (sc) lt += 0.4 * p.base
      else if (vsc) lt += 0.3 * p.base
      pace.set(c.code, lt)
      c.age++
      if (stop) {
        const factor = sc ? SC_PIT_FACTOR : vsc ? VSC_PIT_FACTOR : 1
        lt += p.pitLoss * factor + (opts.calm ? 0 : 0.8 * rand.normal())
        c.compound = stop.compound; c.age = 0; c.stops++; c.done++
        c.pitted = n
      }
      c.t += lt
    }
    // Track position: a car that did not pit cannot pass the car ahead without enough pace.
    const after = [...cars].sort((a, b) => a.t - b.t)
    for (let i = 1; i < order.length; i++) {
      const c = order[i], ahead = order[i - 1]
      if (c.pitted === n || ahead.pitted === n) continue
      if (c.t < ahead.t + 0.2) {
        const delta = pace.get(ahead.code) - pace.get(c.code)
        if (sc || vsc || delta < s.passDelta) c.t = Math.max(c.t, ahead.t + 0.3 + (sc ? 0 : DIRTY_AIR))
      }
    }
    if (sc) {
      const field = [...cars].sort((a, b) => a.t - b.t)
      for (let i = 1; i < field.length; i++) field[i].t = Math.min(field[i].t, field[i - 1].t + SC_GAP + 0.5 * (field[i].t - field[i - 1].t))
      sc--
    } else if (vsc) vsc--
    void after
  }
  const final = [...cars].sort((a, b) => a.t - b.t)
  final.forEach((c, i) => { c.finish = i + 1 })
  return { cars: final, events }
}

function describe(stops) {
  if (!stops.length) return 'No further stops'
  return stops.map(x => `L${x.lap} ${x.compound[0] + x.compound.slice(1).toLowerCase()}`).join(' → ')
}

function candidates(s, car, extra = []) {
  const out = [[]]
  const choices = tyreChoices(s)
  const R = s.total - s.lap
  for (let a = s.lap + 1; a <= Math.min(s.total - 2, s.lap + 25); a++) for (const c of choices) out.push([{ lap: a, compound: c }])
  if (R > 20) for (let a = s.lap + 1; a <= s.total - 10; a += 2) for (let b = a + 8; b <= s.total - 3; b += 2)
    for (const c1 of choices) for (const c2 of choices) out.push([{ lap: a, compound: c1 }, { lap: b, compound: c2 }])
  for (const e of extra) out.push(e)
  const seen = new Set()
  return out.filter(o => {
    const k = JSON.stringify(o)
    if (seen.has(k)) return false
    seen.add(k)
    return legal(s, car, o) && lifeOk(s, car, o)
  })
}

// Search the driver's best plan from this lap. Common random numbers across plans,
// so differences come from the strategy, not from luck in the draws.
export function advise(race, lap, code, { runs = 300, shortlist = 8, seed = 7, actual = null } = {}) {
  const s = stateAt(race, lap)
  if (!s.p) return { error: 'The pace model needs a few clean laps before it can advise.' }
  const me = s.cars.find(c => c.code === code)
  if (!me) return { error: 'This driver is not running at this lap.' }
  if (lap >= s.total - 1) return { error: 'The race is effectively over.' }
  const plans = {}
  for (const c of s.cars) if (c.code !== code) plans[c.code] = rivalPlan(s, c)
  const extra = actual ? [actual] : []
  const pool = candidates(s, me, extra)
  // Stage 1: calm, deterministic race for every candidate.
  const scored = pool.map(stops => {
    const r = simulate(s, { ...plans, [code]: stops }, rng(1), { calm: true })
    const mine = r.cars.find(c => c.code === code)
    return { stops, calm: mine.finish, time: mine.t }
  }).sort((a, b) => a.time - b.time)
  const keep = scored.slice(0, shortlist)
  if (actual && !keep.some(k => JSON.stringify(k.stops) === JSON.stringify(actual))) {
    const a = scored.find(k => JSON.stringify(k.stops) === JSON.stringify(actual))
    if (a) keep.push(a)
  }
  // Stage 2: Monte Carlo with safety cars, weather drift and lap-time noise.
  const results = keep.map(k => ({ ...k, finishes: [], times: [] }))
  const scSeen = []
  for (let i = 0; i < runs; i++) {
    for (const k of results) {
      const r = simulate(s, { ...plans, [code]: k.stops }, rng(seed * 100003 + i))
      const mine = r.cars.find(c => c.code === code)
      k.finishes.push(mine.finish); k.times.push(mine.t)
      if (k === results[0]) scSeen.push(r.events.some(e => e[0] === 'SC' && e[1] <= lap + 10))
    }
  }
  const now = me.pos
  for (const k of results) {
    const n = k.finishes.length
    k.expected = k.finishes.reduce((a, b) => a + b, 0) / n
    k.pGain = k.finishes.filter(f => f < now).length / n
    k.pLoss = k.finishes.filter(f => f > now).length / n
    k.pPodium = k.finishes.filter(f => f <= 3).length / n
    k.pPoints = k.finishes.filter(f => f <= 10).length / n
    k.dist = Array.from({ length: s.cars.length }, (_, j) => k.finishes.filter(f => f === j + 1).length / n)
    k.meanTime = k.times.reduce((a, b) => a + b, 0) / n
    k.label = describe(k.stops)
    k.isActual = actual && JSON.stringify(k.stops) === JSON.stringify(actual)
  }
  results.sort((a, b) => a.expected - b.expected || a.meanTime - b.meanTime)
  const best = results[0]
  return {
    lap, code, now, total: s.total, options: results, best,
    call: callFor(best, lap), why: explain(s, me, best, results, plans, scSeen),
    rivals: plans, pScIn10: scSeen.filter(Boolean).length / Math.max(1, scSeen.length),
  }
}

function callFor(best, lap) {
  const next = best.stops[0]
  if (!next) return { action: 'STAY OUT', detail: 'Run to the flag on this set' }
  const name = next.compound[0] + next.compound.slice(1).toLowerCase()
  if (next.lap === lap + 1) return { action: 'BOX THIS LAP', detail: `Fit ${name}s` }
  return { action: `BOX IN ${next.lap - lap} LAPS`, detail: `Lap ${next.lap} for ${name}s` }
}

// Where the driver would rejoin after stopping now, from current gaps.
export function rejoin(s, code) {
  const me = s.cars.find(c => c.code === code)
  const t = me.t + s.p.pitLoss
  const others = s.cars.filter(c => c.code !== code).sort((a, b) => a.t - b.t)
  let pos = 1
  for (const c of others) if (c.t < t) pos++
  const ahead = others.filter(c => c.t < t).at(-1), behind = others.find(c => c.t >= t)
  return { pos, ahead: ahead && { code: ahead.code, gap: t - ahead.t }, behind: behind && { code: behind.code, gap: behind.t - t } }
}

function f1(x) { return (Math.round(x * 10) / 10).toFixed(1) }

function explain(s, me, best, all, plans, scSeen) {
  const out = []
  const p = s.p
  const fresh = c => lapTime(p, me.code, c, 1, s.lap + 1, s.wet)
  const worn = lapTime(p, me.code, me.compound, me.age + 1, s.lap + 1, s.wet)
  const name = c => c[0] + c.slice(1).toLowerCase()
  const next = best.stops[0]
  if (next) {
    const gain = worn - fresh(next.compound)
    out.push(`${name(me.compound)}s are ${me.age} laps old. A fresh set of ${name(next.compound)}s would be ${f1(Math.abs(gain))}s a lap ${gain > 0 ? 'faster' : 'slower'} right now, against a ${f1(p.pitLoss)}s pit loss.`)
    const j = rejoin(s, me.code)
    let txt = `Stopping now rejoins in P${j.pos}`
    if (j.ahead) txt += `, ${f1(j.ahead.gap)}s behind ${j.ahead.code}`
    if (j.behind) txt += ` and ${f1(j.behind.gap)}s ahead of ${j.behind.code}`
    out.push(txt + '.')
    const idx = s.cars.findIndex(c => c.code === me.code)
    const target = s.cars[idx - 1]
    if (target && me.t - target.t < p.pitLoss) {
      const theirs = plans[target.code]?.[0]
      if (theirs && theirs.lap > next.lap) out.push(`${target.code} is ${f1(me.t - target.t)}s ahead and expected to stop on lap ${theirs.lap}: stopping first on lap ${next.lap} is the undercut.`)
      else if (theirs && theirs.lap < next.lap) out.push(`${target.code} is expected to stop on lap ${theirs.lap}, before you: staying out longer sets up the overcut with clean air.`)
    }
  } else {
    out.push(`The current ${name(me.compound)}s can reach the flag: degradation over the remaining ${s.total - s.lap} laps costs less than the ${f1(p.pitLoss)}s a stop would.`)
  }
  const alt = all.find(o => o !== best)
  if (alt) out.push(`Next best is ${alt.label} (expected P${f1(alt.expected)} vs P${f1(best.expected)}).`)
  const pSc = scSeen.filter(Boolean).length / Math.max(1, scSeen.length)
  if (pSc > 0.05) out.push(`There is a ${Math.round(pSc * 100)}% chance of a Safety Car in the next 10 laps; a stop under it costs about ${f1(p.pitLoss * (1 - SC_PIT_FACTOR))}s less.`)
  if (s.wet > 0.15) out.push(`${Math.round(s.wet * 100)}% of the field is on intermediates or wets, so the track is being treated as ${s.wet > 0.5 ? 'wet' : 'mixed'}.`)
  return out
}

// What the team actually did from this lap on, for comparison.
export function actualPlan(race, code, lap) {
  const stops = (race.stops || []).filter(x => x.Driver === code && x.Lap > lap && x.To)
  return stops.map(x => ({ lap: x.Lap, compound: x.To }))
}
