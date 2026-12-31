// Pitlane Strategist: a lap-by-lap Monte Carlo race simulator and strategy search.
// Runs in the browser and in Node (tests and backtests). Every input comes from the
// race JSON exported by src/v2/build.py, fitted only on laps up to the chosen lap.

export const DRY = ['SOFT', 'MEDIUM', 'HARD']
export const WET = ['INTERMEDIATE', 'WET']

// Behaviour learned from earlier seasons (src/v2/behaviour.py): when teams stop, what they
// fit, and how likely a pass is at each circuit. Without it the simulator falls back
// to fixed rules, which is also how the backtest measures what learning adds.
let B = null
export function setBehaviour(b) { B = b }
const sigmoid = x => 1 / (1 + Math.exp(-x))

export function pitChance(c, lap, total, sc, vsc, need, degLoss, wet) {
  const w = B.pit, rel = Math.min(c.age / (B.typical[c.compound] ?? 22), 2.5)
  const soft = c.compound === 'SOFT' ? 1 : 0, hard = c.compound === 'HARD' ? 1 : 0
  const onWet = c.compound === 'INTERMEDIATE' || c.compound === 'WET' ? 1 : 0
  const prog = lap / total, late = Math.min(1, Math.max(0, (prog - 0.6) / 0.4)), st = Math.min(c.stops, 3), r1 = Math.min(rel, 1)
  return sigmoid(w.bias + w.rel * rel + w.rel2 * rel * rel + w.over * Math.max(rel - 1, 0) + w.soft * soft + w.hard * hard +
    w.softRel * soft * rel + w.hardRel * hard * rel + w.sc * sc + w.vsc * vsc + w.scRel * sc * r1 + w.vscRel * vsc * r1 +
    w.need * need + w.needLate * need * late + w.late * late + (total - lap <= 8 ? w.last8 : 0) + (lap <= 6 ? w.early : 0) +
    w.stops * st + w.stopsRel * st * rel + w.degLoss * Math.min(4, Math.max(-1, degLoss)) +
    w.wetMismatch * (1 - onWet) * wet + w.dryMismatch * onWet * (1 - wet))
}

export function tyreOdds(compound, need, left) {
  const s = compound === 'SOFT' ? 1 : 0, h = compound === 'HARD' ? 1 : 0
  const x = [1, s, h, need, left, left * left, need * s, need * h]
  const e = DRY.map(c => c === compound && need ? 0 : Math.exp(B.choice[c].reduce((a, w, i) => a + w * x[i], 0)))
  const t = e.reduce((a, b) => a + b, 0)
  return e.map(v => v / t)
}

export function passChance(circuit, delta, gap) {
  const w = B.pass.terms, d = Math.min(3, Math.max(-2, delta)), close = gap < 1 ? 1 : 0
  return sigmoid(w.bias + w.delta * d + w.deltaPos * Math.max(d, 0) + w.gap * gap + w.close * close + w.closeDelta * close * d + (B.pass.circuits[circuit] ?? 0))
}

const LETTER = { S: 'SOFT', M: 'MEDIUM', H: 'HARD', I: 'INTERMEDIATE', W: 'WET' }
// Longest sensible stint on each compound before the tyre is beyond use (assumption).
export const LIFE = { SOFT: 28, MEDIUM: 40, HARD: 52, INTERMEDIATE: 45, WET: 40 }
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

// The same fit with tyre wear steadied by earlier seasons (src/v2/tyres.py). Used for planning ahead.
export function planParams(race, lap) {
  const p = paramsAt(race, lap)
  return p && p.plan ? { ...p, ...p.plan, live: p } : p
}

export function lapTime(p, code, compound, age, lap, wet) {
  const slick = !WET.includes(compound)
  return p.base + (p.driver[code] ?? 0) + (p.offset[compound] ?? 0) + (p.deg[compound] ?? 0) * age +
    (p.quad[compound] ?? 0) * age * age + p.lapSlope * lap + (slick ? p.slickWet * wet : p.wetDry * (1 - wet))
}

// Race state at the end of `lap`: who is running, where, on what. Never reads a later lap.
export function stateAt(race, lap) {
  if (race.frozen) return race.frozen
  const rows = race.laps[lap] || []
  const cars = rows.filter(r => r[1] !== null && r[2] !== null).map(r => ({
    code: r[0], pos: r[1], t: r[2], compound: LETTER[r[5]] || 'MEDIUM', age: r[6] ?? 1,
    stops: r[9], rule: r[10], pitting: r[7],
  }))
  cars.sort((a, b) => a.pos - b.pos)
  const s = { lap, total: race.totalLaps, cars, p: planParams(race, lap), wet: race.wetShare?.[lap] ?? 0, hazard: race.hazard,
    passDelta: race.passDelta, circuit: race.circuit, minStops: race.minStops || 0, maxStint: race.maxStint || 99, state: race.state?.[lap] || 'GREEN' }
  return finishStops(s)
}

// A car entering the pits has its stop under way, but its next tyre is not known until it comes out:
// assume the likeliest one.
export function finishStops(s) {
  const wet = s.wet > 0.3
  for (const c of s.cars) if (c.pitting) {
    if (!wet && DRY.includes(c.compound)) {
      const o = B ? tyreOdds(c.compound, c.rule ? 0 : 1, (s.total - s.lap) / s.total) : null
      c.compound = o ? DRY[o.indexOf(Math.max(...o))] : c.compound === 'HARD' ? 'MEDIUM' : 'HARD'
    }
    c.age = 0; c.stops += 1; c.rule = true; c.inPit = true; c.guess = true
  }
  return s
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
  if (car.stops + stops.length < s.minStops) return false
  const used = new Set([car.compound, ...stops.map(x => x.compound)])
  if (car.rule || !dryRace(s)) return true
  return DRY.filter(c => used.has(c)).length >= 2
}

function lifeOk(s, car, stops) {
  let comp = car.compound, start = s.lap - car.age
  const seq = [...stops].sort((a, b) => a.lap - b.lap)
  for (const st of seq) {
    if (st.lap - start > Math.min(LIFE[comp] ?? 40, s.maxStint)) return false
    comp = st.compound; start = st.lap
  }
  return s.total - start <= Math.min(LIFE[comp] ?? 40, s.maxStint)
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

// The pit-stop model was trained on the live fit's wear, so it keeps reading that.
const degLoss = (q, c) => { const p = q.live || q; return (p.deg[c.compound] ?? 0) * c.age + (p.quad[c.compound] ?? 0) * c.age * c.age }
const needsStop = (s, c) => !c.rule || c.stops < s.minStops

// The most likely plan for a rival: it stops once the chance it has already stopped passes one half.
export function expectedPlan(s, car) {
  if (!B || !dryRace(s)) return rivalPlan(s, car)
  const c = { ...car }, plan = []
  let cum = 0
  for (let n = s.lap + 1; n < s.total; n++) {
    const need = needsStop(s, c)
    const h = pitChance(c, n, s.total, 0, 0, need ? 1 : 0, degLoss(s.p, c), s.wet)
    cum += -Math.log(1 - h); c.age++
    if (cum > Math.LN2 || c.age >= s.maxStint || (need && n === s.total - 1)) {
      const o = tyreOdds(c.compound, c.rule ? 0 : 1, (s.total - n) / s.total)
      c.compound = DRY[o.indexOf(Math.max(...o))]; c.rule = true; c.stops++; c.age = 0; cum = 0
      plan.push({ lap: n, compound: c.compound })
    }
  }
  return plan
}

// One Monte Carlo race from lap s.lap to the flag. plans: code -> [{lap, compound}].
export function simulate(s, plans, rand, opts = {}) {
  const p = s.p, sigma = p.sigma
  const learned = B && !opts.calm && !opts.fixed, dry = dryRace(s)
  const cars = s.cars.map(c => ({ ...c, plan: plans[c.code] || [], auto: learned && dry && c.code !== opts.me, press: 0, done: 0, t: c.t + (c.inPit ? 0.6 * p.pitLoss : 0) }))
  let sc = 0, vsc = 0, wet = s.wet
  const events = []
  let forced = opts.forceSC
  for (let n = s.lap + 1; n <= s.total; n++) {
    if (forced) { sc = 4; forced = false; events.push(['SC', n]) }
    else if (!opts.calm && sc === 0 && vsc === 0) {
      const u = rand()
      if (u < s.hazard.sc) { sc = Math.max(2, Math.round(s.hazard.scLaps + rand.normal())); events.push(['SC', n]) }
      else if (u < s.hazard.sc + s.hazard.vsc) { vsc = Math.max(1, Math.round(s.hazard.vscLaps + 0.5 * rand.normal())); events.push(['VSC', n]) }
    }
    if (!opts.calm) wet = Math.min(1, Math.max(0, wet + (opts.wetDrift || 0) + 0.02 * rand.normal()))
    const order = [...cars].sort((a, b) => a.t - b.t)
    const pace = new Map(), gaps = new Map()
    for (let i = 1; i < order.length; i++) gaps.set(order[i].code, order[i].t - order[i - 1].t)
    if (learned) for (const c of cars) {
      c.u = rand()                                  // drawn for every car on every lap, so plans share their luck
      const v = rand(), z = rand()
      c.next = null
      if (c.auto && n < s.total) {
        const need = needsStop(s, c)
        const h = pitChance(c, n, s.total, sc ? 1 : 0, vsc ? 1 : 0, need ? 1 : 0, degLoss(p, c), wet)
        if (v < h || c.age + 1 >= s.maxStint || (need && n === s.total - 1)) {
          const o = tyreOdds(c.compound, c.rule ? 0 : 1, (s.total - n) / s.total)
          c.next = { lap: n, compound: z < o[0] ? DRY[0] : z < o[0] + o[1] ? DRY[1] : DRY[2] }
        }
      }
    }
    for (const c of order) {
      const stop = c.auto ? c.next : c.plan.find(x => x.lap === n)
      const clean = lapTime(p, c.code, c.compound, c.age + 1, n, wet)
      let lt = clean + (opts.calm ? 0 : sigma * rand.normal())
      if (sc) lt += 0.4 * p.base
      else if (vsc) lt += 0.3 * p.base
      pace.set(c.code, B && !opts.fixed ? clean : lt)
      c.age++
      if (stop) {
        const factor = sc ? SC_PIT_FACTOR : vsc ? VSC_PIT_FACTOR : 1
        lt += p.pitLoss * factor + (opts.calm ? 0 : 0.8 * rand.normal())
        c.compound = stop.compound; c.age = 0; c.stops++; c.done++; c.rule = true
        c.pitted = n
      }
      c.t += lt
    }
    // Track position: a car that did not pit cannot pass the car ahead without enough pace.
    const after = [...cars].sort((a, b) => a.t - b.t)
    for (let i = 1; i < order.length; i++) {
      const c = order[i], ahead = order[i - 1]
      if (c.pitted === n || ahead.pitted === n) continue
      if (B && !opts.fixed) {
        const gap = gaps.get(c.code), delta = pace.get(ahead.code) - pace.get(c.code)
        if (sc || vsc) { c.t = Math.max(c.t, ahead.t + 0.3); continue }
        if (gap < 2) {
          const chance = passChance(s.circuit, delta, gap)
          c.press += -Math.log(1 - Math.min(chance, 0.999))
          const passes = opts.calm ? c.press > Math.LN2 : c.u < chance
          if (passes) { if (c.t > ahead.t - 0.3) ahead.t = c.t + 0.3; c.press = 0 }   // the passed car loses the time, the passer gains none
          else c.t = Math.max(c.t, ahead.t + 0.3 + DIRTY_AIR)
        } else if (c.t < ahead.t + 0.3) c.t = ahead.t + 0.3 + DIRTY_AIR
        continue
      }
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

// Finish distribution for the whole field, every car driven by the learned behaviour.
export function fieldOdds(race, lap, { runs = 300, seed = 11, fixed = false } = {}) {
  const s = stateAt(race, lap)
  if (!s.p) return null
  const plans = {}
  for (const c of s.cars) plans[c.code] = fixed ? rivalPlan(s, c) : expectedPlan(s, c)
  const n = s.cars.length, out = Object.fromEntries(s.cars.map(c => [c.code, new Array(n).fill(0)]))
  for (let i = 0; i < runs; i++) for (const c of simulate(s, plans, rng(seed * 100003 + i), { fixed }).cars) out[c.code][c.finish - 1] += 1 / runs
  return out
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
export function advise(race, lap, code, { runs = 300, shortlist = 8, seed = 7, fixed = false } = {}) {
  const s = stateAt(race, lap)
  if (!s.p) return { error: 'The pace model needs a few clean laps before it can advise.' }
  const me = s.cars.find(c => c.code === code)
  if (!me) return { error: 'This driver is not running at this lap.' }
  if (lap >= s.total - 1) return { error: 'The race is effectively over.' }
  const plans = {}
  for (const c of s.cars) if (c.code !== code) plans[c.code] = fixed ? rivalPlan(s, c) : expectedPlan(s, c)
  let pool = candidates(s, me)
  if (!pool.length) {
    // Late in a race with stops still owed (Monaco 2025), or tyres already past their life: allow short stints.
    const short = []
    for (let a = lap + 1; a < s.total; a++) for (const c1 of tyreChoices(s)) {
      short.push([{ lap: a, compound: c1 }])
      for (let b = a + 1; b < Math.min(s.total, a + 12); b++) for (const c2 of tyreChoices(s)) short.push([{ lap: a, compound: c1 }, { lap: b, compound: c2 }])
    }
    pool = short.filter(o => legal(s, me, o))
  }
  if (!pool.length) return { error: 'No legal strategy is left for this driver.' }
  // Stage 1: calm, deterministic race for every candidate.
  const scored = pool.map(stops => {
    const r = simulate(s, { ...plans, [code]: stops }, rng(1), { calm: true, fixed })
    const mine = r.cars.find(c => c.code === code)
    return { stops, calm: mine.finish, time: mine.t }
  }).sort((a, b) => a.time - b.time)
  const keep = scored.slice(0, shortlist)
  // Stage 2: Monte Carlo with safety cars, weather drift and lap-time noise.
  const results = keep.map(k => ({ ...k, finishes: [], times: [] }))
  const scSeen = []
  for (let i = 0; i < runs; i++) {
    for (const k of results) {
      const r = simulate(s, { ...plans, [code]: k.stops }, rng(seed * 100003 + i), { me: code, fixed })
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
  }
  // Plans within a tenth of a place are a tie on position, so the faster one wins it.
  const top = Math.min(...results.map(k => k.expected))
  const tier = k => k.expected <= top + 0.1 ? 0 : 1
  results.sort((a, b) => tier(a) - tier(b) || (tier(a) ? a.expected - b.expected : a.meanTime - b.meanTime))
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

// The genuinely different plans open to a driver: one per tyre sequence, each at its best timing.
const planKey = o => o.map(x => x.compound[0]).join('')
const summarise = (k, now, n) => {
  const f = [...k.finishes].sort((a, b) => a - b), m = f.length, share = t => f.filter(t).length / m
  return { stops: k.stops, window: k.window, label: describe(k.stops), expected: f.reduce((a, b) => a + b, 0) / m, meanTime: k.times.reduce((a, b) => a + b, 0) / m,
    good: f[Math.floor(m * 0.1)], bad: f[Math.floor(m * 0.9)], pGain: share(x => x < now), pLoss: share(x => x > now), pWin: share(x => x === 1),
    pPodium: share(x => x <= 3), pPoints: share(x => x <= 10), dist: Array.from({ length: n }, (_, j) => share(x => x === j + 1)) }
}
const rank = rows => {
  const top = Math.min(...rows.map(k => k.expected)), tier = k => k.expected <= top + 0.1 ? 0 : 1
  return rows.sort((a, b) => tier(a) - tier(b) || (tier(a) ? a.expected - b.expected : a.meanTime - b.meanTime))
}

export function strategyOptions(race, lap, code, { runs = 300, families = 5, seed = 7, forceSC = false, include = null, only = null } = {}) {
  const s = stateAt(race, lap)
  if (!s.p) return { error: 'I need a few more clean laps before I can judge pace.' }
  const me = s.cars.find(c => c.code === code)
  if (!me) return { error: `${code} is not running.` }
  if (lap >= s.total - 1) return { error: 'There is no time left for another stop.' }
  const plans = {}
  for (const c of s.cars) if (c.code !== code) plans[c.code] = expectedPlan(s, c)
  let pick
  if (only) pick = only.map(stops => ({ stops }))
  else {
    let pool = candidates(s, me).filter(o => o.length < 2 || (o[0].lap - lap) % 3 === 1)
    if (!pool.length) for (let a = lap + 1; a < s.total; a++) for (const c of tyreChoices(s)) if (legal(s, me, [{ lap: a, compound: c }])) pool.push([{ lap: a, compound: c }])
    if (!pool.length) return { error: 'No legal strategy is left from here.' }
    const best = new Map()
    for (const stops of pool) {
      const mine = simulate(s, { ...plans, [code]: stops }, rng(1), { calm: true, forceSC }).cars.find(c => c.code === code)
      const k = planKey(stops), g = best.get(k) || { time: Infinity, all: [] }
      g.all.push([stops, mine.t])
      if (mine.t < g.time) { g.time = mine.t; g.stops = stops }
      best.set(k, g)
    }
    const groups = [...best.values()].sort((a, b) => a.time - b.time)
    pick = groups.slice(0, families)
    const stay = best.get('')
    if (stay && !pick.includes(stay)) pick.push(stay)
    // First-stop laps that cost no more than a second and a half against the best one.
    for (const g of pick) if (g.stops.length) {
      const near = g.all.filter(([, t]) => t <= g.time + 1.5).map(([o]) => o[0].lap)
      g.window = [Math.min(...near), Math.max(...near)]
    }
    const now = scoredNow(pick, best)
    if (now) pick.push(now)
  }
  if (include) pick.push({ stops: include, asked: true })
  const rows = pick.map(k => ({ ...k, all: null, finishes: [], times: [] }))
  let sc = 0
  for (let i = 0; i < runs; i++) for (const k of rows) {
    const r = simulate(s, { ...plans, [code]: k.stops }, rng(seed * 100003 + i), { me: code, forceSC })
    const mine = r.cars.find(c => c.code === code)
    k.finishes.push(mine.finish); k.times.push(mine.t)
    if (k === rows[0] && r.events.some(e => e[0] === 'SC' && e[1] <= lap + 10)) sc++
  }
  const options = rank(rows.map(k => ({ ...summarise(k, me.pos, s.cars.length), asked: k.asked, boxNow: k.stops[0]?.lap === lap + 1 })))
  return { s, me, plans, options, pSC: sc / runs, runs }

  // Always price stopping right now, since that is the live decision.
  function scoredNow(pick, best) {
    if (pick.some(g => g.stops[0]?.lap === lap + 1)) return null
    const now = [...best.values()].flatMap(g => g.all).filter(([o]) => o[0]?.lap === lap + 1).sort((a, b) => a[1] - b[1])[0]
    return now ? { stops: now[0] } : null
  }
}

export function legalPlan(race, lap, code, stops) {
  const s = stateAt(race, lap), me = s.cars.find(c => c.code === code)
  return { legal: legal(s, me, stops), life: lifeOk(s, me, stops) }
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
