// What the pit wall can know at the moment one driver crosses the line.
//
// freeze(race, lap, code) builds a new object from scratch. It copies in only facts whose
// timestamp is at or before that moment. Everything else about the race is simply not in it,
// so nothing downstream can peek, even by mistake. tests/snapshot.test.mjs scrambles every
// later value in a race and checks that no answer changes.
import { finishStops, planParams } from './strategist.js'

const FULL = { S: 'SOFT', M: 'MEDIUM', H: 'HARD', I: 'INTERMEDIATE', W: 'WET' }
const CLOCK = 12, STATE = 11

export function freeze(race, lap, code) {
  const find = (l, c) => (race.laps[l] || []).find(r => r[0] === c)
  const mine = find(lap, code)
  if (!mine || mine[CLOCK] == null) return null
  const now = mine[CLOCK]

  const cars = [], history = {}
  let common = lap                                       // last lap every running car has finished
  for (const c of (race.laps[1] || []).map(r => r[0])) {
    // Latest lap this car had completed by now. Walk forward and stop at the first unknown one.
    let n = 0
    history[c] = []
    while (n < lap) {
      const r = find(n + 1, c)
      if (!r || r[CLOCK] == null || r[CLOCK] > now) break
      history[c].push(r); n++
    }
    if (!n) continue
    const r = history[c][n - 1], ref = find(n, code)
    let gap = r[CLOCK] - ref[CLOCK]                      // seconds behind our driver, last time both were timed
    if (n < lap) {
      if (now - r[CLOCK] > 1.6 * (now - (find(lap - 1, code)?.[CLOCK] ?? now)) + Math.max(gap, 0) + 30) continue  // stopped on track
      gap = Math.max(gap, 0.2)                           // not over the line yet, so it is behind
      common = Math.min(common, n)
    }
    cars.push({ code: c, t: gap, compound: FULL[r[5]] || 'MEDIUM', unknownTyre: !FULL[r[5]], age: (r[6] ?? 1) + (r[7] ? 0 : lap - n), stops: r[9], rule: r[10], pitting: r[7], seen: n })
  }
  cars.sort((a, b) => a.t - b.t)
  const lead = cars[0].t
  cars.forEach((c, i) => { c.pos = i + 1; c.t -= lead })
  const wet = cars.filter(c => c.compound === 'INTERMEDIATE' || c.compound === 'WET').length / cars.length
  const s = finishStops({
    lap, total: race.totalLaps, cars, p: planParams(race, common), wet, hazard: race.hazard, passDelta: race.passDelta,
    circuit: race.circuit, minStops: race.minStops || 0, maxStint: race.maxStint || 99, state: mine[STATE],
  })
  const w = race.weather.find(x => x.lap === common)
  return {
    frozen: s, lap, code, fitted: common, name: race.name, totalLaps: race.totalLaps,
    drivers: race.drivers.map(d => ({ code: d.code, name: d.name, team: d.team, grid: d.grid })).sort((a, b) => a.code < b.code ? -1 : 1),
    history, outlook: race.outlook?.[common] || {}, weather: w ? { ...w } : null,
  }
}
