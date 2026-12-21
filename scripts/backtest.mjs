// Strategist backtest: five laps before every real green-flag pit stop, ask the
// strategist for its call using only data up to that lap, then compare with what
// the team actually did. Writes docs/data/backtest.json.
//
//   node scripts/backtest.mjs [runs]
import fs from 'node:fs'
import path from 'node:path'
import { advise, actualPlan } from '../docs/js/strategist.js'

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const dir = path.join(root, 'docs', 'data')
const runs = +(process.argv[2] || 120)
const season = JSON.parse(fs.readFileSync(path.join(dir, 'season.json')))
const LEAD = 5
let n = 0, w2 = 0, w5 = 0, comp = 0, soon = 0
const perRace = []
for (const r of season.races) {
  const race = JSON.parse(fs.readFileSync(path.join(dir, 'races', r.slug + '.json')))
  let rn = 0, r2 = 0
  for (const stop of race.stops) {
    if (stop.RaceState !== 'GREEN' || !stop.To) continue
    const lap = stop.Lap - LEAD
    if (lap < 3 || !race.params[lap]) continue
    const res = advise(race, lap, stop.Driver, { runs, actual: actualPlan(race, stop.Driver, lap) })
    if (res.error) continue
    const first = res.best.stops[0]
    n++; rn++
    if (first) {
      const d = Math.abs(first.lap - stop.Lap)
      if (d <= 2) { w2++; r2++ }
      if (d <= 5) w5++
      if (first.compound === stop.To) comp++
      if (first.lap - lap <= 10) soon++
    }
  }
  perRace.push({ race: r.name, decisions: rn, within2: rn ? r2 / rn : null })
  console.log(r.name, rn, rn ? (r2 / rn).toFixed(2) : '-')
}
const out = {
  races: season.races.length, decisions: n, within2: w2 / n, within5: w5 / n, compound: comp / n, stopSoon: soon / n,
  perRace,
  method: `At ${LEAD} laps before each real green-flag stop, the strategist ran ${runs} simulated races per shortlisted plan using only data up to that lap. Its top plan's first stop is compared with the lap and compound the team actually chose. Agreement shows the strategist reads tyre life and pit windows the way teams do; it does not prove either call was better.`,
}
fs.writeFileSync(path.join(dir, 'backtest.json'), JSON.stringify(out))
console.log(out)
