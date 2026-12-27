// Two tests of the Pitlane Strategist on real 2025 races, each run twice:
// once with the original fixed rules, once with behaviour learned from 2022-24.
//
//   1. Field test. At 25, 50 and 75% distance, simulate the rest of the race and
//      score the finish odds it gives every car against the real result.
//   2. Pit wall test. Five laps before each real green-flag stop, ask for a call
//      and compare it with what the team did. The real plan is never shown to it.
//
//   node scripts/backtest.mjs [runs]
import fs from 'node:fs'
import path from 'node:path'
import { advise, fieldOdds, setBehaviour } from '../docs/js/strategist.js'

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const dir = path.join(root, 'docs', 'data')
const runs = +(process.argv[2] || 60)
const [part, parts] = (process.argv[3] || '0/1').split('/').map(Number)   // split races across processes
const season = JSON.parse(fs.readFileSync(path.join(dir, 'season.json')))
setBehaviour(JSON.parse(fs.readFileSync(path.join(dir, 'behaviour.json'))))
const LEAD = 5
const field = { learned: [], fixed: [] }
const wall = { learned: { n: 0, w2: 0, w5: 0, comp: 0 }, fixed: { n: 0, w2: 0, w5: 0, comp: 0 } }
for (const [ri, r] of season.races.entries()) {
  if (ri % parts !== part) continue
  const race = JSON.parse(fs.readFileSync(path.join(dir, 'races', r.slug + '.json')))
  const done = new Set(race.drivers.filter(d => d.status !== 'Retired' && d.finish).map(d => d.code))
  for (const mode of ['learned', 'fixed']) {
    const fixed = mode === 'fixed'
    for (const frac of [0.25, 0.5, 0.75]) {
      const lap = Math.round(race.totalLaps * frac)
      const odds = fieldOdds(race, lap, { runs: 200, fixed })
      if (!odds) continue
      // Retirements are not simulated, so score the order among cars that reached the flag.
      const codes = Object.keys(odds).filter(c => done.has(c))
      const order = [...codes].sort((a, b) => race.drivers.find(d => d.code === a).finish - race.drivers.find(d => d.code === b).finish)
      const pos = Object.fromEntries(race.laps[lap].map(x => [x[0], x[1]]))
      let rps = 0, hold = 0
      const now = [...codes].sort((a, b) => pos[a] - pos[b])
      codes.forEach(c => {
        const all = Object.keys(odds).length, y = order.indexOf(c), stay = now.indexOf(c)
        let cum = 0
        for (let k = 0; k < all; k++) { cum += odds[c][k]; rps += (cum - (k >= y ? 1 : 0)) ** 2; hold += ((k >= stay ? 1 : 0) - (k >= y ? 1 : 0)) ** 2 }
      })
      field[mode].push({ race: r.name, frac, rps: rps / codes.length, hold: hold / codes.length })
    }
    for (const [i, stop] of race.stops.entries()) {
      if (i % 2) continue                      // every other stop, to keep the run short
      const lap = stop.Lap - LEAD
      if (stop.RaceState !== 'GREEN' || !stop.To || stop.To === 'UNKNOWN' || lap < 3 || !race.params[lap]) continue
      const res = advise(race, lap, stop.Driver, { runs, fixed })
      if (res.error) continue
      const w = wall[mode], first = res.best.stops[0]
      w.n++
      if (!first) continue
      const d = Math.abs(first.lap - stop.Lap)
      if (d <= 2) w.w2++
      if (d <= 5) w.w5++
      if (first.compound === stop.To) w.comp++
    }
  }
  console.log(r.name, wall.learned, wall.fixed)
}
const save = path.join(root, 'data', 'processed', `backtest-${part}.json`)
fs.writeFileSync(save, JSON.stringify({ field, wall }))
// The last process to finish merges every part.
const files = Array.from({ length: parts }, (_, k) => path.join(root, 'data', 'processed', `backtest-${k}.json`))
if (files.every(f => fs.existsSync(f))) {
  const all = files.map(f => JSON.parse(fs.readFileSync(f)))
  const rows = m => all.flatMap(a => a.field[m])
  const mean = (a, k) => a.reduce((s, x) => s + x[k], 0) / a.length
  const rate = m => {
    const t = k => all.reduce((s, a) => s + a.wall[m][k], 0)
    return { decisions: t('n'), within2: t('w2') / t('n'), within5: t('w5') / t('n'), compound: t('comp') / t('n') }
  }
  const out = { lead: LEAD, runs, learned: rate('learned'), fixed: rate('fixed'),
    field: { learned: mean(rows('learned'), 'rps'), fixed: mean(rows('fixed'), 'rps'), hold: mean(rows('learned'), 'hold') } }
  fs.writeFileSync(path.join(dir, 'backtest.json'), JSON.stringify(out))
  console.log(JSON.stringify(out, null, 1))
}
