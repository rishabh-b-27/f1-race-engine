// Two tests of the Pitlane Strategist on one real season, each race run twice:
// once with the original fixed rules, once with behaviour learned from other seasons.
//
//   1. Field test. At 25, 50 and 75% distance, simulate the rest of the race and
//      score the finish odds it gives every car against the real result.
//   2. Pit wall test. At four points of each dry race, ask for a call for every other car
//      using a frozen snapshot, and check "stop within six laps, or stay out" against what
//      the team did. Laps where teams stayed out count as much as laps where they stopped.
//
//   node scripts/backtest.mjs YEAR [runs] [part/parts]
import fs from 'node:fs'
import path from 'node:path'
import { advise, fieldOdds, setBehaviour } from '../docs/js/strategist.js'
import { freeze } from '../docs/js/snapshot.js'

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const year = process.argv[2] || '2026'
const dir = path.join(root, 'docs', 'data', year)
const runs = +(process.argv[3] || 60)
const [part, parts] = (process.argv[4] || '0/1').split('/').map(Number)   // split races across processes
const season = JSON.parse(fs.readFileSync(path.join(dir, 'season.json')))
setBehaviour(JSON.parse(fs.readFileSync(path.join(dir, 'behaviour.json'))))
const SOON = 6
const field = { learned: [], fixed: [] }
const blank = () => ({ n: 0, stops: 0, caught: 0, quiet: 0, comp: 0 })
const wall = { learned: blank(), fixed: blank() }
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
    for (const frac of [0.2, 0.35, 0.5, 0.65]) {
      const lap = Math.round(race.totalLaps * frac)
      for (const [i, row] of race.laps[lap].entries()) {
        if (i % 2 || race.state[lap] !== 'GREEN') continue    // every other car, to keep the run short
        const snap = freeze(race, lap, row[0])
        if (!snap || !snap.frozen.p || snap.frozen.wet > 0.2) continue
        const res = advise(snap, lap, row[0], { runs, fixed })
        if (res.error) continue
        const first = res.best.stops[0], real = race.stops.find(x => x.Driver === row[0] && x.Lap > lap && x.Lap <= lap + SOON)
        const w = wall[mode], say = first && first.lap <= lap + SOON
        w.n++
        if (real) { w.stops++; if (say) w.caught++; if (say && first.compound === real.To) w.comp++ }
        else if (!say) w.quiet++
      }
    }
  }
  console.log(r.name, wall.learned, wall.fixed)
}
const save = path.join(root, 'data', 'processed', `backtest-${year}-${part}.json`)
fs.writeFileSync(save, JSON.stringify({ field, wall }))
// The last process to finish merges every part.
const files = Array.from({ length: parts }, (_, k) => path.join(root, 'data', 'processed', `backtest-${year}-${k}.json`))
if (files.every(f => fs.existsSync(f))) {
  const all = files.map(f => JSON.parse(fs.readFileSync(f)))
  const rows = m => all.flatMap(a => a.field[m])
  const mean = (a, k) => a.reduce((s, x) => s + x[k], 0) / a.length
  const rate = m => {
    const t = k => all.reduce((s, a) => s + a.wall[m][k], 0)
    const n = t('n'), stops = t('stops'), stays = n - stops
    return { decisions: n, stops, right: (t('caught') + t('quiet')) / n, caught: t('caught') / stops, quiet: t('quiet') / stays, compound: t('comp') / t('caught'), alwaysStay: stays / n }
  }
  const out = { soon: SOON, runs, learned: rate('learned'), fixed: rate('fixed'),
    field: { learned: mean(rows('learned'), 'rps'), fixed: mean(rows('fixed'), 'rps'), hold: mean(rows('learned'), 'hold') } }
  fs.writeFileSync(path.join(dir, 'backtest.json'), JSON.stringify(out))
  console.log(JSON.stringify(out, null, 1))
}
