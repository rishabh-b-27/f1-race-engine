// The no-future guarantee. For many races, laps and drivers: scramble every value that was
// not known when that driver crossed the line, then check every answer is identical.
//   node --test tests/snapshot.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { answer } from '../docs/js/assistant.js'
import { freeze } from '../docs/js/snapshot.js'
import { rng, setBehaviour } from '../docs/js/strategist.js'

const dir = new URL('../docs/data/', import.meta.url)
const read = f => JSON.parse(fs.readFileSync(new URL(f, dir)))
const seasons = read('seasons.json').map(s => s.year)

export function scramble(race, lap, code, rand) {
  const r = structuredClone(race), now = r.laps[lap].find(x => x[0] === code)[12], common = freeze(race, lap, code).fitted
  const any = a => a[Math.floor(rand() * a.length)]
  for (const l of Object.keys(r.laps)) r.laps[l] = r.laps[l].filter(x => x[12] <= now || rand() < 0.7).map(x => x[12] <= now ? x :
    [x[0], 1 + Math.floor(rand() * 20), rand() * 90, rand() * 9, 60 + rand() * 60, any(['S', 'M', 'H', 'I', 'W']), Math.floor(rand() * 50), rand() < 0.5, rand() < 0.5, Math.floor(rand() * 5), rand() < 0.5, any(['GREEN', 'SC', 'RED']), now + 0.01 + rand() * 5000])
  for (const l of Object.keys(r.params)) if (+l > common) r.params[l] = { ...r.params[l], base: rand() * 200, pitLoss: rand() * 90 }
  for (const l of Object.keys(r.outlook)) if (+l > common) r.outlook[l] = Object.fromEntries(r.drivers.map(d => [d.code, [rand(), rand(), rand(), rand(), rand()]]))
  r.weather = r.weather.map(w => w.lap <= common ? w : { ...w, rain: !w.rain, track: rand() * 70 })
  for (const d of r.drivers) { d.finish = Math.floor(rand() * 20); d.status = any(['Retired', 'Finished']); d.points = rand() * 25 }
  r.stops = []; r.stints = []; r.forecast = {}; r.state = {}; r.wetShare = {}
  return r
}

const asks = ['best strategy', 'what if there is a safety car', 'what if we stop in 4 laps for hards', 'who can undercut us', 'where would we rejoin', 'will he win', 'tyres', 'is it raining']

for (const year of seasons) test(`${year}: no answer changes when everything after the pause is scrambled`, () => {
  const rand = rng(5)
  let checked = 0
  setBehaviour(read(`${year}/behaviour.json`))
  for (const { slug } of read(`${year}/season.json`).races) {
    const race = read(`${year}/races/${slug}.json`)
    for (let k = 0; k < 4; k++) {
      const lap = k ? 5 + Math.floor(rand() * (race.lastLap - 9)) : Math.min(34, race.lastLap)
      const row = race.laps[lap][Math.floor(rand() * race.laps[lap].length)]
      if (!freeze(race, lap, row[0])) continue
      const other = scramble(race, lap, row[0], rand)
      for (const q of asks) {
        assert.deepEqual(answer(other, lap, row[0], q, { runs: 12 }), answer(race, lap, row[0], q, { runs: 12 }), `${race.name} lap ${lap} ${row[0]}: ${q}`)
        checked++
      }
    }
  }
  assert.ok(checked > 550, `only ${checked} answers checked`)
  console.log(checked, 'answers identical')
})

test('the snapshot itself holds nothing later than the pause', () => {
  const race = read('2025/races/24.json'), snap = freeze(race, 34, 'VER')
  const now = race.laps[34].find(r => r[0] === 'VER')[12]
  for (const rows of Object.values(snap.history)) for (const r of rows) assert.ok(r[12] <= now)
  assert.ok(!/finish|status|points|"stops":\[/.test(JSON.stringify(snap)))
  assert.ok(snap.fitted <= 34)
})

test('it refuses questions about the future', () => {
  const race = read('2025/races/24.json')
  for (const q of ['who won?', 'what did verstappen do', 'did norris pit again', 'best strategy at lap 50', 'what happened in the end'])
    assert.equal(answer(race, 34, 'VER', q).intent, 'future', q)
})

test('it understands who and what is asked', () => {
  const race = read('2025/races/24.json'), is = (q, intent, who) => { const a = answer(race, 34, 'VER', q, { runs: 5 }); assert.deepEqual([a.intent, a.who], [intent, who], q) }
  is('best strategy for norris', 'best', 'NOR'); is('give me all options for Hülkenberg', 'best', 'HUL'); is('what should lewis do', 'best', 'HAM')
  is('what if PIA pits on lap 40 for mediums', 'whatif', 'PIA'); is('should we box now', 'whatif', 'VER'); is('is leclerc better off than russell', 'compare', 'LEC')
  is('hello', 'help', 'VER')
})
