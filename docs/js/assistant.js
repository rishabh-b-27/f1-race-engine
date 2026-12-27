// The pit wall assistant. It works out what was asked, runs the race simulator on a frozen
// snapshot, and puts the numbers into words. No language model: every figure it states was
// computed, and it has no way to know anything past the paused lap.
import { lapTime, rejoin, strategyOptions, legalPlan } from './strategist.js'
import { freeze } from './snapshot.js'

const nice = c => c[0] + c.slice(1).toLowerCase()
const plural = c => ({ INTERMEDIATE: 'Inters', WET: 'Wets' }[c] || nice(c) + 's')
const one = x => (Math.round(x * 10) / 10).toFixed(1)
const pc = x => x > 0 && x < 0.01 ? 'under 1%' : Math.round(x * 100) + '%'
const plain = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase()
const TYRE = [[/\b(softs?|reds?)\b/, 'SOFT'], [/\b(mediums?|meds?|yellows?)\b/, 'MEDIUM'], [/\b(hards?|whites?)\b/, 'HARD'], [/\b(inters?|intermediates?)\b/, 'INTERMEDIATE'], [/\b(wets|full wets?)\b/, 'WET']]

function mentioned(race, q) {
  const hits = []
  for (const d of race.drivers) {
    const words = plain(d.name).split(/\s+/)
    for (const w of [d.code.toLowerCase(), words.at(-1), words[0]]) {
      const at = q.search(new RegExp(`\\b${w}\\b`))
      if (at >= 0) { hits.push([at, d.code]); break }
    }
  }
  return hits.sort((a, b) => a[0] - b[0]).map(h => h[1])
}

export function understand(race, lap, selected, text) {
  const q = plain(text), who = mentioned(race, q)
  const laps = [...q.matchAll(/\b(?:laps?|l)\s*(\d{1,2})\b/g)].map(m => +m[1])
  const within = q.match(/\bin (\d{1,2}) laps?\b/)
  const tyres = TYRE.map(([re, c]) => [q.search(re), c]).filter(x => x[0] >= 0).sort((a, b) => a[0] - b[0]).map(x => x[1])
  const pit = /\b(pit(s|ting)?|box(ing)?|stop(s|ping)?|switch|change|undercut|overcut)\b/.test(q)
  const at = { who: who[0] || selected, other: who[1] || null, tyres, lap }
  const asked = !pit && laps.length ? laps[0] : null
  if (/\b(who won|did .*(win|happen|finish|pit|do|stop)|what happened|actual(ly)?|real result|final result|in the end)\b/.test(q)) return { ...at, intent: 'future' }
  if (asked > lap) return { ...at, intent: 'future' }
  if (asked) at.lap = asked
  if (/\b(safety car|sc|vsc|red flag)\b/.test(q)) return { ...at, intent: 'safety' }
  if (/\b(compare|versus|vs|better (off|placed))\b/.test(q) && at.other) return { ...at, intent: 'compare' }
  if (/\b(undercut|overcut|threat|attack|behind|ahead|catch|defend|cover)\b/.test(q)) return { ...at, intent: 'rivals' }
  if (/\b(rejoin|come out|traffic)\b/.test(q)) return { ...at, intent: 'rejoin' }
  const planned = pit && (laps.length || within || tyres.length || /\bnow\b/.test(q))
  if (planned || (tyres.length && /\b(what if|if|go|put|fit|onto)\b/.test(q))) {
    const on = laps.length ? laps : within ? [lap + +within[1]] : /\b(now|this lap)\b/.test(q) ? [lap + 1] : []
    return { ...at, intent: 'whatif', laps: on }
  }
  if (/\b(win|winning|podium|points|chances?|odds)\b/.test(q)) return { ...at, intent: 'chances' }
  if (/\b(rain|weather|wet|temperature)\b/.test(q)) return { ...at, intent: 'weather' }
  if (/\b(tyres?|tires?|deg|degradation|pace|worn|old)\b/.test(q) && !/\b(strateg|best|option)/.test(q)) return { ...at, intent: 'tyres' }
  if (/strateg|option|best|plan|should|recommend|\bcall\b|what now|what do/.test(q) || pit || who.length) return { ...at, intent: 'best' }
  return { ...at, intent: 'help' }
}

const windowText = o => !o.stops.length ? 'Stay out to the end' : o.stops.map((x, i) =>
  i === 0 && o.window && o.window[1] - o.window[0] > 1 ? `Stop laps ${o.window[0]}–${o.window[1]} for ${plural(x.compound)}` : `${i ? 'then' : 'Stop'} lap ${x.lap} for ${plural(x.compound)}`).join(', ')

function reason(o, r, first) {
  const { s, me } = r, p = s.p, best = r.options[0]
  if (!o.stops.length) return first ? `Track position is worth more than the ${one(p.pitLoss)}s a stop costs.` : `Saves the ${one(p.pitLoss)}s stop, but the ${plural(me.compound)} will be ${me.age + s.total - s.lap} laps old at the flag.`
  const gain = lapTime(p, me.code, me.compound, o.stops[0].lap - s.lap + me.age, o.stops[0].lap, s.wet) - lapTime(p, me.code, o.stops[0].compound, 1, o.stops[0].lap, s.wet)
  let t = Math.abs(gain) < 0.05 ? `New ${plural(o.stops[0].compound)} would be no faster than the old tyres at that point.` : `New ${plural(o.stops[0].compound)} should be ${one(Math.abs(gain))}s a lap ${gain > 0 ? 'faster' : 'slower'} than the old tyres at that point.`
  if (!me.rule && s.wet < 0.3) t += first ? ' It also covers the two-tyre rule.' : ''
  if (o.stops.length > best.stops.length) t += ' The extra stop needs clear air to pay off.'
  return t
}

const card = (o, r, i) => ({ title: windowText(o), expected: o.expected, good: o.good, bad: o.bad, pGain: o.pGain, pLoss: o.pLoss, why: reason(o, r, i === 0), tag: i === 0 ? 'Best' : o.asked ? 'You asked' : o.boxNow ? 'Stop now' : '', stops: o.stops })

export function answer(race, lap, selected, text, { runs = 300 } = {}) {
  const u = understand(race, lap, selected, text)
  const base = { who: u.who, lap: u.lap, intent: u.intent }
  if (u.intent === 'future') return { ...base, lead: `I can't tell you that. The race is paused on lap ${lap}, and nothing after it is in the data I'm given.`, lines: [`I can tell you what I'd expect from here, for example "best strategy for ${selected}".`] }
  if (u.intent === 'help') return { ...base, lead: 'I can answer questions about strategy at this lap.', lines: ['Try "best strategy for Norris", "what if we stop on lap 40 for Softs", "what if there is a safety car" or "who can undercut us".'] }
  const snap = freeze(race, u.lap, u.who)
  const name = race.drivers.find(d => d.code === u.who)?.name || u.who
  if (!snap) return { ...base, lead: `${name} is not running on lap ${u.lap}.`, lines: [] }
  const s = snap.frozen, me = s.cars.find(c => c.code === u.who), p = s.p
  const foot = `Uses only what was known when ${u.who} finished lap ${u.lap}.`
  const guess = me.guess ? [`${u.who} is in the pits right now. The new tyre isn't known yet, so I'm assuming ${plural(me.compound)}.`] : []
  const out = (lead, lines = [], options = null) => ({ ...base, lead, lines: [...guess, ...lines], options, foot })
  const status = `${name} is P${me.pos} on ${plural(me.compound)} that are ${me.age} laps old, with ${s.total - s.lap} laps left.`

  if (u.intent === 'weather') {
    const w = snap.weather
    return out(w ? `${w.rain ? 'It is raining' : 'It is dry'}. Track ${Math.round(w.track)}°C, air ${Math.round(w.air)}°C.` : 'There is no weather reading yet.', [`${Math.round(s.wet * 100)}% of the field is on Inters or Wets.`, 'I have no rain forecast, only what has been measured so far.'])
  }
  if (!p) return out('I need a few more clean laps before I can judge pace.')
  if (u.intent === 'chances') {
    const o = snap.outlook[u.who]
    if (!o) return out(`I have no odds for ${name} at this lap.`)
    return out(`${name} has ${o[0] < 0.01 ? 'an' : 'a'} ${pc(o[0])} chance of winning.`, [`Podium ${pc(o[1])}, points ${pc(o[2])}, retiring ${pc(o[3])}.`, `These come from the neural network after lap ${snap.fitted}, the last lap every car had finished.`])
  }
  if (u.intent === 'tyres') {
    const now = lapTime(p, u.who, me.compound, me.age + 1, s.lap + 1, s.wet), later = lapTime(p, u.who, me.compound, me.age + 11, s.lap + 1, s.wet)
    const alt = ['SOFT', 'MEDIUM', 'HARD'].map(c => `${plural(c)} ${one(now - lapTime(p, u.who, c, 1, s.lap + 1, s.wet))}s`).join(', ')
    return out(status, [`Another 10 laps on them should cost about ${one(Math.max(0, later - now))}s a lap in wear.`, `Gain per lap from a new set right now: ${alt}. A stop costs ${one(p.pitLoss)}s.`])
  }
  const where = () => {
    const j = rejoin(s, u.who)
    return `Stopping now would bring ${u.who} out in P${j.pos}${j.ahead ? `, ${one(j.ahead.gap)}s behind ${j.ahead.code}` : ''}${j.behind ? `${j.ahead ? ' and' : ','} ${one(j.behind.gap)}s ahead of ${j.behind.code}` : ''}.`
  }
  if (u.intent === 'rejoin') return out(where(), [`That assumes a normal ${one(p.pitLoss)}s stop under green.`])
  if (u.intent === 'rivals') {
    const i = s.cars.indexOf(me), lines = [], ahead = s.cars[i - 1], behind = s.cars[i + 1]
    for (const [c, front] of [[ahead, true], [behind, false]]) if (c) {
      const gap = Math.abs(c.t - me.t), chaser = front ? me : c, target = front ? c : me
      const fresh = Math.min(...['SOFT', 'MEDIUM', 'HARD'].map(k => lapTime(p, chaser.code, k, 1, s.lap + 2, s.wet)))
      const gain = lapTime(p, target.code, target.compound, target.age + 2, s.lap + 2, s.wet) - fresh
      lines.push(`${c.code} is ${one(gap)}s ${front ? 'ahead' : 'behind'}, on ${plural(c.compound)} ${c.age} laps old. A new set would gain ${chaser.code} about ${one(gain)}s a lap, so an undercut ${gain > gap ? 'could work within a lap' : gain * 3 > gap ? 'would need about ' + Math.ceil(gap / gain) + ' laps' : 'is out of range'}.`)
    }
    return out(status, lines)
  }
  if (u.intent === 'compare') {
    const other = freeze(race, u.lap, u.other)
    const a = strategyOptions(snap, u.lap, u.who, { runs, families: 3 }), b = other && strategyOptions(other, u.lap, u.other, { runs, families: 3 })
    if (a.error || !b || b.error) return out(a.error || b?.error || `${u.other} is not running.`)
    const line = (c, r) => `${c}: ${windowText(r.options[0]).toLowerCase()}. Expected finish P${one(r.options[0].expected)}.`
    const [x, y] = [a.options[0].expected, b.options[0].expected]
    return out(Math.abs(x - y) < 0.3 ? `Too close to call between ${u.who} and ${u.other}.` : `${x < y ? u.who : u.other} is better placed.`, [line(u.who, a), line(u.other, b)])
  }
  if (u.intent === 'safety') {
    const r = strategyOptions(snap, u.lap, u.who, { runs, forceSC: true })
    if (r.error) return out(r.error)
    const norm = strategyOptions(snap, u.lap, u.who, { runs, families: 3 }), now = r.options.find(o => o.boxNow), best = r.options[0]
    return out(best.boxNow ? `If the Safety Car comes out next lap, stop straight away for ${plural(best.stops[0].compound)}.` : `Even with a Safety Car next lap, I would not stop straight away.`,
      [`A stop then costs about ${one(p.pitLoss * 0.55)}s instead of ${one(p.pitLoss)}s.`, `Chance of one in the next 10 laps: ${pc(norm.pSC)}, based on earlier races.`,
        ...(now && !best.boxNow ? [`Stopping under it gives an expected P${one(now.expected)}, against P${one(best.expected)}.`] : [])], r.options.slice(0, 4).map((o, i) => card(o, r, i)))
  }
  if (u.intent === 'whatif') {
    const laps = u.laps.filter(l => l > u.lap && l < s.total)
    if (u.laps.length && !laps.length) return out(`Lap ${u.laps[0]} ${u.laps[0] <= u.lap ? 'has already gone' : 'is too late for a stop'}.`)
    const tyres = u.tyres.length ? u.tyres : [null]
    const n = Math.max(1, laps.length), tries = [['SOFT', 'MEDIUM', 'HARD', ...(s.wet > 0.15 ? ['INTERMEDIATE'] : [])]].flat()
    const choices = (laps.length ? [laps] : Array.from({ length: Math.min(20, s.total - s.lap - 2) }, (_, i) => [s.lap + 1 + i])).flatMap(ls =>
      (tyres[0] ? [tyres[0]] : tries).map(c => ls.slice(0, n).map((l, i) => ({ lap: l, compound: u.tyres[i] || (i ? tries.find(z => z !== c) : c) }))))
    const ok = choices.filter(o => legalPlan(snap, u.lap, u.who, o).legal)
    if (!ok.length) return out('That plan would break the tyre rules, because it leaves a required stop or a second type of tyre undone.')
    const pick = ok.length === 1 ? ok[0] : strategyOptions(snap, u.lap, u.who, { runs: 40, only: ok }).options[0].stops
    const r = strategyOptions(snap, u.lap, u.who, { runs, include: pick })
    if (r.error) return out(r.error)
    const mine = r.options.find(o => o.asked), same = o => JSON.stringify(o.stops) === JSON.stringify(mine.stops)
    const best = r.options.find(o => !o.asked && !same(o)) , top = r.options.find(o => !o.asked), diff = mine.expected - best.expected
    const worn = legalPlan(snap, u.lap, u.who, pick).life ? [] : ['It asks a set of tyres to last longer than I think is safe.']
    return out(`${windowText(mine)}: expected finish P${one(mine.expected)}.`, [same(top) ? 'That is my best plan too.' : diff > 0.1 ? `My best plan is ${one(diff)} places better.` : diff < -0.1 ? 'That is better than anything else I tried.' : 'That is about as good as my best plan.', ...worn], [mine, best].sort((a, b) => a.expected - b.expected).map((o, i) => ({ ...card(o, r, i), tag: o.asked ? 'You asked' : same(top) ? 'Next best' : 'My pick' })))
  }

  const r = strategyOptions(snap, u.lap, u.who, { runs })
  if (r.error) return out(r.error)
  const best = r.options[0], next = r.options[1]
  const lead = !best.stops.length ? 'Stay out.' : best.boxNow ? `Stop now for ${plural(best.stops[0].compound)}.` : `${windowText(best)}.`
  const lines = [status]
  if (next) lines.push(next.expected - best.expected < 0.15 ? 'It is close: the first two options finish in nearly the same place on average.' : `It beats the next option by ${one(next.expected - best.expected)} places on average.`)
  if (best.stops.length || r.options.some(o => o.boxNow)) lines.push(where())
  if (r.pSC > 0.08) lines.push(`There is a ${pc(r.pSC)} chance of a Safety Car in the next 10 laps, so ask me about that too.`)
  if (s.wet > 0.1) lines.push('The track is wet or drying and I have no rain forecast, so this assumes it stays as it is now.')
  if (me.unknownTyre) lines.push('The tyre feed is missing here, so I am assuming Mediums.')
  return out(lead, lines, r.options.slice(0, 6).map((o, i) => card(o, r, i)))
}
