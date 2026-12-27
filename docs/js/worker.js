import { advise, actualPlan, setBehaviour } from './strategist.js'

let race = null
self.onmessage = e => {
  const { type } = e.data
  if (type === 'behaviour') { setBehaviour(e.data.behaviour); return }
  if (type === 'race') { race = e.data.race; return }
  if (type === 'advise') {
    const { lap, code, id } = e.data
    try {
      const actual = actualPlan(race, code, lap)
      const res = advise(race, lap, code, { actual })
      res.actualPlan = actual
      // Trim per-run arrays before posting back.
      if (res.options) for (const o of res.options) { delete o.finishes; delete o.times }
      self.postMessage({ id, res })
    } catch (err) {
      self.postMessage({ id, res: { error: String(err.message || err) } })
    }
  }
}
