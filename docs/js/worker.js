import { advise, actualPlan, setBehaviour } from './strategist.js'
import { freeze } from './snapshot.js'
import { answer } from './assistant.js'

let race = null
self.onmessage = e => {
  const { type } = e.data
  if (type === 'behaviour') { setBehaviour(e.data.behaviour); return }
  if (type === 'race') { race = e.data.race; return }
  if (type === 'ask') {
    const { lap, code, text, id } = e.data
    try { self.postMessage({ type: 'answer', id, res: answer(race, lap, code, text) }) }
    catch (err) { self.postMessage({ type: 'answer', id, res: { lead: 'Something went wrong working that out.', lines: [String(err.message || err)] } }) }
    return
  }
  if (type === 'advise') {
    const { lap, code, id } = e.data
    try {
      const snap = freeze(race, lap, code)
      const res = snap ? advise(snap, lap, code) : { error: 'This driver is not running at this lap.' }
      res.actualPlan = actualPlan(race, code, lap)     // shown only when the viewer reveals the full race
      // Trim per-run arrays before posting back.
      if (res.options) for (const o of res.options) { delete o.finishes; delete o.times }
      self.postMessage({ id, res })
    } catch (err) {
      self.postMessage({ id, res: { error: String(err.message || err) } })
    }
  }
}
