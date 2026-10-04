// Builds timeline.json: absolute scene starts and per-sentence offsets from measured narration durations.
import fs from 'node:fs'

const script = JSON.parse(fs.readFileSync('script.json', 'utf8'))
const dur = JSON.parse(fs.readFileSync('audio/durations.json', 'utf8'))
const PAD = { page: 3.2, terminal: 2.6, slide: 1.4 } // seconds of "reading time" after each spoken sentence
const LEAD = 0.5
const TAIL = 0.6

let t = 0
const scenes = []
for (const sc of script.scenes) {
  let rel = LEAD
  const sents = sc.sentences.map((text, i) => {
    const d = dur[sc.id][i]
    const s = { i, text, t: +rel.toFixed(3), d: +d.toFixed(3), audio: `audio/${sc.id}_${i}.wav` }
    rel += d + (sc.kind === 'page' ? Math.max(PAD.page, 6.0 - d) : PAD[sc.kind])
    return s
  })
  const duration = +(rel + TAIL).toFixed(3)
  scenes.push({ id: sc.id, kind: sc.kind, start: +t.toFixed(3), duration, sents })
  t += duration
}
fs.writeFileSync('timeline.json', JSON.stringify({ total: +t.toFixed(3), scenes }, null, 1))
console.log('total seconds', t.toFixed(1), '=', Math.floor(t / 60) + ':' + String(Math.round(t % 60)).padStart(2, '0'))
for (const s of scenes) console.log(s.id.padEnd(10), 'start', s.start.toFixed(1).padStart(6), 'dur', s.duration.toFixed(1))
