// Generates one WAV per sentence with HyperFrames' local Kokoro TTS and measures durations -> audio/durations.json
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'

const script = JSON.parse(fs.readFileSync('script.json', 'utf8'))
fs.mkdirSync('audio', { recursive: true })
const py = 'C:\\Users\\admin\\Documents\\University\\Semester 7\\Gen AI\\GenAI-A1\\.venv\\Scripts\\python.exe'
const durations = {}
for (const sc of script.scenes) {
  durations[sc.id] = []
  for (let i = 0; i < sc.sentences.length; i++) {
    const out = `audio/${sc.id}_${i}.wav`
    if (!fs.existsSync(out)) {
      execFileSync('npx.cmd', ['--yes', 'hyperframes', 'tts', sc.sentences[i], '-v', script.voice, '-s', String(script.speed), '-o', out],
        { env: { ...process.env, HYPERFRAMES_PYTHON: py }, stdio: 'pipe', shell: true })
    }
    const d = parseFloat(execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', out]).toString())
    durations[sc.id].push(d)
    console.log(sc.id, i, d.toFixed(2))
  }
}
fs.writeFileSync('audio/durations.json', JSON.stringify(durations, null, 1))
const total = Object.values(durations).flat().reduce((a, b) => a + b, 0)
console.log('total narration seconds', total.toFixed(1))
