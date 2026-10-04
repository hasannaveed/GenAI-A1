// Frame-accurate page recorder using the DevTools screencast; assembles a constant-frame-rate MP4 with ffmpeg.
import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'

export class Recorder {
  constructor(page, dir) {
    this.page = page
    this.dir = dir
    this.frames = []
  }
  async start() {
    fs.rmSync(this.dir, { recursive: true, force: true })
    fs.mkdirSync(this.dir, { recursive: true })
    this.client = await this.page.createCDPSession()
    this.t0 = Date.now() / 1000
    this.client.on('Page.screencastFrame', async (ev) => {
      const i = this.frames.length
      fs.writeFileSync(path.join(this.dir, `f${i}.jpg`), Buffer.from(ev.data, 'base64'))
      this.frames.push(ev.metadata.timestamp)
      try { await this.client.send('Page.screencastFrameAck', { sessionId: ev.sessionId }) } catch {}
    })
    await this.client.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1 })
  }
  /** seconds since start() */
  now() { return Date.now() / 1000 - this.t0 }
  async stop(out, totalSeconds) {
    await this.client.send('Page.stopScreencast')
    const n = this.frames.length
    if (!n) throw new Error('no frames captured')
    const lines = []
    for (let i = 0; i < n; i++) {
      const start = i === 0 ? 0 : Math.max(0, this.frames[i] - this.t0)
      const next = i + 1 < n ? Math.max(0, this.frames[i + 1] - this.t0) : totalSeconds
      lines.push(`file 'f${i}.jpg'`, `duration ${Math.max(0.001, next - start).toFixed(4)}`)
    }
    lines.push(`file 'f${n - 1}.jpg'`)
    fs.writeFileSync(path.join(this.dir, 'list.txt'), lines.join('\n'))
    execFileSync('ffmpeg', ['-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', path.join(this.dir, 'list.txt'),
      '-vf', 'fps=30,scale=1920:1080:flags=lanczos,format=yuv420p', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-t', String(totalSeconds), out])
    return n
  }
}
