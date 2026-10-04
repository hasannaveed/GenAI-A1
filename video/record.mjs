// Drives the REAL running app (docker compose, http://localhost:8080) and MLflow UI and records only the browser page.
// Usage: node record.mjs <scene id> [...]      Actions are scheduled at the narration sentence start times in timeline.json.
import fs from 'node:fs'
import path from 'node:path'
import puppeteer from 'puppeteer-core'
import { Recorder } from './capture.mjs'

const TL = JSON.parse(fs.readFileSync('timeline.json', 'utf8'))
const ROOT = path.resolve('.')
const A = (f) => path.join(ROOT, 'assets', f)
const DL = path.join(ROOT, 'downloads')
const APP = 'http://localhost:8080/'
const MLF = 'http://127.0.0.1:5000/'
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
fs.mkdirSync(DL, { recursive: true })
fs.mkdirSync('clips', { recursive: true })

const CURSOR = () => {
  addEventListener('DOMContentLoaded', () => {
    const c = document.createElement('div')
    c.id = '__cur'
    c.style.cssText = 'position:fixed;z-index:2147483647;width:26px;height:26px;border-radius:50%;border:3px solid #fff;background:rgba(108,140,255,.6);box-shadow:0 0 0 2px rgba(0,0,0,.35);pointer-events:none;left:-60px;top:-60px;transform:translate(-50%,-50%);transition:transform .12s'
    document.body.appendChild(c)
    addEventListener('mousemove', (e) => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px' }, true)
    addEventListener('mousedown', () => { c.style.transform = 'translate(-50%,-50%) scale(.6)' }, true)
    addEventListener('mouseup', () => { c.style.transform = 'translate(-50%,-50%) scale(1)' }, true)
  })
}

class Helper {
  constructor(page) { this.page = page; this.x = 800; this.y = 450 }
  async moveTo(x, y, steps = 22) { await this.page.mouse.move(x, y, { steps }); this.x = x; this.y = y }
  async center(handle) {
    await handle.evaluate((e) => e.scrollIntoView({ block: 'center', behavior: 'smooth' }))
    await sleep(650)
    const b = await handle.boundingBox()
    return { x: b.x + b.width / 2, y: b.y + b.height / 2 }
  }
  async find(tag, test) {
    const h = await this.page.evaluateHandle((tag, test) => {
      const f = new Function('e', 'return ' + test)
      return [...document.querySelectorAll(tag)].find((e) => f(e)) || null
    }, tag, test)
    const el = h.asElement()
    if (!el) throw new Error(`not found: ${tag} ${test}`)
    return el
  }
  async click(el) {
    const p = await this.center(el)
    await this.moveTo(p.x, p.y)
    await sleep(160)
    await this.page.mouse.down(); await sleep(70); await this.page.mouse.up()
    await sleep(250)
  }
  async btn(text) { await this.click(await this.find('button', `e.innerText.trim()===${JSON.stringify(text)}`)) }
  async btnHas(text) { await this.click(await this.find('button', `e.innerText.includes(${JSON.stringify(text)})`)) }
  async upload(file) {
    const el = await this.find('label', 'e.innerText.includes("Upload image")')
    const p = await this.center(el)
    await this.moveTo(p.x, p.y); await sleep(160)
    const [fc] = await Promise.all([this.page.waitForFileChooser(), (async () => { await this.page.mouse.down(); await sleep(70); await this.page.mouse.up() })()])
    await fc.accept([file])
    await sleep(900)
  }
  async check(text) {
    const el = await this.find('label', `e.innerText.includes(${JSON.stringify(text)})`)
    await this.click(el)
  }
  async run(label = 'Corrupt & restore') {
    await this.btn(label)
    await sleep(900)
    await this.page.waitForFunction((l) => ![...document.querySelectorAll('button')].some((b) => /Running|Generating/.test(b.innerText)), { timeout: 20000 })
    await sleep(500)
  }
  async top() { await this.page.evaluate(() => window.scrollTo({ top: 0, behavior: 'smooth' })); await sleep(800) }
  async scrollToText(text) {
    await this.page.evaluate((t) => { const e = [...document.querySelectorAll('h2,h3,div,span')].find((x) => x.innerText?.trim().toUpperCase().startsWith(t.toUpperCase())); e?.scrollIntoView({ block: 'center', behavior: 'smooth' }) }, text)
    await sleep(900)
  }
  async toast(msg) {
    await this.page.evaluate((m) => {
      const d = document.createElement('div')
      d.textContent = m
      d.style.cssText = 'position:fixed;right:28px;bottom:28px;z-index:2147483646;background:#0f5132;color:#d1f7e2;padding:14px 20px;border-radius:12px;font:600 17px Inter,system-ui;box-shadow:0 8px 30px rgba(0,0,0,.5)'
      document.body.appendChild(d); setTimeout(() => d.remove(), 4200)
    }, msg)
  }
  async download(selectorTest, label) {
    const before = new Set(fs.readdirSync(DL))
    const el = await this.find('a', selectorTest)
    await this.click(el)
    let got = null
    for (let i = 0; i < 40 && !got; i++) { await sleep(150); got = fs.readdirSync(DL).find((f) => !before.has(f) && !f.endsWith('.crdownload')) }
    await this.toast(got ? `Saved ${got} to Downloads` : `${label} clicked`)
    console.log('  download ->', got)
  }
}

const hover = async (h, test, tag = 'img') => { const e = await h.find(tag, test); const p = await h.center(e); await h.moveTo(p.x, p.y, 30) }

const SCENES = {
  universal: { url: APP, steps: [
    async (h) => { await h.upload(A('pet1.jpg')) },
    async (h) => { await h.btn('Salt & pepper'); await h.btn('High'); await h.run(); await h.top() },
    async (h) => { await hover(h, 'e.alt==="2. Model input"'); await sleep(1500); await hover(h, 'e.alt==="3. Restored"'); await sleep(1200); await hover(h, 'e.alt==="4. Absolute error"') },
    async (h) => { await h.btn('Gaussian blur'); await h.btn('Medium'); await h.run(); await h.top() },
    async (h) => { await h.btn('Occlusion'); await h.btn('High'); await h.run(); await h.top() },
    async (h) => { await h.download('e.innerText.trim()==="Download"', 'Download') },
    async (h) => { await h.check('My image is already corrupted'); await h.upload(A('corrupted_upload.png')); await h.run(); await h.top() },
  ] },
  hard: { url: APP, steps: [
    async (h) => { await h.btn('Hard-Routed Restoration'); await h.upload(A('pet2.jpg')) },
    async (h) => { await h.btn('None (clean)'); await h.run(); await h.scrollToText('Classifier probabilities') },
    async (h) => { await h.btn('Salt & pepper'); await h.btn('High'); await h.run(); await h.scrollToText('Classifier probabilities') },
    async (h) => { await h.btn('Occlusion'); await h.btn('Medium'); await h.run(); await h.scrollToText('Classifier probabilities') },
  ] },
  soft: { url: APP, steps: [
    async (h) => { await h.btn('Soft Mixture-of-Experts Restoration'); await h.upload(A('pet2.jpg')) },
    async (h) => { await h.btn('Gaussian blur'); await h.btn('Low'); await h.run(); await h.scrollToText('Soft routing weights') },
    async (h) => { await h.btn('High'); await h.run(); await h.scrollToText('Soft routing weights') },
    async (h) => { await h.btn('Salt & pepper'); await h.btn('Medium'); await h.run(); await h.scrollToText('Soft routing weights') },
  ] },
  sketch: { url: APP, steps: [
    async (h) => { await h.btn('Face-to-Sketch Generator'); await h.upload(A('face1.jpg')) },
    async (h) => { await h.btnHas('Style 1'); await h.run('Generate sketch'); await h.top() },
    async (h) => { await h.btnHas('Style 2'); await h.run('Generate sketch'); await h.top() },
    async (h) => { await h.btnHas('Style 3'); await h.run('Generate sketch'); await h.top() },
    async (h) => { await h.download('e.innerText.includes("Download PNG")', 'Download PNG'); const w = await h.find('button', 'e.innerText.includes("webcam")'); const p = await h.center(w); await h.moveTo(p.x, p.y, 30) },
  ] },
  tracking: { url: MLF, steps: [
    async (h) => {
      await h.page.goto(MLF + '#/experiments', { waitUntil: 'networkidle2' }); await sleep(2200)
      await h.click(await h.find('*', 'e.children.length===0 && e.innerText && e.innerText.trim()==="Model training"')); await sleep(1200)
    },
    async (h) => {
      const a = await h.find('a', 'e.innerText.trim()==="task3_soft_moe"'); await h.click(a); await sleep(1500)
      await h.page.waitForFunction(() => document.body.innerText.includes('moe_final'), { timeout: 30000 }).catch(() => {}); await sleep(1500)
    },
    async (h) => {
      const a = await h.find('a', 'e.innerText.trim()==="moe_final"'); await h.click(a)
      await h.page.waitForFunction(() => document.body.innerText.includes('Metrics ('), { timeout: 30000 })
      await sleep(2500)
      try { await h.click(await h.find('*', 'e.children.length===0 && e.innerText && e.innerText.trim()==="Model metrics"')); await sleep(3500) } catch (e) { console.log('  ! metrics tab:', e.message) }
    },
  ] },
}

async function record(id) {
  for (const f of fs.readdirSync(DL)) fs.rmSync(path.join(DL, f), { force: true })
  const sc = TL.scenes.find((s) => s.id === id)
  const def = SCENES[id]
  const browser = await puppeteer.launch({ executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', headless: true,
    defaultViewport: { width: 1664, height: 936, deviceScaleFactor: 1920 / 1664 }, args: ['--hide-scrollbars'] })
  const page = await browser.newPage()
  await page.evaluateOnNewDocument(CURSOR)
  const cdp = await page.createCDPSession()
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: DL })
  await page.goto(def.url, { waitUntil: 'networkidle2' })
  if (id === 'tracking') { // close the MLflow assistant side panel and switch to the training view
    await page.evaluate(() => { document.querySelectorAll('[aria-label="Close"],button[aria-label*="lose"]').forEach((b) => b.click()) })
    await page.goto(MLF + '#/experiments?workflowType=machine_learning', { waitUntil: 'networkidle2' })
  }
  const h = new Helper(page)
  await h.moveTo(800, 460, 2)
  const rec = new Recorder(page, `frames_${id}`)
  await rec.start()
  for (let i = 0; i < sc.sents.length; i++) {
    const at = sc.sents[i].t + 0.35
    const wait = at - rec.now()
    if (wait > 0) await sleep(wait * 1000)
    else console.log(`  ! sentence ${i} late by ${(-wait).toFixed(2)}s`)
    try { await def.steps[i](h) } catch (e) { console.log(`  ! step ${i} failed: ${e.message}`) }
    const end = sc.sents[i].t + sc.sents[i].d + 2.4
    if (rec.now() > end) console.log(`  ! step ${i} overran by ${(rec.now() - end).toFixed(2)}s`)
  }
  const wait = sc.duration - rec.now()
  if (wait > 0) await sleep(wait * 1000)
  const n = await rec.stop(`clips/${id}.mp4`, sc.duration)
  await browser.close()
  console.log(id, 'recorded', n, 'frames,', sc.duration.toFixed(1), 's')
}

for (const id of process.argv.slice(2)) await record(id)
