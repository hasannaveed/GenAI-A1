// Generates demo/index.html (HyperFrames composition) from timeline.json, the recorded clips, narration audio,
// the REAL captured terminal output and the REAL measured results.
import fs from 'node:fs'

const TL = JSON.parse(fs.readFileSync('timeline.json', 'utf8'))
const cap = { down: fs.readFileSync('cap_down.txt', 'utf8'), up: fs.readFileSync('cap_up.txt', 'utf8'), health: fs.readFileSync('cap_health.txt', 'utf8') }
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const f = (x) => +x.toFixed(3)

// ---- copy media into the project
fs.mkdirSync('demo/clips', { recursive: true })
fs.mkdirSync('demo/audio', { recursive: true })
for (const sc of TL.scenes) {
  if (fs.existsSync(`clips/${sc.id}.mp4`)) fs.copyFileSync(`clips/${sc.id}.mp4`, `demo/clips/${sc.id}.mp4`)
  sc.sents.forEach((s) => fs.copyFileSync(s.audio, `demo/${s.audio}`))
}

const LABELS = {
  universal: 'Task 1 · Universal Restoration', hard: 'Task 2 · Hard-Routed Restoration', soft: 'Task 3 · Soft Mixture-of-Experts',
  sketch: 'Task 4 · Face-to-Sketch cGAN', tracking: 'Experiment tracking · MLflow + Optuna', startup: 'Startup · docker compose', results: 'Results', title: '',
}

let html = ''
let js = ''
const sc = Object.fromEntries(TL.scenes.map((s) => [s.id, s]))

// ---------------------------------------------------------------- recorded page scenes
for (const id of ['universal', 'hard', 'soft', 'sketch', 'tracking']) {
  const s = sc[id]
  html += `<video id="v-${id}" class="clip vid" src="clips/${id}.mp4" muted playsinline data-start="${f(s.start)}" data-duration="${f(s.duration)}" data-track-index="1"></video>\n`
  html += `<div id="band-${id}" class="clip band" data-start="${f(s.start)}" data-duration="${f(s.duration)}" data-track-index="2"></div>
`
  html += `<div id="lab-${id}" class="clip lab"><div class="pill">${esc(LABELS[id])}</div></div>\n`.replace('class="clip lab"', `class="clip lab" data-start="${f(s.start + 0.2)}" data-duration="${f(s.duration - 0.4)}" data-track-index="5"`)
  js += `tl.fromTo("#lab-${id} .pill", { opacity: 0, y: -14 }, { opacity: 1, y: 0, duration: 0.5 }, ${f(s.start + 0.3)});\n`
  js += `tl.to("#lab-${id} .pill", { opacity: 0, duration: 0.5 }, ${f(s.start + s.duration - 0.8)});\n`
}

// ---------------------------------------------------------------- title slide
{
  const s = sc.title
  const cards = [['1', 'Universal restoration', 'one denoising autoencoder'], ['2', 'Hard-routed restoration', 'classifier + 3 specialists'], ['3', 'Soft mixture-of-experts', 'gate + experts, trained jointly'], ['4', 'Face-to-sketch cGAN', 'U-Net + PatchGAN, 3 styles']]
  html += `<div id="sc-title" class="clip slide" data-start="${f(s.start)}" data-duration="${f(s.duration)}" data-track-index="1">
  <div class="tt-wrap"><div id="tt-h" class="tt-h">Generative AI · Assignment 1</div>
  <div id="tt-s" class="tt-s">Image restoration &amp; style-conditioned face-to-sketch generation</div>
  <div id="tt-n" class="tt-n">Muhammad Hasan Naveed · 23I-0797</div>
  <div class="tt-cards">${cards.map((c, i) => `<div id="tc-${i}" class="tcard"><div class="tnum">${c[0]}</div><div class="tname">${c[1]}</div><div class="tsub">${c[2]}</div></div>`).join('')}</div></div></div>\n`
  js += `tl.fromTo("#tt-h", { opacity: 0, y: 30 }, { opacity: 1, y: 0, duration: 0.8 }, ${f(s.start + 0.4)});\n`
  js += `tl.fromTo("#tt-s", { opacity: 0, y: 20 }, { opacity: 1, y: 0, duration: 0.7 }, ${f(s.start + 1.0)});\n`
  js += `tl.fromTo("#tt-n", { opacity: 0, y: 20 }, { opacity: 1, y: 0, duration: 0.7 }, ${f(s.start + 1.6)});\n`
  cards.forEach((c, i) => { js += `tl.fromTo("#tc-${i}", { opacity: 0, y: 40 }, { opacity: 1, y: 0, duration: 0.6 }, ${f(s.start + s.sents[1].t + 1.2 + i * 1.9)});\n` })
}

// ---------------------------------------------------------------- terminal / startup scene
{
  const s = sc.startup
  const clean = (t) => t.split(/\r?\n/).map((l) => l.trimEnd()).filter((l) => l.trim().length)
  const down = clean(cap.down).filter((l) => /Removed/.test(l)), up = clean(cap.up).filter((l) => /^ (Image|Network|Container)/.test(l)).filter((l, i, a) => a.indexOf(l) === i)
  let health = {}
  try { health = JSON.parse(cap.health) } catch {}
  const nModels = Object.values(health.models || {}).filter(Boolean).length
  const cmd1 = 'docker compose down', cmd2 = 'docker compose up -d --build', cmd3 = 'curl http://localhost:8080/api/health'
  const lines = [] // {id, html, at(rel seconds)}
  let n = 0
  const L = (cls, text, at) => { lines.push({ id: `tl-${n++}`, cls, text, at }) }
  const t0 = s.sents[0].t, t1 = s.sents[1].t, t2 = s.sents[2].t
  L('cmd', `PS ...\\GenAI-A1> ${cmd1}`, t0 + 0.2)
  down.forEach((l, i) => L('out', l, t0 + 1.4 + i * 0.12))
  L('cmd', `PS ...\\GenAI-A1> ${cmd2}`, t0 + 3.2)
  up.forEach((l, i) => L('out', l, t1 + 0.3 + i * (Math.min(5.8, s.sents[1].d) / Math.max(up.length, 1))))
  L('cmd', `PS ...\\GenAI-A1> ${cmd3}`, t2 + 0.3)
  L('json', JSON.stringify(health), t2 + 1.5)
  html += `<div id="sc-startup" class="clip slide" data-start="${f(s.start)}" data-duration="${f(s.duration)}" data-track-index="1">
  <div class="term"><div class="termbar"><span class="dot r"></span><span class="dot y"></span><span class="dot g"></span><span class="termtitle">Terminal — real output captured from this machine (docker build-step log lines trimmed)</span></div>
  <div class="termbody">${lines.map((l) => `<div id="${l.id}" class="tline ${l.cls}">${esc(l.text)}</div>`).join('\n')}</div></div>
  <div id="badge" class="badge">API status: ${esc(health.status || '?')} · ${nModels}/7 models loaded · http://localhost:8080</div></div>\n`
  lines.forEach((l) => { js += `tl.fromTo("#${l.id}", { opacity: 0 }, { opacity: 1, duration: 0.15 }, ${f(s.start + l.at)});\n` })
  js += `tl.fromTo("#badge", { opacity: 0, y: 20 }, { opacity: 1, y: 0, duration: 0.6 }, ${f(s.start + t2 + 3.2)});\n`
}

// ---------------------------------------------------------------- results slide (REAL measured numbers)
{
  const s = sc.results
  html += `<div id="sc-results" class="clip slide" data-start="${f(s.start)}" data-duration="${f(s.duration)}" data-track-index="1">
  <div class="res-wrap">
   <div id="rs-h" class="rs-h">Results on the held-out test set</div>
   <div id="rs-t" class="rs-t"><table>
     <tr><th>System</th><th>Corrupted-image mean PSNR</th><th>Note</th></tr>
     <tr><td>Corrupted input</td><td>19.26 dB</td><td>36,690-sample deterministic test manifest</td></tr>
     <tr><td>Task 1 universal autoencoder</td><td>21.20 dB</td><td>bottleneck of 1,024 values</td></tr>
     <tr><td>Task 2 hard routing (predicted)</td><td>21.27 dB</td><td>classifier accuracy 98.9 %, macro-F1 0.983</td></tr>
     <tr><td>Task 3 soft mixture-of-experts</td><td>22.22 dB</td><td>best SSIM, best on blur (24.6 dB)</td></tr>
     <tr><td>Task 4 cGAN (FS2K test split)</td><td colspan="2">L1 0.117 · SSIM 0.50 · three visibly different styles</td></tr></table></div>
   <ul id="rs-b" class="rs-b"><li>Specialisation adds little over a well-trained universal model; routing's real gain is the exact clean-image bypass.</li>
     <li>Strict-bottleneck autoencoders lose texture: on blur they score below the input; the soft mixture avoids this with its identity branch.</li>
     <li>The cGAN under-represents dense hair texture and overfits quickly with only 899 training pairs.</li></ul>
   <div id="rs-e" class="rs-e"><div class="rs-e1">github.com/hasannaveed/GenAI-A1</div><div class="rs-e2">Thank you for watching</div></div>
  </div></div>\n`
  js += `tl.fromTo("#rs-h", { opacity: 0, y: 24 }, { opacity: 1, y: 0, duration: 0.6 }, ${f(s.start + 0.5)});\n`
  js += `tl.fromTo("#rs-t", { opacity: 0, y: 30 }, { opacity: 1, y: 0, duration: 0.8 }, ${f(s.start + s.sents[0].t + 0.6)});\n`
  js += `tl.fromTo("#rs-t", { opacity: 1 }, { opacity: 0, duration: 0.6 }, ${f(s.start + s.sents[1].t - 0.2)});\n`
  js += `tl.fromTo("#rs-b", { opacity: 0, y: 30 }, { opacity: 1, y: 0, duration: 0.8 }, ${f(s.start + s.sents[1].t + 0.2)});\n`
  js += `tl.fromTo("#rs-b", { opacity: 1 }, { opacity: 0, duration: 0.6 }, ${f(s.start + s.sents[2].t - 0.2)});\n`
  js += `tl.fromTo("#rs-e", { opacity: 0, scale: 0.96 }, { opacity: 1, scale: 1, duration: 0.8 }, ${f(s.start + s.sents[2].t + 0.2)});\n`
}

// ---------------------------------------------------------------- narration audio + captions
let ci = 0
for (const s of TL.scenes) {
  for (const x of s.sents) {
    const a = f(s.start + x.t), d = f(x.d)
    html += `<audio id="a-${s.id}-${x.i}" src="${x.audio}" data-start="${a}" data-duration="${d}" data-volume="1" data-track-index="3"></audio>\n`
    html += `<div id="cap-${ci}" class="clip capw" data-start="${a}" data-duration="${f(x.d + 0.5)}" data-track-index="4"><div class="t">${esc(x.text)}</div></div>\n`
    js += `tl.fromTo("#cap-${ci} .t", { opacity: 0, y: 14 }, { opacity: 1, y: 0, duration: 0.3 }, ${a});\n`
    js += `tl.fromTo("#cap-${ci} .t", { opacity: 1 }, { opacity: 0, duration: 0.3 }, ${f(s.start + x.t + x.d + 0.15)});\n`
    ci++
  }
}

const css = `
@font-face{font-family:'Consolas';src:local('Consolas')}
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:1920px;height:1080px;overflow:hidden;background:#0b1020}
#root{position:relative;width:100%;height:100%;font-family:system-ui,'Segoe UI',sans-serif;color:#e8ecf8}
.vid{position:absolute;left:96px;top:0;width:1728px;height:972px;object-fit:contain;z-index:1}
.band{position:absolute;left:0;top:972px;width:1920px;height:108px;background:#070b1a;z-index:2}
.slide{background:radial-gradient(1200px 700px at 20% 10%,#1a2750 0%,#0b1020 60%);z-index:1}
.lab{z-index:6;pointer-events:none}
.pill{position:absolute;left:50%;top:26px;transform:translateX(-50%);background:rgba(108,140,255,.92);color:#0b1020;font-weight:700;font-size:26px;padding:10px 30px;border-radius:999px;white-space:nowrap;letter-spacing:.2px}
.capw{z-index:10;pointer-events:none}
.capw .t{position:absolute;left:50%;bottom:10px;transform:translateX(-50%);width:1780px;text-align:center;color:#fff;font-weight:600;font-size:30px;line-height:1.25;padding:6px 20px}
.tt-wrap{position:absolute;left:140px;top:150px;width:1640px}
.tt-h{font-size:92px;font-weight:800;letter-spacing:-2px;background:linear-gradient(90deg,#fff,#9db2ff);-webkit-background-clip:text;background-clip:text;color:transparent}
.tt-s{margin-top:18px;font-size:40px;color:#b8c3e6}
.tt-n{margin-top:26px;font-size:34px;color:#38e1c0;font-weight:600}
.tt-cards{margin-top:120px;display:flex;gap:26px}
.tcard{flex:1;background:#121a2f;border:1px solid #2b3d78;border-radius:22px;padding:32px 28px;min-height:230px}
.tnum{width:54px;height:54px;border-radius:50%;background:#6c8cff;color:#0b1020;font-weight:800;font-size:30px;display:flex;align-items:center;justify-content:center}
.tname{margin-top:22px;font-size:34px;font-weight:700}
.tsub{margin-top:8px;font-size:25px;color:#9aa8d4}
.term{position:absolute;left:120px;top:36px;width:1680px;height:850px;background:#0d1117;border:1px solid #30363d;border-radius:16px;overflow:hidden}
.termbar{height:48px;background:#161b22;display:flex;align-items:center;padding:0 18px;gap:10px}
.dot{width:15px;height:15px;border-radius:50%}.r{background:#ff5f56}.y{background:#ffbd2e}.g{background:#27c93f}
.termtitle{margin-left:18px;color:#8b949e;font-size:20px}
.termbody{padding:18px 26px;font-family:Consolas,monospace;font-size:22px;line-height:1.3}
.tline{white-space:pre-wrap;word-break:break-all}.cmd{color:#7ee787;font-weight:700;margin-top:10px}.out{color:#c9d1d9}.json{color:#79c0ff;font-size:17px}
.badge{position:absolute;left:50%;top:905px;transform:translateX(-50%);background:#0f5132;color:#d1f7e2;border:1px solid #2ea66f;font-weight:700;font-size:34px;padding:16px 36px;border-radius:999px;white-space:nowrap}
.res-wrap{position:absolute;left:130px;top:70px;width:1660px;height:860px}
.rs-h{font-size:64px;font-weight:800;letter-spacing:-1px}
.rs-t{position:absolute;left:0;top:130px;width:1660px}
table{border-collapse:collapse;width:100%;font-size:31px}
th,td{padding:20px 22px;text-align:left;border-bottom:1px solid #2b3d78}
th{color:#9db2ff;font-size:25px;text-transform:uppercase;letter-spacing:1px}
tr:nth-child(4) td{color:#38e1c0;font-weight:700}
.rs-b{position:absolute;left:40px;top:150px;width:1560px;font-size:40px;line-height:1.5;color:#dbe3ff}.rs-b li{margin-bottom:34px}
.rs-e{position:absolute;left:0;top:250px;width:1660px;text-align:center}
.rs-e1{font-size:76px;font-weight:800;color:#9db2ff;letter-spacing:-1px}.rs-e2{margin-top:34px;font-size:48px;color:#38e1c0;font-weight:600}
`

const out = `<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=1920, height=1080" />
<script src="https://cdn.jsdelivr.net/npm/gsap@3.14.2/dist/gsap.min.js"></script>
<style>${css}</style>
</head>
<body>
<div id="root" data-composition-id="main" data-start="0" data-duration="${f(TL.total)}" data-width="1920" data-height="1080">
${html}
</div>
<script>
const tl = gsap.timeline({ paused: true });
${js}
window.__timelines["main"] = tl;
tl.seek(0);
</script>
</body>
</html>
`
fs.writeFileSync('demo/index.html', out)
console.log('wrote demo/index.html', out.length, 'bytes; total', TL.total, 's; captions', ci)
