import React, { useEffect, useState } from 'react'
import { Bars, Button, Card, ImagePanel, ImagePicker, Segmented, Stat } from './components.jsx'
import { health, post } from './api.js'

const PET_SAMPLES = [
  'Abyssinian_205', 'British_Shorthair_267', 'Persian_266', 'Siamese_247', 'beagle_197', 'great_pyrenees_26',
].map((n) => `/samples/pet_${n}.jpg`)
const FACE_SAMPLES = ['image0294', 'image0796', 'image1120'].map((n) => `/samples/face_${n}.jpg`)

const TABS = [
  { id: 'universal', label: 'Universal Restoration', blurb: 'One shared autoencoder restores any corruption.' },
  { id: 'hard', label: 'Hard-Routed Restoration', blurb: 'A classifier picks one specialist autoencoder.' },
  { id: 'soft', label: 'Soft Mixture-of-Experts Restoration', blurb: 'A gate blends the experts with continuous weights.' },
  { id: 'sketch', label: 'Face-to-Sketch Generator', blurb: 'Style-conditioned cGAN turns a photo into a sketch.' },
]
const CORRUPTIONS = [
  { value: 'none', label: 'None (clean)' }, { value: 'salt_pepper', label: 'Salt & pepper' },
  { value: 'blur', label: 'Gaussian blur' }, { value: 'occlusion', label: 'Occlusion' },
]
const SEVERITIES = [{ value: 'low', label: 'Low' }, { value: 'medium', label: 'Medium' }, { value: 'high', label: 'High' }]

function useHealth() {
  const [h, setH] = useState(null)
  useEffect(() => { health().then(setH).catch(() => setH({ status: 'offline', models: {} })) }, [])
  return h
}

function describeCorruption(c) {
  if (!c) return '—'
  if (c.type === 'salt_pepper') return `Salt & pepper, p = ${c.p} (${c.severity}), seed ${c.seed}`
  if (c.type === 'blur') return `Gaussian blur, kernel ${c.k}, σ = ${c.sigma} (${c.severity})`
  if (c.type === 'occlusion') return `Occlusion, ${c.n} rectangle(s), ≈${Math.round(c.frac * 100)}% area (${c.severity}), seed ${c.seed}`
  return c.type === 'none' ? 'None — clean image' : c.type
}

function RestorationWorkspace({ mode }) {
  const [file, setFile] = useState(null)
  const [corruption, setCorruption] = useState('salt_pepper')
  const [severity, setSeverity] = useState('medium')
  const [pre, setPre] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [res, setRes] = useState(null)

  const run = async () => {
    setBusy(true); setErr(null)
    try {
      setRes(await post(`/api/restore/${mode}`, { file, corruption: pre ? 'none' : corruption, severity, pre_corrupted: pre }))
    } catch (e) { setErr(e.message); setRes(null) } finally { setBusy(false) }
  }

  return (
    <div className="grid gap-5 lg:grid-cols-[360px_1fr]">
      <div className="space-y-5">
        <Card title="1 · Input image">
          <ImagePicker samples={PET_SAMPLES} onFile={setFile} />
        </Card>
        <Card title="2 · Corruption">
          <label className="mb-3 flex items-center gap-2 text-sm text-slate-300">
            <input type="checkbox" checked={pre} onChange={(e) => setPre(e.target.checked)} />
            My image is already corrupted (skip runtime corruption)
          </label>
          <div className={`space-y-3 ${pre ? 'pointer-events-none opacity-40' : ''}`}>
            <Segmented label="Type" options={CORRUPTIONS} value={corruption} onChange={setCorruption} />
            {corruption !== 'none' && <Segmented label="Severity" options={SEVERITIES} value={severity} onChange={setSeverity} />}
          </div>
          <Button className="mt-4 w-full" disabled={!file || busy} onClick={run}>{busy ? 'Running…' : 'Corrupt & restore'}</Button>
          {err && <p className="mt-3 rounded-lg bg-red-500/10 p-2 text-sm text-red-300">{err}</p>}
        </Card>
      </div>

      <div className="space-y-5">
        <Card>
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <h2 className="text-lg font-semibold">Result inspection</h2>
            {res && <span className="rounded-full bg-emerald-500/15 px-3 py-0.5 text-xs font-medium text-emerald-300">Execution completed</span>}
            {res?.metrics && (
              <span className="ml-auto rounded-full border border-line px-3 py-0.5 text-xs text-slate-300">
                PSNR {res.metrics.psnr_input} → {res.metrics.psnr_restored} dB
                <b className={res.metrics.psnr_restored >= res.metrics.psnr_input ? 'ml-1 text-accent2' : 'ml-1 text-amber-300'}>
                  ({(res.metrics.psnr_restored - res.metrics.psnr_input >= 0 ? '+' : '') + (res.metrics.psnr_restored - res.metrics.psnr_input).toFixed(1)} dB)
                </b>
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <ImagePanel title="1. Clean (128×128)" src={res?.clean} />
            <ImagePanel title="2. Model input" src={res?.input} caption={res?.metrics && `${res.metrics.psnr_input} dB`} />
            <ImagePanel title="3. Restored" src={res?.restored} caption={res?.metrics && `${res.metrics.psnr_restored} dB`} download="restored.png" />
            <ImagePanel title="4. Absolute error" src={res?.error_map} />
          </div>
          {res && (
            <div className="mt-4 grid gap-3 sm:grid-cols-3">
              <Stat label="Inference time" value={`${res.inference_ms} ms`} />
              <div className="sm:col-span-2"><Stat label="Corruption settings" value={<span className="text-sm">{describeCorruption(res.corruption)}</span>} /></div>
            </div>
          )}
        </Card>

        {res?.task === 'hard' && (
          <Card title="Classifier probabilities & routing">
            <div className="mb-3 flex flex-wrap gap-3">
              <Stat label="Predicted corruption" value={res.predicted.replace('_', ' ')} />
              <Stat label="Selected expert" value={res.selected_expert} />
            </div>
            <Bars data={res.probabilities} highlight={res.predicted} />
          </Card>
        )}
        {res?.task === 'soft' && (
          <Card title="Soft routing weights">
            <div className="mb-3 flex flex-wrap gap-3">
              <Stat label="Dominant branch" value={res.dominant_expert.replace('_', ' ')} />
              <Stat label="Strong contributors (≥15%)" value={res.contributing.map((c) => c.replace('_', ' ')).join(', ')} />
            </div>
            <Bars data={res.weights} highlight={res.dominant_expert} />
          </Card>
        )}
      </div>
    </div>
  )
}

function SketchWorkspace() {
  const [file, setFile] = useState(null)
  const [style, setStyle] = useState(0)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [res, setRes] = useState(null)
  const run = async () => {
    setBusy(true); setErr(null)
    try { setRes(await post('/api/sketch', { file, style })) } catch (e) { setErr(e.message); setRes(null) } finally { setBusy(false) }
  }
  return (
    <div className="grid gap-5 lg:grid-cols-[360px_1fr]">
      <div className="space-y-5">
        <Card title="1 · Photograph"><ImagePicker samples={FACE_SAMPLES} onFile={setFile} webcam /></Card>
        <Card title="2 · Sketch style">
          <div className="space-y-2">
            {[0, 1, 2].map((i) => (
              <button key={i} onClick={() => setStyle(i)}
                className={`flex w-full items-center justify-between rounded-xl border px-4 py-3 text-left ${style === i ? 'border-accent bg-accent/15' : 'border-line hover:bg-line/40'}`}>
                <span>
                  <span className="block text-sm font-semibold">Style {i + 1}{i === 0 && <span className="ml-2 rounded bg-line px-1.5 py-0.5 text-[10px] font-normal text-slate-300">default</span>}</span>
                  <span className="text-xs text-slate-400">FS2K style category {i + 1} (learned embedding)</span>
                </span>
                <span className={`h-4 w-4 rounded-full border-2 ${style === i ? 'border-accent bg-accent' : 'border-slate-500'}`} />
              </button>
            ))}
          </div>
          <Button className="mt-4 w-full" disabled={!file || busy} onClick={run}>{busy ? 'Generating…' : 'Generate sketch'}</Button>
          {err && <p className="mt-3 rounded-lg bg-red-500/10 p-2 text-sm text-red-300">{err}</p>}
        </Card>
      </div>
      <Card>
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <h2 className="text-lg font-semibold">Face-to-Sketch conversion</h2>
          {res && <span className="rounded-full bg-emerald-500/15 px-3 py-0.5 text-xs font-medium text-emerald-300">Generated in {res.inference_ms} ms</span>}
          {res && (
            <a href={res.sketch} download={`sketch_style${style + 1}.png`}
              className="ml-auto rounded-xl bg-accent px-4 py-2 text-sm font-semibold text-ink hover:brightness-110">Download PNG</a>
          )}
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          <ImagePanel title="Original photograph" src={res?.photo} smooth />
          <ImagePanel title="Generated sketch" caption={res?.style} src={res?.sketch} smooth />
        </div>
        {res && (
          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <Stat label="Inference time" value={`${res.inference_ms} ms`} />
            <Stat label="Style applied" value={res.style} />
            <Stat label="Output size" value="128 × 128 px" />
          </div>
        )}
      </Card>
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState('universal')
  const h = useHealth()
  const cur = TABS.find((t) => t.id === tab)
  const missing = h ? Object.entries(h.models || {}).filter(([, ok]) => !ok).map(([k]) => k) : []
  return (
    <div className="mx-auto min-h-screen max-w-7xl px-4 pb-10 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-3 py-5">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-panel text-accent">✦</div>
          <div>
            <h1 className="text-xl font-bold tracking-tight">GenAI Studio</h1>
            <p className="text-xs text-slate-400">Image restoration &amp; face-to-sketch generation</p>
          </div>
        </div>
        <span className={`rounded-full px-3 py-1 text-xs font-medium ${h?.status === 'ok' ? 'bg-emerald-500/15 text-emerald-300' : 'bg-amber-500/15 text-amber-300'}`}>
          API: {h ? h.status : 'checking…'}{missing.length ? ` · missing ${missing.length} model(s)` : ''}
        </span>
      </header>
      <nav className="mb-5 flex flex-wrap gap-2 border-b border-line pb-3">
        {TABS.map((t) => (
          <button key={t.id} onClick={() => setTab(t.id)}
            className={`rounded-xl px-4 py-2 text-sm font-medium ${tab === t.id ? 'bg-accent text-ink' : 'text-slate-300 hover:bg-line/40'}`}>
            {t.label}
          </button>
        ))}
      </nav>
      <p className="mb-5 text-sm text-slate-400">{cur.blurb}</p>
      {tab === 'sketch' ? <SketchWorkspace /> : <RestorationWorkspace key={tab} mode={tab} />}
    </div>
  )
}
