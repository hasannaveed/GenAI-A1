import React, { useEffect, useRef, useState } from 'react'

export const Card = ({ title, children, className = '' }) => (
  <section className={`rounded-2xl border border-line bg-panel/80 p-5 shadow-lg ${className}`}>
    {title && <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-400">{title}</h3>}
    {children}
  </section>
)

export const Button = ({ children, variant = 'primary', className = '', ...p }) => (
  <button
    {...p}
    className={`rounded-xl px-4 py-2 text-sm font-semibold transition disabled:cursor-not-allowed disabled:opacity-40 ${
      variant === 'primary' ? 'bg-accent text-ink hover:brightness-110' : 'border border-line text-slate-200 hover:bg-line/40'
    } ${className}`}
  >
    {children}
  </button>
)

export const Segmented = ({ options, value, onChange, label }) => (
  <div>
    {label && <div className="mb-1 text-xs text-slate-400">{label}</div>}
    <div className="flex flex-wrap gap-2">
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          className={`rounded-lg border px-3 py-1.5 text-sm ${
            value === o.value ? 'border-accent bg-accent/20 text-white' : 'border-line text-slate-300 hover:bg-line/40'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  </div>
)

export const ImagePanel = ({ title, src, caption, download, smooth = false }) => (
  <figure className="flex flex-col gap-2">
    <div className="aspect-square overflow-hidden rounded-xl border border-line bg-black/40">
      {src ? <img src={src} alt={title} className={`h-full w-full object-contain ${smooth ? '' : 'pixelated'}`} /> : (
        <div className="flex h-full items-center justify-center text-xs text-slate-500">{title}</div>
      )}
    </div>
    <figcaption className="flex items-center justify-between text-xs text-slate-400">
      <span>{title}{caption ? ` · ${caption}` : ''}</span>
      {src && download && (
        <a className="text-accent2 hover:underline" href={src} download={download}>Download</a>
      )}
    </figcaption>
  </figure>
)

export const Stat = ({ label, value }) => (
  <div className="rounded-xl border border-line bg-ink/60 px-4 py-3">
    <div className="text-xs text-slate-400">{label}</div>
    <div className="text-lg font-semibold">{value}</div>
  </div>
)

export const Bars = ({ data, highlight }) => (
  <div className="space-y-2">
    {Object.entries(data).map(([k, v]) => (
      <div key={k}>
        <div className="mb-0.5 flex justify-between text-xs">
          <span className={k === highlight ? 'font-semibold text-accent2' : 'text-slate-300'}>{k.replace('_', ' ')}</span>
          <span className="tabular-nums text-slate-400">{(v * 100).toFixed(1)}%</span>
        </div>
        <div className="h-2.5 rounded-full bg-line/60">
          <div className={`h-2.5 rounded-full ${k === highlight ? 'bg-accent2' : 'bg-accent'}`} style={{ width: `${Math.max(1, v * 100)}%` }} />
        </div>
      </div>
    ))}
  </div>
)

const toFile = (blob, name) => new File([blob], name, { type: blob.type || 'image/jpeg' })

/** Upload / sample / webcam picker. Calls onFile(File, previewUrl). */
export function ImagePicker({ samples, onFile, webcam = false }) {
  const [preview, setPreview] = useState(null)
  const [cam, setCam] = useState(false)
  const video = useRef(null)
  const stream = useRef(null)

  const set = (file) => {
    setPreview(URL.createObjectURL(file))
    onFile(file)
  }
  const pickSample = async (url) => {
    const blob = await (await fetch(url)).blob()
    set(toFile(blob, url.split('/').pop()))
  }
  const stopCam = () => {
    stream.current?.getTracks().forEach((t) => t.stop())
    stream.current = null
    setCam(false)
  }
  const startCam = async () => {
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
      setCam(true)
      setTimeout(() => { if (video.current) video.current.srcObject = stream.current }, 50)
    } catch (e) {
      alert('Webcam unavailable: ' + e.message)
    }
  }
  const snap = () => {
    const v = video.current
    const c = document.createElement('canvas')
    c.width = v.videoWidth; c.height = v.videoHeight
    c.getContext('2d').drawImage(v, 0, 0)
    c.toBlob((b) => { set(toFile(b, 'webcam.jpg')); stopCam() }, 'image/jpeg', 0.92)
  }
  useEffect(() => stopCam, [])

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2">
        <label className="cursor-pointer rounded-xl bg-accent px-4 py-2 text-sm font-semibold text-ink hover:brightness-110">
          Upload image
          <input type="file" accept="image/jpeg,image/png,image/webp,image/bmp" className="hidden"
            onChange={(e) => e.target.files[0] && set(e.target.files[0])} />
        </label>
        {webcam && <Button variant="ghost" onClick={cam ? stopCam : startCam}>{cam ? 'Close webcam' : 'Use webcam'}</Button>}
      </div>
      {cam && (
        <div className="space-y-2">
          <video ref={video} autoPlay playsInline muted className="w-full max-w-sm rounded-xl border border-line" />
          <Button onClick={snap}>Capture photo</Button>
        </div>
      )}
      <div>
        <div className="mb-1 text-xs text-slate-400">or pick a sample</div>
        <div className="flex flex-wrap gap-2">
          {samples.map((s) => (
            <button key={s} onClick={() => pickSample(s)} className="overflow-hidden rounded-lg border border-line hover:border-accent">
              <img src={s} alt="sample" className="h-14 w-14 object-cover" />
            </button>
          ))}
        </div>
      </div>
      {preview && <img src={preview} alt="selected" className="h-24 w-24 rounded-lg border border-line object-cover" />}
    </div>
  )
}
