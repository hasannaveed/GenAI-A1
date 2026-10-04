export async function post(path, fields) {
  const fd = new FormData()
  Object.entries(fields).forEach(([k, v]) => v !== undefined && v !== null && fd.append(k, v))
  const r = await fetch(path, { method: 'POST', body: fd })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.detail || `Request failed (${r.status})`)
  return j
}
export const health = () => fetch('/api/health').then((r) => r.json())
