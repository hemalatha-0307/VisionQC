import { USE_MOCK, apiFetch, delay, loadMock } from './client'
import type { InspectionResult, Product } from './types'

export interface IdentifyResult {
  matched: boolean
  product: {
    id: string
    name: string
    line: Product['line']
    mode: Product['mode']
    match_inliers: number | null
    match_confidence: number | null
  } | null
}

/** Real product auto-detection, called once per uploaded file. Never a
 * guess — this hits the same match_auto the backend's /inspect endpoint
 * itself runs when no product_id is given. */
export async function identifyProduct(file: File): Promise<IdentifyResult> {
  if (USE_MOCK) {
    // No real pipeline to match against in mock mode; best-effort filename
    // sniff so the demo still shows a plausible detection.
    await delay(null)
    const name = file.name.toLowerCase()
    if (name.includes('tea') || name.includes('honey') || name.includes('label')) {
      return { matched: true, product: { id: name.includes('honey') ? 'organic_honey_label' : 'herbal_tea_label', name: '', line: 'label', mode: 'reference', match_inliers: null, match_confidence: 0.9 } }
    }
    return { matched: true, product: { id: 'arduino_uno_pcb', name: '', line: 'pcb', mode: 'reference', match_inliers: null, match_confidence: 0.95 } }
  }
  const form = new FormData()
  form.append('image', file)
  return apiFetch<IdentifyResult>('/api/inspect/identify', { method: 'POST', body: form })
}

function uuid(): string {
  return crypto.randomUUID()
}

const templateByLine: Record<Product['line'], string> = {
  pcb: 'sample_result_pcb.json',
  label: 'sample_result_label.json',
  object: 'sample_result_object.json',
}

async function mockRunInspection(product: Product, lotId: string | null): Promise<InspectionResult> {
  const template = await loadMock<InspectionResult>(templateByLine[product.line])
  const result: InspectionResult = structuredClone(template)
  result.id = uuid()
  result.created_at = new Date().toISOString()
  result.lot_id = lotId
  if (result.product) {
    result.product = { ...result.product, id: product.id, name: product.name, line: product.line, mode: product.mode }
  }
  return delay(result)
}

export interface RunInspectionInput {
  product: Product
  file: File | null
  lotId?: string | null
}

export async function runInspection({ product, file, lotId = null }: RunInspectionInput): Promise<InspectionResult> {
  if (USE_MOCK) {
    return mockRunInspection(product, lotId)
  }
  const form = new FormData()
  form.append('product_id', product.id)
  if (lotId) form.append('lot_id', lotId)
  if (file) form.append('image', file)
  return apiFetch<InspectionResult>('/api/inspect', { method: 'POST', body: form })
}

export async function getInspection(id: string): Promise<InspectionResult> {
  if (USE_MOCK) {
    // In mock mode we don't persist a history store; reconstruct a plausible
    // result so deep links (e.g. from Lots) still open the workspace.
    const template = await loadMock<InspectionResult>('sample_result_pcb.json')
    return delay({ ...template, id })
  }
  return apiFetch<InspectionResult>(`/api/inspections/${id}`)
}

export async function setDefectReview(
  inspectionId: string,
  defectId: number,
  review: 'confirmed' | 'false_alarm',
): Promise<void> {
  if (USE_MOCK) {
    await delay(null)
    return
  }
  await apiFetch(`/api/inspections/${inspectionId}/defects/${defectId}/review`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ verdict: review }),
  })
}
