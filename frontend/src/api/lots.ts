import { USE_MOCK, apiFetch, loadMock } from './client'
import { runInspection } from './inspections'
import type { InspectionResult, LotSummary, Product } from './types'

const extraMockLots: LotSummary[] = []
const mockLotCounters: Record<string, number> = {}

export function productShortCode(productId: string): string {
  const stripped = productId.replace(/_(pcb|label|object)$/, '')
  const parts = stripped.split('_').filter(Boolean)
  return (parts[parts.length - 1] ?? productId).toUpperCase().slice(0, 6) || 'LOT'
}

function nextMockLotName(productId: string): string {
  const code = productShortCode(productId)
  mockLotCounters[code] = (mockLotCounters[code] ?? 0) + 1
  return `LOT-${code}-${String(mockLotCounters[code]).padStart(3, '0')}`
}

export async function getLots(): Promise<LotSummary[]> {
  if (USE_MOCK) {
    const base = await loadMock<LotSummary[]>('lots.json')
    return [...extraMockLots, ...base]
  }
  return apiFetch<LotSummary[]>('/api/lots')
}

export interface LotDetail {
  summary: LotSummary
  inspections: InspectionResult[]
}

export async function getLot(lotId: string): Promise<LotDetail> {
  if (USE_MOCK) {
    const lots = await getLots()
    const summary = lots.find((l) => l.id === lotId)
    if (!summary) throw new Error(`Lot '${lotId}' not found`)
    return { summary, inspections: [] }
  }
  return apiFetch<LotDetail>(`/api/lots/${lotId}`)
}

export function recordMockLot(summary: LotSummary) {
  extraMockLots.unshift(summary)
}

async function createLot(productId: string, name?: string): Promise<LotSummary> {
  if (USE_MOCK) {
    const summary: LotSummary = {
      id: `lot_${Date.now()}`,
      name: name?.trim() || nextMockLotName(productId),
      product: productId,
      created_at: new Date().toISOString(),
      total: 0,
      passed: 0,
      rejected: 0,
      errors: 0,
      yield_pct: 0,
    }
    return summary
  }
  return apiFetch<LotSummary>('/api/lots', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ product_id: productId, name: name?.trim() || undefined }),
  })
}

export interface RunLotOptions {
  product: Product
  files: File[]
  name?: string
  onItem: (index: number, result: InspectionResult) => void
}

export async function runLot({ product, files, name, onItem }: RunLotOptions): Promise<LotSummary> {
  const lot = await createLot(product.id, name)

  let passed = 0
  let rejected = 0
  let errors = 0

  for (let i = 0; i < files.length; i++) {
    try {
      const result = await runInspection({ product, file: files[i], lotId: lot.id })
      if (result.status === 'PASS') passed++
      else if (result.status === 'REJECT') rejected++
      else errors++
      onItem(i, result)
    } catch {
      errors++
    }
  }

  const total = files.length
  const summary: LotSummary = {
    id: lot.id,
    name: lot.name,
    product: product.id,
    created_at: lot.created_at,
    total,
    passed,
    rejected,
    errors,
    yield_pct: total > 0 ? (passed / total) * 100 : 0,
  }

  if (USE_MOCK) {
    recordMockLot(summary)
    return summary
  }

  // The API is the source of truth for the final tally.
  const detail = await getLot(lot.id)
  return detail.summary
}
