import { USE_MOCK, apiFetch, loadMock } from './client'
import type { Product, ProductLine, ProductMode } from './types'

const extraMockProducts: Product[] = []

export async function getProducts(): Promise<Product[]> {
  if (USE_MOCK) {
    const base = await loadMock<Product[]>('products.json')
    return [...base, ...extraMockProducts]
  }
  return apiFetch<Product[]>('/api/products')
}

export interface CreateProductInput {
  name: string
  line: ProductLine
  mode: ProductMode
  px_per_mm: number | null
  referenceFile: File | null
}

export async function createProduct(input: CreateProductInput): Promise<Product> {
  if (USE_MOCK) {
    const id = input.name.trim().toLowerCase().replace(/\s+/g, '_') || `product_${Date.now()}`
    const product: Product = {
      id,
      name: input.name || 'Untitled product',
      line: input.line,
      mode: input.mode,
      px_per_mm: input.px_per_mm,
      defect_types: input.mode === 'reference' ? ['missing_ink', 'extra_ink'] : ['anomaly'],
      thresholds: input.mode === 'reference' ? { min_area_px: 20 } : { anomaly_threshold: 0.5 },
      reference: input.mode === 'reference' ? (input.referenceFile?.name ?? 'reference.png') : null,
      model: input.mode === 'anomaly' ? 'model.ckpt' : null,
      active: false,
    }
    extraMockProducts.push(product)
    return product
  }

  const form = new FormData()
  form.append('name', input.name)
  form.append('line', input.line)
  form.append('mode', input.mode)
  if (input.px_per_mm != null) form.append('px_per_mm', String(input.px_per_mm))
  if (input.referenceFile) form.append('reference', input.referenceFile)
  return apiFetch<Product>('/api/products', { method: 'POST', body: form })
}

export async function deleteProduct(id: string): Promise<void> {
  if (USE_MOCK) {
    const idx = extraMockProducts.findIndex((p) => p.id === id)
    if (idx >= 0) extraMockProducts.splice(idx, 1)
    return
  }
  await apiFetch(`/api/products/${id}`, { method: 'DELETE' })
}

/** Whether `line` can be run end-to-end: the real API handles every line
 * gracefully (an unconnected line comes back as a normal ERROR result), so
 * this only gates the mock-vs-real distinction that used to exist — kept
 * around so call sites don't need to change if that ever matters again. */
export function isLineConnected(_line: Product['line']): boolean {
  return true
}

export function isProductActive(product: Product): boolean {
  return product.active ?? product.line === 'pcb'
}
