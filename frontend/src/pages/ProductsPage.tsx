import { useQuery, useQueryClient } from '@tanstack/react-query'
import { getProducts } from '@/api/products'
import type { ProductLine } from '@/api/types'
import { NewProductWizard } from '@/components/products/NewProductWizard'
import { ProductCard } from '@/components/products/ProductCard'
import { Skeleton } from '@/components/ui/skeleton'

const GROUPS: { line: ProductLine; title: string }[] = [
  { line: 'pcb', title: 'Electronics (PCB)' },
  { line: 'label', title: 'Packaging (Labels)' },
  { line: 'object', title: 'Components (3D parts)' },
]

export default function ProductsPage() {
  const queryClient = useQueryClient()
  const { data: products, isLoading } = useQuery({ queryKey: ['products'], queryFn: getProducts })

  if (isLoading || !products) {
    return (
      <div className="grid grid-cols-3 gap-4">
        {Array.from({ length: 6 }).map((_, i) => (
          <Skeleton key={i} className="h-64" />
        ))}
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-8">
      <div className="flex items-center justify-between">
        <p className="text-sm text-muted">The product library backs every pipeline VisionQC can run.</p>
        <NewProductWizard onCreated={() => queryClient.invalidateQueries({ queryKey: ['products'] })} />
      </div>

      {GROUPS.map(({ line, title }) => {
        const inLine = products.filter((p) => p.line === line)
        if (inLine.length === 0) return null
        return (
          <section key={line}>
            <h2 className="mb-3 text-sm font-semibold text-text">{title}</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {inLine.map((p) => (
                <ProductCard key={p.id} product={p} />
              ))}
            </div>
          </section>
        )
      })}
    </div>
  )
}
