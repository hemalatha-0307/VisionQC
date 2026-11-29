import { Link } from 'react-router-dom'
import { isProductActive } from '@/api/products'
import type { Product } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { DEFAULT_THUMBNAIL_BY_LINE, PRODUCT_THUMBNAIL } from '@/constants/samples'
import { titleCase } from '@/lib/utils'

export function ProductCard({ product }: { product: Product }) {
  const active = isProductActive(product)

  return (
    <Card className="flex flex-col overflow-hidden">
      <img
        src={PRODUCT_THUMBNAIL[product.id] ?? DEFAULT_THUMBNAIL_BY_LINE[product.line]}
        alt={product.name}
        className="h-36 w-full border-b border-border object-cover"
      />
      <CardHeader className="flex-row items-start justify-between gap-2 space-y-0">
        <div>
          <CardTitle>{product.name}</CardTitle>
          <p className="mt-1 text-xs text-muted">{product.mode === 'reference' ? 'Reference mode' : 'Learned model'}</p>
        </div>
        <Badge variant={active ? 'pass' : 'neutral'}>{active ? 'Active' : 'Pipeline coming soon'}</Badge>
      </CardHeader>
      <CardContent className="flex-1 space-y-2">
        <p className="text-xs text-muted">Checks for:</p>
        <div className="flex flex-wrap gap-1">
          {product.defect_types.map((t) => (
            <Badge key={t} variant="neutral">
              {titleCase(t)}
            </Badge>
          ))}
        </div>
        <p className="text-xs text-muted">
          {Object.entries(product.thresholds)
            .map(([k, v]) => `${titleCase(k)}: ${v}`)
            .join(' · ')}
        </p>
      </CardContent>
      <CardFooter>
        <Button asChild variant="secondary" className="w-full">
          <Link to={`/inspect?product=${product.id}`}>Inspect with this product</Link>
        </Button>
      </CardFooter>
    </Card>
  )
}
