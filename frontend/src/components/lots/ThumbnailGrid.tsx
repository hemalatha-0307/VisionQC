import { Loader2 } from 'lucide-react'
import type { Status } from '@/api/types'
import { Badge } from '@/components/ui/badge'

export interface LotItem {
  id: string
  previewUrl: string
  status: Status | 'pending'
}

function variantFor(status: LotItem['status']) {
  if (status === 'PASS') return 'pass'
  if (status === 'REJECT') return 'reject'
  if (status === 'ERROR') return 'warn'
  return 'neutral'
}

export function ThumbnailGrid({ items, onOpen }: { items: LotItem[]; onOpen: (id: string) => void }) {
  return (
    <div className="grid grid-cols-3 gap-3 sm:grid-cols-4 md:grid-cols-6">
      {items.map((item, i) => (
        <button
          key={i}
          type="button"
          onClick={() => item.status !== 'pending' && onOpen(item.id)}
          className="relative aspect-square overflow-hidden rounded-[8px] border border-border bg-bg"
        >
          <img src={item.previewUrl} alt={`Board ${i + 1}`} className="h-full w-full object-cover" />
          <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-black/50 px-1.5 py-1">
            <span className="text-[10px] text-white">#{i + 1}</span>
            {item.status === 'pending' ? (
              <Loader2 className="h-3 w-3 animate-spin text-white" />
            ) : (
              <Badge variant={variantFor(item.status)} className="text-[9px]">
                {item.status}
              </Badge>
            )}
          </div>
        </button>
      ))}
    </div>
  )
}
