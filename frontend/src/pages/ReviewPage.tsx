import { useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, XCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import { resolveReviewItem } from '@/api/review'
import type { ReviewItem } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { DEFECT_COLORS, DEFECT_EXPLANATIONS } from '@/constants/colors'
import { formatDate, titleCase } from '@/lib/utils'
import { useReviewQueue } from '@/hooks/useReviewQueue'

function severityVariant(s: ReviewItem['severity']) {
  return s
}

export default function ReviewPage() {
  const { data: queue, isLoading } = useReviewQueue()
  const queryClient = useQueryClient()
  const [resolvedCount, setResolvedCount] = useState(0)

  const current = queue?.[0] ?? null

  async function resolve(review: 'confirmed' | 'false_alarm') {
    if (!current) return
    await resolveReviewItem(current, review)
    setResolvedCount((c) => c + 1)
    queryClient.invalidateQueries({ queryKey: ['review-queue'] })
  }

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (!current) return
      if (e.key.toLowerCase() === 'c') resolve('confirmed')
      if (e.key.toLowerCase() === 'f') resolve('false_alarm')
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current])

  if (isLoading) return <Skeleton className="h-96 w-full" />

  const total = (queue?.length ?? 0) + resolvedCount

  if (!current) {
    return (
      <div className="flex flex-col items-center gap-2 py-16 text-center">
        <CheckCircle2 className="h-10 w-10 text-pass" />
        <p className="text-sm font-medium text-text">Review queue is empty.</p>
        <p className="text-xs text-muted">{resolvedCount} defect{resolvedCount === 1 ? '' : 's'} resolved this session.</p>
      </div>
    )
  }

  return (
    <div className="mx-auto flex max-w-xl flex-col gap-4">
      <div className="flex items-center justify-between text-xs text-muted">
        <span>Reviewing defect {resolvedCount + 1} of {total}</span>
        <span className="font-mono">{queue?.length ?? 0} pending</span>
      </div>

      <Card>
        <CardContent className="flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <span
              className="inline-flex h-6 items-center rounded-[6px] px-2 text-xs font-semibold text-white"
              style={{ backgroundColor: DEFECT_COLORS[current.type] }}
            >
              {titleCase(current.type)}
            </span>
            <Badge variant={severityVariant(current.severity)}>{current.severity}</Badge>
          </div>

          <img
            src={current.crop.test}
            alt="Defect crop"
            className="aspect-video w-full rounded-[8px] border border-border object-cover"
          />

          <p className="text-sm text-text">{DEFECT_EXPLANATIONS[current.type]}</p>

          <dl className="grid grid-cols-3 gap-2 text-xs">
            <div>
              <dt className="text-muted">Product</dt>
              <dd>{current.product}</dd>
            </div>
            <div>
              <dt className="text-muted">Age</dt>
              <dd className="font-mono">{formatDate(current.created_at)}</dd>
            </div>
            <div>
              <dt className="text-muted">Confidence</dt>
              <dd className="font-mono">{(current.confidence * 100).toFixed(0)}%</dd>
            </div>
          </dl>

          <div className="flex gap-3">
            <Button size="lg" className="flex-1" onClick={() => resolve('confirmed')}>
              <CheckCircle2 className="h-5 w-5" /> Confirm <kbd className="font-mono text-xs opacity-70">C</kbd>
            </Button>
            <Button size="lg" variant="secondary" className="flex-1" onClick={() => resolve('false_alarm')}>
              <XCircle className="h-5 w-5" /> False alarm <kbd className="font-mono text-xs opacity-70">F</kbd>
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
