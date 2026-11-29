import { useMutation, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, X, XCircle } from 'lucide-react'
import { setDefectReview } from '@/api/inspections'
import type { Defect } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DEFECT_COLORS, DEFECT_EXPLANATIONS } from '@/constants/colors'
import { titleCase } from '@/lib/utils'

export function DefectDetailDrawer({
  defect,
  inspectionId,
  crop,
  onClose,
  onReview,
}: {
  defect: Defect
  inspectionId: string
  crop: { reference: string; test: string } | undefined
  onClose: () => void
  onReview: (review: 'confirmed' | 'false_alarm') => void
}) {
  const queryClient = useQueryClient()
  const mutation = useMutation({
    mutationFn: (review: 'confirmed' | 'false_alarm') => setDefectReview(inspectionId, defect.id, review),
    onSuccess: (_data, review) => {
      onReview(review)
      queryClient.invalidateQueries({ queryKey: ['review-queue'] })
    },
  })

  return (
    <div
      role="dialog"
      aria-label={`Defect ${defect.id} detail`}
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-sm flex-col gap-4 border-l border-border bg-surface p-5 shadow-xl"
    >
      <div className="flex items-start justify-between">
        <div>
          <span
            className="mb-1 inline-flex h-6 items-center rounded-[6px] px-2 text-xs font-semibold text-white"
            style={{ backgroundColor: DEFECT_COLORS[defect.type] }}
          >
            #{defect.id} {titleCase(defect.type)}
          </span>
          <p className="text-xs text-muted">Severity: {defect.severity}</p>
        </div>
        <button type="button" onClick={onClose} aria-label="Close detail" className="text-muted hover:text-text">
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div>
          <p className="mb-1 text-xs text-muted">Reference</p>
          <img src={crop?.reference} alt="Reference crop" className="aspect-square w-full rounded-[8px] border border-border object-cover" />
        </div>
        <div>
          <p className="mb-1 text-xs text-muted">Test</p>
          <img src={crop?.test} alt="Test crop" className="aspect-square w-full rounded-[8px] border border-border object-cover" />
        </div>
      </div>

      <p className="text-sm text-text">{DEFECT_EXPLANATIONS[defect.type]}</p>

      <div className="rounded-[8px] border border-border bg-bg p-3 text-xs text-muted">
        <p>
          Classifier reason: pixel-level difference against the golden reference exceeded the configured area and
          edge-tolerance thresholds for this defect type, with {(defect.confidence * 100).toFixed(0)}% confidence.
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-2 text-xs">
        <div>
          <dt className="text-muted">Location</dt>
          <dd className="font-mono text-text">
            {defect.center_mm[0].toFixed(2)}, {defect.center_mm[1].toFixed(2)} mm
          </dd>
        </div>
        <div>
          <dt className="text-muted">Area</dt>
          <dd className="font-mono text-text">{defect.area_mm2.toFixed(2)} mm²</dd>
        </div>
      </dl>

      {defect.review !== 'pending' && (
        <Badge variant={defect.review === 'confirmed' ? 'reject' : 'neutral'}>
          {defect.review === 'confirmed' ? 'Confirmed' : 'False alarm'}
        </Badge>
      )}

      <div className="mt-auto flex gap-2">
        <Button className="flex-1" onClick={() => mutation.mutate('confirmed')} disabled={mutation.isPending}>
          <CheckCircle2 className="h-4 w-4" /> Confirm defect
        </Button>
        <Button
          variant="secondary"
          className="flex-1"
          onClick={() => mutation.mutate('false_alarm')}
          disabled={mutation.isPending}
        >
          <XCircle className="h-4 w-4" /> False alarm
        </Button>
      </div>
    </div>
  )
}
