import { USE_MOCK, apiFetch, loadMock } from './client'
import type { ReviewItem } from './types'

let mockQueue: ReviewItem[] | null = null

export async function getReviewQueue(): Promise<ReviewItem[]> {
  if (USE_MOCK) {
    if (!mockQueue) {
      mockQueue = await loadMock<ReviewItem[]>('review_queue.json')
    }
    return mockQueue.filter((item) => item.review === 'pending')
  }
  return apiFetch<ReviewItem[]>('/api/review/queue')
}

export async function resolveReviewItem(
  item: ReviewItem,
  review: 'confirmed' | 'false_alarm',
): Promise<void> {
  if (USE_MOCK) {
    if (mockQueue) {
      const target = mockQueue.find(
        (i) => i.inspection_id === item.inspection_id && i.defect_id === item.defect_id,
      )
      if (target) target.review = review
    }
    return
  }
  await apiFetch(`/api/inspections/${item.inspection_id}/defects/${item.defect_id}/review`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ verdict: review }),
  })
}
