import { USE_MOCK, apiFetch, loadMock } from './client'
import type { DashboardStats } from './types'

export async function getDashboardStats(): Promise<DashboardStats> {
  if (USE_MOCK) {
    return loadMock<DashboardStats>('dashboard.json')
  }
  return apiFetch<DashboardStats>('/api/dashboard')
}
