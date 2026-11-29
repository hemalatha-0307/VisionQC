import { API_URL, USE_MOCK } from './client'
import type { HealthStatus } from './types'

export async function getHealth(): Promise<HealthStatus> {
  if (USE_MOCK) {
    return { status: 'ok' }
  }
  try {
    const res = await fetch(`${API_URL}/api/health`)
    if (!res.ok) return { status: 'offline' }
    return res.json() as Promise<HealthStatus>
  } catch {
    return { status: 'offline' }
  }
}
