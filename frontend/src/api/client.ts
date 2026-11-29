export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true'
export const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

function randomDelay(): number {
  return 400 + Math.random() * 500
}

export function delay<T>(value: T): Promise<T> {
  return new Promise((resolve) => setTimeout(() => resolve(value), randomDelay()))
}

export async function loadMock<T>(file: string): Promise<T> {
  const res = await fetch(`/mock/${file}`)
  if (!res.ok) throw new Error(`mock file not found: ${file}`)
  const data = (await res.json()) as T
  return delay(data)
}

export class ApiError extends Error {
  status?: number
  constructor(message: string, status?: number) {
    super(message)
    this.status = status
  }
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_URL}${path}`, init)
  } catch {
    throw new ApiError('Could not reach the VisionQC engine. Is the backend running?')
  }
  if (!res.ok) {
    let message = `${path} failed with ${res.status}`
    try {
      const body = (await res.json()) as { error?: { message?: string } }
      if (body?.error?.message) message = body.error.message
    } catch {
      // response wasn't JSON; keep the generic message
    }
    throw new ApiError(message, res.status)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}
