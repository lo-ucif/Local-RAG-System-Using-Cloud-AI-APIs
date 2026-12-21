import axios, { AxiosError } from 'axios'

const TOKEN_STORAGE_KEY = 'rag_access_token'
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() || 'http://127.0.0.1:8000'

export interface ApiErrorShape {
  status: number | null
  code: string
  message: string
}

type UnauthorizedHandler = () => void
let onUnauthorized: UnauthorizedHandler | null = null

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  onUnauthorized = handler
}

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY)
  } catch {
    return null
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      localStorage.setItem(TOKEN_STORAGE_KEY, token)
    } else {
      localStorage.removeItem(TOKEN_STORAGE_KEY)
    }
  } catch {
    // Ignore storage quota/access errors gracefully.
  }
}

export function extractApiError(error: unknown): ApiErrorShape {
  if (!axios.isAxiosError(error)) {
    return {
      status: null,
      code: 'UnknownError',
      message: error instanceof Error ? error.message : 'An unexpected error occurred.',
    }
  }

  const axiosErr = error as AxiosError<{
    error?: string
    detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>
  }>

  if (!axiosErr.response) {
    return {
      status: null,
      code: 'NetworkError',
      message: 'Unable to reach the backend server. Please check that the API is running.',
    }
  }

  const { status, data } = axiosErr.response
  if (typeof data?.detail === 'string') {
    return {
      status,
      code: data.error || `HTTP_${status}`,
      message: data.detail,
    }
  }

  if (Array.isArray(data?.detail) && data.detail.length > 0) {
    const messages = data.detail
      .map((item) => {
        const field = item.loc?.slice(1).join('.')
        return field ? `${field}: ${item.msg ?? 'Invalid value'}` : (item.msg ?? 'Invalid value')
      })
      .join('; ')
    return {
      status,
      code: 'ValidationError',
      message: messages,
    }
  }

  if (status === 401) {
    return { status, code: 'Unauthorized', message: 'Your session has expired. Please sign in again.' }
  }
  if (status === 403) {
    return { status, code: 'Forbidden', message: 'You do not have permission to perform this action.' }
  }
  if (status === 413) {
    return { status, code: 'PayloadTooLarge', message: 'The uploaded file exceeds the maximum allowed size.' }
  }

  return {
    status,
    code: data?.error || `HTTP_${status}`,
    message: axiosErr.message || `Request failed with status ${status}.`,
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60_000,
  headers: {
    'Content-Type': 'application/json',
  },
})

apiClient.interceptors.request.use((config) => {
  const token = getStoredToken()
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => {
    if (axios.isAxiosError(error) && error.response?.status === 401) {
      const requestUrl = error.config?.url ?? ''
      const isAuthEndpoint =
        requestUrl.includes('/api/v1/auth/login') || requestUrl.includes('/api/v1/auth/register')
      if (!isAuthEndpoint && onUnauthorized) {
        onUnauthorized()
      }
    }
    return Promise.reject(error)
  },
)
