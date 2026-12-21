import { apiClient } from './client'
import type { LoginRequest, RegisterRequest, TokenResponse, User } from '../types/api'

/**
 * Auth API matching FastAPI Phase 11 endpoints:
 * - POST /api/v1/auth/register (JSON)
 * - POST /api/v1/auth/login (JSON — NOT OAuth2PasswordRequestForm)
 * - GET  /api/v1/auth/me (Bearer JWT)
 */
export const authApi = {
  async register(payload: RegisterRequest): Promise<User> {
    const { data } = await apiClient.post<User>('/api/v1/auth/register', payload)
    return data
  },

  async login(payload: LoginRequest): Promise<TokenResponse> {
    const { data } = await apiClient.post<TokenResponse>('/api/v1/auth/login', payload)
    return data
  },

  async getMe(): Promise<User> {
    const { data } = await apiClient.get<User>('/api/v1/auth/me')
    return data
  },
}
