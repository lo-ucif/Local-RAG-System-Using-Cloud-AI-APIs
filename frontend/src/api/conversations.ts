import { apiClient } from './client'
import type {
  ConversationDeleteResponse,
  ConversationDetailResponse,
  ConversationListResponse,
  ConversationSummary,
} from '../types/api'

export const conversationsApi = {
  async create(sessionId?: string): Promise<ConversationSummary> {
    const body = sessionId ? { session_id: sessionId } : {}
    const { data } = await apiClient.post<ConversationSummary>('/api/v1/conversations', body)
    return data
  },

  async list(): Promise<ConversationListResponse> {
    const { data } = await apiClient.get<ConversationListResponse>('/api/v1/conversations')
    return data
  },

  async getById(sessionId: string): Promise<ConversationDetailResponse> {
    const { data } = await apiClient.get<ConversationDetailResponse>(
      `/api/v1/conversations/${encodeURIComponent(sessionId)}`,
    )
    return data
  },

  async remove(sessionId: string): Promise<ConversationDeleteResponse> {
    const { data } = await apiClient.delete<ConversationDeleteResponse>(
      `/api/v1/conversations/${encodeURIComponent(sessionId)}`,
    )
    return data
  },
}
