import { apiClient } from './client'
import type { ChatRequest, ChatResponse } from '../types/api'

export const chatApi = {
  async sendMessage(payload: ChatRequest): Promise<ChatResponse> {
    const { data } = await apiClient.post<ChatResponse>('/api/v1/chat/', payload)
    return data
  },
}
