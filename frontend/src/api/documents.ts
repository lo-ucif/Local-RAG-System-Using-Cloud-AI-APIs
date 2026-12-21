import { apiClient } from './client'
import type {
  DocumentDeleteResponse,
  DocumentListResponse,
  DocumentUploadResponse,
} from '../types/api'

export const documentsApi = {
  async list(): Promise<DocumentListResponse> {
    const { data } = await apiClient.get<DocumentListResponse>('/api/v1/documents')
    return data
  },

  async upload(
    file: File,
    onProgress?: (percent: number) => void,
  ): Promise<DocumentUploadResponse> {
    const formData = new FormData()
    formData.append('file', file)

    const { data } = await apiClient.post<DocumentUploadResponse>(
      '/api/v1/documents/upload',
      formData,
      {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        onUploadProgress: (event) => {
          if (onProgress && event.total && event.total > 0) {
            onProgress(Math.round((event.loaded * 100) / event.total))
          }
        },
      },
    )
    return data
  },

  async remove(documentId: string): Promise<DocumentDeleteResponse> {
    const { data } = await apiClient.delete<DocumentDeleteResponse>(
      `/api/v1/documents/${encodeURIComponent(documentId)}`,
    )
    return data
  },
}
