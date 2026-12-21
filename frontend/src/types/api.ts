/** Exact TypeScript mirrors of the FastAPI Pydantic schemas. */

export type UserRole = 'user' | 'admin'

export interface User {
  id: string
  email: string
  role: UserRole
  is_active: boolean
  created_at: string
}

export interface RegisterRequest {
  email: string
  password: string
}

export interface LoginRequest {
  email: string
  password: string
}

export interface TokenResponse {
  access_token: string
  token_type: string
  expires_in: number
}

export interface SourceCitation {
  filename: string | null
  source: string | null
  file_path: string | null
  file_type: string | null
  page: number | null
  chunk_index: number | null
  metadata: Record<string, unknown>
}

export interface ChatRequest {
  session_id?: string | null
  question: string
  top_k?: number | null
}

export interface ChatResponse {
  session_id: string
  question: string
  standalone_question: string
  answer: string
  sources: SourceCitation[]
}

export interface DocumentRecord {
  document_id: string
  filename: string
  file_type: string
  file_size_bytes: number | null
  chunk_count: number
  uploaded_at: string | null
  chunks_added: number | null
  chunks_skipped: number | null
}

export interface DocumentUploadResponse {
  document: DocumentRecord
  message: string
}

export interface DocumentListResponse {
  documents: DocumentRecord[]
  total: number
}

export interface DocumentDeleteResponse {
  document_id: string
  deleted_chunks: number
  message: string
}

export type MessageRole = 'user' | 'ai'

export interface ConversationMessage {
  role: MessageRole
  content: string
  timestamp: string
  metadata: Record<string, unknown>
}

export interface ConversationSummary {
  session_id: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface ConversationListResponse {
  conversations: ConversationSummary[]
  total: number
}

export interface ConversationDetailResponse {
  session_id: string
  created_at: string
  updated_at: string
  message_count: number
  messages: ConversationMessage[]
}

export interface ConversationDeleteResponse {
  session_id: string
  message: string
}

export interface HealthResponse {
  status: string
  version: string
  environment: string
}
