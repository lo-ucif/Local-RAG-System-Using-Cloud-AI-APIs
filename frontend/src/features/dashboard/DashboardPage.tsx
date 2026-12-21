import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import {
  AlertCircle,
  ArrowRight,
  Database,
  FileText,
  MessageSquare,
  Upload,
} from 'lucide-react'
import { extractApiError } from '../../api/client'
import { conversationsApi } from '../../api/conversations'
import { documentsApi } from '../../api/documents'
import { Button } from '../../components/ui/Button'
import { Card } from '../../components/ui/Card'
import { EmptyState } from '../../components/ui/EmptyState'
import { Skeleton } from '../../components/ui/Skeleton'
import { useAuth } from '../../hooks/useAuth'

function formatBytes(bytes: number | null): string {
  if (bytes === null) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatDate(iso: string | null): string {
  if (!iso) return '—'
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? '—' : date.toLocaleString()
}

export function DashboardPage() {
  const { user } = useAuth()

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: documentsApi.list,
  })

  const convsQuery = useQuery({
    queryKey: ['conversations'],
    queryFn: conversationsApi.list,
  })

  const documents = docsQuery.data?.documents ?? []
  const conversations = convsQuery.data?.conversations ?? []
  const totalChunks = documents.reduce((sum, doc) => sum + doc.chunk_count, 0)
  const totalMessages = conversations.reduce((sum, conv) => sum + conv.message_count, 0)

  const recentDocs = [...documents]
    .sort((a, b) => (b.uploaded_at ?? '').localeCompare(a.uploaded_at ?? ''))
    .slice(0, 5)

  const recentConvs = [...conversations]
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
    .slice(0, 5)

  const stats = [
    { label: 'Indexed Documents', value: docsQuery.data?.total ?? 0, loading: docsQuery.isLoading, icon: FileText, iconColor: 'text-violet-500' },
    { label: 'Stored Chunks', value: totalChunks, loading: docsQuery.isLoading, icon: Database, iconColor: 'text-sky-500' },
    { label: 'Conversations', value: convsQuery.data?.total ?? 0, loading: convsQuery.isLoading, icon: MessageSquare, iconColor: 'text-rose-500' },
    { label: 'Total Messages', value: totalMessages, loading: convsQuery.isLoading, icon: MessageSquare, iconColor: 'text-amber-500' },
  ]

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 px-4 py-8 sm:px-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#111113] dark:text-white">
            Overview
          </h1>
          <p className="mt-1 text-sm text-[#6f6f7c] dark:text-[#9a9aaa]">
            Signed in as <span className="font-medium text-[#111113] dark:text-white">{user?.email}</span>
          </p>
        </div>
        <div className="flex gap-2">
          <Link to="/documents">
            <Button variant="secondary" className="rounded-full">
              <Upload className="h-3.5 w-3.5" />
              Upload
            </Button>
          </Link>
          <Link to="/chat">
            <Button className="rounded-full">
              <MessageSquare className="h-3.5 w-3.5" />
              New chat
            </Button>
          </Link>
        </div>
      </div>

      {(docsQuery.isError || convsQuery.isError) && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{extractApiError(docsQuery.error ?? convsQuery.error).message}</span>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map(({ label, value, loading, icon: Icon, iconColor }) => (
          <Card key={label} className="p-5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium text-[#727280] dark:text-[#9898a8]">{label}</p>
              <Icon className={`h-4 w-4 ${iconColor}`} />
            </div>
            <div className="mt-3">
              {loading ? (
                <Skeleton className="h-8 w-14" />
              ) : (
                <p className="text-2xl font-semibold tracking-tight text-[#111113] dark:text-white">
                  {value}
                </p>
              )}
            </div>
          </Card>
        ))}
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#111113] dark:text-white">
              Recent Documents
            </h2>
            <Link
              to="/documents"
              className="inline-flex items-center gap-1 text-xs font-medium text-[#5b3cf6] hover:text-[#4c2de6]"
            >
              Library
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {docsQuery.isLoading ? (
            <div className="space-y-3">
              <Skeleton className="h-12 w-full rounded-xl" />
              <Skeleton className="h-12 w-full rounded-xl" />
            </div>
          ) : recentDocs.length === 0 ? (
            <EmptyState
              icon={FileText}
              title="No documents yet"
              description="Upload a PDF, DOCX, or TXT file to build your knowledge base."
            />
          ) : (
            <ul className="divide-y divide-[#f2f2f6] dark:divide-[#20202b]">
              {recentDocs.map((doc) => (
                <li key={doc.document_id} className="flex items-center justify-between py-3 text-sm">
                  <div className="min-w-0 pr-3">
                    <p className="truncate font-medium text-[#111113] dark:text-white">
                      {doc.filename}
                    </p>
                    <p className="text-xs text-[#7c7c8c]">
                      {doc.file_type.toUpperCase()} · {formatBytes(doc.file_size_bytes)} ·{' '}
                      {doc.chunk_count} chunk{doc.chunk_count === 1 ? '' : 's'}
                    </p>
                  </div>
                  <span className="shrink-0 text-xs text-[#8e8e9c]">
                    {formatDate(doc.uploaded_at)}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card className="p-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#111113] dark:text-white">
              Recent Conversations
            </h2>
            <Link
              to="/chat"
              className="inline-flex items-center gap-1 text-xs font-medium text-[#5b3cf6] hover:text-[#4c2de6]"
            >
              Open chat
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {convsQuery.isLoading ? (
            <div className="space-y-3">
              <Skeleton className="h-12 w-full rounded-xl" />
              <Skeleton className="h-12 w-full rounded-xl" />
            </div>
          ) : recentConvs.length === 0 ? (
            <EmptyState
              icon={MessageSquare}
              title="No conversations yet"
              description="Start a chat session to ask questions grounded in your documents."
            />
          ) : (
            <ul className="divide-y divide-[#f2f2f6] dark:divide-[#20202b]">
              {recentConvs.map((conv) => (
                <li key={conv.session_id} className="flex items-center justify-between py-3 text-sm">
                  <div className="min-w-0 pr-3">
                    <Link
                      to={`/chat?session=${encodeURIComponent(conv.session_id)}`}
                      className="block truncate font-medium text-[#111113] hover:text-[#5b3cf6] dark:text-white dark:hover:text-[#a898ff]"
                    >
                      Session {conv.session_id.slice(0, 12)}
                    </Link>
                    <p className="text-xs text-[#7c7c8c]">
                      {conv.message_count} message{conv.message_count === 1 ? '' : 's'}
                    </p>
                  </div>
                  <span className="shrink-0 text-xs text-[#8e8e9c]">
                    {formatDate(conv.updated_at)}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  )
}
