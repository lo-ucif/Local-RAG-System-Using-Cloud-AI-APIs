import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import {
  AlertCircle,
  Bot,
  FileText,
  Loader2,
  MessageSquarePlus,
  Send,
  Trash2,
  User as UserIcon,
} from 'lucide-react'
import { chatApi } from '../../api/chat'
import { extractApiError } from '../../api/client'
import { conversationsApi } from '../../api/conversations'
import { Button } from '../../components/ui/Button'
import { Card } from '../../components/ui/Card'
import { EmptyState } from '../../components/ui/EmptyState'
import { Skeleton } from '../../components/ui/Skeleton'
import { useToast } from '../../hooks/useToast'
import type { SourceCitation } from '../../types/api'

interface DisplayMessage {
  id: string
  role: 'user' | 'ai'
  content: string
  standaloneQuestion?: string
  sources?: SourceCitation[]
  sourceFilenames?: string[]
}

export function ChatPage() {
  const queryClient = useQueryClient()
  const { showToast } = useToast()
  const [searchParams, setSearchParams] = useSearchParams()
  const initialSession = searchParams.get('session')

  const [activeSessionId, setActiveSessionId] = useState<string | null>(initialSession)
  const [messages, setMessages] = useState<DisplayMessage[]>([])
  const [draft, setDraft] = useState('')
  const [chatError, setChatError] = useState<string | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  const convsQuery = useQuery({
    queryKey: ['conversations'],
    queryFn: conversationsApi.list,
  })

  const detailQuery = useQuery({
    queryKey: ['conversation', activeSessionId],
    queryFn: () => conversationsApi.getById(activeSessionId!),
    enabled: Boolean(activeSessionId),
  })

  useEffect(() => {
    if (detailQuery.data) {
      setMessages(
        detailQuery.data.messages.map((msg, idx) => {
          const filenames = Array.isArray(msg.metadata?.source_filenames)
            ? (msg.metadata.source_filenames as string[])
            : undefined
          const standalone =
            typeof msg.metadata?.standalone_question === 'string'
              ? msg.metadata.standalone_question
              : undefined
          return {
            id: `${detailQuery.data.session_id}-${idx}`,
            role: msg.role,
            content: msg.content,
            standaloneQuestion: standalone,
            sourceFilenames: filenames,
          }
        }),
      )
    }
  }, [detailQuery.data])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const sendMutation = useMutation({
    mutationFn: (question: string) =>
      chatApi.sendMessage({
        session_id: activeSessionId,
        question,
      }),
    onMutate: (question) => {
      setChatError(null)
      setMessages((prev) => [
        ...prev,
        { id: `temp-user-${Date.now()}`, role: 'user', content: question },
      ])
    },
    onSuccess: (res) => {
      if (res.session_id !== activeSessionId) {
        setActiveSessionId(res.session_id)
        setSearchParams({ session: res.session_id })
      }
      setMessages((prev) => [
        ...prev,
        {
          id: `ai-${Date.now()}`,
          role: 'ai',
          content: res.answer,
          standaloneQuestion:
            res.standalone_question !== res.question ? res.standalone_question : undefined,
          sources: res.sources,
        },
      ])
      void queryClient.invalidateQueries({ queryKey: ['conversations'] })
      void queryClient.invalidateQueries({ queryKey: ['conversation', res.session_id] })
    },
    onError: (error) => {
      // Remove optimistic user message since the backend did not persist a failed turn.
      setMessages((prev) => prev.filter((msg) => !msg.id.startsWith('temp-user-')))
      const msg = extractApiError(error).message
      setChatError(msg)
      showToast(msg, 'error')
    },
  })

  const deleteConvMutation = useMutation({
    mutationFn: (sessionId: string) => conversationsApi.remove(sessionId),
    onSuccess: (_, deletedId) => {
      if (deletedId === activeSessionId) {
        setActiveSessionId(null)
        setMessages([])
        setSearchParams({})
      }
      void queryClient.invalidateQueries({ queryKey: ['conversations'] })
      showToast('Conversation deleted.', 'success')
    },
    onError: (error) => {
      showToast(extractApiError(error).message, 'error')
    },
  })

  const startNewChat = () => {
    setActiveSessionId(null)
    setMessages([])
    setChatError(null)
    setSearchParams({})
  }

  const selectSession = (sessionId: string) => {
    setChatError(null)
    setActiveSessionId(sessionId)
    setSearchParams({ session: sessionId })
  }

  const handleSend = () => {
    const cleaned = draft.trim()
    if (!cleaned || sendMutation.isPending) return
    setDraft('')
    sendMutation.mutate(cleaned)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      handleSend()
    }
  }

  const conversations = convsQuery.data?.conversations ?? []

  return (
    <div className="grid h-[calc(100vh-7rem)] gap-4 lg:grid-cols-[260px_1fr]">
      {/* Conversations sidebar */}
      <Card className="flex flex-col overflow-hidden">
        <div className="border-b border-slate-200 p-3 dark:border-slate-800">
          <Button className="w-full" size="sm" onClick={startNewChat}>
            <MessageSquarePlus className="h-4 w-4" />
            New conversation
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto p-2">
          {convsQuery.isLoading ? (
            <div className="space-y-2 p-2">
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-full" />
            </div>
          ) : conversations.length === 0 ? (
            <p className="p-3 text-center text-xs text-slate-500 dark:text-slate-400">
              No saved sessions yet.
            </p>
          ) : (
            <ul className="space-y-1">
              {conversations.map((conv) => {
                const isActive = conv.session_id === activeSessionId
                return (
                  <li
                    key={conv.session_id}
                    className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition-colors ${
                      isActive
                        ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300'
                        : 'text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => selectSession(conv.session_id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <p className="truncate font-medium">
                        Session {conv.session_id.slice(0, 10)}
                      </p>
                      <p className="text-[11px] opacity-75">
                        {conv.message_count} message(s)
                      </p>
                    </button>
                    <button
                      type="button"
                      onClick={() => deleteConvMutation.mutate(conv.session_id)}
                      aria-label={`Delete conversation ${conv.session_id}`}
                      className="ml-2 rounded p-1 text-slate-400 opacity-0 hover:bg-red-50 hover:text-red-600 group-hover:opacity-100 dark:hover:bg-red-950/60"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </div>
      </Card>

      {/* Main chat panel */}
      <Card className="flex min-h-0 flex-col overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
          <div>
            <h1 className="text-sm font-semibold text-slate-900 dark:text-white">
              {activeSessionId ? `Session ${activeSessionId.slice(0, 12)}` : 'New RAG Chat'}
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Answers are grounded in your uploaded documents with source citations
            </p>
          </div>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {detailQuery.isLoading && activeSessionId ? (
            <div className="space-y-3">
              <Skeleton className="h-14 w-3/4" />
              <Skeleton className="ml-auto h-12 w-1/2" />
            </div>
          ) : messages.length === 0 ? (
            <EmptyState
              icon={Bot}
              title="Ask a question about your documents"
              description="Upload PDF, DOCX, or TXT files first, then ask questions here. Follow-up questions automatically use conversation history."
            />
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {msg.role === 'ai' && (
                  <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-100 text-indigo-600 dark:bg-indigo-500/20 dark:text-indigo-300">
                    <Bot className="h-4 w-4" />
                  </div>
                )}

                <div
                  className={`max-w-[80%] space-y-2 rounded-xl px-4 py-3 text-sm ${
                    msg.role === 'user'
                      ? 'bg-indigo-600 text-white'
                      : 'border border-slate-200 bg-slate-50 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100'
                  }`}
                >
                  <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>

                  {msg.standaloneQuestion && (
                    <p className="border-t border-slate-200/80 pt-2 text-[11px] text-slate-500 dark:border-slate-700 dark:text-slate-400">
                      Search query: {msg.standaloneQuestion}
                    </p>
                  )}

                  {msg.sources && msg.sources.length > 0 && (
                    <div className="border-t border-slate-200/80 pt-2 dark:border-slate-700">
                      <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                        Sources
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {msg.sources.map((src, i) => (
                          <span
                            key={`${src.filename ?? 'src'}-${src.chunk_index ?? i}-${i}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-700 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-200"
                          >
                            <FileText className="h-3 w-3 text-indigo-500" />
                            {src.filename ?? src.source ?? 'document'}
                            {src.page !== null ? ` · p.${src.page + 1}` : ''}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {!msg.sources && msg.sourceFilenames && msg.sourceFilenames.length > 0 && (
                    <div className="border-t border-slate-200/80 pt-2 dark:border-slate-700">
                      <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                        Sources
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {Array.from(new Set(msg.sourceFilenames)).map((name) => (
                          <span
                            key={name}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-700 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-200"
                          >
                            <FileText className="h-3 w-3 text-indigo-500" />
                            {name}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {msg.role === 'user' && (
                  <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                    <UserIcon className="h-4 w-4" />
                  </div>
                )}
              </div>
            ))
          )}

          {sendMutation.isPending && (
            <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
              Retrieving context and generating answer...
            </div>
          )}

          {chatError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{chatError}</span>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        <div className="border-t border-slate-200 p-4 dark:border-slate-800">
          <div className="flex items-end gap-2">
            <textarea
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your uploaded documents... (Enter to send)"
              aria-label="Chat message"
              className="flex-1 resize-none rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            />
            <Button
              onClick={handleSend}
              disabled={!draft.trim()}
              isLoading={sendMutation.isPending}
              aria-label="Send message"
            >
              <Send className="h-4 w-4" />
              <span className="hidden sm:inline">Send</span>
            </Button>
          </div>
        </div>
      </Card>
    </div>
  )
}
