import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useSearchParams } from 'react-router-dom'
import {
  AlertCircle,
  BookOpen,
  Bot,
  Code2,
  FileSearch,
  FileText,
  GraduationCap,
  History,
  Loader2,
  Paperclip,
  PenLine,
  Plus,
  Search,
  Send,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { chatApi } from '../../api/chat'
import { extractApiError } from '../../api/client'
import { conversationsApi } from '../../api/conversations'
import { documentsApi } from '../../api/documents'
import { Skeleton } from '../../components/ui/Skeleton'
import { useAuth } from '../../hooks/useAuth'
import { useToast } from '../../hooks/useToast'
import type { SourceCitation } from '../../types/api'

interface ExtraMessageMeta {
  standaloneQuestion?: string
  sources?: SourceCitation[]
}

const CAPABILITY_CARDS = [
  {
    id: 'summarize',
    title: 'Summarize',
    subtitle: 'Key takeaways from your uploaded files',
    prompt: 'Summarize the main points from my uploaded documents.',
    icon: PenLine,
    iconClass: 'text-sky-500',
  },
  {
    id: 'technical',
    title: 'Code & Specs',
    subtitle: 'Extract technical details and architecture',
    prompt: 'What technical stack, tools, or skills are mentioned in my documents?',
    icon: Code2,
    iconClass: 'text-rose-500',
  },
  {
    id: 'explain',
    title: 'Education',
    subtitle: 'Clear explanations grounded in your notes',
    prompt: 'Explain the core concepts covered in my documents in simple terms.',
    icon: GraduationCap,
    iconClass: 'text-amber-500',
  },
  {
    id: 'extract',
    title: 'Extract',
    subtitle: 'Pull dates, facts, tables, and structured lists',
    prompt: 'List the most important facts, dates, and structured items in my files.',
    icon: FileText,
    iconClass: 'text-violet-500',
  },
  {
    id: 'research',
    title: 'Research',
    subtitle: 'Cross-check answers with source citations',
    prompt: 'Compare the key topics across all of my uploaded documents.',
    icon: FileSearch,
    iconClass: 'text-pink-500',
  },
]

const SUGGESTION_CHIPS = [
  { text: 'Summarize my latest uploaded document', icon: FileText },
  { text: 'What key topics are covered in my files?', icon: Sparkles },
  { text: 'Extract all dates, numbers, and names', icon: Search },
  { text: 'Explain the main ideas clearly and concisely', icon: PenLine },
]

function getDisplayName(email: string | undefined): string {
  if (!email) return 'there'
  const local = email.split('@')[0] ?? ''
  const firstWord = local.split(/[._-]/)[0] ?? ''
  if (!firstWord) return 'there'
  return firstWord.charAt(0).toUpperCase() + firstWord.slice(1)
}

export function ChatPage() {
  const { user } = useAuth()
  const { showToast } = useToast()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const [searchParams, setSearchParams] = useSearchParams()

  const activeSessionId = searchParams.get('session')
  const searchOpen = searchParams.get('search') === '1'

  const [draft, setDraft] = useState('')
  const [searchTerm, setSearchTerm] = useState('')
  const [chatError, setChatError] = useState<string | null>(null)
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null)
  const [metaByAnswerKey, setMetaByAnswerKey] = useState<Record<string, ExtraMessageMeta>>({})

  const textareaRef = useRef<HTMLTextAreaElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: documentsApi.list,
  })

  const convsQuery = useQuery({
    queryKey: ['conversations'],
    queryFn: conversationsApi.list,
  })

  const detailQuery = useQuery({
    queryKey: ['conversation', activeSessionId],
    queryFn: () => conversationsApi.getById(activeSessionId!),
    enabled: Boolean(activeSessionId),
  })

  const displayedMessages = useMemo(() => {
    const history = detailQuery.data?.messages ?? []
    return history.map((msg, idx) => {
      const cacheKey = `${activeSessionId ?? 'none'}:${idx}`
      const extra = metaByAnswerKey[cacheKey]
      const filenames = Array.isArray(msg.metadata?.source_filenames)
        ? (msg.metadata.source_filenames as string[])
        : undefined
      const standalone =
        extra?.standaloneQuestion ??
        (typeof msg.metadata?.standalone_question === 'string'
          ? msg.metadata.standalone_question
          : undefined)
      return {
        id: cacheKey,
        role: msg.role,
        content: msg.content,
        standaloneQuestion: standalone,
        sources: extra?.sources,
        sourceFilenames: filenames,
      }
    })
  }, [detailQuery.data, activeSessionId, metaByAnswerKey])

  useEffect(() => {
    if (displayedMessages.length > 0 || pendingQuestion) {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [displayedMessages.length, pendingQuestion])

  const uploadMutation = useMutation({
    mutationFn: (file: File) => documentsApi.upload(file),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ['documents'] })
      showToast(res.message, 'success')
    },
    onError: (error) => {
      showToast(extractApiError(error).message, 'error')
    },
  })

  const sendMutation = useMutation({
    mutationFn: (question: string) =>
      chatApi.sendMessage({
        session_id: activeSessionId,
        question,
      }),
    onMutate: (question) => {
      setChatError(null)
      setPendingQuestion(question)
    },
    onSuccess: async (res) => {
      const newParams = new URLSearchParams()
      newParams.set('session', res.session_id)
      setSearchParams(newParams, { replace: !activeSessionId })

      const updated = await conversationsApi.getById(res.session_id)
      queryClient.setQueryData(['conversation', res.session_id], updated)
      const aiIdx = Math.max(0, updated.messages.length - 1)
      setMetaByAnswerKey((prev) => ({
        ...prev,
        [`${res.session_id}:${aiIdx}`]: {
          standaloneQuestion:
            res.standalone_question !== res.question ? res.standalone_question : undefined,
          sources: res.sources,
        },
      }))
      setPendingQuestion(null)
      void queryClient.invalidateQueries({ queryKey: ['conversations'] })
    },
    onError: (error) => {
      setPendingQuestion(null)
      const msg = extractApiError(error).message
      setChatError(msg)
      showToast(msg, 'error')
    },
  })

  const deleteConvMutation = useMutation({
    mutationFn: (sessionId: string) => conversationsApi.remove(sessionId),
    onSuccess: (_, deletedId) => {
      if (deletedId === activeSessionId) {
        setSearchParams({})
      }
      void queryClient.invalidateQueries({ queryKey: ['conversations'] })
      showToast('Conversation deleted.', 'success')
    },
    onError: (error) => {
      showToast(extractApiError(error).message, 'error')
    },
  })

  const closeSearchDrawer = () => {
    const next = new URLSearchParams(searchParams)
    next.delete('search')
    setSearchParams(next, { replace: true })
  }

  const openSearchDrawer = () => {
    const next = new URLSearchParams(searchParams)
    next.set('search', '1')
    setSearchParams(next, { replace: true })
  }

  const selectSession = (sessionId: string) => {
    setChatError(null)
    setSearchParams({ session: sessionId })
  }

  const handleSend = (overrideText?: string) => {
    const text = (overrideText ?? draft).trim()
    if (!text || sendMutation.isPending) return
    setDraft('')
    sendMutation.mutate(text)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      handleSend()
    }
  }

  const handleStarterClick = (prompt: string) => {
    setDraft(prompt)
    textareaRef.current?.focus()
  }

  const filteredConversations = useMemo(() => {
    const all = convsQuery.data?.conversations ?? []
    const q = searchTerm.trim().toLowerCase()
    if (!q) return all
    return all.filter((c) => c.session_id.toLowerCase().includes(q))
  }, [convsQuery.data, searchTerm])

  const hasConversation = displayedMessages.length > 0 || Boolean(pendingQuestion)
  const docCount = docsQuery.data?.total ?? 0
  const displayName = getDisplayName(user?.email)

  const composer = (
    <div className="w-full max-w-[680px] rounded-2xl border border-[#e7e7ee] bg-white p-3 shadow-[0_2px_12px_rgba(17,17,19,0.04)] transition-shadow focus-within:border-[#d4cffc] focus-within:shadow-[0_4px_20px_rgba(91,60,246,0.08)] dark:border-[#262633] dark:bg-[#15151d]">
      <textarea
        ref={textareaRef}
        rows={hasConversation ? 2 : 3}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="How can I help you today?"
        aria-label="Message input"
        className="w-full resize-none bg-transparent px-2 pt-1 text-[14.5px] leading-relaxed text-[#111113] placeholder:text-[#9c9ca8] focus:outline-none dark:text-[#f4f4f7] dark:placeholder:text-[#6c6c7c]"
      />

      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.docx,.txt"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) uploadMutation.mutate(file)
          e.target.value = ''
        }}
      />

      <div className="mt-2 flex items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploadMutation.isPending}
            title="Upload PDF, DOCX, or TXT"
            aria-label="Upload document"
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border border-[#e7e7ee] bg-[#fafafc] text-[#555562] transition-colors hover:bg-[#f0f0f5] hover:text-[#111113] disabled:opacity-50 dark:border-[#2c2c3a] dark:bg-[#1c1c26] dark:text-[#a8a8b8] dark:hover:bg-[#252532]"
          >
            {uploadMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Plus className="h-4 w-4" />
            )}
          </button>

          <button
            type="button"
            onClick={() => navigate('/documents')}
            title="Open document library"
            aria-label="Open document library"
            className="flex h-8 cursor-pointer items-center gap-1.5 rounded-full border border-[#e7e7ee] bg-[#fafafc] px-2.5 text-xs font-medium text-[#555562] transition-colors hover:bg-[#f0f0f5] hover:text-[#111113] dark:border-[#2c2c3a] dark:bg-[#1c1c26] dark:text-[#a8a8b8] dark:hover:bg-[#252532]"
          >
            <Paperclip className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">{docCount} file{docCount === 1 ? '' : 's'}</span>
          </button>

          <button
            type="button"
            onClick={openSearchDrawer}
            title="Browse chat history"
            aria-label="Browse chat history"
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border border-[#e7e7ee] bg-[#fafafc] text-[#555562] transition-colors hover:bg-[#f0f0f5] hover:text-[#111113] dark:border-[#2c2c3a] dark:bg-[#1c1c26] dark:text-[#a8a8b8] dark:hover:bg-[#252532]"
          >
            <History className="h-3.5 w-3.5" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => handleSend()}
          disabled={!draft.trim() || sendMutation.isPending}
          aria-label="Send message"
          className="inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-xl bg-[#5b3cf6] px-4 text-xs font-semibold text-white shadow-xs transition-colors hover:bg-[#4c2de6] disabled:cursor-not-allowed disabled:opacity-50"
        >
          {sendMutation.isPending ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Send className="h-3.5 w-3.5" />
          )}
          <span>Ask</span>
        </button>
      </div>
    </div>
  )

  return (
    <div className="relative flex flex-1 flex-col">
      {/* Main Area */}
      {!hasConversation && !detailQuery.isLoading ? (
        <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col items-center justify-center px-4 py-10 sm:px-6">
          {/* Hero greeting matching reference */}
          <div className="text-center">
            <h1 className="text-3xl font-semibold tracking-tight text-[#111113] sm:text-[42px] dark:text-white">
              Good to see you,{' '}
              <span className="text-[#8e8e9c] dark:text-[#88889a]">{displayName}</span>
            </h1>
            <p className="mx-auto mt-2.5 max-w-md text-[14px] leading-relaxed text-[#6f6f7c] dark:text-[#9a9aaa]">
              Your personal AI assistant grounded in your private documents and knowledge base.
            </p>
          </div>

          {/* Capability cards (horizontal row on desktop, pills on mobile) */}
          <div className="mt-8 flex w-full flex-wrap justify-center gap-2 sm:hidden">
            {CAPABILITY_CARDS.map(({ id, title, prompt, icon: Icon, iconClass }) => (
              <button
                key={id}
                type="button"
                onClick={() => handleStarterClick(prompt)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-[#ececf1] bg-white px-3 py-2 text-xs font-medium text-[#1f1f24] shadow-[0_1px_2px_rgba(17,17,19,0.03)] dark:border-[#262633] dark:bg-[#15151d] dark:text-[#e8e8ee]"
              >
                <Icon className={`h-3.5 w-3.5 ${iconClass}`} />
                {title}
              </button>
            ))}
          </div>

          <div className="mt-9 hidden w-full grid-cols-5 gap-3 sm:grid">
            {CAPABILITY_CARDS.map(({ id, title, subtitle, prompt, icon: Icon, iconClass }) => (
              <button
                key={id}
                type="button"
                onClick={() => handleStarterClick(prompt)}
                className="flex cursor-pointer flex-col items-start rounded-2xl border border-[#ececf1] bg-white p-4 text-left shadow-[0_1px_2px_rgba(17,17,19,0.025)] transition-all hover:border-[#d6d6e0] hover:shadow-[0_4px_12px_rgba(17,17,19,0.04)] dark:border-[#242430] dark:bg-[#15151d] dark:hover:border-[#363648]"
              >
                <Icon className={`mb-3 h-4 w-4 ${iconClass}`} />
                <span className="text-[13px] font-semibold text-[#111113] dark:text-white">
                  {title}
                </span>
                <span className="mt-1 text-[11.5px] leading-snug text-[#727280] dark:text-[#9898a8]">
                  {subtitle}
                </span>
              </button>
            ))}
          </div>

          {/* Centered Floating Composer */}
          <div className="mt-10 flex w-full justify-center">{composer}</div>

          {chatError && (
            <div
              role="alert"
              className="mt-3 flex w-full max-w-[680px] items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{chatError}</span>
            </div>
          )}

          {/* Suggestion chips grid matching reference */}
          <div className="mt-4 grid w-full max-w-[680px] grid-cols-1 gap-2 sm:grid-cols-2">
            {SUGGESTION_CHIPS.map(({ text, icon: Icon }) => (
              <button
                key={text}
                type="button"
                onClick={() => handleStarterClick(text)}
                className="flex cursor-pointer items-center gap-2 rounded-xl border border-[#ececf1] bg-white px-3.5 py-2.5 text-left text-xs text-[#555562] transition-colors hover:border-[#d5d5e0] hover:text-[#111113] dark:border-[#242430] dark:bg-[#15151d] dark:text-[#a6a6b6] dark:hover:border-[#363648] dark:hover:text-white"
              >
                <Icon className="h-3.5 w-3.5 shrink-0 text-[#8e8e9c]" />
                <span className="truncate">{text}</span>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 pt-6 pb-4 sm:px-6">
          <div className="flex-1 space-y-5 pb-6">
            {detailQuery.isLoading && displayedMessages.length === 0 ? (
              <div className="space-y-4 py-8">
                <Skeleton className="ml-auto h-12 w-1/2 rounded-2xl" />
                <Skeleton className="h-24 w-3/4 rounded-2xl" />
              </div>
            ) : (
              displayedMessages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                >
                  {msg.role === 'ai' && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[#ececf1] bg-white text-[#5b3cf6] dark:border-[#2a2a36] dark:bg-[#181822]">
                      <Bot className="h-3.5 w-3.5" />
                    </div>
                  )}

                  <div
                    className={`max-w-[85%] space-y-2.5 rounded-2xl px-4 py-3 text-[14px] leading-relaxed ${
                      msg.role === 'user'
                        ? 'bg-[#5b3cf6] text-white'
                        : 'border border-[#ececf1] bg-white text-[#18181d] shadow-[0_1px_2px_rgba(17,17,19,0.03)] dark:border-[#242430] dark:bg-[#15151d] dark:text-[#ececf2]'
                    }`}
                  >
                    <p className="whitespace-pre-wrap">{msg.content}</p>

                    {msg.standaloneQuestion && (
                      <p className="border-t border-[#f0f0f4] pt-2 text-[11px] text-[#7c7c8c] dark:border-[#262633] dark:text-[#9898a8]">
                        Refined query: {msg.standaloneQuestion}
                      </p>
                    )}

                    {msg.sources && msg.sources.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 border-t border-[#f0f0f4] pt-2 dark:border-[#262633]">
                        {msg.sources.map((src, i) => (
                          <span
                            key={`${src.filename ?? 'src'}-${src.chunk_index ?? i}-${i}`}
                            className="inline-flex items-center gap-1 rounded-full border border-[#e7e7ee] bg-[#fafafc] px-2.5 py-0.5 text-[11px] font-medium text-[#4a4a57] dark:border-[#2c2c3a] dark:bg-[#1d1d27] dark:text-[#c8c8d8]"
                          >
                            <BookOpen className="h-3 w-3 text-[#5b3cf6]" />
                            {src.filename ?? src.source ?? 'document'}
                            {src.page !== null ? ` · p.${src.page + 1}` : ''}
                          </span>
                        ))}
                      </div>
                    )}

                    {!msg.sources && msg.sourceFilenames && msg.sourceFilenames.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 border-t border-[#f0f0f4] pt-2 dark:border-[#262633]">
                        {Array.from(new Set(msg.sourceFilenames)).map((name) => (
                          <span
                            key={name}
                            className="inline-flex items-center gap-1 rounded-full border border-[#e7e7ee] bg-[#fafafc] px-2.5 py-0.5 text-[11px] font-medium text-[#4a4a57] dark:border-[#2c2c3a] dark:bg-[#1d1d27] dark:text-[#c8c8d8]"
                          >
                            <BookOpen className="h-3 w-3 text-[#5b3cf6]" />
                            {name}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}

            {pendingQuestion && (
              <>
                <div className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl bg-[#5b3cf6] px-4 py-3 text-[14px] text-white">
                    {pendingQuestion}
                  </div>
                </div>
                <div className="flex items-center gap-2 text-xs text-[#6f6f7c] dark:text-[#9898a8]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#5b3cf6]" />
                  Retrieving context and generating answer...
                </div>
              </>
            )}

            {chatError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{chatError}</span>
              </div>
            )}

            <div ref={bottomRef} />
          </div>

          <div className="sticky bottom-0 flex justify-center bg-gradient-to-t from-[#fbfbfc] via-[#fbfbfc] pt-2 pb-2 dark:from-[#0d0d12] dark:via-[#0d0d12]">
            {composer}
          </div>
        </div>
      )}

      {/* Search / Saved Chats Slide-Over Drawer */}
      {searchOpen && (
        <div className="fixed inset-0 z-40 flex justify-end">
          <div
            className="absolute inset-0 bg-[#111113]/25 backdrop-blur-[1px]"
            onClick={closeSearchDrawer}
            aria-hidden="true"
          />
          <aside
            aria-label="Saved conversations"
            className="relative z-10 flex h-full w-full max-w-sm flex-col border-l border-[#ececf1] bg-white shadow-xl dark:border-[#242430] dark:bg-[#13131a]"
          >
            <div className="flex items-center justify-between border-b border-[#ececf1] px-4 py-3.5 dark:border-[#242430]">
              <h2 className="text-sm font-semibold text-[#111113] dark:text-white">
                Search chats
              </h2>
              <button
                type="button"
                onClick={closeSearchDrawer}
                aria-label="Close chats panel"
                className="rounded-full p-1 text-[#6b6b78] hover:bg-[#f2f2f6] dark:hover:bg-[#22222e]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="border-b border-[#ececf1] p-3 dark:border-[#242430]">
              <div className="relative">
                <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[#8e8e9c]" />
                <input
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Filter by session ID..."
                  className="w-full rounded-xl border border-[#e5e5eb] bg-[#fafafc] py-2 pr-3 pl-9 text-xs text-[#111113] placeholder:text-[#9a9aa6] focus:border-[#5b3cf6] focus:outline-none dark:border-[#2a2a36] dark:bg-[#1b1b24] dark:text-white"
                />
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-3">
              {convsQuery.isLoading ? (
                <div className="space-y-2">
                  <Skeleton className="h-12 w-full rounded-xl" />
                  <Skeleton className="h-12 w-full rounded-xl" />
                </div>
              ) : filteredConversations.length === 0 ? (
                <p className="py-8 text-center text-xs text-[#7c7c8c]">
                  No conversations found.
                </p>
              ) : (
                <ul className="space-y-1.5">
                  {filteredConversations.map((conv) => {
                    const isActive = conv.session_id === activeSessionId
                    return (
                      <li
                        key={conv.session_id}
                        className={`group flex items-center justify-between rounded-xl px-3 py-2.5 text-xs transition-colors ${
                          isActive
                            ? 'bg-[#f2efff] text-[#4c2de6] dark:bg-[#5b3cf6]/20 dark:text-[#c7bcff]'
                            : 'text-[#3c3c46] hover:bg-[#f6f6f9] dark:text-[#d0d0dc] dark:hover:bg-[#1d1d28]'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => selectSession(conv.session_id)}
                          className="min-w-0 flex-1 cursor-pointer text-left"
                        >
                          <p className="truncate font-medium">
                            Session {conv.session_id.slice(0, 14)}
                          </p>
                          <p className="text-[11px] opacity-70">
                            {conv.message_count} message{conv.message_count === 1 ? '' : 's'}
                          </p>
                        </button>
                        <button
                          type="button"
                          onClick={() => deleteConvMutation.mutate(conv.session_id)}
                          aria-label={`Delete conversation ${conv.session_id}`}
                          className="ml-2 cursor-pointer rounded-lg p-1 text-[#9a9aa6] opacity-0 hover:bg-red-50 hover:text-red-600 group-hover:opacity-100 dark:hover:bg-red-950/60"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </li>
                    )
                  })}
                </ul>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  )
}
