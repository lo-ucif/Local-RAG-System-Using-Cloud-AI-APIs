import { useRef, useState, type DragEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, FileText, Trash2, UploadCloud } from 'lucide-react'
import { extractApiError } from '../../api/client'
import { documentsApi } from '../../api/documents'
import { Button } from '../../components/ui/Button'
import { Card } from '../../components/ui/Card'
import { EmptyState } from '../../components/ui/EmptyState'
import { Skeleton } from '../../components/ui/Skeleton'
import { useToast } from '../../hooks/useToast'

const ALLOWED_EXTENSIONS = ['.pdf', '.docx', '.txt']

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

export function DocumentsPage() {
  const queryClient = useQueryClient()
  const { showToast } = useToast()
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: documentsApi.list,
  })

  const uploadMutation = useMutation({
    mutationFn: (file: File) => documentsApi.upload(file, (pct) => setUploadProgress(pct)),
    onSuccess: (res) => {
      setUploadProgress(null)
      setUploadError(null)
      void queryClient.invalidateQueries({ queryKey: ['documents'] })
      showToast(res.message, 'success')
    },
    onError: (error) => {
      setUploadProgress(null)
      const msg = extractApiError(error).message
      setUploadError(msg)
      showToast(msg, 'error')
    },
  })

  const deleteMutation = useMutation({
    mutationFn: (documentId: string) => documentsApi.remove(documentId),
    onMutate: (documentId) => setDeletingId(documentId),
    onSettled: () => setDeletingId(null),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ['documents'] })
      showToast(res.message, 'success')
    },
    onError: (error) => {
      showToast(extractApiError(error).message, 'error')
    },
  })

  const handleFile = (file: File | undefined) => {
    if (!file) return
    setUploadError(null)
    const lower = file.name.toLowerCase()
    const isAllowed = ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext))
    if (!isAllowed) {
      setUploadError(`Unsupported file type. Allowed formats: ${ALLOWED_EXTENSIONS.join(', ')}`)
      return
    }
    if (file.size === 0) {
      setUploadError('The selected file is empty.')
      return
    }
    setUploadProgress(0)
    uploadMutation.mutate(file)
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    handleFile(event.dataTransfer.files?.[0])
  }

  const documents = docsQuery.data?.documents ?? []

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 px-4 py-8 sm:px-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#111113] dark:text-white">
          Library
        </h1>
        <p className="mt-1 text-sm text-[#6f6f7c] dark:text-[#9a9aaa]">
          Upload PDF, DOCX, or TXT files to index them in your private ChromaDB collection
        </p>
      </div>

      <Card className="p-6">
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
          className={`flex flex-col items-center justify-center rounded-2xl border border-dashed px-6 py-10 text-center transition-colors ${
            isDragging
              ? 'border-[#5b3cf6] bg-[#f2efff] dark:bg-[#5b3cf6]/10'
              : 'border-[#dedee6] bg-[#fafafc] dark:border-[#2a2a36] dark:bg-[#111118]'
          }`}
        >
          <div className="mb-3 rounded-xl border border-[#ececf1] bg-white p-3 text-[#5b3cf6] shadow-xs dark:border-[#2c2c3a] dark:bg-[#1a1a24]">
            <UploadCloud className="h-5 w-5" />
          </div>
          <p className="text-sm font-medium text-[#111113] dark:text-white">
            Drag and drop a file here, or browse your computer
          </p>
          <p className="mt-1 text-xs text-[#727280] dark:text-[#9898a8]">
            Supported formats: PDF, DOCX, TXT
          </p>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={(e) => {
              handleFile(e.target.files?.[0])
              e.target.value = ''
            }}
          />

          <Button
            type="button"
            className="mt-4 rounded-full px-5"
            isLoading={uploadMutation.isPending}
            onClick={() => fileInputRef.current?.click()}
          >
            Select file
          </Button>

          {uploadProgress !== null && (
            <div className="mt-5 w-full max-w-sm space-y-1.5">
              <div className="flex justify-between text-xs text-[#555562] dark:text-[#a8a8b8]">
                <span>{uploadProgress < 100 ? 'Uploading...' : 'Indexing chunks...'}</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#ececf1] dark:bg-[#242430]">
                <div
                  className="h-full bg-[#5b3cf6] transition-all duration-150"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {uploadError && (
            <div
              role="alert"
              className="mt-4 flex max-w-md items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-left text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{uploadError}</span>
            </div>
          )}
        </div>
      </Card>

      <Card className="overflow-hidden">
        <div className="border-b border-[#ececf1] px-5 py-4 dark:border-[#242430]">
          <h2 className="text-sm font-semibold text-[#111113] dark:text-white">
            Indexed Documents ({docsQuery.data?.total ?? 0})
          </h2>
        </div>

        <div className="p-5">
          {docsQuery.isLoading ? (
            <div className="space-y-3">
              <Skeleton className="h-12 w-full rounded-xl" />
              <Skeleton className="h-12 w-full rounded-xl" />
            </div>
          ) : docsQuery.isError ? (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{extractApiError(docsQuery.error).message}</span>
            </div>
          ) : documents.length === 0 ? (
            <EmptyState
              icon={FileText}
              title="No indexed documents"
              description="Uploaded files are loaded, split, embedded, and stored in ChromaDB automatically."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-[#ececf1] text-[11px] font-medium uppercase tracking-wide text-[#7c7c8c] dark:border-[#242430] dark:text-[#8e8e9e]">
                    <th className="pb-3 pr-4">File</th>
                    <th className="pb-3 pr-4">Type</th>
                    <th className="pb-3 pr-4">Size</th>
                    <th className="pb-3 pr-4">Chunks</th>
                    <th className="pb-3 pr-4">Uploaded</th>
                    <th className="pb-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f2f2f6] dark:divide-[#20202b]">
                  {documents.map((doc) => (
                    <tr key={doc.document_id}>
                      <td className="py-3 pr-4 font-medium text-[#111113] dark:text-white">
                        <div className="flex items-center gap-2.5">
                          <FileText className="h-4 w-4 shrink-0 text-[#5b3cf6]" />
                          <span className="truncate">{doc.filename}</span>
                        </div>
                      </td>
                      <td className="py-3 pr-4 text-xs uppercase text-[#6f6f7c] dark:text-[#a2a2b2]">
                        {doc.file_type}
                      </td>
                      <td className="py-3 pr-4 text-xs text-[#6f6f7c] dark:text-[#a2a2b2]">
                        {formatBytes(doc.file_size_bytes)}
                      </td>
                      <td className="py-3 pr-4 text-xs text-[#6f6f7c] dark:text-[#a2a2b2]">
                        {doc.chunk_count}
                      </td>
                      <td className="py-3 pr-4 text-xs text-[#8e8e9c]">
                        {formatDate(doc.uploaded_at)}
                      </td>
                      <td className="py-3 text-right">
                        <Button
                          variant="ghost"
                          size="sm"
                          isLoading={deletingId === doc.document_id}
                          onClick={() => deleteMutation.mutate(doc.document_id)}
                          aria-label={`Delete ${doc.filename}`}
                          className="text-red-600 hover:bg-red-50 hover:text-red-700 dark:text-red-400 dark:hover:bg-red-950/50"
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>
    </div>
  )
}
