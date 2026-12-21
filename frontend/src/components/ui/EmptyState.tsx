import type { ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'

interface EmptyStateProps {
  icon: LucideIcon
  title: string
  description: string
  action?: ReactNode
}

export function EmptyState({ icon: Icon, title, description, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-[#e5e5eb] bg-[#fafafc] px-6 py-10 text-center dark:border-[#2a2a35] dark:bg-[#121219]">
      <div className="mb-3 rounded-xl border border-[#ececf1] bg-white p-2.5 text-[#5b3cf6] shadow-xs dark:border-[#2a2a35] dark:bg-[#1b1b24]">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="text-sm font-semibold text-[#111113] dark:text-white">{title}</h3>
      <p className="mt-1 max-w-sm text-xs leading-relaxed text-[#6b6b78] dark:text-[#9a9aa8]">
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}
