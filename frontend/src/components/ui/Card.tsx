import type { ReactNode } from 'react'

interface CardProps {
  children: ReactNode
  className?: string
}

export function Card({ children, className = '' }: CardProps) {
  return (
    <div
      className={`rounded-2xl border border-[#ececf1] bg-white shadow-[0_1px_2px_rgba(17,17,19,0.03)] dark:border-[#242430] dark:bg-[#15151c] ${className}`}
    >
      {children}
    </div>
  )
}
