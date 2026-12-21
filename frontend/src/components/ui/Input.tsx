import { forwardRef, type InputHTMLAttributes } from 'react'

interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label?: string
  error?: string
}

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input(
  { label, error, id, className = '', ...props },
  ref,
) {
  const inputId = id ?? props.name
  return (
    <div className="flex flex-col gap-1.5">
      {label && (
        <label
          htmlFor={inputId}
          className="text-xs font-medium text-[#3c3c46] dark:text-[#d0d0dc]"
        >
          {label}
        </label>
      )}
      <input
        ref={ref}
        id={inputId}
        className={`w-full rounded-xl border bg-white px-3.5 py-2.5 text-sm text-[#111113] placeholder:text-[#9a9aa6] focus:border-[#5b3cf6] focus:ring-3 focus:ring-[#5b3cf6]/15 focus:outline-none dark:bg-[#101016] dark:text-[#f4f4f7] dark:placeholder:text-[#6e6e7d] ${
          error
            ? 'border-red-500 focus:border-red-500 focus:ring-red-500/15'
            : 'border-[#e5e5eb] dark:border-[#2a2a35]'
        } ${className}`}
        {...props}
      />
      {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
    </div>
  )
})
