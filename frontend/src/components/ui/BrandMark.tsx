export function BrandMark({ className = 'h-7 w-7' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <circle
        cx="16"
        cy="16"
        r="14.5"
        stroke="currentColor"
        strokeWidth="1.5"
        className="text-[#111113] dark:text-white"
      />
      <g
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        className="text-[#111113] dark:text-white"
      >
        <line x1="16" y1="8.5" x2="16" y2="12" />
        <line x1="16" y1="20" x2="16" y2="23.5" />
        <line x1="8.5" y1="16" x2="12" y2="16" />
        <line x1="20" y1="16" x2="23.5" y2="16" />
        <line x1="10.7" y1="10.7" x2="13.2" y2="13.2" />
        <line x1="18.8" y1="18.8" x2="21.3" y2="21.3" />
        <line x1="21.3" y1="10.7" x2="18.8" y2="13.2" />
        <line x1="13.2" y1="18.8" x2="10.7" y2="21.3" />
      </g>
    </svg>
  )
}
