import { useState } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import {
  BookOpen,
  LayoutGrid,
  LogOut,
  Menu,
  Moon,
  PlusCircle,
  Search,
  Sun,
  X,
} from 'lucide-react'
import { useAuth } from '../../hooks/useAuth'
import { BrandMark } from '../ui/BrandMark'
import { useTheme } from '../../hooks/useTheme'

function getInitial(email: string | undefined): string {
  if (!email) return 'U'
  return email.trim().charAt(0).toUpperCase() || 'U'
}

export function Navbar() {
  const { user, logout } = useAuth()
  const { theme, toggleTheme } = useTheme()
  const navigate = useNavigate()
  const [mobileOpen, setMobileOpen] = useState(false)

  const linkClass = (isActive: boolean) =>
    `inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[13px] font-medium transition-colors ${
      isActive
        ? 'bg-[#f2f2f6] text-[#111113] dark:bg-[#22222e] dark:text-white'
        : 'text-[#555562] hover:bg-[#f6f6f9] hover:text-[#111113] dark:text-[#a2a2b2] dark:hover:bg-[#1c1c26] dark:hover:text-white'
    }`

  const handleNewChat = () => {
    setMobileOpen(false)
    navigate('/chat?new=' + Date.now())
  }

  return (
    <header className="sticky top-0 z-30 border-b border-[#ececf1] bg-white/95 backdrop-blur-sm dark:border-[#22222c] dark:bg-[#0d0d12]/95">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
        {/* Left: brand + mobile menu */}
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label="Toggle navigation menu"
            className="rounded-lg p-1.5 text-[#555562] hover:bg-[#f3f3f7] md:hidden dark:text-[#a2a2b2] dark:hover:bg-[#1e1e28]"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>

          <NavLink to="/chat" className="flex items-center gap-2">
            <BrandMark className="h-6 w-6" />
            <span className="text-[15px] font-semibold tracking-tight text-[#111113] dark:text-white">
              Avac RAG
            </span>
          </NavLink>
        </div>

        {/* Center: minimalist pill navigation matching reference design */}
        <nav
          aria-label="Primary navigation"
          className="hidden items-center gap-1 md:flex"
        >
          <button type="button" onClick={handleNewChat} className={linkClass(false)}>
            <PlusCircle className="h-3.5 w-3.5" />
            <span>New chat</span>
          </button>

          <NavLink to="/chat?search=1" className={() => linkClass(false)}>
            <Search className="h-3.5 w-3.5" />
            <span>Search chats</span>
          </NavLink>

          <NavLink to="/documents" className={({ isActive }) => linkClass(isActive)}>
            <BookOpen className="h-3.5 w-3.5" />
            <span>Library</span>
          </NavLink>

          <NavLink to="/dashboard" className={({ isActive }) => linkClass(isActive)}>
            <LayoutGrid className="h-3.5 w-3.5" />
            <span>Overview</span>
          </NavLink>
        </nav>

        {/* Right: theme toggle, avatar, sign out */}
        <div className="flex items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label="Toggle color theme"
            className="rounded-full p-2 text-[#5f5f6d] hover:bg-[#f3f3f7] hover:text-[#111113] dark:text-[#a2a2b2] dark:hover:bg-[#1e1e28] dark:hover:text-white"
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>

          {user && (
            <div
              title={`${user.email} (${user.role})`}
              className="flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-amber-400 to-orange-500 text-xs font-semibold text-white ring-2 ring-white dark:ring-[#1c1c26]"
            >
              {getInitial(user.email)}
            </div>
          )}

          <button
            type="button"
            onClick={logout}
            aria-label="Sign out"
            title="Sign out"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#e5e5eb] bg-white px-2.5 py-1.5 text-xs font-medium text-[#3c3c46] transition-colors hover:bg-[#f6f6f9] dark:border-[#2a2a35] dark:bg-[#17171f] dark:text-[#d8d8e4] dark:hover:bg-[#22222d]"
          >
            <LogOut className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Sign out</span>
          </button>
        </div>
      </div>

      {/* Mobile menu dropdown */}
      {mobileOpen && (
        <nav
          aria-label="Mobile navigation"
          className="flex flex-col gap-1 border-t border-[#ececf1] bg-white px-4 py-3 md:hidden dark:border-[#22222c] dark:bg-[#121218]"
        >
          <button
            type="button"
            onClick={handleNewChat}
            className={`${linkClass(false)} justify-start`}
          >
            <PlusCircle className="h-4 w-4" />
            <span>New chat</span>
          </button>
          <NavLink
            to="/chat?search=1"
            onClick={() => setMobileOpen(false)}
            className={() => `${linkClass(false)} justify-start`}
          >
            <Search className="h-4 w-4" />
            <span>Search chats</span>
          </NavLink>
          <NavLink
            to="/documents"
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) => `${linkClass(isActive)} justify-start`}
          >
            <BookOpen className="h-4 w-4" />
            <span>Library</span>
          </NavLink>
          <NavLink
            to="/dashboard"
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) => `${linkClass(isActive)} justify-start`}
          >
            <LayoutGrid className="h-4 w-4" />
            <span>Overview</span>
          </NavLink>
        </nav>
      )}
    </header>
  )
}
