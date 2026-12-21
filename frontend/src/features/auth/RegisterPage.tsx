import { useState } from 'react'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { Link, useNavigate } from 'react-router-dom'
import { z } from 'zod'
import { AlertCircle } from 'lucide-react'
import { extractApiError } from '../../api/client'
import { BrandMark } from '../../components/ui/BrandMark'
import { Button } from '../../components/ui/Button'
import { Card } from '../../components/ui/Card'
import { Input } from '../../components/ui/Input'
import { useAuth } from '../../hooks/useAuth'
import { useToast } from '../../hooks/useToast'

const registerSchema = z
  .object({
    email: z.string().email('Please enter a valid email address.'),
    password: z
      .string()
      .min(8, 'Password must be at least 8 characters long.')
      .max(128, 'Password must be 128 characters or fewer.'),
    confirmPassword: z.string().min(1, 'Please confirm your password.'),
  })
  .refine((data) => data.password === data.confirmPassword, {
    message: 'Passwords do not match.',
    path: ['confirmPassword'],
  })

type RegisterFormValues = z.infer<typeof registerSchema>

export function RegisterPage() {
  const { register: registerUser, login } = useAuth()
  const { showToast } = useToast()
  const navigate = useNavigate()
  const [formError, setFormError] = useState<string | null>(null)

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<RegisterFormValues>({
    resolver: zodResolver(registerSchema),
  })

  const onSubmit = async (values: RegisterFormValues) => {
    setFormError(null)
    try {
      await registerUser({ email: values.email, password: values.password })
      await login({ email: values.email, password: values.password })
      showToast('Account created and signed in.', 'success')
      navigate('/chat', { replace: true })
    } catch (error) {
      setFormError(extractApiError(error).message)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#fbfbfc] px-4 py-12 dark:bg-[#0d0d12]">
      <div className="w-full max-w-sm space-y-6">
        <div className="flex flex-col items-center text-center">
          <BrandMark className="mb-3 h-9 w-9" />
          <h1 className="text-2xl font-semibold tracking-tight text-[#111113] dark:text-white">
            Create your account
          </h1>
          <p className="mt-1 text-sm text-[#6f6f7c] dark:text-[#9a9aaa]">
            Start chatting with your private documents
          </p>
        </div>

        <Card className="p-6">
          <form onSubmit={handleSubmit(onSubmit)} className="space-y-4" noValidate>
            {formError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3 py-2.5 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{formError}</span>
              </div>
            )}

            <Input
              label="Email"
              type="email"
              autoComplete="email"
              placeholder="you@example.com"
              error={errors.email?.message}
              {...register('email')}
            />

            <Input
              label="Password"
              type="password"
              autoComplete="new-password"
              placeholder="At least 8 characters"
              error={errors.password?.message}
              {...register('password')}
            />

            <Input
              label="Confirm password"
              type="password"
              autoComplete="new-password"
              placeholder="Repeat your password"
              error={errors.confirmPassword?.message}
              {...register('confirmPassword')}
            />

            <Button type="submit" className="w-full rounded-xl py-2.5" isLoading={isSubmitting}>
              Create account
            </Button>
          </form>
        </Card>

        <p className="text-center text-xs text-[#6f6f7c] dark:text-[#9a9aaa]">
          Already have an account?{' '}
          <Link to="/login" className="font-medium text-[#5b3cf6] hover:text-[#4c2de6]">
            Sign in
          </Link>
        </p>
      </div>
    </div>
  )
}
