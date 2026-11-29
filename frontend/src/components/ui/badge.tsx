import { type VariantProps, cva } from 'class-variance-authority'
import * as React from 'react'
import { cn } from '@/lib/utils'

const badgeVariants = cva(
  'inline-flex items-center gap-1 rounded-[6px] px-2 py-0.5 text-xs font-medium border',
  {
    variants: {
      variant: {
        default: 'bg-bg text-muted border-border',
        pass: 'bg-pass/10 text-pass border-pass/30',
        reject: 'bg-reject/10 text-reject border-reject/30',
        warn: 'bg-warn/10 text-warn border-warn/30',
        critical: 'bg-reject text-white border-reject',
        major: 'bg-transparent text-warn border-warn',
        minor: 'bg-transparent text-muted border-muted',
        brand: 'bg-brand/10 text-brand border-brand/30',
        neutral: 'bg-bg text-muted border-border',
      },
    },
    defaultVariants: { variant: 'default' },
  },
)

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant, className }))} {...props} />
}
