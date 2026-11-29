import { CheckCircle2, ClipboardCheck, Sparkles, Upload } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { TRY_SAMPLES, type SampleFile } from '@/constants/samples'

const STEPS = [
  { icon: Upload, title: 'Upload', body: 'Drop a photo of the item, or pick a sample below.' },
  { icon: Sparkles, title: 'Inspect', body: 'VisionQC matches the product and runs its pipeline.' },
  { icon: ClipboardCheck, title: 'Review', body: 'Confirm or dismiss flagged defects, export the report.' },
]

export function EmptyState({ onSample }: { onSample: (sample: SampleFile) => void }) {
  return (
    <div className="flex flex-col items-center gap-8 py-10 text-center">
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-3">
        {STEPS.map(({ icon: Icon, title, body }, i) => (
          <div key={title} className="flex max-w-xs flex-col items-center gap-2 px-4">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-brand/10 text-brand">
              <Icon className="h-5 w-5" aria-hidden />
            </div>
            <p className="text-sm font-semibold text-text">
              {i + 1}. {title}
            </p>
            <p className="text-xs text-muted">{body}</p>
          </div>
        ))}
      </div>

      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="secondary">
            <CheckCircle2 className="h-4 w-4" /> Try a sample
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="center">
          {(Object.keys(TRY_SAMPLES) as Array<keyof typeof TRY_SAMPLES>).map((line) => (
            <div key={line}>
              <DropdownMenuLabel className="capitalize">{line}</DropdownMenuLabel>
              {TRY_SAMPLES[line].map((sample) => (
                <DropdownMenuItem key={sample.path} onSelect={() => onSample(sample)}>
                  {sample.label}
                </DropdownMenuItem>
              ))}
              <DropdownMenuSeparator />
            </div>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  )
}
