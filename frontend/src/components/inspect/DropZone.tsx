import { UploadCloud } from 'lucide-react'
import { useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { cn } from '@/lib/utils'

export function DropZone({ onFile }: { onFile: (file: File) => void }) {
  const onDrop = useCallback(
    (accepted: File[]) => {
      if (accepted[0]) onFile(accepted[0])
    },
    [onFile],
  )

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': [] },
    maxFiles: 1,
  })

  return (
    <div
      {...getRootProps()}
      className={cn(
        'flex cursor-pointer flex-col items-center justify-center gap-3 rounded-[8px] border-2 border-dashed border-border bg-surface p-12 text-center transition-colors',
        isDragActive && 'border-brand bg-brand/5',
      )}
    >
      <input {...getInputProps()} aria-label="Drop any product image" />
      <UploadCloud className="h-10 w-10 text-muted" aria-hidden />
      <div>
        <p className="text-sm font-medium text-text">Drop any product image</p>
        <p className="text-xs text-muted">or click to browse · JPG, PNG</p>
      </div>
    </div>
  )
}
