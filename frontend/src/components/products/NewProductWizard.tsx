import { useState } from 'react'
import { createProduct } from '@/api/products'
import type { ProductLine, ProductMode } from '@/api/types'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'

const LINES: ProductLine[] = ['pcb', 'label', 'object']

export function NewProductWizard({ onCreated }: { onCreated: () => void }) {
  const [open, setOpen] = useState(false)
  const [step, setStep] = useState(1)
  const [name, setName] = useState('')
  const [line, setLine] = useState<ProductLine>('label')
  const [mode, setMode] = useState<ProductMode>('reference')
  const [referenceFile, setReferenceFile] = useState<File | null>(null)
  const [goodSampleFolder, setGoodSampleFolder] = useState('')

  function reset() {
    setStep(1)
    setName('')
    setLine('label')
    setMode('reference')
    setReferenceFile(null)
    setGoodSampleFolder('')
  }

  async function save() {
    if (mode === 'anomaly') return // anomaly-mode registration isn't wired up yet
    await createProduct({
      name: name || 'Untitled product',
      line,
      mode,
      px_per_mm: 12,
      referenceFile,
    })
    onCreated()
    setOpen(false)
    reset()
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(v) => {
        setOpen(v)
        if (!v) reset()
      }}
    >
      <DialogTrigger asChild>
        <Button>New product</Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>New product — step {step} of 3</DialogTitle>
          <DialogDescription>
            {step === 1 && 'Choose the product line and inspection mode.'}
            {step === 2 && (mode === 'reference' ? 'Upload the golden reference image.' : 'Describe where the good-sample folder lives.')}
            {step === 3 && 'Review and save.'}
          </DialogDescription>
        </DialogHeader>

        {step === 1 && (
          <div className="flex flex-col gap-3">
            <label className="text-xs font-medium text-muted">Name</label>
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Ginger Tea Label" />

            <label className="text-xs font-medium text-muted">Line</label>
            <Select value={line} onValueChange={(v) => setLine(v as ProductLine)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                {LINES.map((l) => (
                  <SelectItem key={l} value={l}>
                    {l}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>

            <label className="text-xs font-medium text-muted">Mode</label>
            <Select value={mode} onValueChange={(v) => setMode(v as ProductMode)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="reference">Reference (golden image)</SelectItem>
                <SelectItem value="anomaly">Anomaly (learned model)</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}

        {step === 2 && mode === 'reference' && (
          <div className="flex flex-col gap-2">
            <label className="text-xs font-medium text-muted">Golden reference image</label>
            <Input type="file" accept="image/*" onChange={(e) => setReferenceFile(e.target.files?.[0] ?? null)} />
            {referenceFile && <p className="text-xs text-muted">Selected: {referenceFile.name}</p>}
          </div>
        )}

        {step === 2 && mode === 'anomaly' && (
          <div className="flex flex-col gap-2">
            <label className="text-xs font-medium text-muted">Good-sample folder path</label>
            <Input
              value={goodSampleFolder}
              onChange={(e) => setGoodSampleFolder(e.target.value)}
              placeholder="e.g. data/bottle/good"
            />
          </div>
        )}

        {step === 3 && (
          <div className="space-y-2 text-sm">
            <p><span className="text-muted">Name:</span> {name || '—'}</p>
            <p><span className="text-muted">Line:</span> {line}</p>
            <p><span className="text-muted">Mode:</span> {mode}</p>
            <p><span className="text-muted">Source:</span> {mode === 'reference' ? referenceFile?.name ?? '—' : goodSampleFolder || '—'}</p>
            {mode === 'anomaly' && (
              <p className="rounded-[8px] border border-warn/30 bg-warn/10 p-2 text-xs text-warn">
                Anomaly-mode registration is coming soon — the API only accepts reference-mode
                products right now. Choose "Reference" in step 1 to save this product.
              </p>
            )}
          </div>
        )}

        <div className="mt-4 flex justify-between">
          <Button variant="ghost" disabled={step === 1} onClick={() => setStep((s) => s - 1)}>
            Back
          </Button>
          {step < 3 ? (
            <Button onClick={() => setStep((s) => s + 1)} disabled={step === 1 && !name.trim()}>
              Next
            </Button>
          ) : (
            <Button onClick={save} disabled={mode === 'anomaly'}>
              Save product
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}
