import type { DefectType, ProductLine, Status } from '@/api/types'

export const DEFECT_COLORS: Record<DefectType, string> = {
  open: '#DC2626',
  short: '#9333EA',
  mousebite: '#EA580C',
  spur: '#0891B2',
  spurious_copper: '#2563EB',
  pin_hole: '#DB2777',
  missing_text: '#7C3AED',
  scratch: '#CA8A04',
  torn_corner: '#991B1B',
  faded_print: '#0D9488',
  smudge: '#475569',
  stain: '#9D174D',
  anomaly: '#E11D48',
  broken_large: '#B91C1C',
  broken_small: '#F97316',
  contamination: '#65A30D',
  bent: '#7C2D12',
  flip: '#0369A1',
  color: '#C026D3',
}

export const LINE_COLORS: Record<ProductLine, string> = {
  pcb: '#B4632E',
  label: '#4F46E5',
  object: '#0F766E',
}

export const LINE_LABELS: Record<ProductLine, string> = {
  pcb: 'PCB',
  label: 'Labels',
  object: '3D parts',
}

export const STATUS_COLORS: Record<Status, string> = {
  PASS: '#15803D',
  REJECT: '#B91C1C',
  ERROR: '#B45309',
}

export const DEFECT_EXPLANATIONS: Record<DefectType, string> = {
  open: 'A copper trace is broken where it should be continuous, interrupting the electrical connection.',
  short: 'Two copper features touch where they should be separated, creating an unintended connection.',
  mousebite: 'A small bite-shaped notch has eaten into the edge of a copper trace or pad.',
  spur: 'A stray sliver of copper projects from a trace or pad where no copper should be.',
  spurious_copper: 'An isolated island of copper exists where the design calls for bare board.',
  pin_hole: 'A small pinhole gap exists inside a copper pad or trace.',
  missing_text: 'Most of a text line’s ink is gone, leaving the printed text unreadable.',
  scratch: 'A thin, long, lightened mark cuts across the label where ink should be solid.',
  torn_corner: 'A corner of the label is physically torn away, showing the table underneath.',
  faded_print: 'Part of a text line is lighter than it should be, though still partly visible.',
  smudge: 'A soft, dark smear of extra ink with no sharp edge or strong colour shift.',
  stain: 'An extra-ink blob with a distinct colour shift, unlike the surrounding print.',
  anomaly: 'The surface deviates from the learned appearance of a normal, defect-free part.',
  broken_large: 'A large section of the part is broken or missing compared to a normal part.',
  broken_small: 'A small chip or break exists where the surface should be intact.',
  contamination: 'Foreign material is visible on the surface where it should be clean.',
  bent: 'The part is bent out of its normal shape.',
  flip: 'The part is oriented upside down or mirrored relative to normal.',
  color: 'The part shows an unexpected colour compared to a normal part.',
}
