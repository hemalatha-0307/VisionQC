// Mirrors backend/app/schemas.py — keep in sync with the Python models.

export type ProductLine = 'pcb' | 'label' | 'object'
export type ProductMode = 'reference' | 'anomaly'

export type DefectType =
  | 'open'
  | 'short'
  | 'mousebite'
  | 'spur'
  | 'spurious_copper'
  | 'pin_hole'
  | 'missing_text'
  | 'scratch'
  | 'torn_corner'
  | 'faded_print'
  | 'smudge'
  | 'stain'
  | 'anomaly'
  | 'broken_large'
  | 'broken_small'
  | 'contamination'
  | 'bent'
  | 'flip'
  | 'color'

export type Severity = 'critical' | 'major' | 'minor'
export type ReviewState = 'pending' | 'confirmed' | 'false_alarm'
export type Status = 'PASS' | 'REJECT' | 'ERROR'
export type CopperState = 'missing' | 'extra'

export interface ImageSize {
  width: number
  height: number
}

export interface TimingsMs {
  preprocess: number
  match: number
  align: number
  compare: number
  classify: number
  total: number
}

export interface ProductInfo {
  id: string
  name: string
  line: ProductLine
  mode: ProductMode
  match_inliers: number | null
  match_confidence: number | null
}

export interface AnomalyInfo {
  score: number
  threshold: number
  heatmap_url: string
}

export interface Defect {
  id: number
  type: DefectType
  type_id: number
  severity: Severity
  box: [number, number, number, number]
  box_ref: [number, number, number, number]
  center_mm: [number, number]
  area_mm2: number
  confidence: number
  copper: CopperState
  review: ReviewState
}

export interface Summary {
  total: number
  by_type: Record<string, number>
  by_severity: Record<string, number>
}

export interface CropPair {
  reference: string
  test: string
}

export interface Images {
  original: string
  annotated: string
  copper_map: string
  aligned: string
  analysis: string
  crops: Record<string, CropPair>
}

export interface InspectionResult {
  id: string
  created_at: string
  lot_id: string | null
  status: Status
  message: string | null
  product: ProductInfo | null
  anomaly: AnomalyInfo | null
  image_size: ImageSize
  timings_ms: TimingsMs
  defects: Defect[]
  summary: Summary
  images: Images
}

export interface Product {
  id: string
  name: string
  line: ProductLine
  mode: ProductMode
  px_per_mm: number | null
  defect_types: string[]
  thresholds: Record<string, number>
  reference: string | null
  model: string | null
  /** Backend-computed: has a reference image/model and its line's pipeline
   * is wired up. Optional because mock Product fixtures don't set it. */
  active?: boolean
}

export interface LotSummary {
  id: string
  name: string
  product: string
  created_at: string
  total: number
  passed: number
  rejected: number
  errors: number
  yield_pct: number
}

export interface RecentInspection {
  id: string
  product: string
  created_at: string
  status: Status
  lot_id?: string | null
  lot_name?: string | null
}

export interface DefectParetoEntry {
  type: string
  count: number
}

export interface DashboardStats {
  inspections_today: number
  yield_by_line: Record<ProductLine, number>
  defect_pareto: DefectParetoEntry[]
  recent: RecentInspection[]
}

export interface ReviewItem {
  inspection_id: string
  defect_id: number
  product: string
  created_at: string
  type: DefectType
  severity: Severity
  confidence: number
  review: ReviewState
  crop: CropPair
}

export interface HealthStatus {
  status: 'ok' | 'offline'
}
