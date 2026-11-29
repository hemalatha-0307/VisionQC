import { API_URL, USE_MOCK, delay } from './client'

export interface PerTypeF1 {
  type: string
  f1: number
}

export interface RobustnessRow {
  condition: string
  f1: number
}

export interface HeldOutMetrics {
  board_ids: string[]
  precision: number
  recall: number
  f1: number
  board_accuracy: number
}

export interface DatasetMetrics {
  id: string
  name: string
  available: boolean
  note?: string
  precision: number
  recall: number
  f1: number
  board_accuracy: number
  avg_time_ms: number
  per_type_f1: PerTypeF1[]
  confusion_labels: string[]
  confusion_matrix: number[][]
  robustness: RobustnessRow[]
  operator_confirmed_pct: number
  operator_false_alarm_pct: number
  held_out?: HeldOutMetrics
  unseen?: HeldOutMetrics
  // object (anomaly-mode) datasets only
  image_auroc?: number
  pixel_auroc?: number
  full_test_set_image_auroc?: number
  region_hit_rate?: number
  false_alarms_per_good_image?: number
  type_accuracy?: number
}


const UNAVAILABLE_PLACEHOLDER: DatasetMetrics = {
  id: 'labels',
  name: 'Labels',
  available: false,
  precision: 0,
  recall: 0,
  f1: 0,
  board_accuracy: 0,
  avg_time_ms: 0,
  per_type_f1: [],
  confusion_labels: [],
  confusion_matrix: [],
  robustness: [],
  operator_confirmed_pct: 0,
  operator_false_alarm_pct: 0,
}

function objectMock(id: string, name: string, overrides: Partial<DatasetMetrics>): DatasetMetrics {
  return {
    ...UNAVAILABLE_PLACEHOLDER, id, name, available: true,
    confusion_labels: [], confusion_matrix: [], per_type_f1: [], robustness: [],
    ...overrides,
  }
}

const BOTTLE_MOCK = objectMock('bottle_anomaly', 'Bottle', {
  precision: 1.0, recall: 0.9688, f1: 0.9841, board_accuracy: 0.9762, avg_time_ms: 626,
  image_auroc: 1.0, pixel_auroc: 0.9815, full_test_set_image_auroc: 1.0,
  region_hit_rate: 0.9697, false_alarms_per_good_image: 0, type_accuracy: 0.5938,
})

const METAL_NUT_MOCK = objectMock('metal_nut_anomaly', 'Metal Nut', {
  precision: 0.9796, recall: 1.0, f1: 0.9897, board_accuracy: 0.9831, avg_time_ms: 490,
  image_auroc: 1.0, pixel_auroc: 0.9806, full_test_set_image_auroc: 0.999,
  region_hit_rate: 0.9855, false_alarms_per_good_image: 1.6364, type_accuracy: 0.4412,
})

const LABELS_MOCK: DatasetMetrics = {
  id: 'labels',
  name: 'Labels (herbal tea + organic honey)',
  available: true,
  precision: 0.36,
  recall: 0.462,
  f1: 0.405,
  board_accuracy: 0.9,
  avg_time_ms: 345,
  per_type_f1: [
    { type: 'missing_text', f1: 0.667 },
    { type: 'scratch', f1: 0 },
    { type: 'torn_corner', f1: 0.286 },
    { type: 'faded_print', f1: 0.154 },
    { type: 'smudge', f1: 0.476 },
    { type: 'stain', f1: 0.483 },
  ],
  confusion_labels: ['missing_text', 'scratch', 'torn_corner', 'faded_print', 'smudge', 'stain'],
  confusion_matrix: [
    [4, 0, 0, 1, 1, 0],
    [0, 0, 0, 2, 2, 2],
    [0, 0, 1, 0, 0, 0],
    [1, 0, 0, 1, 2, 1],
    [0, 0, 0, 1, 5, 1],
    [0, 0, 0, 0, 1, 7],
  ],
  robustness: [],
  operator_confirmed_pct: 0,
  operator_false_alarm_pct: 0,
  held_out: { board_ids: [], precision: 0.367, recall: 0.458, f1: 0.407, board_accuracy: 0.95 },
  unseen: { board_ids: [], precision: 0.36, recall: 0.462, f1: 0.405, board_accuracy: 0.9 },
}

const MOCK_DATASETS: DatasetMetrics[] = [
  {
    id: 'arduino_uno',
    name: 'Arduino Uno set',
    available: true,
    precision: 0.91,
    recall: 0.88,
    f1: 0.895,
    board_accuracy: 0.85,
    avg_time_ms: 278,
    per_type_f1: [
      { type: 'open', f1: 0.94 },
      { type: 'short', f1: 0.9 },
      { type: 'mousebite', f1: 0.86 },
      { type: 'spur', f1: 0.88 },
      { type: 'spurious_copper', f1: 0.91 },
      { type: 'pin_hole', f1: 0.82 },
    ],
    confusion_labels: ['open', 'short', 'mousebite', 'spur', 'spurious_copper', 'pin_hole'],
    confusion_matrix: [
      [18, 0, 1, 0, 0, 0],
      [0, 14, 0, 0, 1, 0],
      [1, 0, 12, 1, 0, 0],
      [0, 0, 1, 11, 0, 0],
      [0, 1, 0, 0, 15, 0],
      [0, 0, 0, 0, 0, 9],
    ],
    robustness: [
      { condition: 'Rotation ±3°', f1: 0.89 },
      { condition: 'Uneven lighting', f1: 0.86 },
      { condition: 'Sensor noise', f1: 0.87 },
      { condition: 'Scale ±5%', f1: 0.9 },
    ],
    operator_confirmed_pct: 82,
    operator_false_alarm_pct: 18,
    held_out: { board_ids: ['11', '12', '13', '14', '15', '16', '17', '18', '19', '20'], precision: 0.94, recall: 0.82, f1: 0.87, board_accuracy: 1 },
  },
  {
    id: 'deeppcb',
    name: 'DeepPCB',
    available: false,
    note: 'DeepPCB not found, skipped',
    precision: 0,
    recall: 0,
    f1: 0,
    board_accuracy: 0,
    avg_time_ms: 0,
    per_type_f1: [],
    confusion_labels: [],
    confusion_matrix: [],
    robustness: [],
    operator_confirmed_pct: 0,
    operator_false_alarm_pct: 0,
  },
  LABELS_MOCK,
  BOTTLE_MOCK,
  METAL_NUT_MOCK,
]

interface PRF {
  tp: number
  fp: number
  fn: number
  precision: number
  recall: number
  f1: number
}

interface ApiDatasetSection {
  available?: boolean
  note?: string
  overall?: PRF
  overall_type_aware?: PRF
  per_type?: Record<string, PRF>
  confusion_labels?: string[]
  confusion_matrix?: number[][]
  board_accuracy?: number
  avg_time_ms?: number
  robustness?: RobustnessRow[]
  held_out?: {
    board_ids?: string[]
    overall_type_aware: PRF
    board_accuracy: number
  }
  unseen?: {
    board_ids?: string[]
    overall_type_aware: PRF
    board_accuracy: number
  }
}

interface ApiObjectProductMetrics {
  evaluation: {
    image_auroc: number
    pixel_auroc: number
    image_precision: number
    image_recall: number
    image_f1: number
    image_accuracy: number
    region_hit_rate: number | null
    false_alarms_per_good_image: number | null
    type_accuracy: number | null
    avg_time_ms: number | null
  }
  full_test_set_image_auroc: number
}

interface ApiObjectsSection {
  available?: boolean
  per_product?: Record<string, ApiObjectProductMetrics>
}

interface ApiMetricsResponse {
  datasets: Record<string, ApiDatasetSection> & { objects?: ApiObjectsSection }
  operator_stats: { reviewed: number; confirmed_pct: number; false_alarm_pct: number }
}

function transformObjectDataset(id: string, name: string, data: ApiObjectProductMetrics | undefined): DatasetMetrics {
  if (!data) {
    return { ...UNAVAILABLE_PLACEHOLDER, id, name, note: `${name} has not been trained yet.` }
  }
  const e = data.evaluation
  return objectMock(id, name, {
    precision: e.image_precision, recall: e.image_recall, f1: e.image_f1, board_accuracy: e.image_accuracy,
    avg_time_ms: e.avg_time_ms ?? 0,
    image_auroc: e.image_auroc, pixel_auroc: e.pixel_auroc, full_test_set_image_auroc: data.full_test_set_image_auroc,
    region_hit_rate: e.region_hit_rate ?? undefined,
    false_alarms_per_good_image: e.false_alarms_per_good_image ?? undefined,
    type_accuracy: e.type_accuracy ?? undefined,
  })
}

function transformDataset(id: string, name: string, data: ApiDatasetSection | undefined, operatorStats: ApiMetricsResponse['operator_stats']): DatasetMetrics {
  if (!data || data.available === false) {
    return { ...UNAVAILABLE_PLACEHOLDER, id, name, note: data?.note ?? `${name} has not been run yet.` }
  }
  const scored = data.overall_type_aware ?? data.overall
  return {
    id,
    name,
    available: true,
    precision: scored?.precision ?? 0,
    recall: scored?.recall ?? 0,
    f1: scored?.f1 ?? 0,
    board_accuracy: data.board_accuracy ?? 0,
    avg_time_ms: data.avg_time_ms ?? 0,
    per_type_f1: Object.entries(data.per_type ?? {}).map(([type, m]) => ({ type, f1: m.f1 })),
    confusion_labels: data.confusion_labels ?? [],
    confusion_matrix: data.confusion_matrix ?? [],
    robustness: data.robustness ?? [],
    operator_confirmed_pct: operatorStats.confirmed_pct,
    operator_false_alarm_pct: operatorStats.false_alarm_pct,
    held_out: data.held_out
      ? {
          board_ids: data.held_out.board_ids ?? [],
          precision: data.held_out.overall_type_aware.precision,
          recall: data.held_out.overall_type_aware.recall,
          f1: data.held_out.overall_type_aware.f1,
          board_accuracy: data.held_out.board_accuracy,
        }
      : undefined,
    unseen: data.unseen
      ? {
          board_ids: data.unseen.board_ids ?? [],
          precision: data.unseen.overall_type_aware.precision,
          recall: data.unseen.overall_type_aware.recall,
          f1: data.unseen.overall_type_aware.f1,
          board_accuracy: data.unseen.board_accuracy,
        }
      : undefined,
  }
}

export async function getValidationDatasets(): Promise<DatasetMetrics[]> {
  if (USE_MOCK) {
    return delay(MOCK_DATASETS)
  }

  const res = await fetch(`${API_URL}/api/metrics`)
  if (!res.ok) throw new Error('Could not load validation metrics.')
  const body = (await res.json()) as ApiMetricsResponse

  return [
    transformDataset('arduino_uno', 'Arduino Uno set', body.datasets.arduino_uno, body.operator_stats),
    transformDataset('deeppcb', 'DeepPCB', body.datasets.deeppcb, body.operator_stats),
    transformDataset('labels', 'Labels (herbal tea + organic honey)', body.datasets.labels, body.operator_stats),
    transformObjectDataset('bottle_anomaly', 'Bottle', body.datasets.objects?.per_product?.bottle),
    transformObjectDataset('metal_nut_anomaly', 'Metal Nut', body.datasets.objects?.per_product?.metal_nut),
  ]
}
