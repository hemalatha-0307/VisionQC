import type { ProductLine } from '@/api/types'

export const PRODUCT_THUMBNAIL: Record<string, string> = {
  arduino_uno_pcb: '/samples/pcb/golden_board_photo.jpg',
  herbal_tea_label: '/samples/labels/herbal_tea_reference.png',
  organic_honey_label: '/samples/labels/organic_honey_reference.png',
  bottle: '/samples/objects/bottle_good_1.png',
  metal_nut: '/samples/objects/metal_nut_good_1.png',
}

export const DEFAULT_THUMBNAIL_BY_LINE: Record<ProductLine, string> = {
  pcb: '/samples/pcb/golden_board_photo.jpg',
  label: '/samples/labels/herbal_tea_reference.png',
  object: '/samples/objects/metal_nut_good_1.png',
}

export interface SampleFile {
  label: string
  path: string
  productId: string
}

export const TRY_SAMPLES: Record<ProductLine, SampleFile[]> = {
  pcb: [
    { label: 'Board with defects (test_01)', path: '/samples/pcb/test_01.jpg', productId: 'arduino_uno_pcb' },
    { label: 'Good board (test_15)', path: '/samples/pcb/test_15_good.jpg', productId: 'arduino_uno_pcb' },
    { label: 'Golden reference photo', path: '/samples/pcb/golden_board_photo.jpg', productId: 'arduino_uno_pcb' },
  ],
  label: [
    { label: 'Herbal tea — with defect', path: '/samples/labels/herbal_tea_defective.jpg', productId: 'herbal_tea_label' },
    { label: 'Herbal tea — good label', path: '/samples/labels/herbal_tea_good.jpg', productId: 'herbal_tea_label' },
    { label: 'Organic honey — with defect', path: '/samples/labels/organic_honey_defective.jpg', productId: 'organic_honey_label' },
    { label: 'Organic honey — good label', path: '/samples/labels/organic_honey_good.jpg', productId: 'organic_honey_label' },
  ],
  object: [
    { label: 'Bottle — with defect', path: '/samples/objects/bottle_defective_1.png', productId: 'bottle' },
    { label: 'Bottle — good', path: '/samples/objects/bottle_good_1.png', productId: 'bottle' },
    { label: 'Metal nut — with defect', path: '/samples/objects/metal_nut_defective_1.png', productId: 'metal_nut' },
    { label: 'Metal nut — good', path: '/samples/objects/metal_nut_good_1.png', productId: 'metal_nut' },
  ],
}

export async function sampleUrlToFile(url: string): Promise<File> {
  const res = await fetch(url)
  const blob = await res.blob()
  const name = url.split('/').pop() ?? 'sample'
  return new File([blob], name, { type: blob.type })
}
