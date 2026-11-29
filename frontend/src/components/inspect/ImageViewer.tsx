import { Maximize2, Minimize2, Scan, ZoomIn } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { TransformWrapper, TransformComponent, type ReactZoomPanPinchRef } from 'react-zoom-pan-pinch'
import type { Defect, ImageSize, Images, ProductMode } from '@/api/types'
import { Button } from '@/components/ui/button'
import { DEFECT_COLORS } from '@/constants/colors'
import { cn, titleCase } from '@/lib/utils'

type Layer = 'annotated' | 'original' | 'analysis' | 'reference'

const VIEWER_BG = '#1F2328'

export function ImageViewer({
  images,
  imageSize,
  defects,
  mode,
  selectedId,
  hoveredId,
  onHover,
  onSelect,
  expanded = false,
  onToggleExpand,
}: {
  images: Images
  imageSize: ImageSize
  defects: Defect[]
  mode: ProductMode
  selectedId: number | null
  hoveredId: number | null
  onHover: (id: number | null) => void
  onSelect: (id: number) => void
  expanded?: boolean
  onToggleExpand?: () => void
}) {
  const [layer, setLayer] = useState<Layer>('annotated')
  const transformRef = useRef<ReactZoomPanPinchRef | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)

  const layers: { key: Layer; label: string; src: string }[] = [
    { key: 'annotated', label: 'Annotated', src: images.annotated },
    { key: 'original', label: 'Original', src: images.original },
    { key: 'analysis', label: 'Analysis', src: images.analysis },
    // Reference-mode: the golden/warped reference. Anomaly-mode: one
    // representative good training image (copper_map doubles as this slot
    // in both cases — see render_results_generic's copper_map_image param).
    { key: 'reference', label: 'Reference', src: images.copper_map },
  ]
  const current = layers.find((l) => l.key === layer) ?? layers[0]
  const showBoxes = layer !== 'reference'
  const showHeatmapLegend = layer === 'analysis' && mode === 'anomaly'

  const usedTypes = Array.from(new Set(defects.map((d) => d.type)))

  const computeFitScale = useCallback(() => {
    const el = containerRef.current
    if (!el || imageSize.width <= 0 || imageSize.height <= 0) return 1
    const { clientWidth, clientHeight } = el
    if (clientWidth <= 0 || clientHeight <= 0) return 1
    return Math.min(clientWidth / imageSize.width, clientHeight / imageSize.height)
  }, [imageSize])

  const fitToScreen = useCallback(
    (animate = true) => {
      requestAnimationFrame(() => {
        const scale = computeFitScale()
        transformRef.current?.centerView(scale, animate ? 150 : 0)
      })
    },
    [computeFitScale],
  )

  useEffect(() => {
    fitToScreen(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layer])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const observer = new ResizeObserver(() => fitToScreen(false))
    observer.observe(el)
    return () => observer.disconnect()
  }, [fitToScreen])

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <div className="flex items-center justify-between">
        <div className="flex gap-1 rounded-[8px] border border-border bg-bg p-1">
          {layers.map((l) => (
            <button
              key={l.key}
              type="button"
              onClick={() => setLayer(l.key)}
              className={cn(
                'rounded-[6px] px-3 py-1 text-xs font-medium transition-colors',
                layer === l.key ? 'bg-surface text-text shadow-sm' : 'text-muted hover:text-text',
              )}
            >
              {l.label}
            </button>
          ))}
        </div>
        <div className="flex gap-1">
          <Button variant="outline" size="icon" aria-label="Fit" title="Fit" onClick={() => fitToScreen()}>
            <Scan className="h-4 w-4" />
          </Button>
          <Button
            variant="outline"
            size="icon"
            aria-label="Zoom to 1:1"
            title="1:1"
            onClick={() => transformRef.current?.centerView(1, 150)}
          >
            <ZoomIn className="h-4 w-4" />
          </Button>
          {onToggleExpand &&
            (expanded ? (
              <Button variant="outline" size="sm" onClick={onToggleExpand}>
                <Minimize2 className="h-4 w-4" /> Collapse
              </Button>
            ) : (
              <Button
                variant="outline"
                size="icon"
                aria-label="Expand viewer"
                title="Expand viewer"
                onClick={onToggleExpand}
              >
                <Maximize2 className="h-4 w-4" />
              </Button>
            ))}
        </div>
      </div>

      <div
        ref={containerRef}
        className="relative min-h-0 flex-1 overflow-hidden rounded-[8px] border border-border"
        style={{ backgroundColor: VIEWER_BG }}
      >
        <TransformWrapper
          ref={transformRef}
          minScale={0.05}
          maxScale={8}
          initialScale={1}
          limitToBounds={false}
          centerZoomedOut={false}
          onInit={() => fitToScreen(false)}
        >
          <TransformComponent wrapperStyle={{ width: '100%', height: '100%' }}>
            <div className="relative" style={{ width: imageSize.width, height: imageSize.height }}>
              <img
                src={current.src}
                alt={current.label}
                width={imageSize.width}
                height={imageSize.height}
                className="block max-w-none select-none"
                draggable={false}
              />
              {showBoxes &&
                defects.map((d) => {
                  const [x1, y1, x2, y2] = d.box
                  const color = DEFECT_COLORS[d.type]
                  const active = d.id === selectedId || d.id === hoveredId
                  return (
                    <button
                      key={d.id}
                      type="button"
                      aria-label={`Defect ${d.id}: ${titleCase(d.type)}`}
                      onMouseEnter={() => onHover(d.id)}
                      onMouseLeave={() => onHover(null)}
                      onClick={() => onSelect(d.id)}
                      className="absolute border-2 transition-all focus-visible:outline-none"
                      style={{
                        left: x1,
                        top: y1,
                        width: x2 - x1,
                        height: y2 - y1,
                        borderColor: color,
                        boxShadow: active ? `0 0 0 3px ${color}55` : undefined,
                        backgroundColor: active ? `${color}22` : 'transparent',
                      }}
                    >
                      <span
                        className="absolute -left-0.5 -top-5 rounded-sm px-1 text-[10px] font-semibold text-white"
                        style={{ backgroundColor: color }}
                      >
                        {d.id}
                      </span>
                    </button>
                  )
                })}
            </div>
          </TransformComponent>
        </TransformWrapper>
      </div>

      {showHeatmapLegend && (
        <div className="flex items-center gap-2 text-xs text-muted">
          <span>Anomaly score</span>
          <span className="h-2.5 w-32 rounded-sm" style={{ background: 'linear-gradient(to right, #000080, #00ffff, #ffff00, #ff0000, #800000)' }} />
          <span>low → high</span>
        </div>
      )}

      {usedTypes.length > 0 && (
        <div className="flex flex-wrap gap-3 text-xs text-muted">
          {usedTypes.map((t) => (
            <span key={t} className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: DEFECT_COLORS[t] }} />
              {titleCase(t)}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
