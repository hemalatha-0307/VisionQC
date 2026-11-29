import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { getValidationDatasets, type DatasetMetrics } from '@/api/validation'
import { KpiCard } from '@/components/dashboard/KpiCard'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ConfusionMatrix } from '@/components/validation/ConfusionMatrix'
import { DEFECT_COLORS } from '@/constants/colors'
import { formatMs, titleCase } from '@/lib/utils'

const PRODUCT_GROUPS = [
  { id: 'pcb', name: 'PCB', datasetIds: ['arduino_uno', 'deeppcb'] },
  { id: 'labels', name: 'Labels', datasetIds: ['labels'] },
  { id: 'object', name: 'Objects', datasetIds: ['bottle_anomaly', 'metal_nut_anomaly'] },
] as const

export default function ValidationPage() {
  const { data: allDatasets, isLoading } = useQuery({ queryKey: ['validation'], queryFn: getValidationDatasets })

  if (isLoading || !allDatasets) {
    return <Skeleton className="h-96 w-full" />
  }

  return (
    <div className="flex flex-col gap-4">
      <Tabs defaultValue={PRODUCT_GROUPS[0].id}>
        <TabsList>
          {PRODUCT_GROUPS.map((g) => (
            <TabsTrigger key={g.id} value={g.id}>
              {g.name}
            </TabsTrigger>
          ))}
        </TabsList>

        {PRODUCT_GROUPS.map((group) => {
          const datasets = allDatasets.filter((d) => group.datasetIds.includes(d.id as never))
          return (
            <TabsContent key={group.id} value={group.id}>
              <ValidationDatasetTabs datasets={datasets} />
            </TabsContent>
          )
        })}
      </Tabs>

      <p className="text-xs text-muted">Measured on held-out test data.</p>
    </div>
  )
}

function ValidationDatasetTabs({ datasets }: { datasets: DatasetMetrics[] }) {
  if (datasets.length === 0) {
    return <p className="py-8 text-center text-sm text-muted">No datasets for this product yet.</p>
  }

  return (
    <div className="flex flex-col gap-4">
      <Tabs defaultValue={datasets[0].id}>
        <TabsList>
          {datasets.map((d) => (
            <TabsTrigger key={d.id} value={d.id}>
              {d.name}
            </TabsTrigger>
          ))}
        </TabsList>

        {datasets.map((d) => (
          <TabsContent key={d.id} value={d.id}>
            {!d.available ? (
              <div className="flex flex-col items-center gap-2 py-16 text-center text-muted">
                <p className="text-sm font-medium text-text">{d.note ?? `${d.name} validation is coming soon.`}</p>
                <p className="text-xs">Metrics will appear once this pipeline is connected.</p>
              </div>
            ) : (
              <div className="flex flex-col gap-6">
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                  <KpiCard label="Precision" value={d.precision.toFixed(2)} />
                  <KpiCard label="Recall" value={d.recall.toFixed(2)} />
                  <KpiCard label="F1" value={d.f1.toFixed(2)} />
                  <KpiCard label="Board accuracy" value={`${(d.board_accuracy * 100).toFixed(0)}%`} />
                  <KpiCard label="Avg time" value={formatMs(d.avg_time_ms)} />
                </div>

                {d.image_auroc !== undefined && (
                  <Card>
                    <CardHeader>
                      <CardTitle>Anomaly detection (PatchCore)</CardTitle>
                    </CardHeader>
                    <CardContent className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                      <KpiCard label="Image AUROC" value={d.image_auroc.toFixed(3)} />
                      <KpiCard label="Pixel AUROC" value={(d.pixel_auroc ?? 0).toFixed(3)} />
                      <KpiCard label="Region hit rate" value={d.region_hit_rate != null ? `${(d.region_hit_rate * 100).toFixed(0)}%` : '—'} />
                      <KpiCard label="Type accuracy" value={d.type_accuracy != null ? `${(d.type_accuracy * 100).toFixed(0)}%` : '—'} />
                      <KpiCard label="False alarms / good image" value={d.false_alarms_per_good_image != null ? d.false_alarms_per_good_image.toFixed(2) : '—'} />
                      <KpiCard label="Full-test-set image AUROC" value={(d.full_test_set_image_auroc ?? 0).toFixed(3)} />
                    </CardContent>
                  </Card>
                )}

                {d.held_out && (
                  <Card>
                    <CardHeader>
                      <CardTitle>Held-out {d.held_out.board_ids.length > 0 ? `boards (${d.held_out.board_ids.length})` : '(images 11-20, never tuned on)'}</CardTitle>
                    </CardHeader>
                    <CardContent className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                      <KpiCard label="Precision" value={d.held_out.precision.toFixed(2)} />
                      <KpiCard label="Recall" value={d.held_out.recall.toFixed(2)} />
                      <KpiCard label="F1" value={d.held_out.f1.toFixed(2)} />
                      <KpiCard label="Board accuracy" value={`${(d.held_out.board_accuracy * 100).toFixed(0)}%`} />
                    </CardContent>
                  </Card>
                )}

                {d.unseen && (
                  <Card>
                    <CardHeader>
                      <CardTitle>Unseen (final check set, never tuned on)</CardTitle>
                    </CardHeader>
                    <CardContent className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                      <KpiCard label="Precision" value={d.unseen.precision.toFixed(2)} />
                      <KpiCard label="Recall" value={d.unseen.recall.toFixed(2)} />
                      <KpiCard label="F1" value={d.unseen.f1.toFixed(2)} />
                      <KpiCard label="Label accuracy" value={`${(d.unseen.board_accuracy * 100).toFixed(0)}%`} />
                    </CardContent>
                  </Card>
                )}

                <Card>
                  <CardHeader>
                    <CardTitle>F1 by defect type</CardTitle>
                  </CardHeader>
                  <CardContent className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={d.per_type_f1.map((p) => ({ ...p, label: titleCase(p.type) }))}>
                        <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" vertical={false} />
                        <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Bar dataKey="f1" radius={[4, 4, 0, 0]}>
                          {d.per_type_f1.map((p) => (
                            <Cell key={p.type} fill={DEFECT_COLORS[p.type as keyof typeof DEFECT_COLORS]} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <Card>
                    <CardHeader>
                      <CardTitle>Confusion matrix</CardTitle>
                    </CardHeader>
                    <CardContent>
                      <ConfusionMatrix labels={d.confusion_labels} matrix={d.confusion_matrix} />
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardTitle>Robustness</CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-2">
                      {d.robustness.map((r) => (
                        <div key={r.condition} className="flex items-center justify-between text-sm">
                          <span className="text-muted">{r.condition}</span>
                          <span className="font-mono">{r.f1.toFixed(2)}</span>
                        </div>
                      ))}
                      <div className="mt-3 border-t border-border pt-3">
                        <p className="mb-1 text-xs text-muted">Operator feedback</p>
                        <div className="flex gap-4 text-sm">
                          <span>Confirmed: <span className="font-mono text-pass">{d.operator_confirmed_pct}%</span></span>
                          <span>False alarm: <span className="font-mono text-warn">{d.operator_false_alarm_pct}%</span></span>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </div>
              </div>
            )}
          </TabsContent>
        ))}
      </Tabs>

      <p className="text-xs text-muted">Measured on held-out test data.</p>
    </div>
  )
}
