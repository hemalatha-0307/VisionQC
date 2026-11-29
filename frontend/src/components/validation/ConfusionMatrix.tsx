export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const max = Math.max(1, ...matrix.flat())

  return (
    <div className="overflow-x-auto">
      <table className="border-collapse text-xs">
        <thead>
          <tr>
            <th className="p-1" />
            {labels.map((l) => (
              <th key={l} className="p-1 text-center font-medium text-muted">
                {l.slice(0, 4)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th className="p-1 text-right font-medium text-muted">{labels[i].slice(0, 4)}</th>
              {row.map((v, j) => (
                <td
                  key={j}
                  className="h-8 w-8 border border-border text-center font-mono"
                  style={{ backgroundColor: `rgba(180,99,46,${v / max})`, color: v / max > 0.5 ? '#fff' : '#0F172A' }}
                >
                  {v}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
