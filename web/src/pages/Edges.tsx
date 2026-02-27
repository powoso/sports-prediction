import { useState } from 'react'
import clsx from 'clsx'
import { TrendingUp, TrendingDown, Filter, AlertTriangle } from 'lucide-react'
import { api } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { Card } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

type EdgeFilter = 'all' | 'positive' | 'negative'

export default function Edges({ sport }: { sport: string }) {
  const { data, status, error, refetch } = useApi(
    () => api.scanEdges(sport),
    [sport]
  )
  const [filter, setFilter] = useState<EdgeFilter>('all')
  const [minEdge, setMinEdge] = useState(0.03)

  if (status === 'loading') return <Spinner label="Scanning edges..." />
  if (status === 'error') return <ErrorBox message={error!} onRetry={refetch} />

  const edges = (data?.edges ?? [])
    .filter((e) => {
      if (filter === 'positive' && e.edge < 0) return false
      if (filter === 'negative' && e.edge > 0) return false
      return Math.abs(e.edge) >= minEdge
    })
    .sort((a, b) => Math.abs(b.edge) - Math.abs(a.edge))

  const summary = data?.summary as { total_edges: number; avg_edge: number; max_edge: number; positive_edges: number } | undefined

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-4">
        <div>
          <h2 className="text-2xl font-bold text-text-primary">Edge Scanner</h2>
          <p className="text-sm text-text-secondary mt-1">{sport.toUpperCase()} model vs market ({edges.length} edges found)</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex rounded-lg overflow-hidden border border-border">
            {(['all', 'positive', 'negative'] as EdgeFilter[]).map((f) => (
              <button key={f} onClick={() => setFilter(f)}
                className={clsx('px-3 py-1.5 text-xs font-medium transition-colors capitalize',
                  filter === f ? 'bg-accent text-white' : 'bg-surface-elevated text-text-secondary hover:text-text-primary'
                )}>{f}</button>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <Filter className="w-3.5 h-3.5 text-text-muted" />
            <input type="range" min={0} max={0.2} step={0.01} value={minEdge} onChange={(e) => setMinEdge(Number(e.target.value))}
              className="w-20 accent-accent" />
            <span className="text-xs text-text-muted font-mono w-10">{(minEdge * 100).toFixed(0)}%</span>
          </div>
        </div>
      </div>

      {summary && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <Card className="text-center"><p className="text-xs text-text-muted uppercase">Total Edges</p><p className="text-xl font-bold text-text-primary">{summary.total_edges}</p></Card>
          <Card className="text-center"><p className="text-xs text-text-muted uppercase">Avg Edge</p><p className="text-xl font-bold text-accent">{(summary.avg_edge * 100).toFixed(1)}%</p></Card>
          <Card className="text-center"><p className="text-xs text-text-muted uppercase">Max Edge</p><p className="text-xl font-bold text-green">{(summary.max_edge * 100).toFixed(1)}%</p></Card>
          <Card className="text-center"><p className="text-xs text-text-muted uppercase">Positive</p><p className="text-xl font-bold text-cyan">{summary.positive_edges}</p></Card>
        </div>
      )}

      <Card className="overflow-hidden !p-0">
        {edges.length === 0 ? (
          <div className="p-8 text-center text-text-muted">
            <AlertTriangle className="w-8 h-8 mx-auto mb-2 opacity-50" />
            <p>No edges found matching filters</p>
          </div>
        ) : (
          <div className="divide-y divide-border/50">
            {edges.map((edge, i) => (
              <EdgeRow key={i} edge={edge} />
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}

function EdgeRow({ edge }: { edge: { game: string; home_team: string; away_team: string; model_prob: number; market_prob: number; edge: number; confidence: number; signal: string } }) {
  const isPositive = edge.edge > 0
  return (
    <div className="flex items-center gap-4 px-5 py-3 hover:bg-surface-hover/50 transition-colors">
      <div className={clsx('w-8 h-8 rounded-full flex items-center justify-center', isPositive ? 'bg-green/10' : 'bg-red/10')}>
        {isPositive ? <TrendingUp className="w-4 h-4 text-green" /> : <TrendingDown className="w-4 h-4 text-red" />}
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-sm font-bold text-text-primary truncate">{edge.game}</p>
        <p className="text-xs text-text-muted">{edge.signal}</p>
      </div>
      <div className="text-right">
        <p className="text-xs text-text-muted">Model</p>
        <p className="text-sm font-mono font-bold text-text-primary">{(edge.model_prob * 100).toFixed(1)}%</p>
      </div>
      <div className="text-right">
        <p className="text-xs text-text-muted">Market</p>
        <p className="text-sm font-mono text-text-secondary">{(edge.market_prob * 100).toFixed(1)}%</p>
      </div>
      <div className="text-right w-16">
        <p className={clsx('text-sm font-mono font-bold', isPositive ? 'text-green' : 'text-red')}>
          {isPositive ? '+' : ''}{(edge.edge * 100).toFixed(1)}%
        </p>
      </div>
      <div className="w-24 hidden sm:block">
        <div className="w-full h-1.5 bg-surface-hover rounded-full overflow-hidden">
          <div className="h-full rounded-full bg-gradient-to-r from-accent/50 to-accent" style={{ width: `${Math.min(edge.confidence * 100, 100)}%` }} />
        </div>
      </div>
    </div>
  )
}
