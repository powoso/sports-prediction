import { useState } from 'react'
import clsx from 'clsx'
import { Filter, ArrowUpRight, ArrowDownRight, Minus } from 'lucide-react'
import { api, type EdgeItem } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { Card, StatCard } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

type FilterMode = 'all' | 'positive' | 'negative'

export default function Edges({ sport }: { sport: string }) {
  const { data, status, error, refetch } = useApi(
    () => api.scanEdges(sport).then((r) => r.edges),
    [sport]
  )
  const [filter, setFilter] = useState<FilterMode>('all')
  const [minEdge, setMinEdge] = useState(0)

  if (status === 'loading') return <Spinner label="Scanning for edges..." />
  if (status === 'error') return <ErrorBox message={error!} onRetry={refetch} />

  const edges = (data ?? [])
    .filter((e) => {
      if (filter === 'positive' && e.edge <= 0) return false
      if (filter === 'negative' && e.edge >= 0) return false
      return Math.abs(e.edge) >= minEdge / 100
    })
    .sort((a, b) => Math.abs(b.edge) - Math.abs(a.edge))

  const positiveCount = (data ?? []).filter((e) => e.edge > 0).length
  const negativeCount = (data ?? []).filter((e) => e.edge < 0).length
  const avgAbsEdge =
    edges.length > 0 ? edges.reduce((s, e) => s + Math.abs(e.edge), 0) / edges.length : 0

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-text-primary">Edge Scanner</h2>
        <p className="text-sm text-text-secondary mt-1">
          Model vs. market probability divergences
        </p>
      </div>

      {/* Summary */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <StatCard
          label="Positive Edges"
          value={positiveCount}
          sub="Model > Market"
          trend="up"
          icon={<ArrowUpRight className="w-5 h-5" />}
        />
        <StatCard
          label="Negative Edges"
          value={negativeCount}
          sub="Market > Model"
          trend="down"
          icon={<ArrowDownRight className="w-5 h-5" />}
        />
        <StatCard
          label="Avg |Edge|"
          value={`${(avgAbsEdge * 100).toFixed(1)}%`}
          sub={`${edges.length} total edges`}
          icon={<Minus className="w-5 h-5" />}
        />
      </div>

      {/* Filters */}
      <Card className="flex flex-wrap items-center gap-4">
        <div className="flex items-center gap-2">
          <Filter className="w-4 h-4 text-text-muted" />
          <span className="text-xs text-text-muted uppercase font-semibold">Signal</span>
        </div>
        <div className="flex gap-1">
          {(['all', 'positive', 'negative'] as FilterMode[]).map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={clsx(
                'px-3 py-1.5 rounded-md text-xs font-medium capitalize transition-all',
                filter === f
                  ? 'bg-accent text-white'
                  : 'bg-surface-hover text-text-secondary hover:text-text-primary'
              )}
            >
              {f}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2 ml-auto">
          <span className="text-xs text-text-muted">Min edge:</span>
          <input
            type="range"
            min={0}
            max={15}
            step={1}
            value={minEdge}
            onChange={(e) => setMinEdge(Number(e.target.value))}
            className="w-24 accent-accent"
          />
          <span className="text-xs font-mono text-text-primary w-8">{minEdge}%</span>
        </div>
      </Card>

      {/* Edge cards */}
      <div className="space-y-3">
        {edges.length === 0 && (
          <div className="text-center py-16">
            <p className="text-text-muted text-sm">No edges match current filters</p>
          </div>
        )}
        {edges.map((edge, i) => (
          <EdgeRow key={i} edge={edge} />
        ))}
      </div>
    </div>
  )
}

function EdgeRow({ edge }: { edge: EdgeItem }) {
  const isPositive = edge.edge > 0
  const absEdge = Math.abs(edge.edge) * 100

  return (
    <Card hover className="flex items-center gap-4">
      {/* Signal badge */}
      <div
        className={clsx(
          'w-10 h-10 rounded-lg flex items-center justify-center shrink-0',
          isPositive ? 'bg-green/10' : 'bg-red/10'
        )}
      >
        {isPositive ? (
          <ArrowUpRight className="w-5 h-5 text-green" />
        ) : (
          <ArrowDownRight className="w-5 h-5 text-red" />
        )}
      </div>

      {/* Game info */}
      <div className="flex-1 min-w-0">
        <p className="text-sm font-bold text-text-primary truncate">
          {edge.away_team} @ {edge.home_team}
        </p>
        <p className="text-xs text-text-muted mt-0.5">
          {edge.platform} &middot; {edge.signal}
        </p>
      </div>

      {/* Probabilities */}
      <div className="hidden sm:flex items-center gap-6 text-center">
        <div>
          <p className="text-[10px] text-text-muted uppercase">Model</p>
          <p className="text-sm font-mono font-bold text-text-primary">
            {(edge.model_prob * 100).toFixed(1)}%
          </p>
        </div>
        <div>
          <p className="text-[10px] text-text-muted uppercase">Market</p>
          <p className="text-sm font-mono font-bold text-text-secondary">
            {(edge.market_prob * 100).toFixed(1)}%
          </p>
        </div>
      </div>

      {/* Edge value */}
      <div
        className={clsx(
          'px-3 py-1.5 rounded-lg text-sm font-mono font-bold',
          isPositive ? 'bg-green/10 text-green' : 'bg-red/10 text-red'
        )}
      >
        {isPositive ? '+' : '-'}{absEdge.toFixed(1)}%
      </div>

      {/* Confidence */}
      <div className="w-16 text-right">
        <div className="inline-flex items-center gap-1">
          <div className="w-8 h-1.5 bg-surface-hover rounded-full overflow-hidden">
            <div
              className={clsx(
                'h-full rounded-full',
                edge.confidence > 0.7 ? 'bg-green' : edge.confidence > 0.4 ? 'bg-amber' : 'bg-red'
              )}
              style={{ width: `${edge.confidence * 100}%` }}
            />
          </div>
          <span className="text-[10px] text-text-muted">{(edge.confidence * 100).toFixed(0)}%</span>
        </div>
      </div>
    </Card>
  )
}
