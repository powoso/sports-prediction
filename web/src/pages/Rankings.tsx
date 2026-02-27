import { useState } from 'react'
import clsx from 'clsx'
import { ArrowUpDown, Search } from 'lucide-react'
import { api } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { Card } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

type SortKey = 'elo' | 'team' | 'games'

export default function Rankings({ sport }: { sport: string }) {
  const { data, status, error, refetch } = useApi(
    () => api.eloRankings(sport).then((r) => r.rankings),
    [sport]
  )
  const [sortKey, setSortKey] = useState<SortKey>('elo')
  const [sortAsc, setSortAsc] = useState(false)
  const [search, setSearch] = useState('')

  if (status === 'loading') return <Spinner label="Loading rankings..." />
  if (status === 'error') return <ErrorBox message={error!} onRetry={refetch} />

  const rankings = data ?? []

  const filtered = rankings
    .filter((t) => t.team.toLowerCase().includes(search.toLowerCase()))
    .sort((a, b) => {
      const mul = sortAsc ? 1 : -1
      if (sortKey === 'team') return mul * a.team.localeCompare(b.team)
      return mul * (a[sortKey] - b[sortKey])
    })

  const handleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc(!sortAsc)
    else { setSortKey(key); setSortAsc(false) }
  }

  const avgElo = rankings.length > 0 ? rankings.reduce((s, t) => s + t.elo, 0) / rankings.length : 1500
  const maxElo = Math.max(...rankings.map((t) => t.elo), 1500)
  const minElo = Math.min(...rankings.map((t) => t.elo), 1500)

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-text-primary">Elo Rankings</h2>
          <p className="text-sm text-text-secondary mt-1">
            {sport.toUpperCase()} power rankings ({rankings.length} teams)
          </p>
        </div>
        <div className="relative">
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
          <input
            type="text"
            placeholder="Search teams..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-9 pr-4 py-2 bg-surface-elevated border border-border rounded-lg text-sm text-text-primary placeholder-text-muted focus:outline-none focus:border-accent/50 w-48"
          />
        </div>
      </div>

      {/* Summary strip */}
      <div className="grid grid-cols-3 gap-4">
        <Card className="text-center">
          <p className="text-xs text-text-muted uppercase">Highest</p>
          <p className="text-xl font-bold text-green">{Math.round(maxElo)}</p>
        </Card>
        <Card className="text-center">
          <p className="text-xs text-text-muted uppercase">Average</p>
          <p className="text-xl font-bold text-text-primary">{Math.round(avgElo)}</p>
        </Card>
        <Card className="text-center">
          <p className="text-xs text-text-muted uppercase">Lowest</p>
          <p className="text-xl font-bold text-red">{Math.round(minElo)}</p>
        </Card>
      </div>

      {/* Table */}
      <Card className="overflow-hidden !p-0">
        <table className="w-full">
          <thead>
            <tr className="border-b border-border">
              <th className="px-5 py-3 text-left text-xs font-semibold text-text-muted uppercase w-12">
                #
              </th>
              <SortHeader label="Team" sortKey="team" current={sortKey} asc={sortAsc} onClick={handleSort} />
              <SortHeader label="Elo Rating" sortKey="elo" current={sortKey} asc={sortAsc} onClick={handleSort} />
              <th className="px-5 py-3 text-left text-xs font-semibold text-text-muted uppercase hidden sm:table-cell">
                Elo Bar
              </th>
              <SortHeader label="Games" sortKey="games" current={sortKey} asc={sortAsc} onClick={handleSort} />
              <th className="px-5 py-3 text-left text-xs font-semibold text-text-muted uppercase hidden sm:table-cell">
                vs Avg
              </th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((team, i) => {
              const diff = team.elo - avgElo
              const barWidth = ((team.elo - minElo) / (maxElo - minElo)) * 100

              return (
                <tr
                  key={team.team}
                  className="border-b border-border/50 hover:bg-surface-hover/50 transition-colors"
                  style={{ animationDelay: `${i * 20}ms` }}
                >
                  <td className="px-5 py-3 text-sm font-mono text-text-muted">{i + 1}</td>
                  <td className="px-5 py-3">
                    <span className="text-sm font-bold text-text-primary">{team.team}</span>
                  </td>
                  <td className="px-5 py-3">
                    <span className="text-sm font-mono font-bold text-text-primary">
                      {Math.round(team.elo)}
                    </span>
                  </td>
                  <td className="px-5 py-3 hidden sm:table-cell">
                    <div className="w-32 h-2 bg-surface-hover rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-accent/50 to-accent transition-all duration-500"
                        style={{ width: `${Math.max(barWidth, 3)}%` }}
                      />
                    </div>
                  </td>
                  <td className="px-5 py-3 text-sm text-text-secondary font-mono">{team.games}</td>
                  <td className="px-5 py-3 hidden sm:table-cell">
                    <span
                      className={clsx(
                        'text-xs font-mono font-medium px-2 py-0.5 rounded-full',
                        diff > 30 && 'bg-green/10 text-green',
                        diff >= -30 && diff <= 30 && 'bg-surface-hover text-text-secondary',
                        diff < -30 && 'bg-red/10 text-red'
                      )}
                    >
                      {diff >= 0 ? '+' : ''}{Math.round(diff)}
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </Card>
    </div>
  )
}

function SortHeader({
  label,
  sortKey,
  current,
  asc,
  onClick,
}: {
  label: string
  sortKey: SortKey
  current: SortKey
  asc: boolean
  onClick: (key: SortKey) => void
}) {
  return (
    <th
      className="px-5 py-3 text-left text-xs font-semibold text-text-muted uppercase cursor-pointer hover:text-text-primary transition-colors select-none"
      onClick={() => onClick(sortKey)}
    >
      <span className="flex items-center gap-1">
        {label}
        <ArrowUpDown
          className={clsx('w-3 h-3', current === sortKey ? 'text-accent' : 'opacity-30')}
        />
        {current === sortKey && (
          <span className="text-accent text-[10px]">{asc ? '↑' : '↓'}</span>
        )}
      </span>
    </th>
  )
}
