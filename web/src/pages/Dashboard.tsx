import { Trophy, TrendingUp, Target, BarChart3 } from 'lucide-react'
import { api, type EloRanking } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { StatCard, Card } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

export default function Dashboard({ sport }: { sport: string }) {
  const rankings = useApi(() => api.eloRankings(sport).then((r) => r.rankings), [sport])
  const summary = useApi(() => api.edgeSummary(), [])

  if (rankings.status === 'loading') return <Spinner label="Loading dashboard..." />
  if (rankings.status === 'error') return <ErrorBox message={rankings.error!} onRetry={rankings.refetch} />

  const top = rankings.data?.slice(0, 10) ?? []
  const sumData = summary.data

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-text-primary">Dashboard</h2>
        <p className="text-sm text-text-secondary mt-1">
          {sport.toUpperCase()} prediction system overview
        </p>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Teams Rated"
          value={rankings.data?.length ?? 0}
          sub={`${sport.toUpperCase()} Elo system`}
          icon={<Trophy className="w-5 h-5" />}
        />
        <StatCard
          label="Top Elo"
          value={top[0] ? Math.round(top[0].elo) : '—'}
          sub={top[0]?.team ?? ''}
          icon={<BarChart3 className="w-5 h-5" />}
          trend="up"
        />
        <StatCard
          label="Edges Found"
          value={sumData?.edges_found ?? '—'}
          sub={sumData ? `${sumData.total_scanned} games scanned` : ''}
          icon={<TrendingUp className="w-5 h-5" />}
        />
        <StatCard
          label="Avg Edge"
          value={sumData ? `${(sumData.avg_edge * 100).toFixed(1)}%` : '—'}
          sub={sumData ? `Best: ${(sumData.best_edge * 100).toFixed(1)}%` : ''}
          icon={<Target className="w-5 h-5" />}
          trend="up"
        />
      </div>

      {/* Top 10 teams */}
      <Card>
        <h3 className="text-sm font-semibold text-text-primary mb-4">
          Top 10 {sport.toUpperCase()} Teams by Elo
        </h3>
        <div className="space-y-2">
          {top.map((team: EloRanking, i: number) => (
            <TopTeamRow key={team.team} rank={i + 1} team={team} maxElo={top[0]?.elo ?? 1600} />
          ))}
        </div>
      </Card>

      {/* Platform breakdown */}
      {sumData?.by_platform && (
        <Card>
          <h3 className="text-sm font-semibold text-text-primary mb-4">Edge by Platform</h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {Object.entries(sumData.by_platform).map(([platform, data]) => (
              <div
                key={platform}
                className="bg-surface-hover/50 rounded-lg p-4 border border-border"
              >
                <p className="text-xs text-text-muted uppercase font-semibold">{platform}</p>
                <p className="text-xl font-bold text-text-primary mt-1">{data.edges}</p>
                <p className="text-xs text-text-secondary">
                  Avg edge: {(data.avg_edge * 100).toFixed(1)}%
                </p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}

function TopTeamRow({
  rank,
  team,
  maxElo,
}: {
  rank: number
  team: EloRanking
  maxElo: number
}) {
  const pct = ((team.elo - 1300) / (maxElo - 1300)) * 100

  return (
    <div className="flex items-center gap-3 group">
      <span className="w-6 text-right text-xs font-mono text-text-muted">{rank}</span>
      <span className="w-12 text-sm font-bold text-text-primary">{team.team}</span>
      <div className="flex-1 h-6 bg-surface-hover rounded-full overflow-hidden">
        <div
          className="h-full bg-gradient-to-r from-accent/60 to-accent rounded-full transition-all duration-700 flex items-center justify-end pr-2"
          style={{ width: `${Math.max(pct, 8)}%` }}
        >
          <span className="text-[10px] font-mono text-white/90">{Math.round(team.elo)}</span>
        </div>
      </div>
      <span className="w-16 text-right text-xs text-text-secondary">{team.games}g</span>
    </div>
  )
}
