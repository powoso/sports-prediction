import { useState } from 'react'
import clsx from 'clsx'
import { ChevronDown, ChevronUp, Trophy } from 'lucide-react'
import { api } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { Card } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

export default function Predictions({ sport }: { sport: string }) {
  const { data, status, error, refetch } = useApi(
    () => api.matchups(sport),
    [sport]
  )
  const [expanded, setExpanded] = useState<string | null>(null)

  if (status === 'loading') return <Spinner label="Loading predictions..." />
  if (status === 'error') return <ErrorBox message={error!} onRetry={refetch} />

  const matchups = data?.matchups ?? []

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-text-primary">Predictions</h2>
        <p className="text-sm text-text-secondary mt-1">
          {sport.toUpperCase()} matchup probabilities ({matchups.length} games)
        </p>
      </div>
      <div className="grid gap-4">
        {matchups.map((m) => (
          <MatchupCard
            key={m.game_id}
            matchup={m}
            isExpanded={expanded === m.game_id}
            onToggle={() => setExpanded(expanded === m.game_id ? null : m.game_id)}
          />
        ))}
        {matchups.length === 0 && (
          <Card>
            <p className="text-center text-text-muted py-6">No upcoming matchups found</p>
          </Card>
        )}
      </div>
    </div>
  )
}

interface Matchup {
  game_id: string
  home_team: string
  away_team: string
  home_win_prob: number
  away_win_prob: number
  predicted_spread?: number
  confidence?: number
  home_elo?: number
  away_elo?: number
  home_name?: string
  away_name?: string
}

function MatchupCard({ matchup: m, isExpanded, onToggle }: { matchup: Matchup; isExpanded: boolean; onToggle: () => void }) {
  const homeWins = m.home_win_prob > 0.5
  const homePct = Math.round(m.home_win_prob * 100)
  const awayPct = Math.round(m.away_win_prob * 100)

  return (
    <Card className="!p-0 overflow-hidden">
      <button onClick={onToggle} className="w-full text-left px-5 py-4 flex items-center gap-4 hover:bg-surface-hover/30 transition-colors">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className={clsx('text-sm font-bold', homeWins ? 'text-text-primary' : 'text-text-secondary')}>{m.home_name || m.home_team}</span>
            {homeWins && <Trophy className="w-3.5 h-3.5 text-yellow-500" />}
            <span className="text-[10px] font-medium text-accent bg-accent/10 px-1.5 py-0.5 rounded">HOME</span>
          </div>
          <div className="flex items-center gap-2 mt-1">
            <span className={clsx('text-sm font-bold', !homeWins ? 'text-text-primary' : 'text-text-secondary')}>{m.away_name || m.away_team}</span>
            {!homeWins && <Trophy className="w-3.5 h-3.5 text-yellow-500" />}
          </div>
        </div>
        <div className="w-48">
          <div className="flex justify-between text-xs font-mono mb-1">
            <span className="text-accent">{homePct}%</span>
            <span className="text-cyan">{awayPct}%</span>
          </div>
          <div className="h-2 bg-surface-hover rounded-full overflow-hidden flex">
            <div className="h-full bg-accent rounded-l-full transition-all duration-500" style={{ width: `${homePct}%` }} />
            <div className="h-full bg-cyan rounded-r-full transition-all duration-500" style={{ width: `${awayPct}%` }} />
          </div>
        </div>
        {isExpanded ? <ChevronUp className="w-4 h-4 text-text-muted" /> : <ChevronDown className="w-4 h-4 text-text-muted" />}
      </button>
      {isExpanded && <DetailPanel matchup={m} />}
    </Card>
  )
}

function DetailPanel({ matchup: m }: { matchup: Matchup }) {
  return (
    <div className="px-5 py-3 border-t border-border/50 bg-surface-hover/20">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-center">
        {m.predicted_spread != null && (
          <div>
            <p className="text-xs text-text-muted uppercase">Spread</p>
            <p className="text-sm font-mono font-bold text-text-primary">
              {m.predicted_spread > 0 ? '+' : ''}{m.predicted_spread.toFixed(1)}
            </p>
          </div>
        )}
        {m.home_elo != null && (
          <div>
            <p className="text-xs text-text-muted uppercase">Home Elo</p>
            <p className="text-sm font-mono font-bold text-text-primary">{Math.round(m.home_elo)}</p>
          </div>
        )}
        {m.away_elo != null && (
          <div>
            <p className="text-xs text-text-muted uppercase">Away Elo</p>
            <p className="text-sm font-mono font-bold text-text-primary">{Math.round(m.away_elo)}</p>
          </div>
        )}
        {m.confidence != null && (
          <div>
            <p className="text-xs text-text-muted uppercase">Confidence</p>
            <p className="text-sm font-mono font-bold text-accent">{(m.confidence * 100).toFixed(0)}%</p>
          </div>
        )}
      </div>
    </div>
  )
}
