import { useState } from 'react'
import clsx from 'clsx'
import { ChevronRight } from 'lucide-react'
import { api, type Matchup, type MatchupPrediction } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { Card } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

export default function Predictions({ sport }: { sport: string }) {
  const { data, status, error, refetch } = useApi(
    () => api.matchups(sport).then((r) => r.matchups),
    [sport]
  )
  const [selected, setSelected] = useState<Matchup | null>(null)

  if (status === 'loading') return <Spinner label="Loading predictions..." />
  if (status === 'error') return <ErrorBox message={error!} onRetry={refetch} />

  const matchups = data ?? []

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-text-primary">Predictions</h2>
        <p className="text-sm text-text-secondary mt-1">
          {sport.toUpperCase()} matchup win probabilities ({matchups.length} games)
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {matchups.map((m) => (
          <MatchupCard
            key={`${m.home_team}-${m.away_team}`}
            matchup={m}
            isSelected={selected?.home_team === m.home_team && selected?.away_team === m.away_team}
            onSelect={() => setSelected(m)}
          />
        ))}
      </div>

      {/* Detail panel */}
      {selected && <DetailPanel matchup={selected} onClose={() => setSelected(null)} />}
    </div>
  )
}

function MatchupCard({
  matchup,
  isSelected,
  onSelect,
}: {
  matchup: Matchup
  isSelected: boolean
  onSelect: () => void
}) {
  const homeWin = matchup.home_win_prob * 100
  const awayWin = matchup.away_win_prob * 100
  const homeFav = matchup.home_win_prob >= 0.5

  return (
    <Card
      hover
      className={clsx(
        'cursor-pointer transition-all',
        isSelected && '!border-accent/40 shadow-lg shadow-accent/10'
      )}
    >
      <div onClick={onSelect}>
        {/* Teams */}
        <div className="flex items-center justify-between">
          <div className="flex-1">
            <div className="flex items-center gap-2">
              <span
                className={clsx(
                  'text-sm font-bold',
                  homeFav ? 'text-green' : 'text-text-primary'
                )}
              >
                {matchup.home_name || matchup.home_team}
              </span>
              <span className="text-[10px] text-text-muted px-1.5 py-0.5 rounded bg-surface-hover">
                HOME
              </span>
            </div>
            <p className="text-xs text-text-muted mt-0.5">{matchup.home_city}</p>
          </div>
          <div className="text-center px-4">
            <span className="text-xs text-text-muted">vs</span>
          </div>
          <div className="flex-1 text-right">
            <span
              className={clsx(
                'text-sm font-bold',
                !homeFav ? 'text-green' : 'text-text-primary'
              )}
            >
              {matchup.away_name || matchup.away_team}
            </span>
            <p className="text-xs text-text-muted mt-0.5">{matchup.away_city}</p>
          </div>
        </div>

        {/* Probability bar */}
        <div className="mt-4">
          <div className="flex items-center justify-between text-xs mb-1.5">
            <span className={clsx('font-bold', homeFav ? 'text-green' : 'text-text-secondary')}>
              {homeWin.toFixed(1)}%
            </span>
            <span className={clsx('font-bold', !homeFav ? 'text-green' : 'text-text-secondary')}>
              {awayWin.toFixed(1)}%
            </span>
          </div>
          <div className="h-2 bg-surface-hover rounded-full overflow-hidden flex">
            <div
              className="h-full bg-gradient-to-r from-accent to-accent-bright transition-all duration-500"
              style={{ width: `${homeWin}%` }}
            />
            <div
              className="h-full bg-gradient-to-l from-cyan to-cyan/60 transition-all duration-500"
              style={{ width: `${awayWin}%` }}
            />
          </div>
        </div>

        {/* Spread + confidence */}
        <div className="flex items-center justify-between mt-3 pt-3 border-t border-border/50">
          <div className="flex items-center gap-4">
            <div>
              <span className="text-[10px] text-text-muted uppercase">Spread</span>
              <p className="text-xs font-mono font-bold text-text-primary">
                {matchup.spread > 0 ? '+' : ''}{matchup.spread.toFixed(1)}
              </p>
            </div>
            <div>
              <span className="text-[10px] text-text-muted uppercase">Confidence</span>
              <p className="text-xs font-mono font-bold text-text-primary">
                {(matchup.confidence * 100).toFixed(0)}%
              </p>
            </div>
          </div>
          <ChevronRight className="w-4 h-4 text-text-muted" />
        </div>
      </div>
    </Card>
  )
}

function DetailPanel({
  matchup,
  onClose,
}: {
  matchup: Matchup & Partial<MatchupPrediction>
  onClose: () => void
}) {
  return (
    <Card className="animate-slide-up">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-sm font-semibold text-text-primary">Matchup Detail</h3>
        <button
          onClick={onClose}
          className="text-xs text-text-muted hover:text-text-primary transition-colors"
        >
          Close
        </button>
      </div>

      <div className="grid grid-cols-3 gap-4 text-center">
        <div>
          <p className="text-lg font-bold text-text-primary">{matchup.home_team}</p>
          <p className="text-xs text-text-muted">Home</p>
          <p className="text-2xl font-bold text-green mt-2">
            {(matchup.home_win_prob * 100).toFixed(1)}%
          </p>
          {matchup.home_elo && (
            <p className="text-xs text-text-secondary mt-1">
              Elo: {Math.round(matchup.home_elo)}
            </p>
          )}
        </div>
        <div className="flex flex-col items-center justify-center">
          <div className="w-10 h-10 rounded-full bg-surface-hover flex items-center justify-center">
            <span className="text-xs font-bold text-text-muted">VS</span>
          </div>
          <p className="text-xs text-text-muted mt-2">
            Spread: <span className="font-mono text-text-primary">{matchup.spread > 0 ? '+' : ''}{matchup.spread.toFixed(1)}</span>
          </p>
        </div>
        <div>
          <p className="text-lg font-bold text-text-primary">{matchup.away_team}</p>
          <p className="text-xs text-text-muted">Away</p>
          <p className="text-2xl font-bold text-cyan mt-2">
            {(matchup.away_win_prob * 100).toFixed(1)}%
          </p>
          {matchup.away_elo && (
            <p className="text-xs text-text-secondary mt-1">
              Elo: {Math.round(matchup.away_elo)}
            </p>
          )}
        </div>
      </div>
    </Card>
  )
}
