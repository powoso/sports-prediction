import { useState } from 'react'
import clsx from 'clsx'
import {
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  ScatterChart, Scatter, ReferenceLine,
} from 'recharts'
import { Play, CheckCircle, XCircle } from 'lucide-react'
import { api, type BacktestResult } from '../lib/api'
import { useApi } from '../hooks/useApi'
import { Card, StatCard } from '../components/Card'
import Spinner, { ErrorBox } from '../components/Spinner'

export default function Backtest() {
  const [seasons, setSeasons] = useState('2021-2024')
  const { data, status, error, refetch } = useApi(
    () => api.backtest(seasons),
    [seasons]
  )

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-text-primary">Backtest</h2>
          <p className="text-sm text-text-secondary mt-1">
            NFL Elo model historical validation
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={seasons}
            onChange={(e) => setSeasons(e.target.value)}
            placeholder="2020-2024"
            className="px-3 py-2 bg-surface-elevated border border-border rounded-lg text-sm text-text-primary placeholder-text-muted focus:outline-none focus:border-accent/50 w-32 font-mono"
          />
          <button
            onClick={refetch}
            disabled={status === 'loading'}
            className="flex items-center gap-2 px-4 py-2 bg-accent text-white rounded-lg text-sm font-medium hover:bg-accent-bright transition-colors disabled:opacity-50"
          >
            <Play className="w-4 h-4" />
            Run
          </button>
        </div>
      </div>

      {status === 'loading' && <Spinner label="Running backtest (downloading real NFL data)..." />}
      {status === 'error' && <ErrorBox message={error!} onRetry={refetch} />}

      {data && <BacktestResults result={data} />}
    </div>
  )
}

function BacktestResults({ result }: { result: BacktestResult }) {
  return (
    <div className="space-y-6 animate-fade-in">
      {/* Key metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <StatCard
          label="Brier Score"
          value={result.brier_score.toFixed(4)}
          sub={result.brier_score < 0.22 ? 'Better than market' : 'Needs improvement'}
          trend={result.brier_score < 0.22 ? 'up' : 'down'}
        />
        <StatCard
          label="Accuracy"
          value={`${(result.accuracy * 100).toFixed(1)}%`}
          sub={`${result.total_games} games`}
          trend={result.accuracy > 0.6 ? 'up' : 'neutral'}
        />
        <StatCard
          label="Seasons"
          value={result.seasons.length}
          sub={`${result.seasons[0]}–${result.seasons[result.seasons.length - 1]}`}
        />
        <StatCard
          label="Total Games"
          value={result.total_games}
          sub="Out-of-sample"
        />
      </div>

      {/* Calibration Curve */}
      <Card>
        <h3 className="text-sm font-semibold text-text-primary mb-4">Calibration Curve</h3>
        <p className="text-xs text-text-secondary mb-4">
          Predicted probability vs. actual win rate — closer to diagonal = better calibrated
        </p>
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e1e2e" />
            <XAxis
              dataKey="predicted"
              type="number"
              domain={[0, 1]}
              tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
              label={{ value: 'Predicted', position: 'bottom', fill: '#8888a0', fontSize: 11 }}
              stroke="#555570"
              tick={{ fontSize: 10, fill: '#8888a0' }}
            />
            <YAxis
              dataKey="actual"
              type="number"
              domain={[0, 1]}
              tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
              label={{ value: 'Actual', angle: -90, position: 'insideLeft', fill: '#8888a0', fontSize: 11 }}
              stroke="#555570"
              tick={{ fontSize: 10, fill: '#8888a0' }}
            />
            <Tooltip
              content={({ payload }) => {
                if (!payload?.length) return null
                const d = payload[0].payload
                return (
                  <div className="glass rounded-lg px-3 py-2 text-xs">
                    <p className="text-text-primary font-medium">
                      Predicted: {(d.predicted * 100).toFixed(0)}%
                    </p>
                    <p className="text-text-secondary">
                      Actual: {(d.actual * 100).toFixed(1)}%
                    </p>
                    <p className="text-text-muted">{d.count} games</p>
                  </div>
                )
              }}
            />
            <ReferenceLine
              segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
              stroke="#555570"
              strokeDasharray="4 4"
            />
            <Scatter
              data={result.calibration_curve}
              fill="#6366f1"
              stroke="#818cf8"
              strokeWidth={1}
              r={6}
            />
          </ScatterChart>
        </ResponsiveContainer>
      </Card>

      {/* Season-by-season */}
      <Card>
        <h3 className="text-sm font-semibold text-text-primary mb-4">Season Metrics</h3>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-border">
                <th className="px-4 py-2 text-left text-xs text-text-muted font-semibold">Season</th>
                <th className="px-4 py-2 text-left text-xs text-text-muted font-semibold">Brier</th>
                <th className="px-4 py-2 text-left text-xs text-text-muted font-semibold">Accuracy</th>
                <th className="px-4 py-2 text-left text-xs text-text-muted font-semibold">Games</th>
                <th className="px-4 py-2 text-left text-xs text-text-muted font-semibold">Performance</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(result.season_metrics)
                .sort(([a], [b]) => a.localeCompare(b))
                .map(([season, m]) => (
                  <tr key={season} className="border-b border-border/50">
                    <td className="px-4 py-2.5 text-sm font-mono text-text-primary">{season}</td>
                    <td className={clsx('px-4 py-2.5 text-sm font-mono', m.brier < 0.22 ? 'text-green' : 'text-text-primary')}>
                      {m.brier.toFixed(4)}
                    </td>
                    <td className={clsx('px-4 py-2.5 text-sm font-mono', m.accuracy > 0.63 ? 'text-green' : 'text-text-primary')}>
                      {(m.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 text-sm text-text-secondary">{m.games}</td>
                    <td className="px-4 py-2.5">
                      <div className="w-24 h-2 bg-surface-hover rounded-full overflow-hidden">
                        <div
                          className={clsx(
                            'h-full rounded-full transition-all',
                            m.brier < 0.22 ? 'bg-green' : m.brier < 0.25 ? 'bg-amber' : 'bg-red'
                          )}
                          style={{ width: `${Math.max((1 - m.brier / 0.3) * 100, 10)}%` }}
                        />
                      </div>
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Rankings + Recent Games side by side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* End-of-backtest rankings */}
        <Card>
          <h3 className="text-sm font-semibold text-text-primary mb-4">
            Final Elo Rankings
          </h3>
          <div className="space-y-1.5 max-h-80 overflow-y-auto">
            {result.rankings.slice(0, 15).map((t, i) => (
              <div key={t.team} className="flex items-center gap-2 text-xs">
                <span className="w-5 text-right font-mono text-text-muted">{i + 1}</span>
                <span className="w-10 font-bold text-text-primary">{t.team}</span>
                <div className="flex-1 h-1.5 bg-surface-hover rounded-full overflow-hidden">
                  <div
                    className="h-full bg-accent rounded-full"
                    style={{
                      width: `${((t.elo - 1350) / (result.rankings[0].elo - 1350)) * 100}%`,
                    }}
                  />
                </div>
                <span className="font-mono text-text-secondary w-10 text-right">
                  {Math.round(t.elo)}
                </span>
              </div>
            ))}
          </div>
        </Card>

        {/* Recent game predictions */}
        <Card>
          <h3 className="text-sm font-semibold text-text-primary mb-4">
            Recent Predictions
          </h3>
          <div className="space-y-1.5 max-h-80 overflow-y-auto">
            {result.recent_games.slice(0, 15).map((g) => (
              <div key={g.game_id} className="flex items-center gap-2 text-xs">
                {g.correct ? (
                  <CheckCircle className="w-3.5 h-3.5 text-green shrink-0" />
                ) : (
                  <XCircle className="w-3.5 h-3.5 text-red shrink-0" />
                )}
                <span className="text-text-secondary w-12 shrink-0">
                  S{g.season % 100} W{g.week}
                </span>
                <span className="text-text-primary font-medium truncate flex-1">
                  {g.away} @ {g.home}
                </span>
                <span className="font-mono text-text-muted w-14 text-right">
                  {g.away_score}-{g.home_score}
                </span>
                <span className="font-mono text-accent w-10 text-right">
                  {(g.pred * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  )
}
