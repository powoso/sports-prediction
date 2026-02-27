import { useState } from 'react'
import clsx from 'clsx'
import {
  LayoutDashboard,
  Trophy,
  BarChart3,
  TrendingUp,
  FlaskConical,
  Activity,
} from 'lucide-react'
import Dashboard from './pages/Dashboard'
import Rankings from './pages/Rankings'
import Predictions from './pages/Predictions'
import Edges from './pages/Edges'
import Backtest from './pages/Backtest'

const TABS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'rankings', label: 'Elo Rankings', icon: Trophy },
  { id: 'predictions', label: 'Predictions', icon: BarChart3 },
  { id: 'edges', label: 'Edge Scanner', icon: TrendingUp },
  { id: 'backtest', label: 'Backtest', icon: FlaskConical },
] as const

type TabId = (typeof TABS)[number]['id']

export default function App() {
  const [tab, setTab] = useState<TabId>('dashboard')
  const [sport, setSport] = useState('nfl')

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-border sticky top-0 z-50 bg-surface/80 backdrop-blur-xl">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between h-16">
            {/* Logo */}
            <div className="flex items-center gap-3">
              <Activity className="w-6 h-6 text-accent" />
              <h1 className="text-lg font-bold text-text-primary tracking-tight">
                Sports<span className="text-accent">Edge</span>
              </h1>
            </div>

            {/* Sport selector */}
            <div className="flex items-center gap-1 bg-surface-elevated rounded-lg p-1">
              {['nfl', 'nba', 'mlb'].map((s) => (
                <button
                  key={s}
                  onClick={() => setSport(s)}
                  className={clsx(
                    'px-3 py-1.5 rounded-md text-xs font-semibold uppercase tracking-wider transition-all',
                    sport === s
                      ? 'bg-accent text-white shadow-lg shadow-accent/25'
                      : 'text-text-secondary hover:text-text-primary hover:bg-surface-hover'
                  )}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>

      <div className="flex flex-1">
        {/* Sidebar nav */}
        <nav className="w-56 border-r border-border bg-surface-elevated/50 hidden md:flex flex-col pt-4 px-3 gap-1">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={clsx(
                'flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all',
                tab === id
                  ? 'bg-accent/10 text-accent border border-accent/20'
                  : 'text-text-secondary hover:text-text-primary hover:bg-surface-hover border border-transparent'
              )}
            >
              <Icon className="w-4 h-4" />
              {label}
            </button>
          ))}
        </nav>

        {/* Mobile nav */}
        <div className="md:hidden flex border-b border-border bg-surface-elevated overflow-x-auto">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={clsx(
                'flex items-center gap-2 px-4 py-3 text-xs font-medium whitespace-nowrap transition-all border-b-2',
                tab === id
                  ? 'border-accent text-accent'
                  : 'border-transparent text-text-secondary hover:text-text-primary'
              )}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>

        {/* Page content */}
        <main className="flex-1 overflow-auto">
          <div className="max-w-6xl mx-auto p-6 animate-fade-in" key={`${tab}-${sport}`}>
            {tab === 'dashboard' && <Dashboard sport={sport} />}
            {tab === 'rankings' && <Rankings sport={sport} />}
            {tab === 'predictions' && <Predictions sport={sport} />}
            {tab === 'edges' && <Edges sport={sport} />}
            {tab === 'backtest' && <Backtest />}
          </div>
        </main>
      </div>
    </div>
  )
}
