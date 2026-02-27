import clsx from 'clsx'

interface CardProps {
  children: React.ReactNode
  className?: string
  hover?: boolean
}

export function Card({ children, className, hover }: CardProps) {
  return (
    <div
      className={clsx(
        'glass rounded-xl p-5',
        hover && 'hover:border-border-bright hover:shadow-lg hover:shadow-accent/5 transition-all',
        className
      )}
    >
      {children}
    </div>
  )
}

interface StatCardProps {
  label: string
  value: string | number
  sub?: string
  icon?: React.ReactNode
  trend?: 'up' | 'down' | 'neutral'
}

export function StatCard({ label, value, sub, icon, trend }: StatCardProps) {
  return (
    <Card hover>
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium text-text-muted uppercase tracking-wider">{label}</p>
          <p className="text-2xl font-bold text-text-primary mt-1">{value}</p>
          {sub && (
            <p
              className={clsx(
                'text-xs mt-1 font-medium',
                trend === 'up' && 'text-green',
                trend === 'down' && 'text-red',
                (!trend || trend === 'neutral') && 'text-text-secondary'
              )}
            >
              {sub}
            </p>
          )}
        </div>
        {icon && <div className="text-accent opacity-60">{icon}</div>}
      </div>
    </Card>
  )
}
