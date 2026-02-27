const BASE = '/api';

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(`${BASE}${url}`);
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export const api = {
  health: () => fetchJson<{ status: string }>('/health'),
  backfillElo: (sport: string, seasons: string) =>
    fetch(`${BASE}/elo/backfill/${sport}?seasons=${seasons}`, { method: 'POST' }).then(r => r.json()),
  eloRankings: (sport: string) => fetchJson<{ rankings: EloRanking[] }>(`/elo/rankings/${sport}`),
  predictMatchup: (sport: string, home: string, away: string) =>
    fetchJson<MatchupPrediction>(`/elo/predict?sport=${sport}&home=${home}&away=${away}`),
  matchups: (sport: string) => fetchJson<{ matchups: Matchup[] }>(`/predictions/matchups?sport=${sport}`),
  predictMatchups: (sport: string) => fetchJson<{ matchups: Matchup[] }>(`/predictions/matchups?sport=${sport}`),
  teams: (sport: string) => fetchJson<{ teams: TeamInfo[] }>(`/predictions/teams?sport=${sport}`),
  scanEdges: (sport: string) => fetchJson<{ edges: EdgeItem[] }>(`/edges/scan?sport=${sport}`),
  edgeSummary: () => fetchJson<EdgeSummary>('/edges/summary'),
  backtest: (seasons: string) => fetchJson<BacktestResult>(`/backtest/nfl?seasons=${seasons}`),
};

export interface EloRanking {
  team: string;
  elo: number;
  games: number;
}

export interface MatchupPrediction {
  home_team: string;
  away_team: string;
  home_elo: number;
  away_elo: number;
  home_win_prob: number;
  away_win_prob: number;
  predicted_spread: number;
}

export interface Matchup extends MatchupPrediction {
  game_id: string;
  home_name: string;
  away_name: string;
  home_city: string;
  away_city: string;
  spread: number;
  confidence: number;
}

export interface TeamInfo {
  abbr: string;
  name: string;
  city: string;
  conf: string;
  div: string;
}

export interface EdgeItem {
  game: string;
  home_team: string;
  away_team: string;
  model_prob: number;
  market_prob: number;
  edge: number;
  abs_edge: number;
  signal: string;
  platform: string;
  confidence: number;
}

export interface EdgeSummary {
  total_scanned: number;
  edges_found: number;
  avg_edge: number;
  best_edge: number;
  by_sport: Record<string, { scanned: number; edges: number; avg_edge: number }>;
  by_platform: Record<string, { edges: number; avg_edge: number }>;
}

export interface CalibrationPoint {
  bin: number;
  predicted: number;
  actual: number;
  count: number;
}

export interface SeasonMetric {
  brier: number;
  accuracy: number;
  games: number;
}

export interface BacktestResult {
  sport: string;
  seasons: number[];
  total_games: number;
  brier_score: number;
  accuracy: number;
  calibration_curve: CalibrationPoint[];
  season_metrics: Record<string, SeasonMetric>;
  rankings: EloRanking[];
  recent_games: RecentGame[];
}

export interface RecentGame {
  game_id: string;
  season: number;
  week: number;
  home: string;
  away: string;
  home_score: number;
  away_score: number;
  pred: number;
  outcome: number;
  correct: boolean;
}
