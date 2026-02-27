# SportsEdge

Multi-sport prediction system with Elo ratings, calibrated win probabilities, and prediction market edge detection for NFL, NBA, and MLB.

## What It Does

- **Elo Ratings** — Sport-specific Elo with margin-of-victory adjustments, home-field advantage, and season regression
- **Win Probabilities** — Calibrated via Platt scaling against historical outcomes
- **Edge Scanner** — Compares model probabilities against Kalshi/Polymarket prices to find mispriced contracts
- **Backtest Engine** — Validates model accuracy on 5 seasons of real NFL data (0.222 Brier score, 64% accuracy)
- **Web Dashboard** — Dark-mode React app with interactive charts, rankings tables, and matchup predictions

## Screenshots

The web app includes 5 pages:
- **Dashboard** — Overview cards, top-10 bar chart, platform breakdown
- **Elo Rankings** — Sortable/searchable table with visual Elo bars
- **Predictions** — Matchup cards with probability bars and spread
- **Edge Scanner** — Filterable edge list with confidence indicators
- **Backtest** — Calibration scatter plot, season-by-season metrics, recent game results

## Install on macOS

### Prerequisites

- **Python 3.11+** — `brew install python@3.13`
- **Node.js 18+** — `brew install node`
- **Git** — `brew install git`

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/sports-prediction.git
cd sports-prediction

# Python environment
python3 -m venv .venv
source .venv/bin/activate

# Install Python dependencies
pip install -e ".[api,dev]"

# If you hit numpy conflicts (nfl-data-py wants <2.0, nba_api wants >=2.1):
pip install numpy==2.1.3
pip install nfl-data-py --no-deps
pip install appdirs  # missed by --no-deps

# Install frontend dependencies
cd web
npm install
cd ..
```

### Run (Development)

You need two terminals:

**Terminal 1 — API server:**
```bash
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 — Frontend dev server:**
```bash
cd web
npm run dev
```

Open http://localhost:5173 in your browser. The Vite dev server proxies `/api` requests to the FastAPI backend.

### Run (Production)

```bash
# Build frontend
cd web && npm run build && cd ..

# Serve everything from FastAPI
source .venv/bin/activate
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 — FastAPI serves the built React app as static files.

### Run Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

94 tests covering Elo math, NFL efficiency, NBA ratings, calibration, ensemble models, and edge detection.

### Run NFL Backtest

```bash
source .venv/bin/activate
python tests/backtest_nfl.py
```

Downloads real 2020-2024 NFL schedule data and validates the Elo model out-of-sample.

## Project Structure

```
sports-prediction/
├── api/                    # FastAPI backend
│   ├── main.py            # App entry + CORS + static serving
│   └── routes/            # Elo, predictions, edges, backtest endpoints
├── models/                # Prediction models
│   ├── elo.py             # Multi-sport Elo system
│   ├── efficiency.py      # DVOA-style opponent-adjusted efficiency
│   ├── ensemble.py        # Weighted model combination
│   └── calibration.py     # Platt scaling + isotonic regression
├── features/              # Feature engineering
│   ├── nfl/               # EPA/play, situational, QB metrics
│   └── nba/               # Net rating, fatigue, lineup analysis
├── edge/                  # Edge detection
│   └── scanner.py         # Model vs. market price comparison
├── collectors/            # Data ingestion (NFL, NBA, MLB, odds, weather)
├── web/                   # React + TypeScript + Tailwind frontend
│   └── src/
│       ├── pages/         # Dashboard, Rankings, Predictions, Edges, Backtest
│       ├── components/    # Card, Spinner, shared UI
│       └── lib/api.ts     # Typed API client
├── tests/                 # 94 unit tests + NFL backtest script
└── pyproject.toml         # Python project config
```

## Tech Stack

**Backend:** Python 3.11+, FastAPI, SQLAlchemy 2.0, nfl-data-py, nba_api, scikit-learn, scipy

**Frontend:** React 19, TypeScript, Tailwind CSS v4, Recharts, Lucide React, Vite

**Key algorithms:** Elo rating system, EPA-based efficiency, Platt scaling calibration, Kelly criterion sizing, ridge regression opponent adjustment

## License

MIT
