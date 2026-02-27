"""MLB umpire strike zone tendency features.

Home plate umpires have documented, consistent biases in their strike zones:
- Some call a wider zone (favoring pitchers)
- Some call a tighter zone (favoring hitters)
- Some have high/low biases

These tendencies affect:
- Strikeout rates (wider zone → more Ks)
- Walk rates (tighter zone → more BBs)
- Total runs scored (wider zone → lower scoring)
"""

from __future__ import annotations

from core.types import FeatureDict


# Historical umpire tendencies (simplified)
# In production, this would be computed from pitch-level Statcast data
# by measuring called strike rates on pitches outside/inside the rule-book zone
UMPIRE_TENDENCIES: dict[str, dict[str, float]] = {
    # Format: {umpire_name: {metric: value}}
    # "zone_expansion": positive = wider zone (favors pitchers)
    # "runs_per_game_adj": how much this ump's games deviate from league avg runs
    # These are illustrative; real data comes from Statcast
}


def compute_umpire_features(
    umpire_name: str | None,
    umpire_stats: dict[str, float] | None = None,
) -> FeatureDict:
    """Compute umpire-related features.

    Args:
        umpire_name: Home plate umpire name.
        umpire_stats: Pre-computed umpire statistics, or None to use defaults.
            Expected keys: avg_k_per_9, avg_bb_per_9, avg_runs_per_game,
                          zone_expansion_rate, consistency_score
    """
    if umpire_stats is None:
        umpire_stats = UMPIRE_TENDENCIES.get(umpire_name or "", {})

    if not umpire_stats:
        return {
            "ump_zone_expansion": 0.0,      # Neutral
            "ump_runs_adjustment": 0.0,      # No adjustment
            "ump_k_rate_adj": 0.0,
            "ump_bb_rate_adj": 0.0,
            "ump_known": 0.0,                # Unknown umpire
        }

    return {
        "ump_zone_expansion": umpire_stats.get("zone_expansion_rate", 0.0),
        "ump_runs_adjustment": umpire_stats.get("avg_runs_per_game", 0.0) - 9.0,  # Deviation from avg
        "ump_k_rate_adj": umpire_stats.get("avg_k_per_9", 8.5) - 8.5,
        "ump_bb_rate_adj": umpire_stats.get("avg_bb_per_9", 3.0) - 3.0,
        "ump_known": 1.0,
    }
