"""Evolutionary tournament, selection, fixed-anchor Elo, and training pipeline."""

from evolution.elo import (
    AnchorEvaluationSummary,
    AnchorMatchResult,
    ELO_COMPARISON_COLUMNS,
    HallOfFameAnchor,
    RANDOM_BOT_ELO,
    ensure_elo_comparison_csv,
    estimate_elo_from_anchors,
    evaluate_against_anchors,
    expected_score,
    list_hof_anchors,
    save_hof_snapshot,
)
from evolution.selection import evolve_population
from evolution.tournament import (
    GameResult,
    TournamentStats,
    evaluate_vs_random,
    play_game,
    run_tournament,
    worker_pool_context,
)

__all__ = [
    "AnchorEvaluationSummary",
    "AnchorMatchResult",
    "ELO_COMPARISON_COLUMNS",
    "GameResult",
    "HallOfFameAnchor",
    "RANDOM_BOT_ELO",
    "TournamentStats",
    "ensure_elo_comparison_csv",
    "estimate_elo_from_anchors",
    "evaluate_against_anchors",
    "evaluate_vs_random",
    "evolve_population",
    "expected_score",
    "list_hof_anchors",
    "play_game",
    "run_tournament",
    "save_hof_snapshot",
    "worker_pool_context",
]
