"""Fixed-anchor (Hall of Fame + RandomBot) absolute Elo evaluation.

Prevents `internal_elo` drift across generations by anchoring every evaluation
against fixed-rating opponents:
  1. Uniform-random legal-move bot (`RANDOM_BOT_ELO = 400.0`, fixed).
  2. Past best-model snapshots stored in `<checkpoint_dir>/hall_of_fame/`
     every `hof_interval` (default 10) generations, each with its `internal_elo`
     frozen at the time it was saved.

Given match outcomes against fixed anchors {(R_i, n_i, S_i)}, the candidate's
absolute Elo R is computed via the standard Elo logistic model by solving:
    sum_i n_i * (1 / (1 + 10 ** ((R_i - R) / 400))) == sum_i S_i
"""

from __future__ import annotations

import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch

from engine.model import ChessEvalNet
from engine.search import SearchEngine
from evolution.tournament import (
    _run_game_worker,
    evaluate_vs_random,
    play_game,
    serialize_model_for_worker,
    worker_pool_context,
)

RANDOM_BOT_ELO: float = 400.0
DEFAULT_HOF_INTERVAL: int = 10
DEFAULT_HOF_MAX_ANCHORS: int = 3
DEFAULT_HOF_EVAL_GAMES: int = 10
HOF_DIR_NAME: str = "hall_of_fame"

ELO_COMPARISON_FILENAME: str = "elo_comparison.csv"
ELO_COMPARISON_COLUMNS: List[str] = [
    "model_generation",
    "internal_elo",
    "site",
    "time_control",
    "site_elo",
    "site_rd",
    "site_games",
    "recorded_at",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_torch_save(obj: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def expected_score(rating_a: float, rating_b: float) -> float:
    """Standard Elo expected score of player A (`rating_a`) vs player B (`rating_b`)."""
    exponent = max(-50.0, min(50.0, (rating_b - rating_a) / 400.0))
    return 1.0 / (1.0 + 10.0 ** exponent)


@dataclass
class AnchorMatchResult:
    """Result of a candidate match against a single fixed-Elo anchor."""

    name: str
    anchor_elo: float
    games: int
    wins: int
    draws: int
    losses: int
    avg_plies: float = 0.0

    @property
    def score(self) -> float:
        return self.wins + 0.5 * self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games > 0 else 0.0

    @property
    def draw_rate(self) -> float:
        return self.draws / self.games if self.games > 0 else 0.0

    @property
    def loss_rate(self) -> float:
        return self.losses / self.games if self.games > 0 else 0.0

    @property
    def score_rate(self) -> float:
        return self.score / self.games if self.games > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "anchor_elo": round(float(self.anchor_elo), 2),
            "games": int(self.games),
            "wins": int(self.wins),
            "draws": int(self.draws),
            "losses": int(self.losses),
            "score_rate": round(self.score_rate, 4),
            "avg_plies": round(float(self.avg_plies), 2),
        }


@dataclass
class HallOfFameAnchor:
    """Metadata for a persisted Hall of Fame model snapshot."""

    generation: int
    elo: float
    path: Path
    model_config: Dict[str, Any]


@dataclass
class AnchorEvaluationSummary:
    """Aggregated outcome of evaluating a candidate against all fixed anchors."""

    internal_elo: float
    vs_random: Dict[str, float]
    anchor_results: List[AnchorMatchResult]

    @property
    def hof_anchors_used(self) -> int:
        return max(0, len(self.anchor_results) - 1)


def estimate_elo_from_anchors(
    results: Sequence[AnchorMatchResult],
    min_elo: float = 0.0,
) -> float:
    """Compute absolute Elo from match results against fixed-Elo anchors.

    Solves `sum_i n_i * expected_score(R, R_i) == S_eff` via bisection, where
    extreme 0% or 100% aggregate scores are softly clamped using `0.5 / (N + 1)`
    so the estimate stays strictly monotonic and finite for any `N >= 1`.
    """
    valid = [r for r in results if r.games > 0]
    if not valid:
        raise ValueError("At least one anchor match with games > 0 is required.")

    total_games = sum(r.games for r in valid)
    total_score = sum(r.score for r in valid)

    if total_score <= 0.0:
        target_score = total_games * (0.5 / (total_games + 1.0))
    elif total_score >= total_games:
        target_score = total_games * (1.0 - 0.5 / (total_games + 1.0))
    else:
        target_score = total_score

    def total_expected(rating: float) -> float:
        return sum(r.games * expected_score(rating, r.anchor_elo) for r in valid)

    anchor_elos = [r.anchor_elo for r in valid]
    low = min(anchor_elos) - 1000.0
    high = max(anchor_elos) + 1000.0

    # Expand search bracket if needed for extreme anchor spreads
    for _ in range(10):
        if total_expected(low) <= target_score:
            break
        low -= 1000.0
    for _ in range(10):
        if total_expected(high) >= target_score:
            break
        high += 1000.0

    for _ in range(80):
        mid = 0.5 * (low + high)
        if total_expected(mid) < target_score:
            low = mid
        else:
            high = mid

    estimated = 0.5 * (low + high)
    return round(max(min_elo, estimated), 2)


def get_hof_dir(checkpoint_dir: Path) -> Path:
    """Return path to `<checkpoint_dir>/hall_of_fame`."""
    return checkpoint_dir / HOF_DIR_NAME


def save_hof_snapshot(
    checkpoint_dir: Path,
    generation: int,
    model: ChessEvalNet,
    internal_elo: float,
    model_config: Dict[str, Any],
    bot_name: str = "ESS CHESSBOT",
    saved_at: Optional[str] = None,
) -> Path:
    """Atomically save a fixed-Elo Hall of Fame snapshot for `generation`."""
    hof_dir = get_hof_dir(checkpoint_dir)
    hof_dir.mkdir(parents=True, exist_ok=True)
    target_path = hof_dir / f"hof_gen_{generation:04d}.pt"

    payload = {
        "bot_name": bot_name,
        "generation": int(generation),
        "internal_elo": round(float(internal_elo), 2),
        "model_config": dict(model_config),
        "state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "saved_at": saved_at or _utc_now_iso(),
    }
    _atomic_torch_save(payload, target_path)
    return target_path


def list_hof_anchors(
    checkpoint_dir: Path,
    before_generation: Optional[int] = None,
    max_anchors: int = DEFAULT_HOF_MAX_ANCHORS,
) -> List[HallOfFameAnchor]:
    """Discover up to `max_anchors` most recent Hall of Fame snapshots.

    When `before_generation` is given, only snapshots strictly older than
    `before_generation` are included. Returned anchors are sorted by generation
    ascending.
    """
    if max_anchors <= 0:
        return []

    hof_dir = get_hof_dir(checkpoint_dir)
    if not hof_dir.exists():
        return []

    anchors: List[HallOfFameAnchor] = []
    for path in sorted(hof_dir.glob("hof_gen_*.pt")):
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            gen = int(payload["generation"])
            elo = float(payload["internal_elo"])
            model_cfg = dict(payload["model_config"])
        except Exception:
            continue

        if before_generation is not None and gen >= before_generation:
            continue

        anchors.append(
            HallOfFameAnchor(
                generation=gen,
                elo=elo,
                path=path,
                model_config=model_cfg,
            )
        )

    # Select the `max_anchors` most recent generations, then return ascending
    anchors.sort(key=lambda a: a.generation, reverse=True)
    selected = anchors[:max_anchors]
    selected.sort(key=lambda a: a.generation)
    return selected


def count_hof_snapshots(checkpoint_dir: Path) -> int:
    """Return total number of saved Hall of Fame snapshots in `checkpoint_dir`."""
    hof_dir = get_hof_dir(checkpoint_dir)
    if not hof_dir.exists():
        return 0
    return len(list(hof_dir.glob("hof_gen_*.pt")))


def load_hof_model(
    anchor: HallOfFameAnchor,
    device: Union[str, torch.device] = "cpu",
) -> ChessEvalNet:
    """Instantiate and load weights for a Hall of Fame snapshot."""
    payload = torch.load(anchor.path, map_location="cpu", weights_only=False)
    model_cfg = dict(payload["model_config"])
    net = ChessEvalNet.from_config(model_cfg).to(device)
    net.load_state_dict(payload["state_dict"])
    net.eval()
    return net


def evaluate_vs_model(
    candidate: ChessEvalNet,
    opponent: ChessEvalNet,
    num_games: int = DEFAULT_HOF_EVAL_GAMES,
    device: Union[str, torch.device] = "auto",
    depth: int = 2,
    max_plies: int = 180,
    tie_break_eps: float = 1e-4,
    max_batch_size: int = 4096,
    seed: Optional[int] = None,
    num_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, float]:
    """Play `num_games` between `candidate` and `opponent` (alternating colors)."""
    rng = random.Random(seed)
    use_parallel = ((executor is not None) or (int(num_workers) > 1)) and num_games > 1

    wins = 0
    draws = 0
    losses = 0
    total_plies = 0

    if use_parallel:
        cand_cfg, cand_sd = serialize_model_for_worker(candidate)
        opp_cfg, opp_sd = serialize_model_for_worker(opponent)
        tasks = []
        colors: List[bool] = []
        for game_idx in range(num_games):
            cand_is_white = (game_idx % 2 == 0)
            colors.append(cand_is_white)
            cand_spec = ("model", cand_cfg, cand_sd, rng.randint(0, 2**31 - 1))
            opp_spec = ("model", opp_cfg, opp_sd, rng.randint(0, 2**31 - 1))
            if cand_is_white:
                tasks.append(
                    (cand_spec, opp_spec, depth, max_plies, tie_break_eps, 0.0, max_batch_size)
                )
            else:
                tasks.append(
                    (opp_spec, cand_spec, depth, max_plies, tie_break_eps, 0.0, max_batch_size)
                )

        with worker_pool_context(num_workers=num_workers, existing_executor=executor) as pool:
            assert pool is not None
            results = list(pool.map(_run_game_worker, tasks))

        for cand_is_white, res in zip(colors, results):
            score = res.white_score if cand_is_white else res.black_score
            total_plies += res.plies
            if score == 1.0:
                wins += 1
            elif score == 0.5:
                draws += 1
            else:
                losses += 1
    else:
        cand_engine = SearchEngine(
            model=candidate,
            device=device,
            default_depth=depth,
            tie_break_eps=tie_break_eps,
            temperature=0.0,
            max_batch_size=max_batch_size,
            seed=rng.randint(0, 2**31 - 1),
        )
        opp_engine = SearchEngine(
            model=opponent,
            device=device,
            default_depth=depth,
            tie_break_eps=tie_break_eps,
            temperature=0.0,
            max_batch_size=max_batch_size,
            seed=rng.randint(0, 2**31 - 1),
        )

        for game_idx in range(num_games):
            cand_is_white = (game_idx % 2 == 0)
            if cand_is_white:
                res = play_game(cand_engine, opp_engine, depth=depth, max_plies=max_plies)
                score = res.white_score
            else:
                res = play_game(opp_engine, cand_engine, depth=depth, max_plies=max_plies)
                score = res.black_score

            total_plies += res.plies
            if score == 1.0:
                wins += 1
            elif score == 0.5:
                draws += 1
            else:
                losses += 1

    denom = max(1, num_games)
    return {
        "games": float(num_games),
        "wins": float(wins),
        "draws": float(draws),
        "losses": float(losses),
        "win_rate": wins / denom,
        "draw_rate": draws / denom,
        "loss_rate": losses / denom,
        "score_rate": (wins + 0.5 * draws) / denom,
        "avg_plies": total_plies / denom,
    }


def evaluate_against_anchors(
    model: ChessEvalNet,
    checkpoint_dir: Path,
    generation: int,
    device: Union[str, torch.device] = "auto",
    depth: int = 2,
    random_games: int = 20,
    hof_games: int = DEFAULT_HOF_EVAL_GAMES,
    max_plies: int = 180,
    tie_break_eps: float = 1e-4,
    max_batch_size: int = 4096,
    max_hof_anchors: int = DEFAULT_HOF_MAX_ANCHORS,
    random_bot_elo: float = RANDOM_BOT_ELO,
    seed: Optional[int] = None,
    num_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> AnchorEvaluationSummary:
    """Evaluate `model` against RandomBot (fixed Elo) + up to 3 recent HoF anchors."""
    rng = random.Random(seed)
    anchor_results: List[AnchorMatchResult] = []
    use_parallel = (executor is not None) or (int(num_workers) > 1)

    with worker_pool_context(
        num_workers=num_workers if use_parallel else 1,
        existing_executor=executor,
    ) as pool:
        vs_random = evaluate_vs_random(
            model=model,
            num_games=random_games,
            device=device,
            depth=depth,
            max_plies=max_plies,
            tie_break_eps=tie_break_eps,
            max_batch_size=max_batch_size,
            seed=rng.randint(0, 2**31 - 1),
            num_workers=num_workers,
            executor=pool,
        )
        anchor_results.append(
            AnchorMatchResult(
                name="random_bot",
                anchor_elo=float(random_bot_elo),
                games=int(vs_random["games"]),
                wins=int(vs_random["wins"]),
                draws=int(vs_random["draws"]),
                losses=int(vs_random["losses"]),
                avg_plies=float(vs_random["avg_plies"]),
            )
        )

        if hof_games > 0 and max_hof_anchors > 0:
            hof_anchors = list_hof_anchors(
                checkpoint_dir=checkpoint_dir,
                before_generation=generation,
                max_anchors=max_hof_anchors,
            )
            for anchor in hof_anchors:
                opp_model = load_hof_model(
                    anchor, device="cpu" if pool is not None else device
                )
                res = evaluate_vs_model(
                    candidate=model,
                    opponent=opp_model,
                    num_games=hof_games,
                    device=device,
                    depth=depth,
                    max_plies=max_plies,
                    tie_break_eps=tie_break_eps,
                    max_batch_size=max_batch_size,
                    seed=rng.randint(0, 2**31 - 1),
                    num_workers=num_workers,
                    executor=pool,
                )
                anchor_results.append(
                    AnchorMatchResult(
                        name=f"hof_gen_{anchor.generation:04d}",
                        anchor_elo=anchor.elo,
                        games=int(res["games"]),
                        wins=int(res["wins"]),
                        draws=int(res["draws"]),
                        losses=int(res["losses"]),
                        avg_plies=float(res["avg_plies"]),
                    )
                )

    internal_elo = estimate_elo_from_anchors(anchor_results)
    return AnchorEvaluationSummary(
        internal_elo=internal_elo,
        vs_random=vs_random,
        anchor_results=anchor_results,
    )


def ensure_elo_comparison_csv(checkpoint_dir: Path) -> Path:
    """Create `<checkpoint_dir>/elo_comparison.csv` with its schema header if missing.

    Never overwrites or truncates an existing `elo_comparison.csv` file.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target_path = checkpoint_dir / ELO_COMPARISON_FILENAME
    if target_path.exists():
        return target_path

    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(ELO_COMPARISON_COLUMNS)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target_path
