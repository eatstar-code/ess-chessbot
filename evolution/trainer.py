"""Evolutionary training loop with atomic checkpointing, auto-resume, and dashboard logging.

CLI usage example:
    python -m evolution.trainer --config config.yaml --checkpoint-dir checkpoints --resume --generations 50
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from engine.model import ChessEvalNet, get_device
from evolution.elo import (
    AnchorEvaluationSummary,
    DEFAULT_HOF_EVAL_GAMES,
    DEFAULT_HOF_INTERVAL,
    DEFAULT_HOF_MAX_ANCHORS,
    ELO_COMPARISON_COLUMNS,
    RANDOM_BOT_ELO,
    count_hof_snapshots,
    ensure_elo_comparison_csv,
    evaluate_against_anchors,
    save_hof_snapshot,
)
from evolution.selection import evolve_population
from evolution.tournament import run_tournament, worker_pool_context

UnionPath = Path | str

DEFAULT_BOT_NAME: str = "ESS CHESSBOT"
INITIAL_INTERNAL_ELO: float = RANDOM_BOT_ELO

METRICS_COLUMNS: List[str] = [
    "bot_name",
    "generation",
    "total_games",
    "best_score",
    "mean_score",
    "win_rate",
    "draw_rate",
    "decisive_rate",
    "avg_plies",
    "gen_duration_sec",
    "cumulative_train_sec",
    "population_size",
    "cumulative_models_created",
    "random_bot_winrate",
    "internal_elo",
    "lichess_rating",
    "vs_random_win_rate",
    "vs_random_draw_rate",
    "vs_random_score",
    "elo_anchors_count",
    "updated_at",
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO 8601 format with 'Z' suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_config(config_path: UnionPath) -> Dict[str, Any]:
    """Load YAML training configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: Any, target_path: Path) -> None:
    """Atomically write a PyTorch checkpoint via temp file + fsync + os.replace."""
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


def atomic_json_save(data: Dict[str, Any], target_path: Path) -> None:
    """Atomically write a JSON file via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_append_metrics(csv_path: Path, row: Dict[str, Any]) -> None:
    """Atomically append/update a generation row in `metrics.csv`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: List[Dict[str, str]] = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("generation") != str(row["generation"]):
                    existing_rows.append(
                        {col: (r.get(col) or "") for col in METRICS_COLUMNS}
                    )

    formatted_row = {
        col: ("" if row.get(col) is None else str(row[col]))
        for col in METRICS_COLUMNS
    }
    existing_rows.append(formatted_row)

    tmp_path = csv_path.with_name(f"{csv_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=METRICS_COLUMNS)
            writer.writeheader()
            writer.writerows(existing_rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, csv_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def save_checkpoint(
    checkpoint_dir: Path,
    generation: int,
    population: List[ChessEvalNet],
    best_model: ChessEvalNet,
    best_score: float,
    model_config: Dict[str, Any],
    train_config: Dict[str, Any],
    py_rng: random.Random,
    vs_random_metrics: Optional[Dict[str, float]] = None,
    cumulative_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically save `latest_gen.pt` and standalone `best_model.pt`."""
    latest_payload = {
        "generation": generation,
        "model_config": model_config,
        "population_state_dicts": [
            {k: v.detach().cpu() for k, v in m.state_dict().items()}
            for m in population
        ],
        "best_score": float(best_score),
        "py_rng_state": py_rng.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "config": train_config,
        "cumulative_state": dict(cumulative_state or {}),
    }
    atomic_torch_save(latest_payload, checkpoint_dir / "latest_gen.pt")

    best_payload = {
        "bot_name": (cumulative_state or {}).get(
            "bot_name", train_config.get("bot_name", DEFAULT_BOT_NAME)
        ),
        "generation": generation,
        "model_config": model_config,
        "state_dict": {
            k: v.detach().cpu() for k, v in best_model.state_dict().items()
        },
        "best_score": float(best_score),
        "internal_elo": (cumulative_state or {}).get("internal_elo"),
        "vs_random": vs_random_metrics,
    }
    atomic_torch_save(best_payload, checkpoint_dir / "best_model.pt")


def load_checkpoint_with_state(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[int, List[ChessEvalNet], Dict[str, Any], random.Random, Dict[str, Any]]:
    """Load `latest_gen.pt` and restore population, RNG states, and cumulative metrics."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    generation = int(payload["generation"])
    model_config = dict(payload["model_config"])

    population: List[ChessEvalNet] = []
    for sd in payload["population_state_dicts"]:
        net = ChessEvalNet.from_config(model_config).to(device)
        net.load_state_dict(sd)
        net.eval()
        population.append(net)

    py_rng = random.Random()
    if "py_rng_state" in payload:
        py_rng.setstate(payload["py_rng_state"])
    if "np_rng_state" in payload:
        np.random.set_state(payload["np_rng_state"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"])

    cumulative_state = dict(payload.get("cumulative_state") or {})
    return generation, population, model_config, py_rng, cumulative_state


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[int, List[ChessEvalNet], Dict[str, Any], random.Random]:
    """Load `latest_gen.pt` and restore population & RNG states."""
    generation, population, model_config, py_rng, _ = load_checkpoint_with_state(
        checkpoint_path, device=device
    )
    return generation, population, model_config, py_rng


def train(
    config: Dict[str, Any],
    checkpoint_dir: Optional[UnionPath] = None,
    resume: Optional[bool] = None,
    generations_override: Optional[int] = None,
    device_override: Optional[str] = None,
    workers_override: Optional[int] = None,
    max_hours: float = 0.0,
) -> Path:
    """Execute the zero-base evolutionary training loop.

    Supports `--generations 0` for continuous 24/7 training, `--max-hours`
    time-budget graceful exit (e.g., Kaggle 12h sessions), CPU multiprocessing
    via `num_workers` / `workers_override`, and graceful `SIGTERM`/`SIGINT`
    shutdown that finishes and saves the current generation before exiting.

    Returns:
        Path to the checkpoint directory containing `latest_gen.pt`,
        `best_model.pt`, `metrics.csv`, and `status.json`.
    """
    session_start = time.perf_counter()
    max_hours_val = max(0.0, float(max_hours))
    max_session_sec = max_hours_val * 3600.0 if max_hours_val > 0.0 else 0.0

    bot_name = str(config.get("bot_name", DEFAULT_BOT_NAME))
    device = get_device(device_override or config.get("device", "auto"))
    seed = int(config.get("seed", 42))
    set_global_seed(seed)

    model_cfg = dict(config.get("model", {}))
    search_cfg = config.get("search", {})
    tourn_cfg = config.get("tournament", {})
    evo_cfg = config.get("evolution", {})
    eval_cfg = config.get("evaluation", {})
    ckpt_cfg = config.get("checkpoint", {})

    ckpt_path = Path(
        checkpoint_dir
        if checkpoint_dir is not None
        else ckpt_cfg.get("checkpoint_dir", "checkpoints")
    )
    ckpt_path.mkdir(parents=True, exist_ok=True)
    ensure_elo_comparison_csv(ckpt_path)
    latest_file = ckpt_path / "latest_gen.pt"
    metrics_file = ckpt_path / "metrics.csv"
    status_file = ckpt_path / "status.json"

    should_resume = (
        bool(resume)
        if resume is not None
        else bool(ckpt_cfg.get("auto_resume", True))
    )

    pop_size = int(evo_cfg.get("population_size", 16))
    total_generations = int(
        generations_override
        if generations_override is not None
        else evo_cfg.get("num_generations", 50)
    )
    infinite_mode = total_generations <= 0
    elite_ratio = float(evo_cfg.get("elite_ratio", 0.125))
    survival_ratio = float(evo_cfg.get("survival_ratio", 0.5))
    mutation_rate = float(evo_cfg.get("mutation_rate", 0.15))
    mutation_std = float(evo_cfg.get("mutation_std", 0.08))
    crossover_rate = float(evo_cfg.get("crossover_rate", 0.3))

    depth = int(search_cfg.get("depth", 2))
    tie_break_eps = float(search_cfg.get("tie_break_eps", 1e-4))
    temperature = float(search_cfg.get("temperature", 0.0))
    max_batch_size = int(search_cfg.get("max_batch_size", 4096))

    pairing = str(tourn_cfg.get("pairing", "swiss"))
    rounds = int(tourn_cfg.get("rounds", 6))
    max_plies = int(tourn_cfg.get("max_plies", 240))
    num_workers = max(
        1,
        int(
            workers_override
            if workers_override is not None
            else tourn_cfg.get("num_workers", config.get("num_workers", 1))
        ),
    )

    eval_interval = int(eval_cfg.get("eval_interval", 5))
    eval_on_gen_one = bool(eval_cfg.get("eval_on_gen_one", False))
    eval_random_games = int(eval_cfg.get("eval_random_games", 20))
    eval_max_plies = int(eval_cfg.get("eval_max_plies", 180))
    hof_interval = int(eval_cfg.get("hof_interval", DEFAULT_HOF_INTERVAL))
    hof_max_anchors = int(eval_cfg.get("hof_max_anchors", DEFAULT_HOF_MAX_ANCHORS))
    hof_eval_games = int(eval_cfg.get("hof_eval_games", DEFAULT_HOF_EVAL_GAMES))
    random_bot_elo = float(eval_cfg.get("random_bot_elo", RANDOM_BOT_ELO))

    target_label = "inf" if infinite_mode else str(total_generations)
    budget_label = f", max_hours={max_hours_val:.2f}h" if max_session_sec > 0.0 else ""

    start_gen = 1
    if should_resume and latest_file.exists():
        (
            last_gen,
            population,
            loaded_model_cfg,
            py_rng,
            restored_state,
        ) = load_checkpoint_with_state(latest_file, device=device)
        model_cfg = loaded_model_cfg
        pop_size = len(population)
        start_gen = last_gen + 1

        bot_name = str(restored_state.get("bot_name", bot_name))
        cumulative_total_games = int(restored_state.get("total_games", 0))
        cumulative_train_sec = float(restored_state.get("cumulative_train_sec", 0.0))
        cumulative_models_created = int(
            restored_state.get("cumulative_models_created", pop_size)
        )
        last_random_bot_winrate: Optional[float] = restored_state.get(
            "random_bot_winrate", None
        )
        internal_elo = float(
            restored_state.get("internal_elo", INITIAL_INTERNAL_ELO)
        )
        lichess_rating: Optional[float] = restored_state.get("lichess_rating", None)
        last_elo_anchors: Optional[List[Dict[str, Any]]] = restored_state.get(
            "elo_anchors", None
        )

        print(
            f"[Resume] {bot_name} loaded {latest_file} (completed gen {last_gen}). "
            f"Resuming from gen {start_gen} -> {target_label} on {device} "
            f"(workers={num_workers}{budget_label}).",
            flush=True,
        )
    else:
        py_rng = random.Random(seed)
        sample_net = ChessEvalNet.from_config(model_cfg)
        model_cfg = sample_net.get_config()
        population = [
            ChessEvalNet.from_config(model_cfg).to(device).eval()
            for _ in range(pop_size)
        ]
        cumulative_total_games = 0
        cumulative_train_sec = 0.0
        cumulative_models_created = pop_size
        last_random_bot_winrate = None
        internal_elo = INITIAL_INTERNAL_ELO
        lichess_rating = None
        last_elo_anchors = None

        print(
            f"[Init] {bot_name} created {pop_size} zero-base ChessEvalNet agents "
            f"({population[0].num_parameters():,} params each) on {device} "
            f"(target={target_label}, workers={num_workers}{budget_label}).",
            flush=True,
        )

    if not infinite_mode and start_gen > total_generations:
        print(
            f"[Done] Already completed generation {start_gen - 1} >= target {total_generations}.",
            flush=True,
        )
        return ckpt_path

    # Register graceful SIGINT / SIGTERM shutdown handlers on main thread
    stop_state: Dict[str, Any] = {"requested": False, "signal_name": None}
    saved_handlers: Dict[int, Any] = {}

    def _handle_shutdown_signal(signum: int, _frame: Any) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = str(signum)
        if not stop_state["requested"]:
            stop_state["requested"] = True
            stop_state["signal_name"] = sig_name
            print(
                f"\n[Signal] Received {sig_name}. Finishing current generation and "
                f"saving checkpoints before exiting cleanly...",
                flush=True,
            )

    if threading.current_thread() is threading.main_thread():
        handled_signals = [signal.SIGINT]
        if hasattr(signal, "SIGTERM"):
            handled_signals.append(signal.SIGTERM)
        for sig in handled_signals:
            saved_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_shutdown_signal)

    try:
        with worker_pool_context(num_workers=num_workers) as pool:
            gen = start_gen
            while infinite_mode or gen <= total_generations:
                if stop_state["requested"]:
                    break

                gen_start = time.perf_counter()

                stats = run_tournament(
                    population=population,
                    device=device,
                    pairing=pairing,
                    rounds=rounds,
                    depth=depth,
                    max_plies=max_plies,
                    tie_break_eps=tie_break_eps,
                    temperature=temperature,
                    max_batch_size=max_batch_size,
                    rng=py_rng,
                    num_workers=num_workers,
                    executor=pool,
                )

                buchholz = stats.buchholz()
                next_population, ranked = evolve_population(
                    population=population,
                    scores=stats.scores,
                    elite_ratio=elite_ratio,
                    survival_ratio=survival_ratio,
                    mutation_rate=mutation_rate,
                    mutation_std=mutation_std,
                    crossover_rate=crossover_rate,
                    tie_breakers=buchholz,
                    rng=py_rng,
                )

                # Count newly spawned models after culling (population minus preserved elites)
                elite_count = max(1, min(pop_size, int(round(pop_size * elite_ratio))))
                newly_created_models = max(0, pop_size - elite_count)

                best_idx = ranked[0]
                best_model = population[best_idx].clone()
                best_score = stats.scores[best_idx]

                # Fixed-anchor absolute Elo evaluation (RandomBot + up to 3 recent HoF snapshots)
                should_eval = (eval_on_gen_one and gen == 1) or (
                    eval_interval > 0 and (gen % eval_interval == 0)
                )
                anchor_summary: Optional[AnchorEvaluationSummary] = None
                vs_random_res: Optional[Dict[str, float]] = None
                if should_eval:
                    anchor_summary = evaluate_against_anchors(
                        model=best_model,
                        checkpoint_dir=ckpt_path,
                        generation=gen,
                        device=device,
                        depth=depth,
                        random_games=eval_random_games,
                        hof_games=hof_eval_games,
                        max_plies=eval_max_plies,
                        tie_break_eps=tie_break_eps,
                        max_batch_size=max_batch_size,
                        max_hof_anchors=hof_max_anchors,
                        random_bot_elo=random_bot_elo,
                        seed=py_rng.randint(0, 2**31 - 1),
                        num_workers=num_workers,
                        executor=pool,
                    )
                    vs_random_res = anchor_summary.vs_random
                    last_random_bot_winrate = float(vs_random_res["win_rate"])
                    internal_elo = float(anchor_summary.internal_elo)
                    last_elo_anchors = [r.to_dict() for r in anchor_summary.anchor_results]

                updated_at = utc_now_iso()
                if hof_interval > 0 and (gen % hof_interval == 0):
                    save_hof_snapshot(
                        checkpoint_dir=ckpt_path,
                        generation=gen,
                        model=best_model,
                        internal_elo=internal_elo,
                        model_config=model_cfg,
                        bot_name=bot_name,
                        saved_at=updated_at,
                    )

                gen_duration_sec = time.perf_counter() - gen_start
                cumulative_total_games += stats.total_games
                cumulative_train_sec += gen_duration_sec
                cumulative_models_created += newly_created_models

                cumulative_state: Dict[str, Any] = {
                    "bot_name": bot_name,
                    "generation": gen,
                    "total_games": cumulative_total_games,
                    "draw_rate": round(stats.draw_rate, 4),
                    "gen_duration_sec": round(gen_duration_sec, 4),
                    "cumulative_train_sec": round(cumulative_train_sec, 4),
                    "population_size": pop_size,
                    "cumulative_models_created": cumulative_models_created,
                    "random_bot_winrate": (
                        round(last_random_bot_winrate, 4)
                        if last_random_bot_winrate is not None
                        else None
                    ),
                    "internal_elo": internal_elo,
                    "lichess_rating": lichess_rating,
                    "hof_count": count_hof_snapshots(ckpt_path),
                    "elo_anchors": last_elo_anchors,
                    "updated_at": updated_at,
                }

                # Advance population and persist checkpoints + dashboard status atomically
                population = next_population
                save_checkpoint(
                    checkpoint_dir=ckpt_path,
                    generation=gen,
                    population=population,
                    best_model=best_model,
                    best_score=best_score,
                    model_config=model_cfg,
                    train_config=config,
                    py_rng=py_rng,
                    vs_random_metrics=vs_random_res,
                    cumulative_state=cumulative_state,
                )
                atomic_json_save(cumulative_state, status_file)

                row = {
                    "bot_name": bot_name,
                    "generation": gen,
                    "total_games": cumulative_total_games,
                    "best_score": f"{best_score:.3f}",
                    "mean_score": f"{stats.mean_score:.3f}",
                    "win_rate": f"{stats.win_rate:.4f}",
                    "draw_rate": f"{stats.draw_rate:.4f}",
                    "decisive_rate": f"{stats.decisive_rate:.4f}",
                    "avg_plies": f"{stats.avg_plies:.2f}",
                    "gen_duration_sec": f"{gen_duration_sec:.4f}",
                    "cumulative_train_sec": f"{cumulative_train_sec:.4f}",
                    "population_size": pop_size,
                    "cumulative_models_created": cumulative_models_created,
                    "random_bot_winrate": (
                        f"{last_random_bot_winrate:.4f}"
                        if last_random_bot_winrate is not None
                        else None
                    ),
                    "internal_elo": f"{internal_elo:.2f}",
                    "lichess_rating": lichess_rating,
                    "vs_random_win_rate": (
                        f"{vs_random_res['win_rate']:.4f}" if vs_random_res else None
                    ),
                    "vs_random_draw_rate": (
                        f"{vs_random_res['draw_rate']:.4f}" if vs_random_res else None
                    ),
                    "vs_random_score": (
                        f"{vs_random_res['score_rate']:.4f}" if vs_random_res else None
                    ),
                    "elo_anchors_count": (
                        len(anchor_summary.anchor_results)
                        if anchor_summary is not None
                        else None
                    ),
                    "updated_at": updated_at,
                }
                atomic_append_metrics(metrics_file, row)

                vs_str = ""
                if vs_random_res is not None:
                    anchors_cnt = (
                        len(anchor_summary.anchor_results)
                        if anchor_summary is not None
                        else 1
                    )
                    vs_str = (
                        f" | vsRandom W={vs_random_res['win_rate']*100:.1f}% "
                        f"D={vs_random_res['draw_rate']*100:.1f}% "
                        f"Score={vs_random_res['score_rate']*100:.1f}% "
                        f"(anchors={anchors_cnt})"
                    )

                gen_total_fmt = "inf" if infinite_mode else f"{total_generations:04d}"
                print(
                    f"[Gen {gen:04d}/{gen_total_fmt}] "
                    f"best={best_score:.1f} mean={stats.mean_score:.2f} "
                    f"decisive={stats.win_rate*100:.1f}% draw={stats.draw_rate*100:.1f}% "
                    f"elo={internal_elo:.1f} models={cumulative_models_created} "
                    f"games={cumulative_total_games}{vs_str} "
                    f"({gen_duration_sec:.2f}s / total {cumulative_train_sec:.2f}s)",
                    flush=True,
                )

                if stop_state["requested"]:
                    print(
                        f"[Shutdown] Graceful stop after generation {gen} "
                        f"({stop_state['signal_name']}). Checkpoints saved safely; exiting cleanly.",
                        flush=True,
                    )
                    break

                if max_session_sec > 0.0:
                    session_elapsed_sec = time.perf_counter() - session_start
                    projected_next_sec = session_elapsed_sec + gen_duration_sec
                    if (
                        session_elapsed_sec >= max_session_sec
                        or projected_next_sec > max_session_sec
                    ):
                        print(
                            f"[TimeBudget] Session elapsed {session_elapsed_sec:.1f}s "
                            f"(last gen {gen_duration_sec:.1f}s, projected next {projected_next_sec:.1f}s) "
                            f"reached limit {max_session_sec:.1f}s ({max_hours_val}h). "
                            f"Saved generation {gen} checkpoints safely; exiting cleanly.",
                            flush=True,
                        )
                        break

                gen += 1
    finally:
        for sig, prev_handler in saved_handlers.items():
            signal.signal(sig, prev_handler)

    return ckpt_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ESS CHESSBOT Zero-Base Evolutionary Chess Trainer (Colab, VPS & Local)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=None,
        help="Resume automatically from latest_gen.pt if present in checkpoint-dir",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Start fresh from generation 1 even if latest_gen.pt exists",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory for latest_gen.pt, best_model.pt, metrics.csv, and status.json",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Total target generations (overrides config.yaml; 0 = run indefinitely)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device ('auto', 'cuda', or 'cpu')",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of CPU worker processes for parallel games (overrides config.yaml num_workers)",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=0.0,
        help="Maximum session duration in hours before graceful exit (0.0 = unlimited)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    train(
        config=config,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        generations_override=args.generations,
        device_override=args.device,
        workers_override=args.workers,
        max_hours=args.max_hours,
    )


if __name__ == "__main__":
    main()
