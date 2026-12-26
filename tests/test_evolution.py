"""Smoke tests for mini evolutionary tournament, selection, and cumulative resume logging."""

from __future__ import annotations

import csv
import json
import random
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
import torch
import yaml

from engine.model import ChessEvalNet
from evolution import trainer as trainer_mod
from evolution.selection import evolve_population
from evolution.tournament import run_tournament
from evolution.trainer import load_checkpoint, load_config, parse_args, train


def _make_mini_config(ckpt_dir: Path) -> dict:
    return {
        "bot_name": "ESS CHESSBOT",
        "device": "cpu",
        "seed": 123,
        "model": {
            "in_channels": 18,
            "conv_channels": 8,
            "head_channels": 4,
            "hidden_dim": 16,
        },
        "search": {
            "depth": 1,
            "tie_break_eps": 1e-4,
            "temperature": 0.0,
            "max_batch_size": 512,
        },
        "tournament": {
            "pairing": "swiss",
            "rounds": 2,
            "max_plies": 24,
        },
        "evolution": {
            "population_size": 4,
            "num_generations": 2,
            "elite_ratio": 0.25,
            "survival_ratio": 0.5,
            "mutation_rate": 0.2,
            "mutation_std": 0.05,
            "crossover_rate": 0.3,
        },
        "evaluation": {
            "eval_interval": 2,
            "eval_random_games": 4,
            "eval_max_plies": 24,
        },
        "checkpoint": {
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
    }


def test_mini_evolution_and_checkpoint_resume(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    cfg = _make_mini_config(ckpt_dir)

    # Phase 1: 4 agents x 2 generations
    train(config=cfg, checkpoint_dir=ckpt_dir, resume=False, generations_override=2)

    latest_file = ckpt_dir / "latest_gen.pt"
    best_file = ckpt_dir / "best_model.pt"
    metrics_file = ckpt_dir / "metrics.csv"
    status_file = ckpt_dir / "status.json"

    assert latest_file.exists()
    assert best_file.exists()
    assert metrics_file.exists()
    assert status_file.exists()

    gen_loaded, pop_loaded, model_cfg, _ = load_checkpoint(
        latest_file, device=torch.device("cpu")
    )
    assert gen_loaded == 2
    assert len(pop_loaded) == 4
    assert model_cfg["conv_channels"] == 8

    best_payload = torch.load(best_file, map_location="cpu", weights_only=False)
    assert best_payload["bot_name"] == "ESS CHESSBOT"
    assert best_payload["generation"] == 2
    assert "state_dict" in best_payload
    assert best_payload["vs_random"] is not None

    status_gen2 = json.loads(status_file.read_text(encoding="utf-8"))
    assert status_gen2["bot_name"] == "ESS CHESSBOT"
    assert status_gen2["generation"] == 2
    assert status_gen2["population_size"] == 4
    assert status_gen2["lichess_rating"] is None
    assert status_gen2["random_bot_winrate"] is not None
    assert isinstance(status_gen2["internal_elo"], float)
    # Validate ISO 8601 UTC timestamp
    assert status_gen2["updated_at"].endswith("Z")
    datetime.fromisoformat(status_gen2["updated_at"].replace("Z", "+00:00"))

    with open(metrics_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["generation"] == "1"
    assert rows[1]["generation"] == "2"
    assert rows[0]["vs_random_win_rate"] == ""
    assert rows[1]["vs_random_win_rate"] != ""

    # Phase 2: Resume seamlessly to generation 3
    train(config=cfg, checkpoint_dir=ckpt_dir, resume=True, generations_override=3)

    gen_after, pop_after, _, _ = load_checkpoint(
        latest_file, device=torch.device("cpu")
    )
    assert gen_after == 3
    assert len(pop_after) == 4

    with open(metrics_file, "r", encoding="utf-8") as f:
        rows_after = list(csv.DictReader(f))
    assert len(rows_after) == 3
    assert [r["generation"] for r in rows_after] == ["1", "2", "3"]


def test_cumulative_metrics_preserved_across_resume(tmp_path: Path) -> None:
    """Verify cumulative_train_sec, cumulative_models_created, total_games, and
    dashboard fields accumulate seamlessly across checkpoint save & resume."""
    ckpt_dir = tmp_path / "resume_cum_ckpt"
    cfg = _make_mini_config(ckpt_dir)
    # pop_size=4, elite_ratio=0.25 -> elite_count=1 -> 3 new models per gen
    # Init: 4 models -> Gen 1: 7 -> Gen 2: 10 -> (Resume) -> Gen 3: 13 -> Gen 4: 16
    # rounds=2, 4 agents -> 4 games per gen -> Gen 2: 8 games -> Gen 4: 16 games

    train(config=cfg, checkpoint_dir=ckpt_dir, resume=False, generations_override=2)

    status_path = ckpt_dir / "status.json"
    metrics_path = ckpt_dir / "metrics.csv"

    status_gen2 = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_gen2["generation"] == 2
    assert status_gen2["total_games"] == 8
    assert status_gen2["cumulative_models_created"] == 10
    assert status_gen2["cumulative_train_sec"] > 0.0
    gen2_cum_sec = status_gen2["cumulative_train_sec"]
    gen2_rand_wr = status_gen2["random_bot_winrate"]
    assert gen2_rand_wr is not None

    # Resume for 2 more generations (gen 3 and gen 4)
    train(config=cfg, checkpoint_dir=ckpt_dir, resume=True, generations_override=4)

    status_gen4 = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_gen4["bot_name"] == "ESS CHESSBOT"
    assert status_gen4["generation"] == 4
    assert status_gen4["total_games"] == 16
    assert status_gen4["population_size"] == 4
    assert status_gen4["cumulative_models_created"] == 16
    assert status_gen4["gen_duration_sec"] > 0.0
    assert status_gen4["cumulative_train_sec"] > gen2_cum_sec
    assert status_gen4["lichess_rating"] is None

    with open(metrics_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 4
    assert [int(r["total_games"]) for r in rows] == [4, 8, 12, 16]
    assert [int(r["cumulative_models_created"]) for r in rows] == [7, 10, 13, 16]
    assert all(r["bot_name"] == "ESS CHESSBOT" for r in rows)

    # Gen 3 (non-eval gen right after resume) should still preserve gen 2's random_bot_winrate
    assert float(rows[2]["random_bot_winrate"]) == gen2_rand_wr

    # Cumulative training time must strictly increase and equal sum of gen_duration_sec
    cum_secs = [float(r["cumulative_train_sec"]) for r in rows]
    gen_secs = [float(r["gen_duration_sec"]) for r in rows]
    assert cum_secs == sorted(cum_secs)
    assert cum_secs[-1] > cum_secs[1]
    assert abs(cum_secs[-1] - sum(gen_secs)) < 1e-2


def test_random_pairing_and_elitism_preservation() -> None:
    torch.manual_seed(9)
    rng = random.Random(9)
    pop = [
        ChessEvalNet(conv_channels=8, head_channels=4, hidden_dim=16).eval()
        for _ in range(4)
    ]

    stats = run_tournament(
        population=pop,
        device="cpu",
        pairing="random",
        rounds=1,
        depth=1,
        max_plies=16,
        rng=rng,
    )
    assert stats.total_games == 2
    assert len(stats.scores) == 4

    next_pop, ranked = evolve_population(
        population=pop,
        scores=stats.scores,
        elite_ratio=0.25,
        survival_ratio=0.5,
        mutation_rate=0.5,
        mutation_std=0.1,
        crossover_rate=0.5,
        rng=rng,
    )
    assert len(next_pop) == 4

    # Top elite must be preserved identically
    top_original = pop[ranked[0]]
    for p_orig, p_elite in zip(top_original.parameters(), next_pop[0].parameters()):
        assert torch.equal(p_orig, p_elite)

    # At least one mutated offspring should differ from the elite
    any_diff = any(
        not torch.equal(p_e, p_c)
        for p_e, p_c in zip(next_pop[0].parameters(), next_pop[-1].parameters())
    )
    assert any_diff


def test_parallel_tournament_and_checkpoint_consistency(tmp_path: Path) -> None:
    """Verify num_workers=2 (spawn) with 4 agents x 1 gen preserves score sums and checkpoints."""
    torch.manual_seed(17)
    rng = random.Random(17)
    pop = [
        ChessEvalNet(conv_channels=8, head_channels=4, hidden_dim=16).eval()
        for _ in range(4)
    ]

    stats = run_tournament(
        population=pop,
        device="cpu",
        pairing="swiss",
        rounds=2,
        depth=1,
        max_plies=24,
        rng=rng,
        num_workers=2,
    )
    assert stats.total_games == 4
    assert stats.total_decisive + stats.total_draws == stats.total_games
    assert sum(stats.scores) == pytest.approx(float(stats.total_games))
    assert sum(stats.wins) == sum(stats.losses) == stats.total_decisive
    assert sum(stats.draws) == 2 * stats.total_draws
    for i in range(4):
        assert stats.scores[i] == pytest.approx(stats.wins[i] + 0.5 * stats.draws[i])
        assert stats.wins[i] + stats.draws[i] + stats.losses[i] == 2

    # Full 1-generation training with num_workers=2 and gen-1 anchor evaluation
    ckpt_dir = tmp_path / "parallel_ckpt"
    cfg = _make_mini_config(ckpt_dir)
    cfg["tournament"]["num_workers"] = 2
    cfg["evaluation"]["eval_on_gen_one"] = True
    cfg["evaluation"]["eval_random_games"] = 4

    train(
        config=cfg,
        checkpoint_dir=ckpt_dir,
        resume=False,
        generations_override=1,
        workers_override=2,
    )

    latest_file = ckpt_dir / "latest_gen.pt"
    best_file = ckpt_dir / "best_model.pt"
    metrics_file = ckpt_dir / "metrics.csv"
    status_file = ckpt_dir / "status.json"
    assert latest_file.exists()
    assert best_file.exists()
    assert metrics_file.exists()
    assert status_file.exists()

    gen_loaded, pop_loaded, _, _ = load_checkpoint(
        latest_file, device=torch.device("cpu")
    )
    assert gen_loaded == 1
    assert len(pop_loaded) == 4

    status = json.loads(status_file.read_text(encoding="utf-8"))
    best_payload = torch.load(best_file, map_location="cpu", weights_only=False)
    with open(metrics_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert status["generation"] == 1
    assert status["total_games"] == 4
    assert int(rows[0]["total_games"]) == 4
    assert status["random_bot_winrate"] is not None
    assert rows[0]["vs_random_win_rate"] != ""
    assert best_payload["generation"] == 1
    assert best_payload["internal_elo"] == pytest.approx(status["internal_elo"], abs=1e-6)
    assert float(rows[0]["internal_elo"]) == pytest.approx(status["internal_elo"], abs=1e-2)


def test_infinite_generations_cli_and_graceful_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --generations 0 / --workers CLI and graceful SIGTERM exit after gen 1."""
    args = parse_args(["--generations", "0", "--workers", "4"])
    assert args.generations == 0
    assert args.workers == 4

    default_cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
    assert default_cfg["tournament"]["num_workers"] == 1

    ckpt_dir = tmp_path / "sigterm_ckpt"
    cfg = _make_mini_config(ckpt_dir)
    cfg["tournament"]["rounds"] = 1
    cfg["tournament"]["max_plies"] = 16

    real_run_tournament = trainer_mod.run_tournament
    calls = {"count": 0}

    def _run_and_signal(*t_args, **t_kwargs):
        calls["count"] += 1
        res = real_run_tournament(*t_args, **t_kwargs)
        if calls["count"] == 1 and hasattr(signal, "SIGTERM"):
            signal.raise_signal(signal.SIGTERM)
        return res

    monkeypatch.setattr(trainer_mod, "run_tournament", _run_and_signal)

    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    train(
        config=cfg,
        checkpoint_dir=ckpt_dir,
        resume=False,
        generations_override=0,
        workers_override=1,
    )

    if hasattr(signal, "SIGTERM"):
        assert signal.getsignal(signal.SIGTERM) == prev_sigterm

    # Must have finished gen 1, saved all checkpoints, and stopped cleanly
    assert calls["count"] == 1
    assert (ckpt_dir / "latest_gen.pt").exists()
    assert (ckpt_dir / "best_model.pt").exists()
    assert (ckpt_dir / "metrics.csv").exists()
    status = json.loads((ckpt_dir / "status.json").read_text(encoding="utf-8"))
    assert status["generation"] == 1


def test_max_hours_time_budget_graceful_exit(tmp_path: Path) -> None:
    """Verify --generations 0 --max-hours 0.0001 finishes >=1 gen, saves checkpoints, and exits 0."""
    args_default = parse_args([])
    assert args_default.max_hours == pytest.approx(0.0)
    args_budget = parse_args(["--generations", "0", "--max-hours", "11.0"])
    assert args_budget.generations == 0
    assert args_budget.max_hours == pytest.approx(11.0)

    ckpt_dir = tmp_path / "budget_ckpt"
    cfg = _make_mini_config(ckpt_dir)
    cfg["tournament"]["rounds"] = 1
    cfg["tournament"]["max_plies"] = 16
    cfg["evaluation"]["eval_on_gen_one"] = True
    cfg["evaluation"]["eval_random_games"] = 2

    cfg_path = tmp_path / "mini_budget.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    project_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evolution.trainer",
            "--config",
            str(cfg_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--no-resume",
            "--generations",
            "0",
            "--max-hours",
            "0.0001",
            "--device",
            "cpu",
            "--workers",
            "1",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "[TimeBudget]" in proc.stdout

    latest_file = ckpt_dir / "latest_gen.pt"
    best_file = ckpt_dir / "best_model.pt"
    metrics_file = ckpt_dir / "metrics.csv"
    status_file = ckpt_dir / "status.json"
    assert latest_file.exists()
    assert best_file.exists()
    assert metrics_file.exists()
    assert status_file.exists()

    gen_loaded, pop_loaded, _, _ = load_checkpoint(
        latest_file, device=torch.device("cpu")
    )
    assert gen_loaded >= 1
    assert len(pop_loaded) == 4

    best_payload = torch.load(best_file, map_location="cpu", weights_only=False)
    assert best_payload["generation"] == gen_loaded

    status = json.loads(status_file.read_text(encoding="utf-8"))
    assert status["generation"] == gen_loaded

    with open(metrics_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == gen_loaded
    assert int(rows[-1]["generation"]) == gen_loaded

    # Sanity-check Kaggle notebook JSON validity
    kaggle_nb = json.loads(
        (project_root / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8")
    )
    assert kaggle_nb["nbformat"] == 4
    code_cells = [c for c in kaggle_nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
