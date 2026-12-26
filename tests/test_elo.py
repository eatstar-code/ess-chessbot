"""Unit and integration tests for fixed-anchor (Hall of Fame) Elo and comparison schema."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
import torch

from engine.model import ChessEvalNet
from evolution.elo import (
    AnchorMatchResult,
    ELO_COMPARISON_COLUMNS,
    ELO_COMPARISON_FILENAME,
    RANDOM_BOT_ELO,
    ensure_elo_comparison_csv,
    estimate_elo_from_anchors,
    expected_score,
    get_hof_dir,
    list_hof_anchors,
    load_hof_model,
    save_hof_snapshot,
)
from evolution.trainer import load_config, train

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_expected_score_and_single_anchor_elo() -> None:
    assert expected_score(400.0, 400.0) == pytest.approx(0.5, abs=1e-9)
    assert expected_score(800.0, 400.0) == pytest.approx(10.0 / 11.0, abs=1e-6)
    assert expected_score(400.0, 800.0) == pytest.approx(1.0 / 11.0, abs=1e-6)

    # 50% vs RandomBot (400.0) -> exact 400.0
    elo_50 = estimate_elo_from_anchors(
        [AnchorMatchResult("random_bot", RANDOM_BOT_ELO, games=20, wins=10, draws=0, losses=10)]
    )
    assert elo_50 == pytest.approx(400.0, abs=0.01)

    # 75% vs RandomBot (400.0) -> 400 + 400*log10(3) = 590.85
    expected_75 = 400.0 + 400.0 * math.log10(3.0)
    elo_75 = estimate_elo_from_anchors(
        [AnchorMatchResult("random_bot", RANDOM_BOT_ELO, games=20, wins=15, draws=0, losses=5)]
    )
    assert elo_75 == pytest.approx(expected_75, abs=0.02)

    # 25% vs RandomBot (400.0) -> 400 - 400*log10(3) = 209.15
    expected_25 = 400.0 - 400.0 * math.log10(3.0)
    elo_25 = estimate_elo_from_anchors(
        [AnchorMatchResult("random_bot", RANDOM_BOT_ELO, games=20, wins=5, draws=0, losses=15)]
    )
    assert elo_25 == pytest.approx(expected_25, abs=0.02)

    # Extreme scores stay finite and strictly monotonic
    elo_19_5 = estimate_elo_from_anchors(
        [AnchorMatchResult("random_bot", RANDOM_BOT_ELO, games=20, wins=19, draws=1, losses=0)]
    )
    elo_20 = estimate_elo_from_anchors(
        [AnchorMatchResult("random_bot", RANDOM_BOT_ELO, games=20, wins=20, draws=0, losses=0)]
    )
    elo_0 = estimate_elo_from_anchors(
        [AnchorMatchResult("random_bot", RANDOM_BOT_ELO, games=20, wins=0, draws=0, losses=20)]
    )
    assert elo_20 > elo_19_5 > elo_75 > elo_50 > elo_25 > elo_0 >= 0.0


def test_multi_anchor_elo_recovery_and_stability() -> None:
    # True rating = 850.0 evaluated against RandomBot (400) + 3 fixed HoF anchors
    true_elo = 850.0
    anchors = [
        ("random_bot", 400.0, 200),
        ("hof_gen_0010", 600.0, 200),
        ("hof_gen_0020", 750.0, 200),
        ("hof_gen_0030", 900.0, 200),
    ]

    results = []
    for name, anchor_elo, n_games in anchors:
        exp = expected_score(true_elo, anchor_elo)
        # Represent score with half-point precision using wins/draws
        half_points = int(round(exp * n_games * 2))
        wins = half_points // 2
        draws = half_points % 2
        losses = n_games - wins - draws
        results.append(AnchorMatchResult(name, anchor_elo, n_games, wins, draws, losses))

    est_1 = estimate_elo_from_anchors(results)
    est_2 = estimate_elo_from_anchors(results)
    assert est_1 == pytest.approx(true_elo, abs=1.5)
    # Identical performance against fixed anchors never drifts
    assert est_1 == est_2


def test_hof_snapshot_save_and_recent_three_selection(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    torch.manual_seed(7)

    saved_models = {}
    for gen, frozen_elo in [(10, 510.0), (20, 620.5), (30, 730.25), (40, 840.75), (50, 950.0)]:
        net = ChessEvalNet(conv_channels=8, head_channels=4, hidden_dim=16).eval()
        saved_models[gen] = net
        path = save_hof_snapshot(
            checkpoint_dir=ckpt_dir,
            generation=gen,
            model=net,
            internal_elo=frozen_elo,
            model_config=net.get_config(),
        )
        assert path.exists()
        assert path.parent == get_hof_dir(ckpt_dir)

    # Before gen 50, max 3 -> must select gens 20, 30, 40 with exact frozen ELOs
    anchors_before_50 = list_hof_anchors(ckpt_dir, before_generation=50, max_anchors=3)
    assert [a.generation for a in anchors_before_50] == [20, 30, 40]
    assert [a.elo for a in anchors_before_50] == [620.5, 730.25, 840.75]

    # Before gen 55, max 3 -> must select gens 30, 40, 50
    anchors_before_55 = list_hof_anchors(ckpt_dir, before_generation=55, max_anchors=3)
    assert [a.generation for a in anchors_before_55] == [30, 40, 50]
    assert [a.elo for a in anchors_before_55] == [730.25, 840.75, 950.0]

    # Loaded model weights must match saved snapshot identically
    reloaded = load_hof_model(anchors_before_55[-1], device="cpu")
    for p_orig, p_load in zip(saved_models[50].parameters(), reloaded.parameters()):
        assert torch.equal(p_orig, p_load)


def test_elo_comparison_csv_auto_init_and_preservation(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_cmp"
    csv_path = ensure_elo_comparison_csv(ckpt_dir)

    assert csv_path == ckpt_dir / ELO_COMPARISON_FILENAME
    assert csv_path.exists()

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [
        [
            "model_generation",
            "internal_elo",
            "site",
            "time_control",
            "site_elo",
            "site_rd",
            "site_games",
            "recorded_at",
        ]
    ]
    assert rows[0] == ELO_COMPARISON_COLUMNS

    # Append a real comparison row and verify subsequent calls preserve it
    sample_row = ["50", "812.50", "lichess", "rapid", "945", "65.2", "30", "2026-12-26T00:00:00Z"]
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(sample_row)

    ensure_elo_comparison_csv(ckpt_dir)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows_after = list(csv.reader(f))
    assert len(rows_after) == 2
    assert rows_after[1] == sample_row


def test_config_yaml_defaults() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    assert cfg["tournament"]["rounds"] == 6
    assert cfg["tournament"]["max_plies"] == 240
    assert cfg["evolution"]["elite_ratio"] == pytest.approx(0.125)
    assert cfg["evolution"]["mutation_std"] == pytest.approx(0.08)
    assert cfg["evaluation"]["eval_on_gen_one"] is True
    assert cfg["evaluation"]["eval_interval"] == 5
    assert cfg["evaluation"]["hof_interval"] == 10
    assert cfg["evaluation"]["hof_max_anchors"] == 3
    assert float(cfg["evaluation"]["random_bot_elo"]) == pytest.approx(400.0)


def test_trainer_fixed_anchor_elo_gen1_hof_and_no_drift(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_hof_e2e"
    cfg = {
        "bot_name": "ESS CHESSBOT",
        "device": "cpu",
        "seed": 77,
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
            "rounds": 1,
            "max_plies": 20,
        },
        "evolution": {
            "population_size": 4,
            "num_generations": 4,
            "elite_ratio": 0.25,
            "survival_ratio": 0.5,
            "mutation_rate": 0.2,
            "mutation_std": 0.05,
            "crossover_rate": 0.3,
        },
        "evaluation": {
            "eval_interval": 2,
            "eval_on_gen_one": True,
            "eval_random_games": 2,
            "eval_max_plies": 20,
            "hof_interval": 2,
            "hof_max_anchors": 3,
            "hof_eval_games": 2,
            "random_bot_elo": 400.0,
        },
        "checkpoint": {
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
    }

    # Phase 1: Generations 1..4
    train(config=cfg, checkpoint_dir=ckpt_dir, resume=False, generations_override=4)

    # 1. elo_comparison.csv auto-initialized with exact schema header
    cmp_csv = ckpt_dir / ELO_COMPARISON_FILENAME
    assert cmp_csv.exists()
    with open(cmp_csv, "r", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert header == ELO_COMPARISON_COLUMNS

    # 2. Hall of Fame snapshots created at gen 2 and gen 4
    hof_gen2 = get_hof_dir(ckpt_dir) / "hof_gen_0002.pt"
    hof_gen4 = get_hof_dir(ckpt_dir) / "hof_gen_0004.pt"
    assert hof_gen2.exists()
    assert hof_gen4.exists()

    # 3. Verify metrics.csv rows for gen 1..4
    with open(ckpt_dir / "metrics.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4

    # Gen 1 (eval_on_gen_one=True): evaluated against random_bot only (1 anchor)
    assert rows[0]["vs_random_win_rate"] != ""
    assert rows[0]["random_bot_winrate"] != ""
    assert rows[0]["elo_anchors_count"] == "1"

    # Gen 2 (eval_interval=2): evaluated against random_bot only (no prior HoF yet)
    assert rows[1]["vs_random_win_rate"] != ""
    assert rows[1]["elo_anchors_count"] == "1"
    hof2_payload = torch.load(hof_gen2, map_location="cpu", weights_only=False)
    assert hof2_payload["internal_elo"] == pytest.approx(float(rows[1]["internal_elo"]), abs=0.01)

    # Gen 3 (non-eval gen): NO drift in internal_elo (must remain equal to Gen 2)
    assert rows[2]["vs_random_win_rate"] == ""
    assert rows[2]["elo_anchors_count"] == ""
    assert float(rows[2]["internal_elo"]) == pytest.approx(float(rows[1]["internal_elo"]), abs=1e-6)

    # Gen 4 (eval_interval=2): evaluated against random_bot + hof_gen_0002 (2 anchors)
    assert rows[3]["vs_random_win_rate"] != ""
    assert rows[3]["elo_anchors_count"] == "2"

    status_gen4 = json.loads((ckpt_dir / "status.json").read_text(encoding="utf-8"))
    assert status_gen4["hof_count"] == 2
    assert len(status_gen4["elo_anchors"]) == 2
    assert [a["name"] for a in status_gen4["elo_anchors"]] == ["random_bot", "hof_gen_0002"]
    assert status_gen4["elo_anchors"][0]["anchor_elo"] == pytest.approx(400.0)
    assert status_gen4["elo_anchors"][1]["anchor_elo"] == pytest.approx(hof2_payload["internal_elo"])
    assert status_gen4["internal_elo"] == pytest.approx(float(rows[3]["internal_elo"]), abs=0.01)

    # Phase 2: Resume to generation 6 -> Gen 6 must evaluate against random_bot + hof_gen_0002 + hof_gen_0004 (3 anchors)
    train(config=cfg, checkpoint_dir=ckpt_dir, resume=True, generations_override=6)

    status_gen6 = json.loads((ckpt_dir / "status.json").read_text(encoding="utf-8"))
    assert status_gen6["hof_count"] == 3
    assert [a["name"] for a in status_gen6["elo_anchors"]] == [
        "random_bot",
        "hof_gen_0002",
        "hof_gen_0004",
    ]
