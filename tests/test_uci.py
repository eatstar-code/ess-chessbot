"""Subprocess end-to-end tests for the UCI protocol engine (`uci/uci_engine.py`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List

import chess
import torch

from engine.model import ChessEvalNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _save_dummy_best_model(path: Path) -> Path:
    model = ChessEvalNet(conv_channels=8, head_channels=4, hidden_dim=16)
    payload = {
        "generation": 1,
        "model_config": model.get_config(),
        "state_dict": model.state_dict(),
        "best_score": 1.0,
    }
    torch.save(payload, path)
    return path


def _run_uci_session(cmd: List[str], commands: List[str], timeout: float = 30.0) -> List[str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdin_payload = "\n".join(commands) + "\n"
    stdout, stderr = proc.communicate(stdin_payload, timeout=timeout)
    assert proc.returncode == 0, f"UCI exited with {proc.returncode}; stderr:\n{stderr}"
    return [line.strip() for line in stdout.splitlines() if line.strip()]


def test_uci_subprocess_startpos_go_depth_2(tmp_path: Path) -> None:
    weights_path = _save_dummy_best_model(tmp_path / "best_model.pt")
    lines = _run_uci_session(
        [
            sys.executable,
            "-u",
            "-m",
            "uci.uci_engine",
            "--weights",
            str(weights_path),
            "--device",
            "cpu",
        ],
        [
            "uci",
            "isready",
            "ucinewgame",
            "position startpos",
            "go depth 2",
            "quit",
        ],
    )

    assert "id name ESS CHESSBOT" in lines
    assert "uciok" in lines
    assert "readyok" in lines

    bestmove_lines = [ln for ln in lines if ln.startswith("bestmove ")]
    assert len(bestmove_lines) == 1
    move_uci = bestmove_lines[0].split()[1]

    board = chess.Board()
    move = chess.Move.from_uci(move_uci)
    assert move in board.legal_moves


def test_uci_subprocess_movetime_and_wtime_btime(tmp_path: Path) -> None:
    weights_path = _save_dummy_best_model(tmp_path / "best_model.pt")
    script_path = PROJECT_ROOT / "uci" / "uci_engine.py"

    lines = _run_uci_session(
        [
            sys.executable,
            "-u",
            str(script_path),
            "--weights",
            str(weights_path),
            "--device",
            "cpu",
        ],
        [
            "uci",
            "isready",
            "position startpos moves e2e4 e7e5",
            "go movetime 150",
            "position startpos moves e2e4 e7e5 g1f3",
            "go wtime 5000 btime 5000 winc 100 binc 100",
            "quit",
        ],
    )

    bestmove_lines = [ln for ln in lines if ln.startswith("bestmove ")]
    assert len(bestmove_lines) == 2

    # First move: White to move after 1. e4 e5
    b1 = chess.Board()
    b1.push_uci("e2e4")
    b1.push_uci("e7e5")
    m1 = chess.Move.from_uci(bestmove_lines[0].split()[1])
    assert m1 in b1.legal_moves

    # Second move: Black to move after 1. e4 e5 2. Nf3
    b2 = b1.copy()
    b2.push_uci("g1f3")
    m2 = chess.Move.from_uci(bestmove_lines[1].split()[1])
    assert m2 in b2.legal_moves
