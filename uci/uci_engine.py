"""Standard UCI protocol entrypoint for ChessEvoBot (compatible with lichess-bot).

Usage:
    python -m uci.uci_engine --weights checkpoints/best_model.pt --depth 2
    python uci/uci_engine.py --weights checkpoints/best_model.pt --depth 2

Supported UCI commands:
    uci, isready, setoption, ucinewgame, position, go, stop, quit
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Support direct execution (`python uci/uci_engine.py`) as well as `python -m uci.uci_engine`
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import chess
import torch

from engine.model import ChessEvalNet, get_device
from engine.search import MATE_SCORE, MATE_THRESHOLD, SearchEngine, SearchResult


def load_best_model(
    weights_path: Optional[str],
    device: torch.device,
) -> Tuple[ChessEvalNet, Dict[str, object]]:
    """Load `best_model.pt` (or initialize a fresh zero-base network if omitted)."""
    if weights_path is None:
        env_path = os.environ.get("CHESS_EVO_MODEL")
        if env_path:
            weights_path = env_path
        elif Path("checkpoints/best_model.pt").exists():
            weights_path = "checkpoints/best_model.pt"

    if weights_path is not None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Model weights not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            model_cfg = payload.get("model_config", {})
            model = ChessEvalNet.from_config(model_cfg).to(device)
            model.load_state_dict(payload["state_dict"])
            meta = {
                "generation": payload.get("generation"),
                "best_score": payload.get("best_score"),
            }
        else:
            # Support loading a raw state_dict directly as fallback
            model = ChessEvalNet().to(device)
            model.load_state_dict(payload)
            meta = {}
        model.eval()
        return model, meta

    print(
        "info string Warning: no weights file provided; using randomly initialized ChessEvalNet",
        file=sys.stderr,
        flush=True,
    )
    model = ChessEvalNet().to(device)
    model.eval()
    return model, {}


def _send(line: str) -> None:
    """Write a single UCI response line immediately without output buffering."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _parse_position(tokens: List[str]) -> chess.Board:
    """Parse `position startpos [moves ...]` or `position fen <fen> [moves ...]`."""
    board = chess.Board()
    if len(tokens) < 2:
        return board

    idx = 1
    if tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif tokens[idx] == "fen":
        idx += 1
        fen_parts: List[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_parts.append(tokens[idx])
            idx += 1
        if fen_parts:
            board = chess.Board(" ".join(fen_parts))

    if idx < len(tokens) and tokens[idx] == "moves":
        for move_uci in tokens[idx + 1 :]:
            try:
                move = chess.Move.from_uci(move_uci)
                if move in board.legal_moves:
                    board.push(move)
            except ValueError:
                break

    return board


def _parse_go_params(
    tokens: List[str],
    board: chess.Board,
    default_depth: int,
    max_timed_depth: int = 4,
) -> Tuple[int, Optional[float]]:
    """Parse `go ...` command into `(target_depth, time_limit_sec)`."""
    params: Dict[str, int] = {}
    i = 1
    while i < len(tokens):
        key = tokens[i]
        if key in ("depth", "movetime", "wtime", "btime", "winc", "binc", "movestogo", "nodes"):
            if i + 1 < len(tokens):
                try:
                    params[key] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
                continue
        i += 1

    # Explicit fixed depth
    if "depth" in params:
        depth = max(1, params["depth"])
        time_limit: Optional[float] = None
        if "movetime" in params:
            time_limit = max(0.05, (params["movetime"] / 1000.0) * 0.85)
        return depth, time_limit

    # Explicit movetime
    if "movetime" in params:
        budget = max(0.05, (params["movetime"] / 1000.0) * 0.85)
        return max(default_depth, max_timed_depth), budget

    # Clock-based wtime / btime allocation
    time_key = "wtime" if board.turn == chess.WHITE else "btime"
    inc_key = "winc" if board.turn == chess.WHITE else "binc"
    if time_key in params:
        remaining_ms = max(50, params[time_key])
        inc_ms = max(0, params.get(inc_key, 0))
        moves_to_go = max(1, params.get("movestogo", 30))

        # Allocate conservative share of remaining time + half increment, capped at 20%
        alloc_ms = (remaining_ms / moves_to_go) + 0.5 * inc_ms
        alloc_ms = min(alloc_ms, remaining_ms * 0.20)
        budget = max(0.05, (alloc_ms / 1000.0) * 0.90)
        return max(default_depth, max_timed_depth), budget

    # Default fixed depth (e.g. plain `go` or `go infinite`)
    return default_depth, None


def _format_uci_info(result: SearchResult) -> str:
    """Format a standard UCI `info` line from a `SearchResult`."""
    elapsed_ms = max(1, int(result.elapsed_sec * 1000))
    nps = int(result.nodes / max(result.elapsed_sec, 1e-4))
    if abs(result.score) >= MATE_THRESHOLD:
        plies_to_mate = max(1, int(round(MATE_SCORE - abs(result.score))))
        moves_to_mate = (plies_to_mate + 1) // 2
        signed_mate = moves_to_mate if result.score > 0 else -moves_to_mate
        score_str = f"mate {signed_mate}"
    else:
        cp = int(round(result.score * 500.0))
        score_str = f"cp {cp}"

    pv = result.best_move.uci() if result.best_move is not None else ""
    parts = [
        "info",
        f"depth {result.depth}",
        f"score {score_str}",
        f"nodes {result.nodes}",
        f"nps {nps}",
        f"time {elapsed_ms}",
    ]
    if pv:
        parts.append(f"pv {pv}")
    return " ".join(parts)


class UCIEngine:
    """Stateful UCI protocol loop wrapper around `SearchEngine`."""

    def __init__(
        self,
        model: ChessEvalNet,
        device: torch.device,
        default_depth: int = 2,
        tie_break_eps: float = 1e-4,
        max_batch_size: int = 4096,
    ) -> None:
        self.default_depth = max(1, int(default_depth))
        self.engine = SearchEngine(
            model=model,
            device=device,
            default_depth=self.default_depth,
            tie_break_eps=tie_break_eps,
            temperature=0.0,
            max_batch_size=max_batch_size,
        )
        self.board = chess.Board()

    def handle_command(self, line: str) -> bool:
        """Process one UCI command line. Returns False when `quit` is received."""
        stripped = line.strip()
        if not stripped:
            return True

        tokens = stripped.split()
        cmd = tokens[0]

        if cmd == "uci":
            _send("id name ESS CHESSBOT")
            _send("id author ESS CHESSBOT")
            _send(f"option name Depth type spin default {self.default_depth} min 1 max 6")
            _send("option name Threads type spin default 1 min 1 max 1")
            _send("uciok")
        elif cmd == "isready":
            _send("readyok")
        elif cmd == "setoption":
            self._handle_setoption(tokens)
        elif cmd == "ucinewgame":
            self.board = chess.Board()
        elif cmd == "position":
            self.board = _parse_position(tokens)
        elif cmd == "go":
            self._handle_go(tokens)
        elif cmd == "stop":
            pass
        elif cmd == "quit":
            return False

        return True

    def _handle_setoption(self, tokens: List[str]) -> None:
        lower = [t.lower() for t in tokens]
        if "name" not in lower or "value" not in lower:
            return
        name_idx = lower.index("name") + 1
        val_idx = lower.index("value")
        name = " ".join(lower[name_idx:val_idx]).strip()
        value = " ".join(tokens[val_idx + 1 :]).strip()
        if name == "depth":
            try:
                self.default_depth = max(1, min(6, int(value)))
                self.engine.default_depth = self.default_depth
            except ValueError:
                pass

    def _handle_go(self, tokens: List[str]) -> None:
        legal_moves = list(self.board.legal_moves)
        if not legal_moves:
            _send("bestmove 0000")
            return

        depth, time_limit = _parse_go_params(
            tokens, self.board, default_depth=self.default_depth
        )
        result = self.engine.search(self.board, depth=depth, time_limit=time_limit)
        best_move = result.best_move
        if best_move is None or best_move not in self.board.legal_moves:
            best_move = legal_moves[0]

        _send(_format_uci_info(result))
        _send(f"bestmove {best_move.uci()}")

    def run_loop(self) -> None:
        """Read UCI commands line-by-line from stdin until EOF or `quit`."""
        try:
            sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
        except Exception:
            pass

        for raw_line in sys.stdin:
            keep_going = self.handle_command(raw_line)
            if not keep_going:
                break


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ChessEvoBot UCI Engine")
    parser.add_argument(
        "--weights",
        "--model",
        dest="weights",
        type=str,
        default=None,
        help="Path to best_model.pt weights file",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Default alpha-beta search depth (default: 2)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run inference on ('auto', 'cuda', or 'cpu')",
    )
    parser.add_argument(
        "--tie-break-eps",
        type=float,
        default=1e-4,
        help="Micro tie-breaker epsilon for equal top root evaluations",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    device = get_device(args.device)
    model, _ = load_best_model(args.weights, device=device)
    uci = UCIEngine(
        model=model,
        device=device,
        default_depth=args.depth,
        tie_break_eps=args.tie_break_eps,
    )
    uci.run_loop()


if __name__ == "__main__":
    main()
