"""Alpha-beta search with batched GPU/CPU leaf evaluation and zero-base rules.

Key properties:
- Strictly zero-base: NO hardcoded piece values or Piece-Square Tables.
- Terminal states: checkmate = +-(1e6 - ply) (faster mates preferred), draw = 0.0.
- Batched leaf evaluation:
  - At depth <= 2 (default depth=2), all non-terminal leaf positions across the
    search tree are collected and evaluated in ONE batched `model(batch_tensor)`
    call (chunked only if exceeding `max_batch_size`), then evaluated via exact
    alpha-beta minimax.
  - At depth >= 3, recursive alpha-beta pruning runs down to the bottom 1-ply
    frontier, where all leaf children of each frontier node are evaluated in a
    single batched GPU/CPU call, with optional iterative deepening and time
    budgeting for UCI play.
- Micro tie-breaking / temperature option at the root prevents identical plays
  when generation-0 networks assign equal evaluations.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import chess
import torch

from engine.encoding import (
    RawBoardFeatures,
    encode_extracted_features,
    extract_board_features,
)
from engine.model import ChessEvalNet, get_device

MATE_SCORE: float = 1_000_000.0
MATE_THRESHOLD: float = 900_000.0
INF: float = 1e9


@dataclass
class SearchResult:
    """Result returned by `SearchEngine.search`."""

    best_move: Optional[chess.Move]
    score: float  # From perspective of the side to move at root
    depth: int
    nodes: int
    model_calls: int
    elapsed_sec: float


class _SearchTimeout(Exception):
    """Internal signal raised when the search time limit expires."""


class SearchEngine:
    """Alpha-beta search engine powered by batched `ChessEvalNet` leaf evaluation."""

    def __init__(
        self,
        model: ChessEvalNet,
        device: Union[str, torch.device] = "auto",
        default_depth: int = 2,
        tie_break_eps: float = 1e-4,
        temperature: float = 0.0,
        max_batch_size: int = 4096,
        seed: Optional[int] = None,
    ) -> None:
        self.device = get_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.default_depth = max(1, int(default_depth))
        self.tie_break_eps = float(tie_break_eps)
        self.temperature = float(temperature)
        self.max_batch_size = max(1, int(max_batch_size))
        self.rng = random.Random(seed)

    def _terminal_score_no_moves(self, board: chess.Board, ply: int) -> float:
        """Score a position known to have zero legal moves (from side-to-move POV)."""
        if board.is_check():
            return -(MATE_SCORE - ply)
        return 0.0

    def _is_rule_draw(self, board: chess.Board) -> bool:
        """Check draw conditions handled strictly by chess rules."""
        return (
            board.halfmove_clock >= 100
            or board.is_insufficient_material()
            or board.is_repetition(3)
        )

    def _leaf_terminal_score(self, board: chess.Board, ply: int) -> Optional[float]:
        """Return exact terminal score if leaf is game over, else None.

        Uses `next(board.generate_legal_moves(), None)` to avoid materializing
        all legal moves at leaf nodes.
        """
        if next(board.generate_legal_moves(), None) is None:
            return self._terminal_score_no_moves(board, ply)
        if self._is_rule_draw(board):
            return 0.0
        return None

    @torch.inference_mode()
    def _evaluate_feature_batch(
        self,
        features: Sequence[RawBoardFeatures],
        turns: Sequence[bool],
    ) -> Tuple[List[float], int]:
        """Run batched model inference and convert White-POV outputs to side-to-move POV."""
        total = len(features)
        if total == 0:
            return [], 0

        scores: List[float] = []
        calls = 0
        for start in range(0, total, self.max_batch_size):
            end = min(start + self.max_batch_size, total)
            batch_tensor = encode_extracted_features(
                features[start:end], device=self.device
            )
            preds = self.model(batch_tensor).detach().cpu().tolist()
            calls += 1
            for val, is_white in zip(preds, turns[start:end]):
                scores.append(float(val) if is_white else -float(val))
        return scores, calls

    def _select_root_move(
        self,
        move_scores: List[Tuple[chess.Move, float]],
    ) -> Tuple[chess.Move, float]:
        """Select root move with optional tie-breaking or softmax temperature.

        Forced checkmate lines are never degraded by tie-breaking or sampling.
        """
        best_score = max(score for _, score in move_scores)

        # If a winning forced mate exists, only choose among moves achieving exact best mate
        if best_score >= MATE_THRESHOLD:
            mate_moves = [m for m, s in move_scores if s == best_score]
            return self.rng.choice(mate_moves), best_score

        # Optional temperature sampling for non-terminal root positions
        if self.temperature > 0.0 and len(move_scores) > 1:
            # Exclude moves that walk into forced checkmate if any safe move exists
            safe = [(m, s) for m, s in move_scores if s > -MATE_THRESHOLD]
            candidates = safe if safe else move_scores
            max_s = max(s for _, s in candidates)
            weights = [math.exp((s - max_s) / self.temperature) for _, s in candidates]
            total_w = sum(weights)
            if total_w > 0.0 and math.isfinite(total_w):
                pick = self.rng.random() * total_w
                acc = 0.0
                for (move, score), w in zip(candidates, weights):
                    acc += w
                    if pick <= acc:
                        return move, score
                return candidates[-1]

        # Micro tie-breaker among top moves within tie_break_eps
        eps = self.tie_break_eps
        if eps > 0.0:
            if best_score <= -MATE_THRESHOLD:
                # All moves get mated; only tie-break exact longest delay
                tied = [(m, s) for m, s in move_scores if s == best_score]
            else:
                tied = [
                    (m, s)
                    for m, s in move_scores
                    if s >= best_score - eps and s > -MATE_THRESHOLD
                ]
                if not tied:
                    tied = [(m, s) for m, s in move_scores if s == best_score]
            return self.rng.choice(tied)

        for move, score in move_scores:
            if score == best_score:
                return move, score
        return move_scores[0]

    def _search_batched_shallow(
        self,
        board: chess.Board,
        depth: int,
        deadline: Optional[float],
    ) -> Tuple[List[Tuple[chess.Move, float]], int, int]:
        """Exact alpha-beta search for depth 1 or 2 using ONE batched model call.

        All non-terminal leaves across the tree are gathered without copying
        `chess.Board` objects, evaluated in a single GPU/CPU batch pass, and
        then backed up with exact alpha-beta minimax.
        """
        root_moves = list(board.legal_moves)
        if not root_moves:
            return [], 1, 0

        leaf_features: List[RawBoardFeatures] = []
        leaf_turns: List[bool] = []
        nodes = 1

        # Each root move maps to either a known float terminal score OR
        # a list of child specs (for depth 2) / single leaf index (for depth 1).
        if depth == 1:
            root_specs: List[Tuple[chess.Move, Union[float, int]]] = []
            for move in root_moves:
                if deadline is not None and time.perf_counter() >= deadline:
                    raise _SearchTimeout()
                board.push(move)
                nodes += 1
                term = self._leaf_terminal_score(board, ply=1)
                if term is not None:
                    # Negate child (ply 1) score for root (ply 0)
                    root_specs.append((move, -term))
                else:
                    idx = len(leaf_features)
                    leaf_features.append(extract_board_features(board))
                    leaf_turns.append(board.turn == chess.WHITE)
                    root_specs.append((move, idx))
                board.pop()

            leaf_scores, calls = self._evaluate_feature_batch(leaf_features, leaf_turns)
            move_scores: List[Tuple[chess.Move, float]] = []
            for move, spec in root_specs:
                if isinstance(spec, float):
                    move_scores.append((move, spec))
                else:
                    move_scores.append((move, -leaf_scores[spec]))
            return move_scores, nodes, calls

        # depth == 2: collect all non-terminal ply-2 leaves in one pass
        # ply1_specs[i] = (move, terminal_score_for_root OR list of (float_term | int_leaf_idx))
        ply1_specs: List[Tuple[chess.Move, Union[float, List[Union[float, int]]]]] = []
        for move1 in root_moves:
            if deadline is not None and time.perf_counter() >= deadline:
                raise _SearchTimeout()
            board.push(move1)
            nodes += 1
            ply2_moves = list(board.legal_moves)
            if not ply2_moves:
                term1 = self._terminal_score_no_moves(board, ply=1)
                ply1_specs.append((move1, -term1))
                board.pop()
                # Immediate mate-in-1 found; no need to evaluate other subtrees deeply
                # if we want pure exact mate-in-1, we can return immediately!
                if -term1 >= MATE_THRESHOLD:
                    return [(move1, -term1)], nodes, 0
                continue

            if self._is_rule_draw(board):
                ply1_specs.append((move1, 0.0))
                board.pop()
                continue

            children_specs: List[Union[float, int]] = []
            for move2 in ply2_moves:
                board.push(move2)
                nodes += 1
                term2 = self._leaf_terminal_score(board, ply=2)
                if term2 is not None:
                    # From ply-1 player's perspective, score of move2 is -term2
                    children_specs.append(-term2)
                else:
                    idx = len(leaf_features)
                    leaf_features.append(extract_board_features(board))
                    leaf_turns.append(board.turn == chess.WHITE)
                    children_specs.append(idx)
                board.pop()

            ply1_specs.append((move1, children_specs))
            board.pop()

        # Single batched GPU/CPU forward pass for ALL ply-2 leaves
        leaf_scores, calls = self._evaluate_feature_batch(leaf_features, leaf_turns)

        # Exact alpha-beta backup over ply 1 -> root.
        # Keep strict cutoff margin when tie_break_eps > 0 so no fail-low blunder
        # can ever appear tied with alpha; disable ply-1 cutoff if temperature > 0.
        alpha = -INF
        use_cutoff = self.temperature <= 0.0
        move_scores = []
        for move1, spec in ply1_specs:
            if isinstance(spec, float):
                score_for_root = spec
            else:
                # Opponent at ply 1 maximizes their own score
                opp_best = -INF
                cutoff = -(alpha - self.tie_break_eps) if use_cutoff else INF
                for child in spec:
                    if isinstance(child, float):
                        opp_val = child
                    else:
                        opp_val = -leaf_scores[child]
                    if opp_val > opp_best:
                        opp_best = opp_val
                        if use_cutoff and opp_best > cutoff:
                            break
                score_for_root = -opp_best

            move_scores.append((move1, score_for_root))
            if score_for_root > alpha:
                alpha = score_for_root

        return move_scores, nodes, calls

    def _alpha_beta_deep(
        self,
        board: chess.Board,
        depth: int,
        ply: int,
        alpha: float,
        beta: float,
        stats: List[int],
        deadline: Optional[float],
    ) -> float:
        """Recursive negamax alpha-beta with batched 1-ply leaf evaluation."""
        if deadline is not None and time.perf_counter() >= deadline:
            raise _SearchTimeout()

        moves = list(board.legal_moves)
        if not moves:
            return self._terminal_score_no_moves(board, ply)
        if ply > 0 and self._is_rule_draw(board):
            return 0.0

        # Frontier (depth == 1): batch-evaluate all non-terminal leaf children at once
        if depth == 1:
            leaf_features: List[RawBoardFeatures] = []
            leaf_turns: List[bool] = []
            best_term = -INF
            for move in moves:
                board.push(move)
                stats[0] += 1
                term = self._leaf_terminal_score(board, ply + 1)
                if term is not None:
                    val = -term
                    if val > best_term:
                        best_term = val
                else:
                    leaf_features.append(extract_board_features(board))
                    leaf_turns.append(board.turn == chess.WHITE)
                board.pop()

            if best_term >= beta:
                return best_term

            leaf_scores, calls = self._evaluate_feature_batch(leaf_features, leaf_turns)
            stats[1] += calls

            best = best_term
            for s in leaf_scores:
                val = -s
                if val > best:
                    best = val
                    if best >= beta:
                        return best
            return best

        best = -INF
        for move in moves:
            board.push(move)
            stats[0] += 1
            val = -self._alpha_beta_deep(
                board, depth - 1, ply + 1, -beta, -alpha, stats, deadline
            )
            board.pop()
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    def _search_fixed_depth(
        self,
        board: chess.Board,
        depth: int,
        move_order: Optional[List[chess.Move]] = None,
        deadline: Optional[float] = None,
    ) -> Tuple[List[Tuple[chess.Move, float]], int, int]:
        """Run a fixed-depth search returning `(move_scores, nodes, model_calls)`."""
        if depth <= 2:
            return self._search_batched_shallow(board, depth, deadline)

        root_moves = list(move_order) if move_order is not None else list(board.legal_moves)
        if not root_moves:
            return [], 1, 0

        stats = [1, 0]  # [nodes, model_calls]
        alpha = -INF
        beta = INF
        move_scores: List[Tuple[chess.Move, float]] = []

        for move in root_moves:
            if deadline is not None and time.perf_counter() >= deadline:
                raise _SearchTimeout()
            board.push(move)
            stats[0] += 1
            search_alpha = -INF if self.temperature > 0.0 else (alpha - self.tie_break_eps)
            val = -self._alpha_beta_deep(
                board, depth - 1, 1, -beta, -search_alpha, stats, deadline
            )
            board.pop()
            move_scores.append((move, val))
            if val > alpha:
                alpha = val
            if val >= MATE_THRESHOLD:
                break

        return move_scores, stats[0], stats[1]

    def search(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> SearchResult:
        """Find the best move for `board` using batched alpha-beta search.

        When `time_limit` is provided, iterative deepening is used from depth 1
        up to `depth` (defaulting to `default_depth`) so a legal move is always
        returned safely before the deadline.
        """
        start_time = time.perf_counter()
        target_depth = self.default_depth if depth is None else max(1, int(depth))

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            score = self._terminal_score_no_moves(board, ply=0)
            return SearchResult(
                best_move=None,
                score=score,
                depth=0,
                nodes=1,
                model_calls=0,
                elapsed_sec=time.perf_counter() - start_time,
            )

        if len(legal_moves) == 1:
            return SearchResult(
                best_move=legal_moves[0],
                score=0.0,
                depth=1,
                nodes=1,
                model_calls=0,
                elapsed_sec=time.perf_counter() - start_time,
            )

        # Single-depth fast path when no time limit is specified
        if time_limit is None:
            work_board = board.copy(stack=True)
            move_scores, nodes, calls = self._search_fixed_depth(
                work_board, target_depth, deadline=None
            )
            best_move, best_score = self._select_root_move(move_scores)
            return SearchResult(
                best_move=best_move,
                score=best_score,
                depth=target_depth,
                nodes=nodes,
                model_calls=calls,
                elapsed_sec=time.perf_counter() - start_time,
            )

        # Iterative deepening with time limit (used by UCI movetime / wtime/btime)
        deadline = start_time + max(0.01, float(time_limit))
        total_nodes = 0
        total_calls = 0
        completed_depth = 0
        best_move: chess.Move = legal_moves[0]
        best_score: float = 0.0
        ordered_moves: List[chess.Move] = legal_moves

        for current_depth in range(1, target_depth + 1):
            # Always allow depth 1 to complete without timeout if possible
            iter_deadline = None if current_depth == 1 else deadline
            work_board = board.copy(stack=True)
            try:
                move_scores, nodes, calls = self._search_fixed_depth(
                    work_board,
                    current_depth,
                    move_order=ordered_moves,
                    deadline=iter_deadline,
                )
            except _SearchTimeout:
                break

            total_nodes += nodes
            total_calls += calls
            completed_depth = current_depth

            # Order root moves for next depth strictly by neural evaluation (zero-base)
            move_scores.sort(key=lambda item: item[1], reverse=True)
            ordered_moves = [m for m, _ in move_scores]
            best_move, best_score = self._select_root_move(move_scores)

            if abs(best_score) >= MATE_THRESHOLD:
                break
            if time.perf_counter() >= deadline:
                break

        return SearchResult(
            best_move=best_move,
            score=best_score,
            depth=completed_depth,
            nodes=total_nodes,
            model_calls=total_calls,
            elapsed_sec=time.perf_counter() - start_time,
        )

    def select_move(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> Optional[chess.Move]:
        """Convenience wrapper returning only the chosen `chess.Move`."""
        return self.search(board, depth=depth, time_limit=time_limit).best_move
