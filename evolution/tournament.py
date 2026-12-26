"""Swiss and random-pairing chess tournaments plus vs-random-bot evaluation.

Scoring (strictly zero-base):
    - Win  (checkmate): 1.0
    - Draw (stalemate, insufficient material, 50-move, 3-fold repetition, or
            early `max_plies` move limit): 0.5
    - Loss: 0.0

No material counting or human heuristics are ever used to adjudicate unfinished games.
"""

from __future__ import annotations

import multiprocessing
import os
import random
import signal
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import chess
import torch

from engine.model import ChessEvalNet
from engine.search import SearchEngine

_THREAD_ENV_KEYS: Tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass
class GameResult:
    """Outcome of a single chess game between two engines."""

    white_score: float  # 1.0, 0.5, or 0.0
    black_score: float  # 0.0, 0.5, or 1.0
    plies: int
    termination: str  # "checkmate", "stalemate", "draw_rule", "max_plies"


@dataclass
class TournamentStats:
    """Aggregated results for a population tournament."""

    scores: List[float]
    wins: List[int]
    draws: List[int]
    losses: List[int]
    total_games: int
    total_decisive: int
    total_draws: int
    total_plies: int
    opponents: List[List[int]] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        """Fraction of games ending in a decisive checkmate (win for one side)."""
        return self.total_decisive / self.total_games if self.total_games > 0 else 0.0

    @property
    def draw_rate(self) -> float:
        """Fraction of games ending in a draw."""
        return self.total_draws / self.total_games if self.total_games > 0 else 0.0

    @property
    def decisive_rate(self) -> float:
        """Alias for fraction of decisive games."""
        return self.win_rate

    @property
    def avg_plies(self) -> float:
        """Average number of half-moves (plies) per game."""
        return self.total_plies / self.total_games if self.total_games > 0 else 0.0

    @property
    def best_score(self) -> float:
        return max(self.scores) if self.scores else 0.0

    @property
    def mean_score(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0

    def buchholz(self) -> List[float]:
        """Compute Buchholz tie-break scores (sum of opponents' scores)."""
        return [
            sum(self.scores[opp] for opp in opp_list) for opp_list in self.opponents
        ]


class RandomBot:
    """Pure uniform-random legal-move chess player for baseline benchmarking."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)

    def select_move(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> Optional[chess.Move]:
        moves = list(board.legal_moves)
        if not moves:
            return None
        return self.rng.choice(moves)


def play_game(
    white_player: Union[SearchEngine, RandomBot],
    black_player: Union[SearchEngine, RandomBot],
    depth: int = 2,
    max_plies: int = 180,
) -> GameResult:
    """Play a single chess game between `white_player` and `black_player`."""
    board = chess.Board()
    plies = 0

    while plies < max_plies:
        if board.is_checkmate():
            # Side to move is checkmated -> previous mover wins
            if board.turn == chess.WHITE:
                return GameResult(0.0, 1.0, plies, "checkmate")
            return GameResult(1.0, 0.0, plies, "checkmate")

        if board.is_stalemate():
            return GameResult(0.5, 0.5, plies, "stalemate")

        if (
            board.is_insufficient_material()
            or board.halfmove_clock >= 100
            or board.is_repetition(3)
        ):
            return GameResult(0.5, 0.5, plies, "draw_rule")

        player = white_player if board.turn == chess.WHITE else black_player
        move = player.select_move(board, depth=depth)
        if move is None:
            if board.is_check():
                return (
                    GameResult(0.0, 1.0, plies, "checkmate")
                    if board.turn == chess.WHITE
                    else GameResult(1.0, 0.0, plies, "checkmate")
                )
            return GameResult(0.5, 0.5, plies, "stalemate")

        board.push(move)
        plies += 1

    # Check if the final move delivered checkmate or stalemate right at max_plies
    if board.is_checkmate():
        if board.turn == chess.WHITE:
            return GameResult(0.0, 1.0, plies, "checkmate")
        return GameResult(1.0, 0.0, plies, "checkmate")
    if board.is_stalemate():
        return GameResult(0.5, 0.5, plies, "stalemate")

    return GameResult(0.5, 0.5, plies, "max_plies")


def _pair_swiss(
    scores: Sequence[float],
    white_counts: Sequence[int],
    played_pairs: Set[Tuple[int, int]],
    rng: random.Random,
) -> Tuple[List[Tuple[int, int]], Optional[int]]:
    """Generate one round of Swiss pairings with color balancing."""
    n = len(scores)
    # Sort by score descending, with random tie-break
    order = list(range(n))
    rng.shuffle(order)
    order.sort(key=lambda idx: scores[idx], reverse=True)

    bye: Optional[int] = None
    if len(order) % 2 == 1:
        # Give bye to the lowest-ranked player
        bye = order.pop()

    unpaired = list(order)
    pairs: List[Tuple[int, int]] = []
    while len(unpaired) >= 2:
        p1 = unpaired.pop(0)
        # Prefer first opponent not yet played
        chosen_pos = 0
        for pos, candidate in enumerate(unpaired):
            key = (min(p1, candidate), max(p1, candidate))
            if key not in played_pairs:
                chosen_pos = pos
                break
        p2 = unpaired.pop(chosen_pos)

        # Balance White/Black color assignments
        if white_counts[p1] < white_counts[p2]:
            white, black = p1, p2
        elif white_counts[p2] < white_counts[p1]:
            white, black = p2, p1
        else:
            if rng.random() < 0.5:
                white, black = p1, p2
            else:
                white, black = p2, p1

        pairs.append((white, black))

    return pairs, bye


def _pair_random(
    n: int,
    white_counts: Sequence[int],
    rng: random.Random,
) -> Tuple[List[Tuple[int, int]], Optional[int]]:
    """Generate one round of random pairings with color balancing."""
    order = list(range(n))
    rng.shuffle(order)

    bye: Optional[int] = None
    if len(order) % 2 == 1:
        bye = order.pop()

    pairs: List[Tuple[int, int]] = []
    for i in range(0, len(order), 2):
        p1, p2 = order[i], order[i + 1]
        if white_counts[p1] <= white_counts[p2]:
            pairs.append((p1, p2))
        else:
            pairs.append((p2, p1))
    return pairs, bye


def _init_worker() -> None:
    """Initialize spawned worker process with single-threaded PyTorch/BLAS settings."""
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = "1"

    # Let the parent process coordinate graceful SIGINT/SIGTERM shutdown so
    # in-flight games finish cleanly and checkpoints can be saved.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def serialize_model_for_worker(
    model: ChessEvalNet,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Extract lightweight CPU `state_dict` and model config for worker IPC."""
    return (
        model.get_config(),
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
    )


def _build_worker_player(
    spec: Tuple[Any, ...],
    depth: int,
    tie_break_eps: float,
    temperature: float,
    max_batch_size: int,
) -> Union[SearchEngine, RandomBot]:
    """Reconstruct a `SearchEngine` (CPU) or `RandomBot` inside a worker process."""
    kind = spec[0]
    if kind == "random":
        return RandomBot(seed=spec[1])
    if kind == "model":
        _, model_cfg, state_dict, seed = spec
        net = ChessEvalNet.from_config(model_cfg)
        net.load_state_dict(state_dict)
        net.eval()
        return SearchEngine(
            model=net,
            device="cpu",
            default_depth=depth,
            tie_break_eps=tie_break_eps,
            temperature=temperature,
            max_batch_size=max_batch_size,
            seed=seed,
        )
    raise ValueError(f"Unsupported worker player spec: {kind!r}")


def _run_game_worker(
    task: Tuple[Tuple[Any, ...], Tuple[Any, ...], int, int, float, float, int],
) -> GameResult:
    """Top-level picklable worker entrypoint for executing a single chess game."""
    (
        white_spec,
        black_spec,
        depth,
        max_plies,
        tie_break_eps,
        temperature,
        max_batch_size,
    ) = task
    white_player = _build_worker_player(
        white_spec, depth, tie_break_eps, temperature, max_batch_size
    )
    black_player = _build_worker_player(
        black_spec, depth, tie_break_eps, temperature, max_batch_size
    )
    return play_game(white_player, black_player, depth=depth, max_plies=max_plies)


@contextmanager
def worker_pool_context(
    num_workers: int = 1,
    existing_executor: Optional[ProcessPoolExecutor] = None,
) -> Iterator[Optional[ProcessPoolExecutor]]:
    """Yield a reusable `spawn` ProcessPoolExecutor when `num_workers > 1`.

    If `existing_executor` is supplied, it is yielded directly without creating
    or shutting down a new pool. If `num_workers <= 1`, yields `None`.
    """
    if existing_executor is not None:
        yield existing_executor
        return

    workers = max(1, int(num_workers))
    if workers <= 1:
        yield None
        return

    prev_env = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = "1"
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_worker,
        ) as pool:
            yield pool
    finally:
        for key, prev_val in prev_env.items():
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val


def run_tournament(
    population: Sequence[ChessEvalNet],
    device: Union[str, torch.device] = "auto",
    pairing: str = "swiss",
    rounds: int = 6,
    depth: int = 2,
    max_plies: int = 180,
    tie_break_eps: float = 1e-4,
    temperature: float = 0.0,
    max_batch_size: int = 4096,
    rng: Optional[random.Random] = None,
    num_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> TournamentStats:
    """Run a multi-round Swiss or random tournament across `population`.

    When `num_workers > 1` (or `executor` is provided), games within each round
    are executed in parallel across CPU worker processes spawned with
    single-threaded PyTorch/BLAS settings. When `num_workers == 1`, runs on the
    zero-overhead single-process path.
    """
    if rng is None:
        rng = random.Random()

    n = len(population)
    use_parallel = (executor is not None) or (int(num_workers) > 1)

    engines: Optional[List[SearchEngine]] = None
    serialized_models: Optional[List[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]]] = None
    if use_parallel:
        serialized_models = [serialize_model_for_worker(m) for m in population]
    else:
        engines = [
            SearchEngine(
                model=model,
                device=device,
                default_depth=depth,
                tie_break_eps=tie_break_eps,
                temperature=temperature,
                max_batch_size=max_batch_size,
                seed=rng.randint(0, 2**31 - 1),
            )
            for model in population
        ]

    scores = [0.0] * n
    wins = [0] * n
    draws = [0] * n
    losses = [0] * n
    white_counts = [0] * n
    opponents: List[List[int]] = [[] for _ in range(n)]
    played_pairs: Set[Tuple[int, int]] = set()

    total_games = 0
    total_decisive = 0
    total_draws = 0
    total_plies = 0

    pairing_mode = pairing.lower().strip()
    if pairing_mode not in ("swiss", "random"):
        raise ValueError(f"Unsupported pairing mode '{pairing}'. Use 'swiss' or 'random'.")

    with worker_pool_context(
        num_workers=num_workers if use_parallel else 1,
        existing_executor=executor,
    ) as pool:
        for _ in range(max(1, int(rounds))):
            if pairing_mode == "swiss":
                pairs, bye = _pair_swiss(scores, white_counts, played_pairs, rng)
            else:
                pairs, bye = _pair_random(n, white_counts, rng)

            if bye is not None:
                scores[bye] += 1.0
                wins[bye] += 1

            for white_idx, black_idx in pairs:
                white_counts[white_idx] += 1
                played_pairs.add((min(white_idx, black_idx), max(white_idx, black_idx)))
                opponents[white_idx].append(black_idx)
                opponents[black_idx].append(white_idx)

            if pool is not None and serialized_models is not None:
                tasks = []
                for white_idx, black_idx in pairs:
                    w_cfg, w_sd = serialized_models[white_idx]
                    b_cfg, b_sd = serialized_models[black_idx]
                    tasks.append(
                        (
                            ("model", w_cfg, w_sd, rng.randint(0, 2**31 - 1)),
                            ("model", b_cfg, b_sd, rng.randint(0, 2**31 - 1)),
                            depth,
                            max_plies,
                            tie_break_eps,
                            temperature,
                            max_batch_size,
                        )
                    )
                results = list(pool.map(_run_game_worker, tasks))
            else:
                assert engines is not None
                results = [
                    play_game(
                        engines[white_idx],
                        engines[black_idx],
                        depth=depth,
                        max_plies=max_plies,
                    )
                    for white_idx, black_idx in pairs
                ]

            for (white_idx, black_idx), result in zip(pairs, results):
                scores[white_idx] += result.white_score
                scores[black_idx] += result.black_score
                total_games += 1
                total_plies += result.plies

                if result.white_score == 1.0:
                    wins[white_idx] += 1
                    losses[black_idx] += 1
                    total_decisive += 1
                elif result.black_score == 1.0:
                    wins[black_idx] += 1
                    losses[white_idx] += 1
                    total_decisive += 1
                else:
                    draws[white_idx] += 1
                    draws[black_idx] += 1
                    total_draws += 1

    return TournamentStats(
        scores=scores,
        wins=wins,
        draws=draws,
        losses=losses,
        total_games=total_games,
        total_decisive=total_decisive,
        total_draws=total_draws,
        total_plies=total_plies,
        opponents=opponents,
    )


def evaluate_vs_random(
    model: ChessEvalNet,
    num_games: int = 20,
    device: Union[str, torch.device] = "auto",
    depth: int = 2,
    max_plies: int = 240,
    tie_break_eps: float = 1e-4,
    max_batch_size: int = 4096,
    seed: Optional[int] = None,
    num_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, float]:
    """Evaluate `model` against a uniform-random legal-move bot.

    Plays half the games as White and half as Black.
    Returns win_rate, draw_rate, loss_rate, score_rate, and avg_plies.
    """
    rng = random.Random(seed)
    use_parallel = ((executor is not None) or (int(num_workers) > 1)) and num_games > 1

    wins = 0
    draws = 0
    losses = 0
    total_plies = 0

    if use_parallel:
        model_cfg, model_sd = serialize_model_for_worker(model)
        tasks = []
        colors: List[bool] = []
        for game_idx in range(num_games):
            model_is_white = (game_idx % 2 == 0)
            colors.append(model_is_white)
            model_spec = ("model", model_cfg, model_sd, rng.randint(0, 2**31 - 1))
            random_spec = ("random", rng.randint(0, 2**31 - 1))
            if model_is_white:
                tasks.append(
                    (model_spec, random_spec, depth, max_plies, tie_break_eps, 0.0, max_batch_size)
                )
            else:
                tasks.append(
                    (random_spec, model_spec, depth, max_plies, tie_break_eps, 0.0, max_batch_size)
                )

        with worker_pool_context(num_workers=num_workers, existing_executor=executor) as pool:
            assert pool is not None
            results = list(pool.map(_run_game_worker, tasks))

        for model_is_white, res in zip(colors, results):
            score = res.white_score if model_is_white else res.black_score
            total_plies += res.plies
            if score == 1.0:
                wins += 1
            elif score == 0.5:
                draws += 1
            else:
                losses += 1
    else:
        engine = SearchEngine(
            model=model,
            device=device,
            default_depth=depth,
            tie_break_eps=tie_break_eps,
            temperature=0.0,
            max_batch_size=max_batch_size,
            seed=rng.randint(0, 2**31 - 1),
        )
        random_bot = RandomBot(seed=rng.randint(0, 2**31 - 1))

        for game_idx in range(num_games):
            model_is_white = (game_idx % 2 == 0)
            if model_is_white:
                res = play_game(engine, random_bot, depth=depth, max_plies=max_plies)
                score = res.white_score
            else:
                res = play_game(random_bot, engine, depth=depth, max_plies=max_plies)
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
