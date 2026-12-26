"""Unit tests for board encoding, ChessEvalNet batch inference, and alpha-beta search."""

from __future__ import annotations

import chess
import torch

from engine.encoding import FLAT_SIZE, NUM_CHANNELS, encode_board, encode_boards
from engine.model import ChessEvalNet
from engine.search import MATE_THRESHOLD, SearchEngine


def test_encoding_shapes_and_planes() -> None:
    board = chess.Board()
    single = encode_board(board)
    assert single.shape == (NUM_CHANNELS, 8, 8)
    assert single.dtype == torch.float32

    # White pawn on E2 (rank=1, file=4) -> channel 0
    assert single[0, 1, 4].item() == 1.0
    # Black king on E8 (rank=7, file=4) -> channel 11
    assert single[11, 7, 4].item() == 1.0
    # White to move -> channel 12 is all 1.0
    assert torch.all(single[12] == 1.0)
    # All 4 castling rights active at startpos -> channels 13..16 all 1.0
    assert torch.all(single[13:17] == 1.0)
    # No en passant square at startpos -> channel 17 all 0.0
    assert torch.all(single[17] == 0.0)

    # After 1. e4, Black to move & en passant target is e3 (rank=2, file=4)
    board_after_e4 = board.copy()
    board_after_e4.push_uci("e2e4")
    batch = encode_boards([board, board_after_e4])
    assert batch.shape == (2, NUM_CHANNELS, 8, 8)
    assert torch.all(batch[1, 12] == 0.0)
    assert batch[1, 17, 2, 4].item() == 1.0
    assert batch[1, 17].sum().item() == 1.0

    flat_batch = encode_boards([board, board_after_e4], flatten=True)
    assert flat_batch.shape == (2, FLAT_SIZE)


def test_model_batch_inference_and_range() -> None:
    torch.manual_seed(0)
    model = ChessEvalNet()
    model.eval()

    # Keep parameter count lightweight for fast neuroevolution
    assert model.num_parameters() < 50_000

    boards = [chess.Board()]
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        b = boards[-1].copy()
        b.push_uci(uci)
        boards.append(b)

    batch = encode_boards(boards)
    with torch.inference_mode():
        preds = model(batch)
        preds_flat = model(batch.view(len(boards), -1))

    assert preds.shape == (len(boards),)
    assert torch.all(preds >= -1.0) and torch.all(preds <= 1.0)
    assert torch.allclose(preds, preds_flat, atol=1e-6)

    # Verify clone independence
    cloned = model.clone()
    with torch.no_grad():
        for p in cloned.parameters():
            p.add_(1.0)
    with torch.inference_mode():
        assert not torch.allclose(model(batch), cloned(batch))


def test_search_detects_mate_in_1_white() -> None:
    # White to move: Qxf7# (Scholar's mate)
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    board = chess.Board(fen)

    model = ChessEvalNet()
    engine = SearchEngine(model=model, device="cpu", default_depth=2, seed=42)
    result = engine.search(board, depth=2)

    assert result.best_move == chess.Move.from_uci("h5f7")
    assert result.score >= MATE_THRESHOLD


def test_search_detects_mate_in_1_black() -> None:
    # Black to move: Qh4# (Fool's mate)
    fen = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"
    board = chess.Board(fen)

    model = ChessEvalNet()
    engine = SearchEngine(model=model, device="cpu", default_depth=2, seed=42)
    result = engine.search(board, depth=2)

    assert result.best_move == chess.Move.from_uci("d8h4")
    assert result.score >= MATE_THRESHOLD


def test_search_batched_single_forward_call_at_depth_2() -> None:
    board = chess.Board()
    model = ChessEvalNet()

    call_batch_sizes = []
    original_forward = model.forward

    def tracked_forward(x: torch.Tensor) -> torch.Tensor:
        call_batch_sizes.append(int(x.shape[0]))
        return original_forward(x)

    model.forward = tracked_forward  # type: ignore[method-assign]

    engine = SearchEngine(model=model, device="cpu", default_depth=2, seed=123)
    result = engine.search(board, depth=2)

    assert result.best_move in board.legal_moves
    # All 400 depth-2 leaves from startpos should be evaluated in ONE single batch call
    assert result.model_calls == 1
    assert len(call_batch_sizes) == 1
    assert call_batch_sizes[0] == 400


def test_search_tie_breaker_for_constant_gen0_model() -> None:
    # Zero out all weights so every leaf evaluates to 0.0
    model = ChessEvalNet()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    board = chess.Board()
    engine = SearchEngine(
        model=model, device="cpu", default_depth=1, tie_break_eps=1e-4, seed=7
    )
    chosen = {engine.select_move(board, depth=1) for _ in range(25)}
    # Should diversify across multiple legal moves rather than repeating one move
    assert len(chosen) > 1
    assert all(m in board.legal_moves for m in chosen)
