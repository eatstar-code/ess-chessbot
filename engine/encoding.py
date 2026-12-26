"""Board-to-tensor encoding utilities for zero-base chess evaluation.

Channel layout (18 x 8 x 8):
    0..5:   White Pawn, Knight, Bishop, Rook, Queen, King
    6..11:  Black Pawn, Knight, Bishop, Rook, Queen, King
    12:     Side to move (all 1.0 if White to move, all 0.0 if Black to move)
    13:     White kingside castling right (all 1.0 or 0.0)
    14:     White queenside castling right (all 1.0 or 0.0)
    15:     Black kingside castling right (all 1.0 or 0.0)
    16:     Black queenside castling right (all 1.0 or 0.0)
    17:     En passant target square (1.0 at target square if present, else 0.0)

No human chess heuristics, piece values, or piece-square tables are used.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import chess
import numpy as np
import torch

NUM_CHANNELS: int = 18
BOARD_SIZE: int = 8
FLAT_SIZE: int = NUM_CHANNELS * BOARD_SIZE * BOARD_SIZE

# Precomputed byte-to-8-bit little-endian lookup table: shape (256, 8)
_BYTE_TO_BITS: np.ndarray = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
).astype(np.float32)

# Compact raw board snapshot: (12 uint64 bitboards, turn, castling_4bit, ep_square)
RawBoardFeatures = Tuple[
    int, int, int, int, int, int,
    int, int, int, int, int, int,
    int, int, int,
]


def extract_board_features(board: chess.Board) -> RawBoardFeatures:
    """Extract lightweight integer bitboards & metadata without copying the Board.

    This avoids expensive `board.copy()` calls during tree search while capturing
    the exact same 18-channel state representation.
    """
    white = board.occupied_co[chess.WHITE]
    black = board.occupied_co[chess.BLACK]

    castling = (
        (1 if board.has_kingside_castling_rights(chess.WHITE) else 0)
        | (2 if board.has_queenside_castling_rights(chess.WHITE) else 0)
        | (4 if board.has_kingside_castling_rights(chess.BLACK) else 0)
        | (8 if board.has_queenside_castling_rights(chess.BLACK) else 0)
    )
    ep_sq = -1 if board.ep_square is None else int(board.ep_square)

    return (
        board.pawns & white,
        board.knights & white,
        board.bishops & white,
        board.rooks & white,
        board.queens & white,
        board.kings & white,
        board.pawns & black,
        board.knights & black,
        board.bishops & black,
        board.rooks & black,
        board.queens & black,
        board.kings & black,
        1 if board.turn == chess.WHITE else 0,
        castling,
        ep_sq,
    )


def encode_extracted_features(
    features: Sequence[RawBoardFeatures],
    flatten: bool = False,
    device: Union[torch.device, str, None] = None,
) -> torch.Tensor:
    """Vectorized conversion of extracted board features into a batched float32 tensor.

    Args:
        features: Sequence of `RawBoardFeatures` tuples of length B.
        flatten: If True, returns shape `(B, 18 * 64)`; else `(B, 18, 8, 8)`.
        device: Optional target torch device.

    Returns:
        `torch.Tensor` of dtype `torch.float32`.
    """
    batch_size = len(features)
    if batch_size == 0:
        shape = (0, FLAT_SIZE) if flatten else (0, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
        return torch.empty(shape, dtype=torch.float32, device=device)

    out = np.zeros((batch_size, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # Vectorized bitboard decoding for all 12 piece channels across the whole batch
    bitboards = np.empty((batch_size, 12), dtype="<u8")
    turns = np.empty(batch_size, dtype=np.float32)
    castling_bits = np.empty(batch_size, dtype=np.uint8)
    ep_squares = np.empty(batch_size, dtype=np.int16)

    for i, feat in enumerate(features):
        bitboards[i, 0] = feat[0]
        bitboards[i, 1] = feat[1]
        bitboards[i, 2] = feat[2]
        bitboards[i, 3] = feat[3]
        bitboards[i, 4] = feat[4]
        bitboards[i, 5] = feat[5]
        bitboards[i, 6] = feat[6]
        bitboards[i, 7] = feat[7]
        bitboards[i, 8] = feat[8]
        bitboards[i, 9] = feat[9]
        bitboards[i, 10] = feat[10]
        bitboards[i, 11] = feat[11]
        turns[i] = feat[12]
        castling_bits[i] = feat[13]
        ep_squares[i] = feat[14]

    # View each little-endian uint64 as 8 bytes (ranks 0..7) and map via LUT to 8 files
    byte_view = bitboards.view(np.uint8).reshape(batch_size, 12, BOARD_SIZE)
    out[:, :12, :, :] = _BYTE_TO_BITS[byte_view]

    # Channel 12: Turn plane
    out[:, 12, :, :] = turns[:, None, None]

    # Channels 13..16: Castling rights planes
    out[:, 13, :, :] = ((castling_bits & 1) != 0).astype(np.float32)[:, None, None]
    out[:, 14, :, :] = ((castling_bits & 2) != 0).astype(np.float32)[:, None, None]
    out[:, 15, :, :] = ((castling_bits & 4) != 0).astype(np.float32)[:, None, None]
    out[:, 16, :, :] = ((castling_bits & 8) != 0).astype(np.float32)[:, None, None]

    # Channel 17: En passant target square
    valid_ep = np.nonzero(ep_squares >= 0)[0]
    if valid_ep.size > 0:
        sq = ep_squares[valid_ep]
        out[valid_ep, 17, sq >> 3, sq & 7] = 1.0

    if flatten:
        out = out.reshape(batch_size, FLAT_SIZE)

    tensor = torch.from_numpy(out)
    if device is not None:
        tensor = tensor.to(device, non_blocking=True)
    return tensor


def encode_board(
    board: chess.Board,
    flatten: bool = False,
    device: Union[torch.device, str, None] = None,
) -> torch.Tensor:
    """Encode a single `chess.Board` into shape `(18, 8, 8)` or `(1152,)`."""
    batch_tensor = encode_extracted_features(
        [extract_board_features(board)], flatten=flatten, device=device
    )
    return batch_tensor.squeeze(0)


def encode_boards(
    boards: Sequence[chess.Board],
    flatten: bool = False,
    device: Union[torch.device, str, None] = None,
) -> torch.Tensor:
    """Encode a batch of `chess.Board` objects into `(B, 18, 8, 8)` or `(B, 1152)`."""
    features = [extract_board_features(b) for b in boards]
    return encode_extracted_features(features, flatten=flatten, device=device)
