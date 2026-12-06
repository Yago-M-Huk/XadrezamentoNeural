"""Motor de Xadrez simplificado e completo em Python puro para treinamento por reforço."""

from typing import Dict, List, Optional, Tuple

# Convenção de peças:
# > 0: Brancas (1=P, 2=N, 3=B, 4=R, 5=Q, 6=K)
# < 0: Pretas  (-1=p, -2=n, -3=b, -4=r, -5=q, -6=k)
# 0: casa vazia

PIECE_VALUES: Dict[int, float] = {
    1: 1.0,
    2: 3.0,
    3: 3.2,
    4: 5.0,
    5: 9.0,
    6: 0.0,
}

PIECE_CHARS: Dict[int, str] = {
    0: ".",
    1: "P",
    2: "N",
    3: "B",
    4: "R",
    5: "Q",
    6: "K",
    -1: "p",
    -2: "n",
    -3: "b",
    -4: "r",
    -5: "q",
    -6: "k",
}

KNIGHT_OFFSETS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
KING_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
QUEEN_DIRS = BISHOP_DIRS + ROOK_DIRS

Move = Tuple[int, int]  # (from_sq, to_sq)


def square_to_uci(sq: int) -> str:
    row, col = divmod(sq, 8)
    return f"{chr(ord('a') + col)}{8 - row}"


def uci_to_move(uci: str) -> Optional[Move]:
    uci = uci.strip().lower()
    if len(uci) < 4:
        return None
    c1, r1, c2, r2 = uci[0], uci[1], uci[2], uci[3]
    if c1 not in "abcdefgh" or c2 not in "abcdefgh" or r1 not in "12345678" or r2 not in "12345678":
        return None
    from_sq = (8 - int(r1)) * 8 + (ord(c1) - ord("a"))
    to_sq = (8 - int(r2)) * 8 + (ord(c2) - ord("a"))
    return (from_sq, to_sq)


def move_to_uci(move: Move) -> str:
    return square_to_uci(move[0]) + square_to_uci(move[1])


class ChessGame:
    """Tabuleiro de Xadrez 8x8 com geração de lances legais, xeque e xeque-mate."""

    def __init__(self) -> None:
        self.board: List[int] = [0] * 64
        self.turn: int = 1  # 1 = Brancas, -1 = Pretas
        self.halfmove_clock: int = 0
        self.reset()

    def reset(self) -> None:
        self.board = [
            -4, -2, -3, -5, -6, -3, -2, -4,
            -1, -1, -1, -1, -1, -1, -1, -1,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
            4, 2, 3, 5, 6, 3, 2, 4,
        ]
        self.turn = 1
        self.halfmove_clock = 0

    def clone(self) -> "ChessGame":
        g = ChessGame.__new__(ChessGame)
        g.board = self.board[:]
        g.turn = self.turn
        g.halfmove_clock = self.halfmove_clock
        return g

    def _is_square_attacked(self, sq: int, by_side: int) -> bool:
        r, c = divmod(sq, 8)
        # Peões
        pawn_row = r + by_side
        if 0 <= pawn_row < 8:
            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < 8 and self.board[pawn_row * 8 + nc] == by_side:
                    return True
        # Cavalos
        for dr, dc in KNIGHT_OFFSETS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr * 8 + nc] == 2 * by_side:
                return True
        # Rei
        for dr, dc in KING_OFFSETS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr * 8 + nc] == 6 * by_side:
                return True
        # Diagonais (Bispo / Dama)
        for dr, dc in BISHOP_DIRS:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                p = self.board[nr * 8 + nc]
                if p != 0:
                    if p == 3 * by_side or p == 5 * by_side:
                        return True
                    break
                nr += dr
                nc += dc
        # Ortogonais (Torre / Dama)
        for dr, dc in ROOK_DIRS:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                p = self.board[nr * 8 + nc]
                if p != 0:
                    if p == 4 * by_side or p == 5 * by_side:
                        return True
                    break
                nr += dr
                nc += dc
        return False

    def is_in_check(self, side: int) -> bool:
        king_piece = 6 * side
        try:
            king_sq = self.board.index(king_piece)
        except ValueError:
            return True
        return self._is_square_attacked(king_sq, -side)

    def _pseudo_legal_moves(self, side: int) -> List[Move]:
        moves: List[Move] = []
        for sq, piece in enumerate(self.board):
            if piece * side <= 0:
                continue
            ptype = abs(piece)
            r, c = divmod(sq, 8)

            if ptype == 1:  # Peão
                forward = -side
                nr = r + forward
                if 0 <= nr < 8:
                    fwd_sq = nr * 8 + c
                    if self.board[fwd_sq] == 0:
                        moves.append((sq, fwd_sq))
                        start_row = 6 if side == 1 else 1
                        if r == start_row:
                            dbl_sq = (r + 2 * forward) * 8 + c
                            if self.board[dbl_sq] == 0:
                                moves.append((sq, dbl_sq))
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nc < 8:
                            cap_sq = nr * 8 + nc
                            if self.board[cap_sq] * side < 0:
                                moves.append((sq, cap_sq))
            elif ptype == 2:  # Cavalo
                for dr, dc in KNIGHT_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        to_sq = nr * 8 + nc
                        if self.board[to_sq] * side <= 0:
                            moves.append((sq, to_sq))
            elif ptype == 6:  # Rei
                for dr, dc in KING_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        to_sq = nr * 8 + nc
                        if self.board[to_sq] * side <= 0:
                            moves.append((sq, to_sq))
            else:  # Peças deslizantes
                dirs = BISHOP_DIRS if ptype == 3 else (ROOK_DIRS if ptype == 4 else QUEEN_DIRS)
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < 8 and 0 <= nc < 8:
                        to_sq = nr * 8 + nc
                        target = self.board[to_sq]
                        if target == 0:
                            moves.append((sq, to_sq))
                        else:
                            if target * side < 0:
                                moves.append((sq, to_sq))
                            break
                        nr += dr
                        nc += dc
        return moves

    def make_move_raw(self, move: Move) -> Tuple[int, int]:
        """Executa lance sem validar xeque; retorna (peça_movida, peça_capturada)."""
        from_sq, to_sq = move
        moved = self.board[from_sq]
        captured = self.board[to_sq]
        self.board[to_sq] = moved
        self.board[from_sq] = 0

        # Promoção automática para Dama
        if abs(moved) == 1:
            to_row = to_sq // 8
            if (moved == 1 and to_row == 0) or (moved == -1 and to_row == 7):
                self.board[to_sq] = 5 * (1 if moved > 0 else -1)

        return moved, captured

    def legal_moves(self) -> List[Move]:
        """Retorna todos os lances legais para o jogador da vez."""
        side = self.turn
        legal: List[Move] = []
        for move in self._pseudo_legal_moves(side):
            from_sq, to_sq = move
            orig_from = self.board[from_sq]
            orig_to = self.board[to_sq]
            self.make_move_raw(move)
            if not self.is_in_check(side):
                legal.append(move)
            self.board[from_sq] = orig_from
            self.board[to_sq] = orig_to
        return legal

    def make_move(self, move: Move) -> bool:
        """Executa um lance legal e alterna o turno."""
        if move not in self.legal_moves():
            return False
        moved, captured = self.make_move_raw(move)
        if abs(moved) == 1 or captured != 0:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1
        self.turn = -self.turn
        return True

    def outcome(self) -> Optional[int]:
        """Retorna 1 (Brancas vencem), -1 (Pretas vencem), 0 (empate) ou None."""
        if self.halfmove_clock >= 100:
            return 0
        if not self.legal_moves():
            if self.is_in_check(self.turn):
                return -self.turn
            return 0
        return None

    def material_score(self, side: int) -> float:
        """Saldo material normalizado em [-1, 1] na perspectiva de `side`."""
        total = 0.0
        for p in self.board:
            if p != 0:
                val = PIECE_VALUES[abs(p)]
                total += val if p * side > 0 else -val
        return max(-1.0, min(1.0, total / 39.0))

    def encode_sparse(self, side: int) -> List[int]:
        """Codifica o tabuleiro como índices ativos em um vetor de 768 entradas (12x64).

        Planos 0..5: peças próprias (P, N, B, R, Q, K).
        Planos 6..11: peças do adversário (p, n, b, r, q, k).
        """
        indices: List[int] = []
        for sq, piece in enumerate(self.board):
            if piece == 0:
                continue
            ptype = abs(piece) - 1  # 0..5
            is_own = (piece * side) > 0
            plane = ptype if is_own else (6 + ptype)
            # Espelha o tabuleiro quando joga de Pretas para manter simetria vertical
            mapped_sq = sq if side == 1 else (63 - sq)
            indices.append(plane * 64 + mapped_sq)
        return indices

    def render(self) -> str:
        lines = []
        for r in range(8):
            row_str = " ".join(PIECE_CHARS[self.board[r * 8 + c]] for c in range(8))
            lines.append(f"{8 - r} | {row_str}")
        lines.append("  +----------------")
        lines.append("    a b c d e f g h")
        return "\n".join(lines)
