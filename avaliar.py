"""Script multi-processo para avaliar o modelo atual e a evolução dos últimos 20 checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from chess_env import PIECE_VALUES, ChessGame, Move
from neural_net import ChessValueNet
from train import (
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_MODEL_PATH,
    choose_move_1ply,
    list_checkpoints,
)


def greedy_material_move(game: ChessGame, rng: random.Random) -> Move:
    """Oponente de referência: captura a peça de maior valor se possível; senão aleatório."""
    legal = game.legal_moves()
    best_cap_val = 0.0
    best_moves: List[Move] = []
    for move in legal:
        captured = game.board[move[1]]
        if captured != 0:
            val = PIECE_VALUES.get(abs(captured), 0.0)
            if val > best_cap_val:
                best_cap_val = val
                best_moves = [move]
            elif val == best_cap_val:
                best_moves.append(move)
    if best_moves:
        return rng.choice(best_moves)
    return rng.choice(legal)


def _eval_worker(
    task: Tuple[str, Dict[str, Any], str, int, int, int]
) -> Tuple[str, str, Dict[str, int], float]:
    """Avalia um modelo contra um oponente específico em um worker paralelo."""
    label, model_dict, opponent, games, max_plies, seed = task
    net = ChessValueNet.from_dict(model_dict)
    rng = random.Random(seed)
    stats = {"win": 0, "draw": 0, "loss": 0}
    total_mat = 0.0

    for i in range(games):
        net_side = 1 if i % 2 == 0 else -1
        game = ChessGame()
        outcome: Optional[int] = None

        for _ in range(max_plies):
            outcome = game.outcome()
            if outcome is not None:
                break
            if game.turn == net_side:
                move = choose_move_1ply(game, net, epsilon=0.0, rng=rng, max_eval_moves=40)
            elif opponent == "greedy":
                move = greedy_material_move(game, rng)
            else:
                move = rng.choice(game.legal_moves())
            game.make_move(move)

        if outcome is None:
            outcome = 0

        if outcome == net_side:
            stats["win"] += 1
        elif outcome == 0:
            stats["draw"] += 1
        else:
            stats["loss"] += 1

        total_mat += game.material_score(net_side) * 39.0

    avg_mat = total_mat / max(1, games)
    return label, opponent, stats, avg_mat


def evaluate_parallel(
    model_paths: List[Tuple[str, str]],
    games: int = 12,
    max_plies: int = 100,
    workers: Optional[int] = None,
    seed: int = 123,
) -> Dict[str, Dict[str, Tuple[Dict[str, int], float]]]:
    """Avalia múltiplos modelos em paralelo contra Aleatório e Guloso."""
    total_threads = os.cpu_count() or 2
    if workers is None:
        workers = max(1, total_threads // 2)

    tasks: List[Tuple[str, Dict[str, Any], str, int, int, int]] = []
    for idx, (label, path) in enumerate(model_paths):
        model_dict = ChessValueNet.load(path).to_dict()
        tasks.append((label, model_dict, "random", games, max_plies, seed + idx * 10))
        tasks.append((label, model_dict, "greedy", games, max_plies, seed + idx * 10 + 1))

    results: Dict[str, Dict[str, Tuple[Dict[str, int], float]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, opp, stats, avg_mat in pool.map(_eval_worker, tasks):
            if label not in results:
                results[label] = {}
            results[label][opp] = (stats, avg_mat)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia o modelo atual e os últimos 20 checkpoints.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Caminho do modelo JSON atual.")
    parser.add_argument("--checkpoints-dir", type=str, default=DEFAULT_CHECKPOINTS_DIR, help="Pasta de checkpoints.")
    parser.add_argument("--games", type=int, default=12, help="Partidas por oponente (metade Brancas, metade Pretas).")
    parser.add_argument("--max-plies", type=int, default=100, help="Limite de meio-lances por partida.")
    parser.add_argument("--workers", type=int, default=None, help="Processos paralelos (padrão: 50%% dos threads).")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Modelo não encontrado em: {args.model}")

    total_threads = os.cpu_count() or 2
    workers = args.workers if args.workers is not None else max(1, total_threads // 2)
    approx_cpu_pct = min(100.0, (workers / total_threads) * 100.0)

    ckpts = list_checkpoints(args.checkpoints_dir)[-20:]
    targets: List[Tuple[str, str]] = [(os.path.basename(p), p) for p in ckpts]
    targets.append(("MODELO ATUAL", args.model))

    print(
        f"Avaliando {len(targets)} modelo(s) | {args.games} partidas/oponente | "
        f"workers={workers}/{total_threads} (~{approx_cpu_pct:.0f}% da CPU)\n"
    )

    t0 = time.time()
    results = evaluate_parallel(
        targets, games=args.games, max_plies=args.max_plies, workers=workers
    )
    elapsed = time.time() - t0

    if ckpts:
        print("=== Evolução dos últimos checkpoints ===")
        for label, _ in targets[:-1]:
            rnd_st, rnd_mat = results[label]["random"]
            grd_st, grd_mat = results[label]["greedy"]
            print(
                f"{label:15s} | "
                f"Aleatório: V={rnd_st['win']:2d} E={rnd_st['draw']:2d} D={rnd_st['loss']:2d} ({rnd_mat:+6.2f}) | "
                f"Guloso: V={grd_st['win']:2d} E={grd_st['draw']:2d} D={grd_st['loss']:2d} ({grd_mat:+6.2f})"
            )
        print()

    rnd_st, rnd_mat = results["MODELO ATUAL"]["random"]
    grd_st, grd_mat = results["MODELO ATUAL"]["greedy"]
    print("=== Modelo Atual ===")
    print(
        f"vs Aleatório          | V={rnd_st['win']:2d} E={rnd_st['draw']:2d} D={rnd_st['loss']:2d} | "
        f"saldo material médio: {rnd_mat:+.2f}"
    )
    print(
        f"vs Guloso (capturas)  | V={grd_st['win']:2d} E={grd_st['draw']:2d} D={grd_st['loss']:2d} | "
        f"saldo material médio: {grd_mat:+.2f}"
    )
    print(f"\nAvaliação concluída em {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
