"""Treinamento paralelo (multi-processo) da rede neural de Xadrez via Self-Play e Histórico."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from chess_env import ChessGame, Move
from neural_net import ChessValueNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "chess_model.json")
DEFAULT_CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")

Sample = Tuple[List[int], float]


def list_checkpoints(checkpoints_dir: str = DEFAULT_CHECKPOINTS_DIR) -> List[str]:
    """Lista os arquivos de checkpoint ordenados cronologicamente."""
    if not os.path.isdir(checkpoints_dir):
        return []
    return sorted(glob.glob(os.path.join(checkpoints_dir, "ckpt_*.json")))


def _next_checkpoint_path(checkpoints_dir: str) -> str:
    os.makedirs(checkpoints_dir, exist_ok=True)
    existing = list_checkpoints(checkpoints_dir)
    max_idx = 0
    for path in existing:
        name = os.path.basename(path)
        num_part = name.replace("ckpt_", "").replace(".json", "")
        if num_part.isdigit():
            max_idx = max(max_idx, int(num_part))
    return os.path.join(checkpoints_dir, f"ckpt_{max_idx + 1:04d}.json")


def choose_move_1ply(
    game: ChessGame,
    net: ChessValueNet,
    epsilon: float,
    rng: random.Random,
    max_eval_moves: int = 24,
) -> Move:
    """Escolhe um lance avaliando posições resultantes (busca 1-ply + epsilon-greedy)."""
    legal = game.legal_moves()
    if epsilon > 0.0 and rng.random() < epsilon:
        return rng.choice(legal)

    captures = [m for m in legal if game.board[m[1]] != 0]
    quiets = [m for m in legal if game.board[m[1]] == 0]
    rng.shuffle(quiets)
    candidates = (captures + quiets)[:max_eval_moves]

    side = game.turn
    best_move = candidates[0]
    best_val = -2.0

    for move in candidates:
        child = game.clone()
        child.make_move_raw(move)
        child.turn = -side
        opp_val = net.predict_sparse(child.encode_sparse(-side))
        mat_bonus = 0.20 * child.material_score(side)
        score = -opp_val + mat_bonus
        if score > best_val:
            best_val = score
            best_move = move

    return best_move


def _play_single_game(
    current_net: ChessValueNet,
    opp_net: Optional[ChessValueNet],
    current_side: int,
    epsilon: float,
    max_plies: int,
    gamma: float,
    rng: random.Random,
) -> Tuple[List[Sample], int]:
    """Executa uma partida: `current_net` contra si mesma ou contra um checkpoint passado."""
    game = ChessGame()
    history: List[Tuple[List[int], int, float]] = []
    outcome: Optional[int] = None

    for _ in range(max_plies):
        outcome = game.outcome()
        if outcome is not None:
            break
        side = game.turn
        use_current = (opp_net is None) or (side == current_side)
        active_net = current_net if use_current else opp_net

        # Registra amostras apenas dos lances da rede atual (ou de ambos no self-play puro)
        if use_current:
            history.append((game.encode_sparse(side), side, game.material_score(side)))

        move = choose_move_1ply(game, active_net, epsilon=epsilon, rng=rng)
        game.make_move(move)

    if outcome is None:
        outcome = 0

    samples: List[Sample] = []
    total_plies = len(history)
    for idx, (sparse_state, side, mat) in enumerate(history):
        steps_to_end = total_plies - 1 - idx
        if outcome == 0:
            target = 0.5 * mat
        else:
            final_reward = 1.0 if outcome == side else -1.0
            target = final_reward * (gamma ** steps_to_end)
        samples.append((sparse_state, max(-1.0, min(1.0, target))))

    return samples, outcome


def _worker_batch(
    task: Tuple[Dict[str, Any], List[Dict[str, Any]], int, float, int, float, int]
) -> Tuple[List[Sample], Dict[str, int]]:
    """Função executada em cada worker paralelo."""
    model_dict, hist_dicts, num_games, epsilon, max_plies, gamma, seed = task
    current_net = ChessValueNet.from_dict(model_dict)
    hist_nets = [ChessValueNet.from_dict(d) for d in hist_dicts]
    rng = random.Random(seed)

    all_samples: List[Sample] = []
    stats = {"white": 0, "black": 0, "draw": 0}

    for g_idx in range(num_games):
        # 50% self-play puro, 50% contra checkpoint passado (quando há histórico)
        if hist_nets and rng.random() < 0.5:
            opp_net: Optional[ChessValueNet] = rng.choice(hist_nets)
        else:
            opp_net = None
        current_side = 1 if g_idx % 2 == 0 else -1

        samples, outcome = _play_single_game(
            current_net, opp_net, current_side, epsilon, max_plies, gamma, rng
        )
        all_samples.extend(samples)
        if outcome == 1:
            stats["white"] += 1
        elif outcome == -1:
            stats["black"] += 1
        else:
            stats["draw"] += 1

    return all_samples, stats


def train_parallel(
    episodes: int = 120,
    workers: Optional[int] = None,
    batch_games: int = 12,
    max_plies: int = 100,
    gamma: float = 0.97,
    lr: float = 0.001,
    seed: int = 42,
    save_path: Optional[str] = DEFAULT_MODEL_PATH,
    checkpoints_dir: Optional[str] = DEFAULT_CHECKPOINTS_DIR,
    resume_from: Optional[str] = None,
    verbose: bool = True,
) -> ChessValueNet:
    """Treina a rede neural usando múltiplos processos e histórico de checkpoints."""
    total_threads = os.cpu_count() or 2
    if workers is None:
        workers = max(1, total_threads // 2)  # Padrão: ~50% da CPU

    if resume_from and os.path.exists(resume_from):
        net = ChessValueNet.load(resume_from)
        net.lr = lr
        start_eps = 0.15
    else:
        net = ChessValueNet(input_size=768, hidden_sizes=(64, 32), lr=lr, seed=seed)
        start_eps = 0.35

    approx_cpu_pct = min(100.0, (workers / total_threads) * 100.0)
    if verbose:
        print(
            f"Iniciando treino paralelo: {episodes} partidas | "
            f"workers={workers}/{total_threads} (~{approx_cpu_pct:.0f}% da CPU)"
        )

    rng = random.Random(seed)
    t_start = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        round_idx = 0
        while completed < episodes:
            round_idx += 1
            remaining = episodes - completed
            round_games = min(batch_games, remaining)
            progress = completed / max(1, episodes)
            epsilon = max(0.05, start_eps * (1.0 - progress * 0.85))

            model_dict = net.to_dict()
            hist_dicts: List[Dict[str, Any]] = []
            if checkpoints_dir:
                recent_ckpts = list_checkpoints(checkpoints_dir)[-20:]
                if recent_ckpts:
                    sampled_paths = rng.sample(recent_ckpts, min(4, len(recent_ckpts)))
                    hist_dicts = [ChessValueNet.load(p).to_dict() for p in sampled_paths]

            per_worker = max(1, round_games // workers)
            tasks = []
            assigned = 0
            for w_idx in range(workers):
                if assigned >= round_games:
                    break
                n_g = per_worker if w_idx < workers - 1 else (round_games - assigned)
                if w_idx == workers - 1 or assigned + n_g > round_games:
                    n_g = round_games - assigned
                tasks.append(
                    (model_dict, hist_dicts, n_g, epsilon, max_plies, gamma, seed + round_idx * 100 + w_idx)
                )
                assigned += n_g

            round_samples: List[Sample] = []
            totals = {"white": 0, "black": 0, "draw": 0}
            for samples, st in pool.map(_worker_batch, tasks):
                round_samples.extend(samples)
                totals["white"] += st["white"]
                totals["black"] += st["black"]
                totals["draw"] += st["draw"]

            rng.shuffle(round_samples)
            total_loss = 0.0
            for sparse_state, target in round_samples:
                total_loss += net.train_step_sparse(sparse_state, target)

            avg_loss = total_loss / max(1, len(round_samples))
            completed += round_games

            if checkpoints_dir:
                ckpt_path = _next_checkpoint_path(checkpoints_dir)
                net.save(ckpt_path)

            if verbose:
                elapsed = time.time() - t_start
                gps = completed / max(0.001, elapsed)
                print(
                    f"[{completed:4d}/{episodes}] eps={epsilon:.2f} | "
                    f"amostras={len(round_samples):4d} | loss={avg_loss:.4f} | "
                    f"B={totals['white']} P={totals['black']} E={totals['draw']} | "
                    f"{gps:.2f} jogos/s"
                )

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        net.save(save_path)
        if verbose:
            print(f"Modelo salvo em: {save_path}")

    return net


def main() -> None:
    parser = argparse.ArgumentParser(description="Treinamento paralelo de rede neural para Xadrez.")
    parser.add_argument("--episodes", type=int, default=120, help="Total de partidas de self-play.")
    parser.add_argument("--workers", type=int, default=None, help="Número de processos paralelos (padrão: 50%% dos threads).")
    parser.add_argument("--batch-games", type=int, default=12, help="Partidas por rodada paralela.")
    parser.add_argument("--max-plies", type=int, default=100, help="Limite de meio-lances por partida.")
    parser.add_argument("--lr", type=float, default=0.001, help="Taxa de aprendizado (Adam).")
    parser.add_argument("--output", type=str, default=DEFAULT_MODEL_PATH, help="Caminho do modelo JSON.")
    parser.add_argument("--checkpoints-dir", type=str, default=DEFAULT_CHECKPOINTS_DIR, help="Pasta de checkpoints.")
    parser.add_argument("--resume", action="store_true", help="Continua o treino do modelo existente.")
    args = parser.parse_args()

    train_parallel(
        episodes=args.episodes,
        workers=args.workers,
        batch_games=args.batch_games,
        max_plies=args.max_plies,
        lr=args.lr,
        save_path=args.output,
        checkpoints_dir=args.checkpoints_dir,
        resume_from=args.output if args.resume else None,
        verbose=True,
    )


if __name__ == "__main__":
    main()
