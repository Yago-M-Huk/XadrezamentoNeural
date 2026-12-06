"""Interface no terminal para jogar Xadrez contra a rede neural treinada."""

import os
import random
import sys

from chess_env import ChessGame, move_to_uci, uci_to_move
from neural_net import ChessValueNet
from train import DEFAULT_MODEL_PATH, choose_move_1ply, train_parallel


def load_or_train(model_path: str = DEFAULT_MODEL_PATH) -> ChessValueNet:
    if os.path.exists(model_path):
        return ChessValueNet.load(model_path)
    print("Modelo não encontrado. Executando treinamento rápido inicial...")
    return train_parallel(episodes=24, save_path=model_path, verbose=True)


def main() -> None:
    net = load_or_train()
    rng = random.Random(42)

    choice = input("Jogar como Brancas (b) ou Pretas (p)? [b/p]: ").strip().lower()
    human_side = -1 if choice == "p" else 1
    ai_side = -human_side

    game = ChessGame()
    while True:
        print("\n" + game.render())
        outcome = game.outcome()
        if outcome is not None:
            if outcome == human_side:
                print("\nVocê venceu!")
            elif outcome == ai_side:
                print("\nA rede neural venceu!")
            else:
                print("\nEmpate!")
            break

        if game.turn == human_side:
            legal = game.legal_moves()
            while True:
                raw = input("Seu lance (ex: e2e4, ou 'q' para sair): ").strip().lower()
                if raw in ("q", "sair", "exit"):
                    sys.exit(0)
                move = uci_to_move(raw)
                if move is not None and move in legal:
                    game.make_move(move)
                    break
                print("Lance inválido. Tente novamente (ex: e2e4).")
        else:
            move = choose_move_1ply(game, net, epsilon=0.0, rng=rng, max_eval_moves=64)
            game.make_move(move)
            print(f"\nRede neural jogou: {move_to_uci(move)}")


if __name__ == "__main__":
    main()
