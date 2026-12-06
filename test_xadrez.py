"""Testes unitários para o motor de Xadrez, rede neural esparsa e treino paralelo."""

import os
import tempfile
import unittest

from chess_env import ChessGame, uci_to_move
from neural_net import ChessValueNet
from train import train_parallel


class TestChessEngine(unittest.TestCase):
    def test_initial_legal_moves_count(self) -> None:
        g = ChessGame()
        self.assertEqual(len(g.legal_moves()), 20)
        self.assertIsNone(g.outcome())

    def test_scholars_mate(self) -> None:
        g = ChessGame()
        for uci in ("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"):
            move = uci_to_move(uci)
            self.assertIsNotNone(move)
            self.assertTrue(g.make_move(move))
        self.assertEqual(g.outcome(), 1)


class TestChessValueNet(unittest.TestCase):
    def test_sparse_training_reduces_loss(self) -> None:
        net = ChessValueNet(input_size=768, hidden_sizes=(32, 16), lr=0.01, seed=7)
        indices = [0, 12, 64, 130, 500]
        loss0 = net.train_step_sparse(indices, target=0.8)
        for _ in range(30):
            loss_n = net.train_step_sparse(indices, target=0.8)
        self.assertLess(loss_n, loss0)

    def test_save_and_load(self) -> None:
        net = ChessValueNet(input_size=768, hidden_sizes=(32, 16), lr=0.001, seed=11)
        indices = [1, 15, 70, 300]
        before = net.predict_sparse(indices)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.json")
            net.save(path)
            loaded = ChessValueNet.load(path)
            after = loaded.predict_sparse(indices)
        self.assertAlmostEqual(before, after, places=10)


class TestParallelTraining(unittest.TestCase):
    def test_parallel_train_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "chess_model.json")
            net = train_parallel(
                episodes=4,
                workers=2,
                batch_games=4,
                max_plies=20,
                save_path=out_path,
                checkpoints_dir=None,
                verbose=False,
            )
            self.assertTrue(os.path.exists(out_path))
            val = net.predict_sparse([0, 10, 100])
            self.assertGreaterEqual(val, -1.0)
            self.assertLessEqual(val, 1.0)


if __name__ == "__main__":
    unittest.main()
