"""Rede Neural de Valor para Xadrez em Python puro com entrada esparsa otimizada."""

import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ChessValueNet:
    """MLP com entrada esparsa (768 -> 64 -> 32 -> 1) e saída tanh em [-1, 1].

    Como no máximo 32 entradas de 768 estão ativas por jogada, o forward pass
    e o backpropagation ignoram as entradas zeradas, acelerando em ~24x.
    """

    def __init__(
        self,
        input_size: int = 768,
        hidden_sizes: Sequence[int] = (64, 32),
        lr: float = 0.001,
        seed: Optional[int] = 42,
    ) -> None:
        self.input_size: int = input_size
        self.layer_sizes: List[int] = [input_size, *hidden_sizes, 1]
        self.lr: float = lr
        self.rng = random.Random(seed)

        self.weights: List[List[List[float]]] = []
        self.biases: List[List[float]] = []

        self.t: int = 0
        self.m_w: List[List[List[float]]] = []
        self.v_w: List[List[List[float]]] = []
        self.m_b: List[List[float]] = []
        self.v_b: List[List[float]] = []

        self._init_parameters()

    def _init_parameters(self) -> None:
        self.weights.clear()
        self.biases.clear()
        self.m_w.clear()
        self.v_w.clear()
        self.m_b.clear()
        self.v_b.clear()

        for l_idx in range(len(self.layer_sizes) - 1):
            in_dim = self.layer_sizes[l_idx]
            out_dim = self.layer_sizes[l_idx + 1]
            limit = math.sqrt(6.0 / (in_dim + out_dim))
            self.weights.append(
                [[self.rng.uniform(-limit, limit) for _ in range(in_dim)] for _ in range(out_dim)]
            )
            self.biases.append([0.0] * out_dim)

            self.m_w.append([[0.0] * in_dim for _ in range(out_dim)])
            self.v_w.append([[0.0] * in_dim for _ in range(out_dim)])
            self.m_b.append([0.0] * out_dim)
            self.v_b.append([0.0] * out_dim)

    def _forward_sparse_with_cache(
        self, active_indices: Sequence[int]
    ) -> Tuple[List[List[float]], float]:
        """Forward pass usando apenas os índices ativos da camada de entrada."""
        activations: List[List[float]] = []

        # Camada 0 (entrada esparsa -> primeira oculta)
        w0 = self.weights[0]
        b0 = self.biases[0]
        h0: List[float] = []
        for o_idx, w_row in enumerate(w0):
            z = b0[o_idx]
            for idx in active_indices:
                z += w_row[idx]
            h0.append(math.tanh(z))
        activations.append(h0)

        # Camadas densas seguintes (todas usam tanh, inclusive saída em [-1, 1])
        current = h0
        for l_idx in range(1, len(self.weights)):
            w_mat = self.weights[l_idx]
            b_vec = self.biases[l_idx]
            nxt: List[float] = []
            for o_idx, w_row in enumerate(w_mat):
                z = b_vec[o_idx]
                for i_idx, val in enumerate(current):
                    z += w_row[i_idx] * val
                nxt.append(math.tanh(z))
            activations.append(nxt)
            current = nxt

        return activations, current[0]

    def predict_sparse(self, active_indices: Sequence[int]) -> float:
        """Retorna o valor estimado da posição em [-1, 1]."""
        _, val = self._forward_sparse_with_cache(active_indices)
        return val

    def train_step_sparse(
        self,
        active_indices: Sequence[int],
        target: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_grad: float = 1.0,
    ) -> float:
        """Executa um passo de backpropagation + Adam usando entrada esparsa."""
        activations, pred = self._forward_sparse_with_cache(active_indices)
        error = pred - target
        loss = 0.5 * error * error

        # Derivada da saída tanh
        delta: List[float] = [max(-clip_grad, min(clip_grad, error * (1.0 - pred * pred)))]

        self.t += 1
        bc1 = 1.0 - (beta1 ** self.t)
        bc2 = 1.0 - (beta2 ** self.t)

        num_layers = len(self.weights)
        for l_idx in range(num_layers - 1, -1, -1):
            w_mat = self.weights[l_idx]
            b_vec = self.biases[l_idx]
            mw_mat = self.m_w[l_idx]
            vw_mat = self.v_w[l_idx]
            mb_vec = self.m_b[l_idx]
            vb_vec = self.v_b[l_idx]

            if l_idx > 0:
                prev_act = activations[l_idx - 1]
                in_dim = len(prev_act)
                prev_delta = [0.0] * in_dim
                for o_idx, d_val in enumerate(delta):
                    w_row = w_mat[o_idx]
                    for i_idx in range(in_dim):
                        prev_delta[i_idx] += w_row[i_idx] * d_val
                for i_idx, a_val in enumerate(prev_act):
                    prev_delta[i_idx] *= 1.0 - a_val * a_val

                # Atualiza pesos densos
                for o_idx, d_val in enumerate(delta):
                    g_b = max(-clip_grad, min(clip_grad, d_val))
                    mb_vec[o_idx] = beta1 * mb_vec[o_idx] + (1.0 - beta1) * g_b
                    vb_vec[o_idx] = beta2 * vb_vec[o_idx] + (1.0 - beta2) * (g_b * g_b)
                    b_vec[o_idx] -= self.lr * (mb_vec[o_idx] / bc1) / (math.sqrt(vb_vec[o_idx] / bc2) + eps)

                    w_row = w_mat[o_idx]
                    mw_row = mw_mat[o_idx]
                    vw_row = vw_mat[o_idx]
                    for i_idx, a_val in enumerate(prev_act):
                        g_w = max(-clip_grad, min(clip_grad, d_val * a_val))
                        mw_row[i_idx] = beta1 * mw_row[i_idx] + (1.0 - beta1) * g_w
                        vw_row[i_idx] = beta2 * vw_row[i_idx] + (1.0 - beta2) * (g_w * g_w)
                        w_row[i_idx] -= self.lr * (mw_row[i_idx] / bc1) / (math.sqrt(vw_row[i_idx] / bc2) + eps)

                delta = prev_delta
            else:
                # Camada 0 esparsa: atualiza apenas pesos conectados aos `active_indices`
                for o_idx, d_val in enumerate(delta):
                    g_b = max(-clip_grad, min(clip_grad, d_val))
                    mb_vec[o_idx] = beta1 * mb_vec[o_idx] + (1.0 - beta1) * g_b
                    vb_vec[o_idx] = beta2 * vb_vec[o_idx] + (1.0 - beta2) * (g_b * g_b)
                    b_vec[o_idx] -= self.lr * (mb_vec[o_idx] / bc1) / (math.sqrt(vb_vec[o_idx] / bc2) + eps)

                    w_row = w_mat[o_idx]
                    mw_row = mw_mat[o_idx]
                    vw_row = vw_mat[o_idx]
                    g_w = max(-clip_grad, min(clip_grad, d_val))
                    for idx in active_indices:
                        mw_row[idx] = beta1 * mw_row[idx] + (1.0 - beta1) * g_w
                        vw_row[idx] = beta2 * vw_row[idx] + (1.0 - beta2) * (g_w * g_w)
                        w_row[idx] -= self.lr * (mw_row[idx] / bc1) / (math.sqrt(vw_row[idx] / bc2) + eps)

        return loss

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_size": self.input_size,
            "hidden_sizes": self.layer_sizes[1:-1],
            "lr": self.lr,
            "weights": self.weights,
            "biases": self.biases,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChessValueNet":
        net = cls(
            input_size=data["input_size"],
            hidden_sizes=data["hidden_sizes"],
            lr=data.get("lr", 0.001),
        )
        net.weights = data["weights"]
        net.biases = data["biases"]
        return net

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> "ChessValueNet":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
