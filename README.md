# Xadrezamento — Rede Neural de Xadrez com Treinamento Multi-Core

Rede neural de valor (`768 -> 64 -> 32 -> 1`) em Python puro com entrada esparsa e treinamento paralelo via `ProcessPoolExecutor` (contornando o GIL do Python para escalar em múltiplos núcleos).

## Uso de CPU no Ryzen 5 5500X3D (6 núcleos / 12 threads)

| `--workers` | Uso aproximado da CPU | Recomendação |
|---|---|---|
| `2` | ~17% | Uso leve em segundo plano |
| `4` | ~33% | Confortável para usar o PC junto |
| `6` *(padrão)* | **~50%** | **Ideal para o limite de 50% da CPU** |
| `8` | ~67% | Treino mais rápido, menos folga no PC |
| `12` | ~100% | Máximo throughput (pode aquecer mais) |

## Comandos

```bash
cd /home/yago/testes/Xadrezamento

# Treinar usando ~50% da CPU (6 workers no 5500X3D)
python3 train.py --episodes 120 --workers 6

# Continuar treinamento existente
python3 train.py --episodes 60 --workers 6 --resume

# Jogar no terminal contra a rede neural
python3 play.py

# Rodar testes automatizados
python3 -m unittest test_xadrez.py -v
```
