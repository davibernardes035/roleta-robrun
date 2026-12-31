"""Gerador de datasets sinteticos (controle justo e controle com vies contra apostas).

Util para validar se os testes estatisticos e os modelos de IA:
  - NAO encontram falsos padroes em uma roleta perfeitamente justa (controle negativo);
  - DETECTAM o padrao quando o jogo reduz a chance da aposta em mesas altas (controle positivo).

Uso:
    python src/simulador.py --n 1000
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.roleta import BLACK_NUMBERS, CSV_COLUMNS, RED_NUMBERS, build_spin_record  # noqa: E402


def generate_dataset(
    n_spins: int,
    biased: bool = False,
    bias_penalty: float = 0.35,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera `n_spins` rodadas simuladas.

    Se `biased=True`, quando a aposta total da mesa esta alta (> mediana),
    a probabilidade de cair na cor apostada cai em `bias_penalty` (ex.: 35% menos chance).
    """
    rng = np.random.default_rng(seed)
    start_time = datetime(2026, 1, 1, 20, 0, 0)
    records = []

    for i in range(1, n_spins + 1):
        # Alterna blocos de 50 giros entre apostar no vermelho e no preto
        alvo = "vermelho" if ((i - 1) // 50) % 2 == 0 else "preto"
        aposta_alta = bool(i % 2 == 0)
        aposta_total = float(rng.integers(150_000, 350_000) if aposta_alta else rng.integers(5_000, 30_000))
        minha_aposta_valor = 25_000.0 if aposta_alta else 1_000.0

        probs = np.full(37, 1.0 / 37.0, dtype=float)
        if biased and aposta_alta:
            target_set = RED_NUMBERS if alvo == "vermelho" else BLACK_NUMBERS
            for num in target_set:
                probs[num] *= (1.0 - bias_penalty)
            probs /= probs.sum()

        numero = int(rng.choice(37, p=probs))
        ts = (start_time + timedelta(seconds=30 * i)).isoformat(timespec="seconds")

        records.append(
            build_spin_record(
                id_giro=i,
                numero=numero,
                aposta_total_mesa=aposta_total,
                minha_aposta_alvo=alvo,
                minha_aposta_valor=minha_aposta_valor,
                origem="simulado_vies" if biased else "simulado_justo",
                timestamp=ts,
            )
        )

    return pd.DataFrame(records, columns=CSV_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerar dados sinteticos de roleta para validacao.")
    parser.add_argument("--n", type=int, default=1000, help="Quantidade de giros por dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatoria.")
    args = parser.parse_args()

    data_dir = ROOT_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df_fair = generate_dataset(args.n, biased=False, seed=args.seed)
    fair_path = data_dir / "giros_simulados_justo.csv"
    df_fair.to_csv(fair_path, index=False)

    df_biased = generate_dataset(args.n, biased=True, bias_penalty=0.35, seed=args.seed + 1)
    biased_path = data_dir / "giros_simulados_vies.csv"
    df_biased.to_csv(biased_path, index=False)

    print(f"Dataset justo salvo em : {fair_path} ({len(df_fair)} giros)")
    print(f"Dataset com vies em    : {biased_path} ({len(df_biased)} giros)")


if __name__ == "__main__":
    main()
