"""Analise estatistica de aleatoriedade e teste de vies contra apostas (H0 vs H1).

Executa:
  1. Teste Qui-Quadrado de uniformidade dos 37 numeros
  2. Teste Qui-Quadrado das cores (verde, vermelho, preto)
  3. Teste de Sequencias (Wald-Wolfowitz Runs Test) para independencia temporal
  4. Autocorrelacao da serie (lags 1 a 10)
  5. Teste Binomial e Teste Exato de Fisher para investigar se o jogo ajusta o
     resultado contra as apostas (H0: independente vs H1: vies contra apostas)

Uso:
    python src/analise_estatistica.py --csv data/giros.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.roleta import check_bet_hit, load_spins  # noqa: E402


def wald_wolfowitz_runs_test(binary_seq: np.ndarray) -> tuple[int, float, float]:
    """Runs test de Wald-Wolfowitz para uma sequencia binaria (0/1)."""
    n = len(binary_seq)
    n1 = int(np.sum(binary_seq == 1))
    n0 = n - n1
    if n0 == 0 or n1 == 0 or n < 10:
        return 0, float("nan"), float("nan")

    runs = 1 + int(np.sum(binary_seq[1:] != binary_seq[:-1]))
    expected = (2 * n1 * n0) / n + 1
    variance = (2 * n1 * n0 * (2 * n1 * n0 - n)) / (n * n * (n - 1))
    if variance <= 0:
        return runs, float("nan"), float("nan")

    z = (runs - expected) / math.sqrt(variance)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return runs, z, float(p_value)


def plot_diagnostics(df: pd.DataFrame, out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)

    # 1. Frequencia dos 37 numeros
    counts = df["numero"].value_counts().reindex(range(37), fill_value=0)
    expected = n / 37.0
    colors = ["#2e8b57" if i == 0 else ("#c0392b" if i in {
        1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36
    } else "#2c3e50") for i in range(37)]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(range(37), counts.values, color=colors, alpha=0.88)
    ax.axhline(expected, color="#f39c12", linestyle="--", linewidth=2, label=f"Esperado uniforme ({expected:.1f})")
    ax.set_title(f"Distribuicao dos 37 Numeros (N = {n} giros)")
    ax.set_xlabel("Numero da Roleta Europeia")
    ax.set_ylabel("Frequencia observada")
    ax.set_xticks(range(37))
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / f"{prefix}_frequencia_numeros.png", dpi=150)
    plt.close(fig)

    # 2. Autocorrelacao (lags 1..10)
    series = df["pos_roda"].astype(float)
    lags = list(range(1, min(11, max(2, n // 4))))
    acfs = [series.autocorr(lag=k) for k in lags]
    conf = 1.96 / math.sqrt(max(1, n))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(lags, acfs, color="#3498db", alpha=0.85)
    ax.axhline(conf, color="#e74c3c", linestyle="--", label="IC 95% (ruido branco)")
    ax.axhline(-conf, color="#e74c3c", linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Autocorrelacao da Posicao na Roda (Lags 1 a 10)")
    ax.set_xlabel("Defasagem (Lag)")
    ax.set_ylabel("Autocorrelacao")
    ax.set_xticks(lags)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / f"{prefix}_autocorrelacao.png", dpi=150)
    plt.close(fig)


def analyze_bet_bias(df: pd.DataFrame) -> None:
    print("\n--- 5. TESTE DE VIES CONTRA APOSTAS (H0: justa vs H1: ajuste contra aposta) ---")
    if "minha_aposta_alvo" not in df.columns:
        print("Coluna 'minha_aposta_alvo' nao encontrada.")
        return

    hits: list[int] = []
    probs: list[float] = []
    valid_idx: list[int] = []

    for idx, row in df.iterrows():
        hit, p = check_bet_hit(int(row["numero"]), str(row.get("minha_aposta_alvo", "")))
        if hit is not None and p is not None:
            hits.append(1 if hit else 0)
            probs.append(p)
            valid_idx.append(int(idx))

    if len(hits) < 10:
        print(f"Poucas rodadas com 'minha_aposta_alvo' preenchido ({len(hits)}). Colete ao menos 30 para testar.")
        return

    sub = df.loc[valid_idx].copy()
    sub["acertou"] = hits
    sub["prob_teorica"] = probs

    # Agrupa por probabilidade teorica (ex.: apostas 18/37 separadas de 1/37)
    for p_theo, grp in sub.groupby("prob_teorica"):
        k = int(grp["acertou"].sum())
        m = len(grp)
        rate = k / m
        binom_res = stats.binomtest(k, m, p=float(p_theo), alternative="two-sided")
        veredito = "REJEITA H0 (possivel vies!)" if binom_res.pvalue < 0.05 else "NAO rejeita H0 (compativel com roleta justa)"
        print(
            f"Apostas com p_teorica={p_theo:.4f}: {k}/{m} acertos ({rate:.2%}) "
            f"| p-valor={binom_res.pvalue:.4f} -> {veredito}"
        )

        # Compara aposta baixa vs aposta alta pela mediana de aposta_total_mesa (se disponivel)
        if grp["aposta_total_mesa"].notna().sum() >= 20:
            med = float(grp["aposta_total_mesa"].median())
            baixa = grp[grp["aposta_total_mesa"] <= med]
            alta = grp[grp["aposta_total_mesa"] > med]
            if len(baixa) >= 10 and len(alta) >= 10:
                b_hit, b_miss = int(baixa["acertou"].sum()), len(baixa) - int(baixa["acertou"].sum())
                a_hit, a_miss = int(alta["acertou"].sum()), len(alta) - int(alta["acertou"].sum())
                _, fisher_p = stats.fisher_exact([[b_hit, b_miss], [a_hit, a_miss]])
                print(
                    f"   -> Mesa baixa (<= {med:,.0f}): {b_hit}/{len(baixa)} ({b_hit/len(baixa):.2%}) | "
                    f"Mesa alta (> {med:,.0f}): {a_hit}/{len(alta)} ({a_hit/len(alta):.2%}) | "
                    f"Fisher p={fisher_p:.4f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analise estatistica dos giros da roleta do ROBRUN.")
    parser.add_argument("--csv", type=Path, default=ROOT_DIR / "data" / "giros.csv", help="CSV de giros.")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "outputs" / "graficos", help="Pasta de graficos.")
    args = parser.parse_args()

    df = load_spins(args.csv)
    n = len(df)
    print(f"=== ANALISE ESTATISTICA ({args.csv.name}) | N = {n} giros ===")
    if n < 20:
        print("Aviso: amostra muito pequena (< 20 giros). Os testes estatisticos terao baixo poder.\n")

    # 1. Qui-Quadrado dos 37 numeros
    counts = df["numero"].value_counts().reindex(range(37), fill_value=0).values
    expected = np.full(37, n / 37.0)
    chi2_num, p_num = stats.chisquare(counts, expected)
    print("\n--- 1. UNIFORMIDADE DOS 37 NUMEROS (Qui-Quadrado) ---")
    print(f"chi2 = {chi2_num:.3f} | p-valor = {p_num:.4f} -> {'Vies detectado (p < 0.05)' if p_num < 0.05 else 'Compativel com uniforme'}")

    # 2. Qui-Quadrado das cores
    color_counts = np.array([
        int((df["cor"] == "verde").sum()),
        int((df["cor"] == "vermelho").sum()),
        int((df["cor"] == "preto").sum()),
    ])
    color_exp = np.array([n * 1 / 37, n * 18 / 37, n * 18 / 37])
    chi2_col, p_col = stats.chisquare(color_counts, color_exp)
    print("\n--- 2. DISTRIBUICAO DE CORES ---")
    print(
        f"Verde: {color_counts[0]} ({color_counts[0]/n:.2%}, esp. 2.70%) | "
        f"Vermelho: {color_counts[1]} ({color_counts[1]/n:.2%}, esp. 48.65%) | "
        f"Preto: {color_counts[2]} ({color_counts[2]/n:.2%}, esp. 48.65%)"
    )
    print(f"chi2 = {chi2_col:.3f} | p-valor = {p_col:.4f} -> {'Vies detectado (p < 0.05)' if p_col < 0.05 else 'Compativel com justo'}")

    # 3. Runs Test (Vermelho vs Preto, ignorando zeros)
    non_zero = df[df["cor"] != "verde"]["cor"].map({"vermelho": 1, "preto": 0}).to_numpy()
    runs, z_runs, p_runs = wald_wolfowitz_runs_test(non_zero)
    print("\n--- 3. INDEPENDENCIA TEMPORAL (Runs Test: Vermelho vs Preto) ---")
    print(f"Sequencias (runs) = {runs} | Z = {z_runs:.3f} | p-valor = {p_runs:.4f}")

    # 4. Autocorrelacao
    print("\n--- 4. AUTOCORRELACAO (Posicao na roda, lags 1..5) ---")
    for lag in range(1, min(6, max(2, n // 4))):
        acf = df["pos_roda"].astype(float).autocorr(lag=lag)
        print(f"Lag {lag}: {acf:+.4f}")

    # 5. Vies contra apostas
    analyze_bet_bias(df)

    # 6. Graficos
    prefix = args.csv.stem
    plot_diagnostics(df, args.out, prefix)
    print(f"\nGraficos salvos em: {args.out}")


if __name__ == "__main__":
    main()
