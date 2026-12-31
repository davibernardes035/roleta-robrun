"""Pipeline de modelos de IA para testar previsibilidade na roleta do ROBRUN.

Compara modelos usando divisao estritamente temporal (sem vazamento de dados):
  1. Baseline Teorico (distribuicao uniforme da Roleta Europeia)
  2. Cadeia de Markov (1a ordem na cor)
  3. Regressao Logistica
  4. Random Forest (com importancia das variaveis)
  5. Rede Neural (MLP)

Inclui features do historico (ultimos K giros) e, quando disponiveis, features
das apostas da rodada (aposta_total_mesa, minha_aposta_alvo, minha_aposta_valor).

Uso:
    python src/modelos_ia.py --csv data/giros.csv
    python src/modelos_ia.py --csv data/giros_simulados_vies.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.roleta import load_spins  # noqa: E402

COLOR_TO_INT = {"verde": 0, "vermelho": 1, "preto": 2}
THEORETICAL_COLOR_PROBS = np.array([1 / 37, 18 / 37, 18 / 37], dtype=float)


def build_feature_matrix(df: pd.DataFrame, lags: int = 5, use_bet_features: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Cria matriz de features X (apenas informacoes disponiveis ANTES do giro t) e alvo y (cor do giro t)."""
    work = df.copy().reset_index(drop=True)
    work["cor_id"] = work["cor"].map(COLOR_TO_INT)

    # Angulo fisico no disco (representacao ciclica seno/cosseno)
    angle = 2 * math.pi * work["pos_roda"].astype(float) / 37.0
    work["roda_sin"] = np.sin(angle)
    work["roda_cos"] = np.cos(angle)

    feats: dict[str, pd.Series] = {}
    for k in range(1, lags + 1):
        feats[f"lag{k}_numero"] = work["numero"].shift(k)
        feats[f"lag{k}_cor"] = work["cor_id"].shift(k)
        feats[f"lag{k}_roda_sin"] = work["roda_sin"].shift(k)
        feats[f"lag{k}_roda_cos"] = work["roda_cos"].shift(k)

    # Frequencia recente de vermelho nos ultimos `lags` giros
    is_red = (work["cor_id"] == 1).astype(float)
    feats["freq_vermelho_janela"] = is_red.shift(1).rolling(lags).mean()

    if use_bet_features:
        if "aposta_total_mesa" in work.columns and work["aposta_total_mesa"].notna().any():
            med = float(work["aposta_total_mesa"].median())
            feats["aposta_total_mesa"] = work["aposta_total_mesa"].fillna(med)
        if "minha_aposta_valor" in work.columns and work["minha_aposta_valor"].notna().any():
            feats["minha_aposta_valor"] = work["minha_aposta_valor"].fillna(0.0)
        if "minha_aposta_alvo" in work.columns:
            alvo = work["minha_aposta_alvo"].astype("object").fillna("").astype(str).str.lower().str.strip()
            if (alvo == "vermelho").any() or (alvo == "preto").any():
                feats["alvo_vermelho"] = (alvo == "vermelho").astype(float)
                feats["alvo_preto"] = (alvo == "preto").astype(float)

    X = pd.DataFrame(feats).iloc[lags:].reset_index(drop=True)
    y = work["cor_id"].iloc[lags:].to_numpy(dtype=int)
    return X, y


def markov_predict_proba(y_train: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    """Cadeia de Markov de 1a ordem com suavizacao de Laplace."""
    trans = np.ones((3, 3), dtype=float)
    for prev_c, next_c in zip(y_train[:-1], y_train[1:]):
        trans[prev_c, next_c] += 1.0
    trans /= trans.sum(axis=1, keepdims=True)

    probs = []
    last_state = int(y_train[-1])
    for actual in y_test:
        probs.append(trans[last_state])
        last_state = int(actual)
    return np.vstack(probs)


def align_proba_3classes(model: object, X_test: pd.DataFrame) -> np.ndarray:
    raw_proba = model.predict_proba(X_test)  # type: ignore[attr-defined]
    classes = list(model.classes_)  # type: ignore[attr-defined]
    full = np.full((len(X_test), 3), 1e-6, dtype=float)
    for idx, cls in enumerate(classes):
        full[:, int(cls)] = raw_proba[:, idx]
    full /= full.sum(axis=1, keepdims=True)
    return full


def evaluate_models(df: pd.DataFrame, lags: int, train_ratio: float, out_dir: Path, prefix: str) -> None:
    X, y = build_feature_matrix(df, lags=lags, use_bet_features=True)
    n = len(X)
    if n < 40:
        raise ValueError(f"Amostra insuficiente para treinar/testar modelos ({n} linhas). Colete ao menos 60 giros.")

    split = int(n * train_ratio)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y[:split], y[split:]

    results: list[dict[str, float | str]] = []

    # 1. Baseline Teorico (sempre prevendo a classe mais provavel entre vermelho/preto com probs teoricas)
    base_probs = np.tile(THEORETICAL_COLOR_PROBS, (len(y_test), 1))
    # Para acuracia de referencia, usa a classe majoritaria no treino
    maj_class = int(np.bincount(y_train, minlength=3).argmax())
    base_preds = np.full(len(y_test), maj_class, dtype=int)
    results.append({
        "modelo": "Baseline Teorico",
        "acuracia": accuracy_score(y_test, base_preds),
        "log_loss": log_loss(y_test, base_probs, labels=[0, 1, 2]),
    })

    # 2. Cadeia de Markov (1a ordem)
    mk_probs = markov_predict_proba(y_train, y_test)
    mk_preds = mk_probs.argmax(axis=1)
    results.append({
        "modelo": "Cadeia de Markov",
        "acuracia": accuracy_score(y_test, mk_preds),
        "log_loss": log_loss(y_test, mk_probs, labels=[0, 1, 2]),
    })

    # 3. Regressao Logistica
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    lr.fit(X_train, y_train)
    lr_probs = align_proba_3classes(lr, X_test)
    results.append({
        "modelo": "Regressao Logistica",
        "acuracia": accuracy_score(y_test, lr_probs.argmax(axis=1)),
        "log_loss": log_loss(y_test, lr_probs, labels=[0, 1, 2]),
    })

    # 4. Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    rf_probs = align_proba_3classes(rf, X_test)
    results.append({
        "modelo": "Random Forest",
        "acuracia": accuracy_score(y_test, rf_probs.argmax(axis=1)),
        "log_loss": log_loss(y_test, rf_probs, labels=[0, 1, 2]),
    })

    # 5. Rede Neural (MLP)
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)),
    ])
    mlp.fit(X_train, y_train)
    mlp_probs = align_proba_3classes(mlp, X_test)
    results.append({
        "modelo": "Rede Neural (MLP)",
        "acuracia": accuracy_score(y_test, mlp_probs.argmax(axis=1)),
        "log_loss": log_loss(y_test, mlp_probs, labels=[0, 1, 2]),
    })

    res_df = pd.DataFrame(results)
    print(f"\n=== COMPARACAO DE MODELOS ({prefix}) ===")
    print(f"Treino: {len(X_train)} giros | Teste (futuro): {len(X_test)} giros | Features: {list(X.columns)}\n")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Top features do Random Forest
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\n--- Top 6 variaveis mais importantes (Random Forest) ---")
    for feat, imp in importances.head(6).items():
        print(f"  {feat:24s}: {imp:.4f}")

    # Grafico comparativo
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(res_df["modelo"], res_df["acuracia"] * 100, color=["#7f8c8d", "#3498db", "#2ecc71", "#e67e22", "#9b59b6"])
    ax.axhline(18 / 37 * 100, color="#c0392b", linestyle="--", linewidth=1.8, label="Chance teorica cor (48,65%)")
    ax.set_ylabel("Acuracia no conjunto de teste (%)")
    ax.set_title(f"Previsao de Cor da Roleta — Validacao Temporal ({prefix})")
    ax.set_ylim(0, max(65, float(res_df["acuracia"].max() * 100) + 10))
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, res_df["acuracia"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.legend()
    plt.tight_layout()
    chart_path = out_dir / f"{prefix}_comparacao_modelos.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"\nGrafico salvo em: {chart_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Treinar e comparar modelos de IA na roleta do ROBRUN.")
    parser.add_argument("--csv", type=Path, default=ROOT_DIR / "data" / "giros.csv", help="CSV de giros.")
    parser.add_argument("--lags", type=int, default=5, help="Quantos giros anteriores usar como janela.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Proporcao temporal para treino.")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "outputs" / "graficos", help="Pasta de graficos.")
    args = parser.parse_args()

    df = load_spins(args.csv)
    evaluate_models(df, lags=args.lags, train_ratio=args.train_ratio, out_dir=args.out, prefix=args.csv.stem)


if __name__ == "__main__":
    main()
