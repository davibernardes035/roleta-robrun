"""Regras oficiais da Roleta Europeia e utilitarios de persistencia de dados."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# Sequencia fisica oficial da Roleta Europeia (sentido horario a partir do 0)
WHEEL_ORDER: list[int] = [
    0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10,
    5, 24, 16, 33, 1, 20, 14, 31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26,
]

WHEEL_INDEX: dict[int, int] = {num: idx for idx, num in enumerate(WHEEL_ORDER)}

RED_NUMBERS: set[int] = {
    1, 3, 5, 7, 9, 12, 14, 16, 18,
    19, 21, 23, 25, 27, 30, 32, 34, 36,
}

BLACK_NUMBERS: set[int] = set(range(1, 37)) - RED_NUMBERS

CSV_COLUMNS: list[str] = [
    "id_giro",
    "timestamp",
    "numero",
    "cor",
    "paridade",
    "duzia",
    "coluna",
    "metade",
    "pos_roda",
    "aposta_total_mesa",
    "minha_aposta_alvo",
    "minha_aposta_valor",
    "imagem_mesa",
    "imagem_resultado",
    "confianca_ocr",
    "origem",
]


def get_color(numero: int) -> str:
    if numero == 0:
        return "verde"
    if numero in RED_NUMBERS:
        return "vermelho"
    if numero in BLACK_NUMBERS:
        return "preto"
    raise ValueError(f"Numero invalido para Roleta Europeia: {numero}")


def get_parity(numero: int) -> str:
    if numero == 0:
        return "zero"
    return "par" if numero % 2 == 0 else "impar"


def get_dozen(numero: int) -> int:
    if numero == 0:
        return 0
    return (numero - 1) // 12 + 1


def get_column(numero: int) -> int:
    if numero == 0:
        return 0
    return ((numero - 1) % 3) + 1


def get_half(numero: int) -> str:
    if numero == 0:
        return "zero"
    return "1-18" if numero <= 18 else "19-36"


def get_wheel_index(numero: int) -> int:
    return WHEEL_INDEX[numero]


def wheel_distance(num_a: int, num_b: int) -> int:
    """Menor distancia em casas fisicas no disco da roleta entre dois numeros."""
    ia = WHEEL_INDEX[num_a]
    ib = WHEEL_INDEX[num_b]
    diff = abs(ia - ib)
    return min(diff, 37 - diff)


def check_bet_hit(numero: int, alvo: str) -> tuple[bool | None, float | None]:
    """Verifica se uma aposta simples acertou e retorna (acertou, prob_teorica).

    Alvos suportados:
      - 'vermelho', 'preto', 'par', 'impar', '1-18', '19-36' (18/37)
      - 'd1', 'd2', 'd3' (duzias: 12/37)
      - 'c1', 'c2', 'c3' (colunas: 12/37)
      - numero exato '0'..'36' (1/37)
    """
    if not alvo:
        return None, None

    alvo_norm = str(alvo).strip().lower()
    if alvo_norm in {"", "sem_aposta", "nenhuma", "none", "nan"}:
        return None, None

    if alvo_norm in {"vermelho", "red"}:
        return get_color(numero) == "vermelho", 18 / 37
    if alvo_norm in {"preto", "black"}:
        return get_color(numero) == "preto", 18 / 37
    if alvo_norm in {"par", "even"}:
        return get_parity(numero) == "par", 18 / 37
    if alvo_norm in {"impar", "odd"}:
        return get_parity(numero) == "impar", 18 / 37
    if alvo_norm in {"1-18", "baixo", "low"}:
        return get_half(numero) == "1-18", 18 / 37
    if alvo_norm in {"19-36", "alto", "high"}:
        return get_half(numero) == "19-36", 18 / 37
    if alvo_norm in {"d1", "1st12", "duzia1"}:
        return get_dozen(numero) == 1, 12 / 37
    if alvo_norm in {"d2", "2nd12", "duzia2"}:
        return get_dozen(numero) == 2, 12 / 37
    if alvo_norm in {"d3", "3rd12", "duzia3"}:
        return get_dozen(numero) == 3, 12 / 37
    if alvo_norm in {"c1", "col1", "coluna1"}:
        return get_column(numero) == 1, 12 / 37
    if alvo_norm in {"c2", "col2", "coluna2"}:
        return get_column(numero) == 2, 12 / 37
    if alvo_norm in {"c3", "col3", "coluna3"}:
        return get_column(numero) == 3, 12 / 37

    if alvo_norm.isdigit():
        num_alvo = int(alvo_norm)
        if 0 <= num_alvo <= 36:
            return numero == num_alvo, 1 / 37

    return None, None


def build_spin_record(
    id_giro: int,
    numero: int,
    aposta_total_mesa: float | None = None,
    minha_aposta_alvo: str = "",
    minha_aposta_valor: float | None = None,
    imagem_mesa: str = "",
    imagem_resultado: str = "",
    confianca_ocr: float | None = None,
    origem: str = "manual",
    timestamp: str | None = None,
) -> dict[str, Any]:
    if not (0 <= numero <= 36):
        raise ValueError(f"Numero fora do intervalo 0..36: {numero}")

    return {
        "id_giro": id_giro,
        "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
        "numero": numero,
        "cor": get_color(numero),
        "paridade": get_parity(numero),
        "duzia": get_dozen(numero),
        "coluna": get_column(numero),
        "metade": get_half(numero),
        "pos_roda": get_wheel_index(numero),
        "aposta_total_mesa": "" if aposta_total_mesa is None else aposta_total_mesa,
        "minha_aposta_alvo": minha_aposta_alvo,
        "minha_aposta_valor": "" if minha_aposta_valor is None else minha_aposta_valor,
        "imagem_mesa": imagem_mesa,
        "imagem_resultado": imagem_resultado,
        "confianca_ocr": "" if confianca_ocr is None else round(confianca_ocr, 4),
        "origem": origem,
    }


def get_next_spin_id(csv_path: str | Path) -> int:
    path = Path(csv_path)
    if not path.exists() or path.stat().st_size == 0:
        return 1
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        last_id = 0
        for row in reader:
            try:
                last_id = max(last_id, int(row["id_giro"]))
            except (KeyError, ValueError):
                continue
        return last_id + 1


def append_spin_to_csv(csv_path: str | Path, record: dict[str, Any]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def load_spins(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de dados nao encontrado: {path}")
    df = pd.read_csv(path)
    df["numero"] = df["numero"].astype(int)
    if "aposta_total_mesa" in df.columns:
        df["aposta_total_mesa"] = pd.to_numeric(df["aposta_total_mesa"], errors="coerce")
    if "minha_aposta_valor" in df.columns:
        df["minha_aposta_valor"] = pd.to_numeric(df["minha_aposta_valor"], errors="coerce")
    return df
