"""Coletor manual rapido via terminal para registrar giros do ROBRUN.

Uso:
    python src/coletor_manual.py
    python src/coletor_manual.py --alvo vermelho --valor 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.roleta import append_spin_to_csv, build_spin_record, get_next_spin_id  # noqa: E402

DEFAULT_CSV_PATH = ROOT_DIR / "data" / "giros.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Registro manual rapido de giros da roleta.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="CSV de destino.")
    parser.add_argument("--alvo", type=str, default="", help="Alvo padrao da sua aposta (opcional).")
    parser.add_argument("--valor", type=float, default=None, help="Valor padrao da sua aposta (opcional).")
    args = parser.parse_args()

    next_id = get_next_spin_id(args.csv)
    alvo_atual = args.alvo
    valor_atual = args.valor

    print("=== COLETOR MANUAL DO ROBRUN ===")
    print("Digite o numero sorteado (0 a 36) e pressione ENTER.")
    print("Comandos extras:")
    print("  'alvo vermelho' -> muda o alvo da sua aposta")
    print("  'valor 5000'    -> muda o valor da sua aposta")
    print("  'sair'          -> encerra\n")

    while True:
        try:
            entrada = input(f"[#{next_id:04d} | alvo={alvo_atual or '-'}] Numero (ou 'num aposta_total'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrado.")
            break

        if not entrada:
            continue
        lower = entrada.lower()
        if lower in {"sair", "exit", "q"}:
            print("Encerrado.")
            break
        if lower.startswith("alvo "):
            alvo_atual = entrada.split(maxsplit=1)[1].strip()
            print(f"  -> Alvo atualizado para: {alvo_atual}")
            continue
        if lower.startswith("valor "):
            try:
                valor_atual = float(entrada.split(maxsplit=1)[1].replace(".", "").replace(",", "."))
                print(f"  -> Valor atualizado para: {valor_atual}")
            except ValueError:
                print("  ! Valor invalido.")
            continue

        parts = entrada.split()
        if not parts[0].isdigit():
            print("  ! Informe um numero entre 0 e 36.")
            continue

        numero = int(parts[0])
        if not (0 <= numero <= 36):
            print("  ! Numero deve estar entre 0 e 36.")
            continue

        aposta_total: float | None = None
        if len(parts) >= 2:
            try:
                aposta_total = float(parts[1].replace("$", "").replace(".", "").replace(",", "."))
            except ValueError:
                print("  ! Aviso: aposta total ignorada (formato invalido).")

        record = build_spin_record(
            id_giro=next_id,
            numero=numero,
            aposta_total_mesa=aposta_total,
            minha_aposta_alvo=alvo_atual,
            minha_aposta_valor=valor_atual,
            origem="manual",
        )
        append_spin_to_csv(args.csv, record)
        print(f"  OK -> Salvo #{next_id:04d}: {numero} ({record['cor']}, {record['paridade']}, duzia {record['duzia']})")
        next_id += 1


if __name__ == "__main__":
    main()
