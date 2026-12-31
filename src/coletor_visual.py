"""Coletor visual passivo para a roleta do ROBRUN.

Monitora a tela sem interagir com o jogo:
  - Detecta quando o jogo esta na mesa de apostas e guarda o ultimo frame da mesa
    + valor de 'Aposta total'.
  - Detecta quando o losango com o numero sorteado aparece na tela da roleta,
    valida o numero e a cor (Roleta Europeia), salva a foto da mesa pre-giro e
    o recorte do resultado, e registra tudo em data/giros.csv.

Uso:
    python src/coletor_visual.py
    python src/coletor_visual.py --alvo vermelho --valor 5000
    python src/coletor_visual.py --test-image caminho/para/print.jpg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import mss
import numpy as np
from rapidocr_onnxruntime import RapidOCR

# Permite executar tanto como `python src/coletor_visual.py` quanto `python -m src.coletor_visual`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.roleta import (  # noqa: E402
    append_spin_to_csv,
    build_spin_record,
    get_color,
    get_next_spin_id,
)

DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "rois.json"
DEFAULT_CSV_PATH = ROOT_DIR / "data" / "giros.csv"
DEFAULT_CAPTURES_DIR = ROOT_DIR / "data" / "capturas"


def load_rois(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Arquivo de configuracao nao encontrado: {config_path}. "
            "Execute `python src/calibrar_tela.py` ou restaure config/rois.json."
        )
    return json.loads(config_path.read_text(encoding="utf-8"))


def crop_normalized(img: np.ndarray, roi: dict[str, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x1 = max(0, int(roi["x"] * w))
    y1 = max(0, int(roi["y"] * h))
    x2 = min(w, int((roi["x"] + roi["w"]) * w))
    y2 = min(h, int((roi["y"] + roi["h"]) * h))
    return img[y1:y2, x1:x2]


def is_betting_table_screen(img: np.ndarray) -> bool:
    """Detecta se a tela atual e a mesa de apostas (feltro verde dominante no centro)."""
    h, w = img.shape[:2]
    sample = img[int(h * 0.45):int(h * 0.78), int(w * 0.12):int(w * 0.88)]
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    # Feltro verde da mesa do ROBRUN
    green_mask = cv2.inRange(hsv, np.array([35, 45, 35]), np.array([90, 255, 220]))
    green_ratio = float(np.count_nonzero(green_mask)) / float(green_mask.size)
    return green_ratio > 0.22


def classify_badge_color(crop_bgr: np.ndarray) -> str:
    """Estima a cor de fundo do losango (verde, vermelho ou preto), ignorando os digitos brancos."""
    h, w = crop_bgr.shape[:2]
    center = crop_bgr[int(h * 0.20):int(h * 0.80), int(w * 0.20):int(w * 0.80)]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)

    # Ignora pixels muito claros (digitos brancos e borda clara)
    non_white = (hsv[:, :, 2] < 210) | (hsv[:, :, 1] > 50)
    if np.count_nonzero(non_white) < 20:
        return "desconhecido"

    h_vals = hsv[:, :, 0][non_white]
    s_vals = hsv[:, :, 1][non_white]
    v_vals = hsv[:, :, 2][non_white]

    green_pixels = np.sum((h_vals >= 35) & (h_vals <= 90) & (s_vals >= 60) & (v_vals >= 40))
    red_pixels = np.sum(((h_vals <= 12) | (h_vals >= 165)) & (s_vals >= 70) & (v_vals >= 40))
    total = len(h_vals)

    if green_pixels / total > 0.18:
        return "verde"
    if red_pixels / total > 0.18:
        return "vermelho"
    return "preto"


def extract_number_from_ocr(ocr_result: Any) -> tuple[int | None, float]:
    if not ocr_result:
        return None, 0.0
    best_num: int | None = None
    best_conf = 0.0
    for item in ocr_result:
        text = str(item[1]).strip()
        conf = float(item[2])
        # Aceita somente strings que contenham apenas digitos (evita ler '4S' do cronometro)
        clean = text.replace(" ", "")
        if re.fullmatch(r"\d{1,2}", clean):
            val = int(clean)
            if 0 <= val <= 36 and conf > best_conf:
                best_num = val
                best_conf = conf
    return best_num, best_conf


def read_result_badge(ocr: RapidOCR, crop_bgr: np.ndarray) -> tuple[int | None, float, str]:
    """Le o numero e a cor do losango de resultado."""
    if crop_bgr.size == 0:
        return None, 0.0, "desconhecido"

    badge_color = classify_badge_color(crop_bgr)

    # Tentativa 1: imagem ampliada 3x em BGR
    up = cv2.resize(crop_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(up)
    num, conf = extract_number_from_ocr(res)

    # Tentativa 2 (fallback): mascara de pixels brancos (digitos) invertida
    if num is None or conf < 0.75:
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY_INV)
        thresh_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        res2, _ = ocr(thresh_bgr)
        num2, conf2 = extract_number_from_ocr(res2)
        if num2 is not None and conf2 > conf:
            num, conf = num2, conf2

    return num, conf, badge_color


def read_total_bet(ocr: RapidOCR, crop_bgr: np.ndarray) -> float | None:
    """Le o valor numerico de 'Aposta total' (ex.: '$156.000' -> 156000.0)."""
    if crop_bgr.size == 0:
        return None
    up = cv2.resize(crop_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(up)
    if not res:
        return None

    texts = [str(item[1]) for item in res]
    joined = " ".join(texts)
    # Remove simbolos de moeda e separadores de milhar
    digits = re.sub(r"[^\d]", "", joined)
    if not digits:
        return None
    try:
        return float(int(digits))
    except ValueError:
        return None


def test_single_image(image_path: Path, config_path: Path) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Nao foi possivel abrir a imagem: {image_path}")

    rois = load_rois(config_path)
    ocr = RapidOCR()

    on_table = is_betting_table_screen(img)
    crop_res = crop_normalized(img, rois["roi_resultado"])
    crop_bet = crop_normalized(img, rois["roi_aposta_total"])

    num, conf, badge_color = read_result_badge(ocr, crop_res)
    total_bet = read_total_bet(ocr, crop_bet)

    debug_dir = ROOT_DIR / "outputs" / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / "crop_resultado.jpg"), crop_res)
    cv2.imwrite(str(debug_dir / "crop_aposta_total.jpg"), crop_bet)

    print("=== TESTE DE IMAGEM ===")
    print(f"Arquivo           : {image_path}")
    print(f"Tela de mesa?     : {'SIM' if on_table else 'NAO (tela da roleta)'}")
    print(f"Numero lido (OCR) : {num} (confianca: {conf:.2%})")
    print(f"Cor do losango    : {badge_color}")
    if num is not None:
        expected_color = get_color(num)
        print(f"Cor oficial ({num:2d}) : {expected_color} ({'OK' if expected_color == badge_color else 'DIVERGENTE'})")
    print(f"Aposta total      : {total_bet}")
    print(f"Recortes salvos em: {debug_dir}")


def run_live_collector(
    config_path: Path,
    csv_path: Path,
    captures_dir: Path,
    interval: float,
    minha_aposta_alvo: str,
    minha_aposta_valor: float | None,
    save_table_image: bool,
) -> None:
    rois = load_rois(config_path)
    monitor_idx = int(rois.get("monitor", 1))
    captures_dir.mkdir(parents=True, exist_ok=True)

    print("Inicializando RapidOCR...")
    ocr = RapidOCR()
    next_id = get_next_spin_id(csv_path)

    # Estado da maquina de coleta
    state = "ESPERANDO_RESULTADO"  # ou "AGUARDANDO_SUMIR"
    candidate_num: int | None = None
    candidate_streak = 0
    absent_streak = 0

    last_table_frame: np.ndarray | None = None
    last_total_bet: float | None = None

    print("\n=== COLETOR VISUAL PASSIVO DO ROBRUN INICIADO ===")
    print(f"CSV destino    : {csv_path}")
    print(f"Proximo ID     : #{next_id}")
    if minha_aposta_alvo:
        print(f"Experimento    : alvo='{minha_aposta_alvo}', valor={minha_aposta_valor}")
    print("Pressione Ctrl+C para encerrar com seguranca.\n")

    with mss.mss() as sct:
        monitors = sct.monitors
        if monitor_idx >= len(monitors):
            monitor_idx = 1
        monitor = monitors[monitor_idx]

        try:
            while True:
                t0 = time.perf_counter()
                raw = sct.grab(monitor)
                frame = cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)

                on_table = is_betting_table_screen(frame)

                if on_table:
                    # Atualiza o ultimo estado conhecido da mesa e da aposta total
                    last_table_frame = crop_normalized(frame, rois["roi_mesa"])
                    bet_val = read_total_bet(ocr, crop_normalized(frame, rois["roi_aposta_total"]))
                    if bet_val is not None:
                        last_total_bet = bet_val

                    # Voltou para a mesa -> rearma o detector para o proximo giro
                    if state == "AGUARDANDO_SUMIR":
                        state = "ESPERANDO_RESULTADO"
                        candidate_num = None
                        candidate_streak = 0
                        absent_streak = 0
                else:
                    # Na tela da roleta, tambem atualiza a aposta total se visivel
                    bet_val = read_total_bet(ocr, crop_normalized(frame, rois["roi_aposta_total"]))
                    if bet_val is not None:
                        last_total_bet = bet_val

                    crop_res = crop_normalized(frame, rois["roi_resultado"])
                    num, conf, badge_color = read_result_badge(ocr, crop_res)

                    valid_read = False
                    if num is not None and conf >= 0.70:
                        official_color = get_color(num)
                        # Aceita se a cor bater com a oficial OU se a confianca do OCR for muito alta
                        if badge_color == official_color or conf >= 0.90:
                            valid_read = True

                    if state == "ESPERANDO_RESULTADO":
                        if valid_read:
                            if num == candidate_num:
                                candidate_streak += 1
                            else:
                                candidate_num = num
                                candidate_streak = 1

                            # Exige 2 leituras consecutivas iguais para confirmar estabilidade
                            if candidate_streak >= 2 and candidate_num is not None:
                                mesa_rel = ""
                                if save_table_image and last_table_frame is not None:
                                    mesa_path = captures_dir / f"mesa_{next_id:04d}.jpg"
                                    cv2.imwrite(str(mesa_path), last_table_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                                    mesa_rel = str(mesa_path.relative_to(ROOT_DIR)).replace("\\", "/")

                                res_path = captures_dir / f"res_{next_id:04d}.jpg"
                                cv2.imwrite(str(res_path), crop_res, [cv2.IMWRITE_JPEG_QUALITY, 92])
                                res_rel = str(res_path.relative_to(ROOT_DIR)).replace("\\", "/")

                                record = build_spin_record(
                                    id_giro=next_id,
                                    numero=candidate_num,
                                    aposta_total_mesa=last_total_bet,
                                    minha_aposta_alvo=minha_aposta_alvo,
                                    minha_aposta_valor=minha_aposta_valor,
                                    imagem_mesa=mesa_rel,
                                    imagem_resultado=res_rel,
                                    confianca_ocr=conf,
                                    origem="visual",
                                )
                                append_spin_to_csv(csv_path, record)

                                bet_str = f"${int(last_total_bet):,}".replace(",", ".") if last_total_bet else "N/D"
                                mesa_tag = " | mesa salva" if mesa_rel else ""
                                print(
                                    f"[#{next_id:04d}] Numero: {candidate_num:2d} ({record['cor']:8s}) "
                                    f"| OCR: {conf:.0%} | Aposta total: {bet_str}{mesa_tag}"
                                )

                                next_id += 1
                                state = "AGUARDANDO_SUMIR"
                                candidate_num = None
                                candidate_streak = 0
                                absent_streak = 0
                                last_table_frame = None
                        else:
                            candidate_num = None
                            candidate_streak = 0

                    elif state == "AGUARDANDO_SUMIR":
                        if not valid_read:
                            absent_streak += 1
                            if absent_streak >= 3:
                                state = "ESPERANDO_RESULTADO"
                                absent_streak = 0
                        else:
                            absent_streak = 0

                elapsed = time.perf_counter() - t0
                sleep_time = max(0.05, interval - elapsed)
                time.sleep(sleep_time)
        except KeyboardInterrupt:
            print("\nColeta encerrada pelo usuario. Dados salvos com seguranca.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coletor visual passivo da roleta do ROBRUN.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Caminho do arquivo rois.json.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="CSV de saida.")
    parser.add_argument("--intervalo", type=float, default=0.35, help="Intervalo entre capturas em segundos.")
    parser.add_argument("--alvo", type=str, default="", help="Alvo fixo da sua aposta (ex.: vermelho, preto, 7, d1).")
    parser.add_argument("--valor", type=float, default=None, help="Valor fixo da sua aposta.")
    parser.add_argument("--sem-foto-mesa", action="store_true", help="Nao salvar imagem da mesa antes do giro.")
    parser.add_argument("--test-image", type=Path, default=None, help="Testar leitura OCR em uma imagem salva.")
    args = parser.parse_args()

    if args.test_image is not None:
        test_single_image(args.test_image, args.config)
        return

    run_live_collector(
        config_path=args.config,
        csv_path=args.csv,
        captures_dir=DEFAULT_CAPTURES_DIR,
        interval=args.intervalo,
        minha_aposta_alvo=args.alvo,
        minha_aposta_valor=args.valor,
        save_table_image=not args.sem_foto_mesa,
    )


if __name__ == "__main__":
    main()
