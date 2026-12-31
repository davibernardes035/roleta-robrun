"""Ferramenta interativa para calibrar as regioes da tela (ROIs) do ROBRUN.

Uso:
    python src/calibrar_tela.py
    python src/calibrar_tela.py --imagem caminho/para/print.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mss
import numpy as np

CONFIG_PATH = Path("config/rois.json")


def capture_screen(monitor_idx: int = 1) -> np.ndarray:
    with mss.mss() as sct:
        monitors = sct.monitors
        if monitor_idx >= len(monitors):
            monitor_idx = 1
        raw = sct.grab(monitors[monitor_idx])
        img = np.array(raw)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def select_normalized_roi(img: np.ndarray, window_title: str) -> dict[str, float]:
    h, w = img.shape[:2]
    scale = min(1.0, 1280 / w, 720 / h)
    preview = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img.copy()

    print(f"\n[{window_title}] Selecione o retangulo com o mouse e pressione ENTER ou ESPACO (C para cancelar).")
    rect = cv2.selectROI(window_title, preview, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_title)

    x, y, rw, rh = rect
    if rw == 0 or rh == 0:
        raise RuntimeError(f"Selecao cancelada para '{window_title}'.")

    return {
        "x": round((x / scale) / w, 4),
        "y": round((y / scale) / h, 4),
        "w": round((rw / scale) / w, 4),
        "h": round((rh / scale) / h, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrar regioes (ROIs) do ROBRUN.")
    parser.add_argument("--imagem", type=str, default="", help="Usar uma imagem salva em vez de capturar a tela.")
    parser.add_argument("--monitor", type=int, default=1, help="Indice do monitor (1 = principal).")
    args = parser.parse_args()

    if args.imagem:
        img = cv2.imread(args.imagem)
        if img is None:
            raise FileNotFoundError(f"Nao foi possivel abrir a imagem: {args.imagem}")
    else:
        input("Deixe o ROBRUN visivel na tela e pressione ENTER para capturar...")
        img = capture_screen(args.monitor)

    config = {}
    if CONFIG_PATH.exists():
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    config["monitor"] = args.monitor
    config["roi_resultado"] = select_normalized_roi(img, "1/3 - Selecione o LOSANGO do resultado")
    config["roi_aposta_total"] = select_normalized_roi(img, "2/3 - Selecione o valor de APOSTA TOTAL")
    config["roi_mesa"] = select_normalized_roi(img, "3/3 - Selecione a MESA DE APOSTAS")

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCalibracao salva em: {CONFIG_PATH.resolve()}")


if __name__ == "__main__":
    main()
