"""Иконки приложения (PWA) из логотипа сайта: горы Алатау и дымка над городом в палитре «рассвет в горах».

    python scripts/make_icons.py      → web/icons/*.png

Без новых зависимостей: многоугольники растеризуются numpy со сглаживанием (рисуем в 4× и усредняем),
PNG пишется стандартной библиотекой (zlib). Геометрия — та же, что у favicon в web/index.html (поле 32×32).
"""
from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "icons"

BG = (0xFB, 0xF6, 0xEF)      # --sky, кремовый
RIDGE = (0x7B, 0x6A, 0x8E)   # --ridge, лиловый хребет
SNOW = (0xFF, 0xFF, 0xFF)
HAZE = (0xD9, 0xB6, 0x8A)    # --haze

# логотип в поле 32×32 (как favicon)
MOUNTAIN = [(2, 26), (11, 10), (15, 16), (20, 7), (30, 26)]
SNOWCAP = [(17, 12), (20, 7), (23, 12)]
HAZE_RECT = [(0, 20), (32, 20), (32, 32), (0, 32)]


def _inside(poly, xs, ys):
    """Чётно-нечётное правило для сетки точек (векторно по numpy)."""
    inside = np.zeros(xs.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[i - 1]
        cross = (y1 > ys) != (y2 > ys)
        xint = (x2 - x1) * (ys - y1) / ((y2 - y1) or 1e-12) + x1
        inside ^= cross & (xs < xint)
    return inside


def render(size: int, content: float, ss: int = 4) -> np.ndarray:
    """RGB-картинка size×size. content — доля стороны под логотип (остальное — поля с фоном)."""
    n = size * ss
    grid = (np.arange(n) + 0.5) / n                      # координаты 0…1
    gx, gy = np.meshgrid(grid, grid)
    off = (1 - content) / 2
    lx, ly = (gx - off) / content * 32, (gy - off) / content * 32   # → поле логотипа 32×32
    img = np.empty((n, n, 3), dtype=float)
    img[:] = BG
    inlogo = (lx >= 0) & (lx <= 32) & (ly >= 0) & (ly <= 32)

    def paint(poly, color, alpha=1.0):
        m = _inside(poly, lx, ly) & inlogo
        img[m] = img[m] * (1 - alpha) + np.array(color, dtype=float) * alpha

    paint(MOUNTAIN, RIDGE)
    paint(SNOWCAP, SNOW)
    # дымка — горизонт на всю ширину и до нижнего края иконки (не «наклейка» с полями)
    haze = ly >= HAZE_RECT[0][1]
    img[haze] = img[haze] * 0.15 + np.array(HAZE, dtype=float) * 0.85
    return img.reshape(size, ss, size, ss, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def write_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))   # фильтр 0 на каждую строку

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    path.write_bytes(png)


# имя → (размер, доля логотипа). Maskable: Android обрезает иконку кругом/«белкой» — логотип в безопасной зоне 80%.
ICONS = {
    "icon-192.png": (192, 0.86),
    "icon-512.png": (512, 0.86),
    "maskable-512.png": (512, 0.62),
    "apple-touch-icon.png": (180, 0.80),   # iOS сам скругляет углы
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (size, content) in ICONS.items():
        write_png(OUT / name, render(size, content))
        print(name, size, (OUT / name).stat().st_size, "bytes")


if __name__ == "__main__":
    sys.exit(main())
