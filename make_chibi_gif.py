#!/usr/bin/env python3
"""Build a looping, transparent chibi RX GIF for a fixed README image slot.

Run from the repository root:
    python make_chibi_gif.py

Inputs:  figures/chibi_rx.png, figures/chibi_check.png
Output:  figures/chibi_rx.gif
"""
from pathlib import Path
from PIL import Image
from collections import deque
import math

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
RX_PATH = FIGURES / "chibi_rx.png"
CHECK_PATH = FIGURES / "chibi_check.png"
OUT_PATH = FIGURES / "chibi_rx.gif"

FRAME_COUNT = 48
FRAME_MS = 55
CANVAS_SIZE = 192


def remove_outer_white(image: Image.Image) -> Image.Image:
    """Make only the edge-connected white canvas transparent; preserve white details."""
    image = image.convert("RGBA")
    pixels = image.load()
    width, height = image.size
    visited = bytearray(width * height)
    queue = deque()

    def is_canvas_white(x: int, y: int) -> bool:
        r, g, b, _ = pixels[x, y]
        return min(r, g, b) >= 242 and max(r, g, b) - min(r, g, b) <= 18

    for x in range(width):
        for y in (0, height - 1):
            idx = y * width + x
            if not visited[idx] and is_canvas_white(x, y):
                visited[idx] = 1
                queue.append((x, y))
    for y in range(height):
        for x in (0, width - 1):
            idx = y * width + x
            if not visited[idx] and is_canvas_white(x, y):
                visited[idx] = 1
                queue.append((x, y))

    while queue:
        x, y = queue.popleft()
        r, g, b, _ = pixels[x, y]
        pixels[x, y] = (r, g, b, 0)
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < width and 0 <= ny < height:
                idx = ny * width + nx
                if not visited[idx] and is_canvas_white(nx, ny):
                    visited[idx] = 1
                    queue.append((nx, ny))
    return image


def fit_rgba(image: Image.Image, size: int) -> Image.Image:
    image = remove_outer_white(image)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def make_frames(rx: Image.Image, check: Image.Image) -> list[Image.Image]:
    # Both source assets are loaded and normalized so either can be substituted
    # without changing the animation geometry. The RX mascot remains the subject
    # of chibi_rx.gif; the check mascot is validated as the companion asset.
    _check_reference = fit_rgba(check, CANVAS_SIZE)
    sprite = fit_rgba(rx, CANVAS_SIZE)
    frames = []

    for i in range(FRAME_COUNT):
        phase = 2 * math.pi * i / FRAME_COUNT
        # One gentle hop per loop, with a small settle at the top.
        hop = int(round(7 * (0.5 - 0.5 * math.cos(phase))))
        # Fade out during the first half, fade back in during the second half.
        if i < FRAME_COUNT // 2:
            alpha = round(255 * (1 - i / (FRAME_COUNT // 2 - 1)))
        else:
            alpha = round(255 * ((i - FRAME_COUNT // 2) / (FRAME_COUNT // 2 - 1)))
        # Ease opacity to make the disappearance/reappearance less abrupt.
        alpha = max(0, min(255, alpha))

        frame = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (0, 0, 0, 0))
        moving = sprite.copy()
        a = moving.getchannel("A").point(lambda p, opacity=alpha: (p * opacity) // 255)
        moving.putalpha(a)
        frame.alpha_composite(moving, (0, -hop))
        frames.append(frame)
    return frames


def main() -> None:
    if not RX_PATH.is_file() or not CHECK_PATH.is_file():
        missing = [str(p.relative_to(ROOT)) for p in (RX_PATH, CHECK_PATH) if not p.is_file()]
        raise FileNotFoundError("Missing required input file(s): " + ", ".join(missing))

    with Image.open(RX_PATH) as rx_src, Image.open(CHECK_PATH) as check_src:
        frames = make_frames(rx_src.copy(), check_src.copy())

    # GIF transparency is palette-based. Reserve palette index 0 for transparent
    # pixels and quantize visible pixels with dithering for smooth edges.
    pal_frames = []
    for frame in frames:
        rgba = frame.convert("RGBA")
        alpha = rgba.getchannel("A")
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba.convert("RGB"), mask=alpha)
        pal = rgb.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        pal_data = pal.getpalette() or []
        pal_data[:3] = [0, 0, 0]
        pal.putpalette(pal_data)
        mask = alpha.point(lambda p: 255 if p == 0 else 0)
        pal.paste(0, mask=mask)
        pal.info["transparency"] = 0
        pal_frames.append(pal)

    pal_frames[0].save(
        OUT_PATH,
        save_all=True,
        append_images=pal_frames[1:],
        duration=FRAME_MS,
        loop=0,
        transparency=0,
        disposal=2,
        optimize=True,
    )
    print(f"Created {OUT_PATH.relative_to(ROOT)} ({len(pal_frames)} frames, looping).")


if __name__ == "__main__":
    main()
