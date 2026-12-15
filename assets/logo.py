import os
import argparse
import matplotlib
import matplotlib.pyplot as plt
from fontTools.ttLib import TTFont
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from matplotlib.font_manager import FontProperties

W = 660.0
H = 213.0
LIGHT = {"ink": "#111111", "detail": "#FFFFFF", "dim": "#8A8A8A"}
DARK = {"ink": "#F2F2F2", "detail": "#0D1117", "dim": "#6E7681"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", default=os.path.expanduser("~/Library/Fonts/PPEditorialSans-Ultrabold.otf"))
    parser.add_argument("--font-light", default=os.path.expanduser("~/Library/Fonts/PPEditorialSans-Ultralight.otf"))
    parser.add_argument("--text", default="UNITY")
    parser.add_argument("--suffix", default="HPC")
    parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--png", action="store_true")
    args = parser.parse_args()
    for name, palette in (("logo", LIGHT), ("logo-dark", DARK)):
        fig, ax = canvas()
        drawing(ax, args.text, args.suffix, args.font, args.font_light, palette)
        fig.savefig(os.path.join(args.out, name + ".svg"), transparent=True, metadata={"Date": None})
        if args.png:
            fig.savefig(os.path.join(args.out, name + ".png"), dpi=300, facecolor=palette["detail"])
        plt.close(fig)


# The drawing

def drawing(
    ax,
    text: str,
    suffix: str,
    font_file: str,
    light_file: str,
    palette: dict
) -> None:
    # A "u" built from rack units, as tall as the text from its top to its bottom,
    # then the name in bold and the suffix in thin.
    x0 = 14.0
    gap = 26.0
    x_end = W - 14.0
    mark_ratio = 0.8
    tracking = 0.02
    font = FontProperties(fname=font_file)
    light = FontProperties(fname=light_file)
    x_suffix = advance(font_file, text) + tracking
    first = TextPath((0, 0), text, size=1.0, prop=font).get_extents()
    last = TextPath((x_suffix, 0), suffix, size=1.0, prop=light).get_extents()
    h_unit = max(first.y1, last.y1)
    y_unit = min(first.y0, last.y0)
    size = (x_end - x0 - gap) / (mark_ratio * (h_unit - y_unit) + last.x1 - first.x0)
    base = H / 2 - (h_unit + y_unit) / 2 * size
    h = (h_unit - y_unit) * size
    w = mark_ratio * h
    rack_u(ax, x0, base + y_unit * size, w, h, palette)
    # Crop the canvas to the drawing, with the same margin as at the sides.
    bottom = base + y_unit * size
    ax.set_ylim(bottom - x0, bottom + h + x0)
    ax.figure.set_size_inches(W / 100, (h + 2 * x0) / 100)
    shift = Affine2D().scale(size).translate(x0 + w + gap - first.x0 * size, base)
    for t, x, prop in ((text, 0.0, font), (suffix, x_suffix, light)):
        path = TextPath((x, 0), t, size=1.0, prop=prop).transformed(shift)
        ax.add_patch(PathPatch(path, facecolor=palette["ink"], edgecolor="none"))


def advance(
    font_file: str,
    text: str
) -> float:
    # Width of the text in em, from the font's advance widths (no kerning).
    f = TTFont(font_file, lazy=True)
    cmap = f.getBestCmap()
    return sum(f["hmtx"][cmap[ord(ch)]][0] for ch in text) / f["head"].unitsPerEm


def rack_u(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    palette: dict
) -> None:
    # Two columns of seven units, closed at the bottom by three narrowing units.
    rows = 10
    pitch = h / rows
    uh = 0.84 * pitch
    col_w = 0.36 * w
    for i in range(7):
        uy = y + h - (i + 1) * pitch + (pitch - uh) / 2
        rack_unit(ax, x, uy, col_w, uh, palette)
        rack_unit(ax, x + w - col_w, uy, col_w, uh, palette)
    for i, frac in enumerate((1.0, 0.84, 0.62)):
        uw = frac * w
        uy = y + h - (8 + i) * pitch + (pitch - uh) / 2
        rack_unit(ax, x + (w - uw) / 2, uy, uw, uh, palette)


def rack_unit(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    palette: dict
) -> None:
    # One rack unit: a rounded plate with a power light and a block of vents.
    r = 0.18 * h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%f" % r, facecolor=palette["ink"], edgecolor="none"))
    cy = y + h / 2
    ax.add_patch(Circle((x + 0.9 * h, cy), 0.17 * h, facecolor=palette["detail"], edgecolor="none"))
    vent_w = 0.12 * h
    vent_h = 0.46 * h
    for k in range(3):
        vx = x + w - 0.75 * h - k * 2.0 * vent_w
        ax.add_patch(Rectangle((vx - vent_w, cy - vent_h / 2), vent_w, vent_h, facecolor=palette["dim"], edgecolor="none"))


# Helpers

def canvas() -> tuple:
    matplotlib.use("Agg")
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["svg.hashsalt"] = "unityhpc"
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


if __name__ == "__main__":
    main()
