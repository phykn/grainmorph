"""Draws the figures of the README: python assets/make_figures.py"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon

import grainmorph as gm
from grainmorph.inscribed import find_inscribed_circle
from grainmorph.mask import trace_boundary
from grainmorph.wadell.corner import (
    _distance,
    _fit_circles,
    _is_clear,
    _select_convex_points,
    compute_corner_radii,
)
from grainmorph.wadell.discretize import discretize_boundary, orient_boundary
from grainmorph.wadell.smoothing import smooth_boundary

HERE = Path(__file__).parent
WIDTH = 2000
MARGIN = 24
GROUND = "#0d1117"
PANEL = "#1c222b"
INK = "#f0f3f6"
MUTED = "#9aa4af"
GOLD = "#ffc53d"
BLUE = "#5eb1ff"
# Without the dark end of plasma, which would sink into the photos, and the yellow one,
# which turns olive in the shade.
ROUNDNESS_COLORS = LinearSegmentedColormap.from_list(
    "roundness", plt.get_cmap("plasma")(np.linspace(0.42, 0.88, 256))
)
ROUNDNESS_RANGE = (0.3, 1.0)

# Particles seen whole or nearly so, picked by hand. A sphere is given by two corners of
# its box, the others by points along their edge, clockwise.
SPHERES = {
    "photo": "ncm_spheres.jpg",
    "view": (244, 58),
    "grains": (
        "497,77 654,233",
        "768,142 954,327",
        "440,342 655,557",
        "374,547 587,762",
        (
            "842,659 859,681 867,697 871,711 873,725 870,738 864,747 840,765 760,810 "
            "713,835 699,840 689,839 680,837 677,814 664,767 634,711 636,703 647,685 "
            "652,681 678,671 699,657 711,646 725,638 751,630 756,631 762,639 767,642 "
            "787,646 814,648 831,652"
        ),
    ),
}
WRINKLED = {
    "photo": "ncm811_wrinkled.jpg",
    "view": (62, 46),
    "grains": (
        (
            "196,318 212,314 224,316 236,320 265,314 309,317 336,312 348,314 390,337 "
            "397,347 400,364 410,379 412,388 412,399 426,426 429,439 426,461 441,481 "
            "443,489 442,494 437,503 424,519 416,543 414,547 402,554 359,570 356,573 "
            "352,587 345,598 316,618 299,625 293,626 285,625 272,618 239,625 229,626 "
            "213,620 198,611 191,603 184,590 185,583 192,569 191,567 179,561 142,536 "
            "123,490 120,476 121,458 132,431 134,411 140,400 152,386 149,374 150,361 "
            "158,348 173,332 188,322"
        ),
        (
            "734,511 750,519 776,538 797,546 802,549 822,580 823,587 820,605 812,622 "
            "801,666 791,679 780,687 765,690 755,695 740,700 730,709 714,717 678,726 "
            "668,725 650,717 646,705 644,684 639,681 623,679 607,655 599,640 595,623 "
            "596,616 601,605 607,583 616,566 619,556 623,551 632,545 642,541 664,539 "
            "688,526 697,515 703,512 720,509"
        ),
        (
            "533,553 555,564 567,568 574,572 584,584 594,599 597,608 595,638 602,655 "
            "600,669 586,694 570,714 553,728 534,741 515,748 508,755 487,754 472,756 "
            "462,754 457,751 454,746 451,727 420,690 419,684 421,677 417,666 414,651 "
            "419,608 425,598 436,587 444,574 452,568 489,553 501,550 514,553"
        ),
        (
            "721,138 746,136 759,137 778,165 796,169 810,175 825,177 835,184 840,194 "
            "842,205 841,220 844,237 840,264 830,305 821,321 812,330 767,353 741,355 "
            "710,343 681,324 670,314 648,276 644,263 643,251 648,239 651,226 657,212 "
            "672,195 708,144 713,141"
        ),
        (
            "480,417 485,413 500,406 535,403 565,414 572,422 579,431 600,443 605,454 "
            "601,504 595,520 594,538 587,540 578,538 572,539 563,543 552,549 539,543 "
            "516,548 496,546 492,543 493,534 491,528 483,518 468,506 461,505 455,507 "
            "452,505 444,478 444,474 451,461 468,436 475,422"
        ),
    ),
}
VIEW_SIZE = (840, 800)
PIXELS_PER_MICRON = 200
CREDIT = "Altynay.Kaiyrgali, CC BY 4.0"


def make_canvas(height):
    # At 72 dpi a point is a pixel, so font sizes and line widths are in pixels too.
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=72, facecolor=GROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    return fig, ax


def save(fig, ax, name):
    height = fig.get_figheight() * 72
    ax.set(xlim=(0, WIDTH), ylim=(height, 0))
    # Without color subsampling, which would smear the thin colored lines.
    fig.savefig(HERE / name, dpi=72, pil_kwargs={"quality": 90, "subsampling": 0})
    plt.close(fig)


def round_corners(ax, image, left, top, width, height, radius):
    frame = FancyBboxPatch(
        (left + radius, top + radius),
        width - 2 * radius,
        height - 2 * radius,
        boxstyle=f"round,pad={radius}",
        fill=False,
        ec="none",
    )
    ax.add_patch(frame)
    image.set_clip_path(frame)
    return frame


class Panel:
    """A photo, or a part of it, in a box with round corners on the canvas."""

    def __init__(self, ax, image, view, left, top, width):
        x, y, w, h = view
        self.ax = ax
        self.scale = width / w
        # Whole coordinates are the centers of the pixels.
        self.offset = np.array([left, top]) - (np.array([x, y]) - 0.5) * self.scale
        self.left, self.top = left, top
        self.width, self.height = width, h * self.scale
        shown = ax.imshow(
            image[y : y + h, x : x + w],
            extent=(left, left + width, top + self.height, top),
            interpolation="lanczos",
            aspect="auto",
        )
        self.frame = round_corners(ax, shown, left, top, width, self.height, 16)

    def place(self, points):
        return np.asarray(points) * self.scale + self.offset

    def add(self, patch):
        self.ax.add_patch(patch)
        patch.set_clip_path(self.frame)

    def outline(self, points, **style):
        self.add(Polygon(self.place(points), joinstyle="round", **style))

    def circle(self, center, radius, **style):
        self.add(Circle(self.place(center), radius * self.scale, **style))


def color_of(roundness):
    low, high = ROUNDNESS_RANGE
    return np.array(ROUNDNESS_COLORS((roundness - low) / (high - low))[:3])


def tint(photo, grains):
    """The photo in color, with the grains lit in the color of their roundness."""
    gray = cv2.GaussianBlur(photo, (0, 0), 0.8)[..., None] / 255
    image = np.repeat(0.42 * gray, 3, axis=2)
    lit = np.tanh(2 * gray**1.3)
    for outline, results in grains:
        color = color_of(results["roundness"]["val"])
        inside = draw_mask(photo.shape, outline) > 0
        image[inside] = (lit * color + 0.3 * lit**4)[inside]
    return np.minimum(image, 1)


def draw_scale(ax, left, right, y):
    low, high = ROUNDNESS_RANGE
    style = {"color": MUTED, "fontsize": 28}
    title = ax.text(
        left, y, "Wadell roundness", color=INK, fontsize=30, fontweight="bold"
    )
    left += title.get_window_extent().width + 60
    start = ax.text(left, y, f"angular  {low}", **style)
    end = ax.text(right, y, f"{high}  round", ha="right", **style)
    left += start.get_window_extent().width + 18
    right -= end.get_window_extent().width + 18
    bar = ax.imshow(
        np.linspace(0, 1, 256)[None],
        cmap=ROUNDNESS_COLORS,
        extent=(left, right, y - 2, y - 18),
        aspect="auto",
    )
    round_corners(ax, bar, left, y - 18, right - left, 16, 8)


def draw_mask(shape, outline):
    mask = np.zeros(shape, np.uint8)
    # Points in sixteenths of a pixel.
    points = np.round(outline * 16).astype(np.int32)
    cv2.fillPoly(mask, [points], 1, shift=4)
    return mask


def blur_around(values, sigma):
    """Gaussian blur along the first axis, which runs around a circle."""
    pad = int(4 * sigma)
    wrapped = np.pad(values, ((pad, pad), (0, 0)), mode="wrap")
    return cv2.GaussianBlur(wrapped, (1, 2 * pad + 1), 0, sigmaY=sigma)[pad:-pad]


def trace_outline(photo, points):
    """The edge of a particle picked by hand, as points in turn around it.

    Within 6 pixels of the picked outline, the edge is the closed line across which the
    photo darkens most, found by dynamic programming. Where a brighter particle touches
    this one there is no such line, and the edge stays at the picked outline.
    """
    points = np.array([point.split(",") for point in points.split()], float)
    if len(points) == 2:
        turn = np.arange(0, 2 * np.pi, 0.05)
        circle = np.column_stack([np.cos(turn), np.sin(turn)])
        points = points.mean(axis=0) + circle * (points[1] - points[0]) / 2

    # A point per pixel along the picked outline.
    closed = np.vstack([points, points[:1]])
    length = np.append(0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T)))
    along = np.arange(length[-1])
    line = np.column_stack([np.interp(along, length, axis) for axis in closed.T])
    line = blur_around(line, 2.5)
    dx, dy = (np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)).T
    outward = np.column_stack([dy, -dx]) / np.hypot(dx, dy)[:, None]

    offset = np.arange(-9, 9.5, 0.5)
    x, y = np.moveaxis(line[:, None] + offset[:, None] * outward[:, None], 2, 0)
    smooth = cv2.GaussianBlur(photo, (0, 0), 1.2).astype(np.float32)
    strip = cv2.remap(
        smooth, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR
    )
    strip = blur_around(strip, 4)
    # The mean of the 3 pixels inside of a point against that of the 3 outside, relative
    # to their brightness, so that edges in the shade count too.
    inside = cv2.blur(strip, (6, 1), anchor=(5, 0))
    outside = cv2.blur(strip, (6, 1), anchor=(0, 0))
    drop = (inside - outside) / (inside + outside + 40)
    gain = np.clip(drop / np.median(drop.max(axis=1)), 0, 1) - 0.5 * (offset / 6) ** 2
    # Keeps the line away from the ends of the strip too, where np.roll would wrap.
    gain[:, np.abs(offset) > 6] = -1000

    # Two laps, of which the middle one closes.
    steps = np.arange(-3, 4)
    total, taken = gain[0], []
    for row in np.concatenate([gain[1:], gain]):
        options = np.stack([np.roll(total, s) - 0.05 * s * s for s in steps])
        taken.append(options.argmax(axis=0))
        total = options.max(axis=0) + row
    path = [total.argmax()]
    for step in reversed(taken):
        path.append(path[-1] - steps[step[path[-1]]])
    half = len(line) // 2
    lap = np.roll(path[::-1][half : half + len(line)], half)
    return line + blur_around(offset[lap][:, None], 2) * outward


def measure_particles(group):
    # The bar with the microscope settings starts at row 960.
    path = HERE / "photos" / group["photo"]
    photo = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[:958]
    outlines = [trace_outline(photo, points) for points in group["grains"]]
    return photo, [(o, gm.analyze_mask(draw_mask(photo.shape, o))) for o in outlines]


def draw_photos():
    width = (WIDTH - 3 * MARGIN) / 2
    height = width * VIEW_SIZE[1] / VIEW_SIZE[0]
    fig, ax = make_canvas(round(MARGIN + height + 92))
    for k, group in enumerate((SPHERES, WRINKLED)):
        photo, grains = measure_particles(group)
        view = (*group["view"], *VIEW_SIZE)
        left = MARGIN + k * (width + MARGIN)
        panel = Panel(ax, tint(photo, grains), view, left, MARGIN, width)
        for outline, results in grains:
            roundness = results["roundness"]["val"]
            panel.outline(outline, fill=False, ec=color_of(roundness), lw=5)
            ellipse = results["aspect_ratio"]["ellipse"]
            ax.text(
                *panel.place((ellipse["x"], ellipse["y"])),
                f"{roundness:.2f}",
                ha="center",
                va="center",
                fontsize=40,
                fontweight="bold",
                color="white",
                bbox={
                    "boxstyle": "round,pad=0.28,rounding_size=0.5",
                    "fc": GROUND,
                    "ec": "none",
                    "alpha": 0.72,
                },
            )

        right, bottom = left + width - 32, MARGIN + height - 32
        length = 0.5 * PIXELS_PER_MICRON * panel.scale
        ax.plot([right - length, right], [bottom, bottom], color=INK, lw=6)
        middle = right - length / 2
        ax.text(middle, bottom - 16, "0.5 µm", color=INK, fontsize=28, ha="center")

    y = MARGIN + height + 58
    draw_scale(ax, MARGIN, MARGIN + width, y)
    credit = {"ha": "right", "color": MUTED, "fontsize": 24}
    ax.text(WIDTH - MARGIN, y, f"Photos: {CREDIT}", **credit)
    save(fig, ax, "battery.jpg")


def find_corner_circles(mask):
    """The search of compute_corner_radii, which keeps only the radii."""
    boundary = trace_boundary(mask)
    inscribed = find_inscribed_circle(mask, boundary=boundary)
    middle = np.array([inscribed["x"], inscribed["y"]])
    keypoints = discretize_boundary(
        orient_boundary(smooth_boundary(boundary, 0.05, 0.001)), 0.3
    )
    expected = compute_corner_radii(keypoints, inscribed["r"], middle, 0.995)

    convex = _select_convex_points(keypoints).astype(np.float32).astype(np.float64)
    keypoints = keypoints.astype(np.float32).astype(np.float64)
    circles, start = [], 0
    while start + 3 <= len(convex):
        radius, center = _fit_circles(convex[start:])
        used = 1
        for size in range(len(convex) - start, 2, -1):
            r, c = radius[size - 3], center[size - 3]
            points = convex[start : start + size]
            if (
                1e-06 < r < inscribed["r"]
                and _distance(c, middle)
                < np.mean([_distance(p, middle) for p in points])
                and _is_clear(keypoints, c, r, 0.995)
            ):
                circles.append((c, r))
                used = size
                break
        start += used
    assert np.allclose([r for _, r in circles], expected)
    return circles


def draw_metrics():
    photo, grains = measure_particles(SPHERES)
    outline, results = grains[-1]
    mask = draw_mask(photo.shape, outline)
    photo = cv2.GaussianBlur(photo, (0, 0), 1) * np.where(mask > 0, 0.72, 0.3) / 255
    photo = np.repeat(photo[..., None], 3, axis=2)

    inscribed = results["sphericity"]["inscribed"]
    enclosing = results["sphericity"]["enclosing"]
    ellipse = results["aspect_ratio"]["ellipse"]
    half = round(enclosing["r"] * 1.12)
    view = (round(enclosing["x"]) - half, round(enclosing["y"]) - half)
    view = (*view, 2 * half, 2 * half)
    width = (WIDTH - 5 * MARGIN) / 4
    fig, ax = make_canvas(round(MARGIN + width + 180))
    panels = [
        Panel(ax, photo, view, MARGIN + k * (width + MARGIN), MARGIN, width)
        for k in range(4)
    ]
    for panel in panels:
        panel.outline(outline, fill=False, ec=INK, lw=2, alpha=0.6)
    gold = {"fill": False, "ec": GOLD, "lw": 4}
    blue = {"fill": False, "ec": BLUE, "lw": 5}

    def add_circle(panel, circle, style):
        panel.circle((circle["x"], circle["y"]), circle["r"], **style)

    add_circle(panels[0], inscribed, blue)
    for center, r in find_corner_circles(mask):
        panels[0].circle(center, r, **gold)

    add_circle(panels[1], enclosing, blue)
    add_circle(panels[1], inscribed, gold | {"lw": 5})

    panels[2].outline(
        outline, fc=(*matplotlib.colors.to_rgb(GOLD), 0.25), ec=GOLD, lw=5
    )
    r = np.sqrt(np.count_nonzero(mask) / np.pi / results["circularity"]["val"])
    panels[2].circle((ellipse["x"], ellipse["y"]), r, **blue)

    middle = np.array([ellipse["x"], ellipse["y"]])
    angle = np.radians(ellipse["angle"])
    panels[3].add(
        Ellipse(
            panels[3].place(middle),
            ellipse["major"] * panels[3].scale,
            ellipse["minor"] * panels[3].scale,
            angle=ellipse["angle"],
            fill=False,
            ec=INK,
            lw=3,
        )
    )
    for length, turn, color in (
        (ellipse["minor"], np.pi / 2, BLUE),
        (ellipse["major"], 0, GOLD),
    ):
        arm = length / 2 * np.array([np.cos(angle + turn), np.sin(angle + turn)])
        ax.plot(*panels[3].place([middle - arm, middle + arm]).T, color=color, lw=6)

    ring = {"marker": "o", "ms": 16, "mfc": "none", "mew": 4}
    disk = {"marker": "o", "ms": 20, "mew": 0}
    line = {"marker": "_", "ms": 20, "mew": 5}
    keys = {
        "roundness": (("mean corner radius", ring), ("inscribed radius", ring)),
        "sphericity": (("inscribed radius", ring), ("enclosing radius", ring)),
        "circularity": (("area", disk), ("circle of equal perimeter", ring)),
        "aspect_ratio": (("major axis", line), ("minor axis", line)),
    }
    for panel, (name, (over, under)) in zip(panels, keys.items(), strict=True):
        left, y = panel.left, panel.top + panel.height
        title = f"{name.replace('_', ' ').capitalize()}  {results[name]['val']:.2f}"
        ax.text(left, y + 54, title, color=INK, fontsize=36, fontweight="bold")
        for (text, marker), color, row in ((over, GOLD, 100), (under, BLUE, 144)):
            ax.plot(left + 10, y + row - 10, mec=color, color=color, **marker)
            sign = "  ÷" if color == GOLD else ""
            ax.text(left + 36, y + row, text + sign, color=MUTED, fontsize=30)
    credit = {"ha": "right", "color": MUTED, "fontsize": 24}
    ax.text(WIDTH - MARGIN - 14, MARGIN + width - 14, f"Photo: {CREDIT}", **credit)
    save(fig, ax, "metrics.jpg")


def make_grains_image():
    """A synthetic grayscale picture of separate bright grains on a dark ground."""
    rng = np.random.default_rng(4)
    image = np.full((720, 1440), 45.0)
    for row in range(4):
        for col in range(8):
            center = (90 + 180 * row, 90 + 180 * col) + rng.uniform(-8, 8, 2)
            grain = gm.utils.create_particle_mask(
                image.shape,
                center,
                rng.uniform(38, 58),
                rng.uniform(0.6, 1),
                rng.uniform(0.5, 0.95),
                seed=int(rng.integers(1000)),
            )
            image[grain] = rng.uniform(150, 215)
    image = cv2.GaussianBlur(image, (0, 0), 1) + rng.normal(0, 7, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def draw_grains():
    image = make_grains_image()
    cv2.imwrite(str(HERE / "grains.png"), image)

    _, binary = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, labels = cv2.connectedComponents(binary)
    image = np.repeat(image[..., None], 3, axis=2) / 255
    colored = np.full_like(image, matplotlib.colors.to_rgb(PANEL))
    texts = []
    for i in range(1, count):
        mask = labels == i
        if mask.sum() < 500:
            continue
        results = gm.analyze_mask(mask)
        roundness = results["roundness"]["val"]
        # Blurred and steepened again, the edge loses the steps of the pixels.
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)[..., None]
        soft = np.clip(3 * soft - 1, 0, 1)
        colored += soft * (color_of(roundness) - colored)
        ellipse = results["aspect_ratio"]["ellipse"]
        texts.append((ellipse["x"], ellipse["y"], f"{roundness:.2f}"))

    view = (0, 0, 720, 540)
    width = (WIDTH - 3 * MARGIN) / 2
    height = width * view[3] / view[2]
    fig, ax = make_canvas(round(MARGIN + height + 92))
    Panel(ax, image, view, MARGIN, MARGIN, width)
    panel = Panel(ax, colored, view, 2 * MARGIN + width, MARGIN, width)
    shown = [(x, y, text) for x, y, text in texts if x < view[2] and y < view[3]]
    for x, y, text in shown:
        ax.text(
            *panel.place((x, y)),
            text,
            ha="center",
            va="center",
            color=GROUND,
            fontsize=40,
            fontweight="bold",
        )
    y = MARGIN + height + 58
    part = f"Part of the image: {len(shown)} of {len(texts)} grains"
    ax.text(MARGIN, y, part, color=INK, fontsize=30, fontweight="bold")
    draw_scale(ax, panel.left, panel.left + width, y)
    save(fig, ax, "batch.jpg")


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    draw_photos()
    draw_metrics()
    draw_grains()
