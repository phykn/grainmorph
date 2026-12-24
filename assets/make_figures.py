"""Draws the figures of the README: python assets/make_figures.py"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse
from matplotlib.patheffects import withStroke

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
CMAP = plt.get_cmap("viridis")
INK = "#24292f"
GRAIN = "#d9c7a3"
# Boxes (x0, y0, x1, y1) set by hand around particles that nothing in front hides and
# whose edge GrabCut can follow.
PHOTOS = {
    "ncm_spheres.jpg": (
        (496, 75, 653, 232),
        (770, 141, 955, 326),
        (1021, 35, 1248, 261),
        (440, 341, 654, 557),
        (800, 395, 990, 581),
        (373, 546, 587, 762),
        (1066, 262, 1195, 389),
        (637, 630, 874, 838),
    ),
    "ncm811_wrinkled.jpg": (
        (120, 310, 445, 628),
        (950, 85, 1198, 330),
        (598, 508, 824, 727),
        (413, 550, 605, 756),
        (670, 350, 845, 505),
        (645, 135, 845, 352),
        (445, 403, 606, 555),
        (185, 30, 386, 228),
    ),
}


def color_of(roundness):
    return CMAP(np.clip((roundness - 0.2) / 0.8, 0, 1))


def draw_mask(ax, mask, color):
    image = np.zeros((*mask.shape, 4))
    image[mask > 0] = matplotlib.colors.to_rgba(color)
    ax.imshow(image, interpolation="antialiased")
    ax.axis("off")


def save(fig, name):
    fig.savefig(HERE / name, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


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
    mask = gm.utils.create_particle_mask(
        (384, 384), (192, 192), 130, 0.75, 0.5, seed=11
    ).astype(np.uint8)
    results = gm.analyze_mask(mask)
    inscribed = results["sphericity"]["inscribed"]
    enclosing = results["sphericity"]["enclosing"]
    ellipse = results["aspect_ratio"]["ellipse"]

    def add_circle(ax, circle, color):
        ax.add_patch(
            Circle((circle["x"], circle["y"]), circle["r"], fill=False, ec=color, lw=2)
        )

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9))
    names = ("roundness", "sphericity", "circularity", "aspect_ratio")
    for ax, name in zip(axes, names, strict=True):
        draw_mask(ax, mask, GRAIN)
        title = name.replace("_", " ").capitalize()
        ax.set_title(f"{title} {results[name]['val']:.2f}", fontsize=14, color=INK)

    for center, r in find_corner_circles(mask):
        axes[0].add_patch(Circle(center, r, fill=False, ec="#d1242f", lw=1.6))
    add_circle(axes[0], inscribed, "#0969da")
    add_circle(axes[1], inscribed, "#0969da")
    add_circle(axes[1], enclosing, "#d1242f")
    outline = trace_boundary(mask)
    axes[2].plot(*np.vstack([outline, outline[:1]]).T, color="#0969da", lw=2)
    axes[3].add_patch(
        Ellipse(
            (ellipse["x"], ellipse["y"]),
            ellipse["major"],
            ellipse["minor"],
            angle=ellipse["angle"],
            fill=False,
            ec="#0969da",
            lw=2,
        )
    )
    x, y, r = enclosing["x"], enclosing["y"], enclosing["r"] + 6
    for ax in axes:
        ax.set_xlim(x - r, x + r)
        ax.set_ylim(y + r, y - r)
    save(fig, "metrics.png")


def cut_out(image, box):
    """The mask of the particle in the box, by GrabCut started from an ellipse."""
    x0, y0, x1, y1 = box
    center = ((x0 + x1) // 2, (y0 + y1) // 2)
    width, height = x1 - x0, y1 - y0
    guess = np.full(image.shape[:2], cv2.GC_BGD, np.uint8)
    for scale, value in ((1.1, cv2.GC_PR_FGD), (0.8, cv2.GC_FGD)):
        axes = (int(width * scale / 2), int(height * scale / 2))
        cv2.ellipse(guess, center, axes, 0, 0, 360, value, -1)

    rows = slice(max(y0 - 25, 0), y1 + 25)
    cols = slice(max(x0 - 25, 0), x1 + 25)
    part = guess[rows, cols].copy()
    # Seeded, since GrabCut starts from random clusters.
    cv2.setRNGSeed(0)
    models = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(image[rows, cols].copy(), part, None, *models, 5, cv2.GC_INIT_WITH_MASK)
    mask = np.zeros(image.shape[:2], np.float32)
    mask[rows, cols] = (part == cv2.GC_FGD) | (part == cv2.GC_PR_FGD)
    # The noise of the photo makes the cut jagged by a few pixels.
    return (cv2.GaussianBlur(mask, (0, 0), 5) > 0.5).astype(np.uint8)


def draw_photos():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, (name, boxes) in zip(axes, PHOTOS.items(), strict=True):
        # The bar with the microscope settings starts at row 960.
        photo = cv2.imread(str(HERE / "photos" / name))[:958]
        smooth = cv2.GaussianBlur(photo, (0, 0), 3)
        ax.imshow(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
        for box in boxes:
            mask = cut_out(smooth, box)
            results = gm.analyze_mask(mask)
            roundness = results["roundness"]["val"]
            color = plt.get_cmap("plasma")(0.35 + 0.6 * roundness)
            outline = trace_boundary(mask)
            ax.fill(*outline.T, color=color, alpha=0.18, lw=0)
            ax.plot(*np.vstack([outline, outline[:1]]).T, color=color, lw=2.5)
            ellipse = results["aspect_ratio"]["ellipse"]
            ax.text(
                ellipse["x"],
                ellipse["y"],
                f"{roundness:.2f}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color="white",
                path_effects=[withStroke(linewidth=3, foreground="black")],
            )
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02)
    fig.savefig(
        HERE / "battery.jpg",
        dpi=130,
        bbox_inches="tight",
        pad_inches=0,
        pil_kwargs={"quality": 88},
    )
    plt.close(fig)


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
    _, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
    colored = np.ones((*image.shape, 3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.7))
    for i in range(1, len(stats)):
        if stats[i, cv2.CC_STAT_AREA] < 500:
            continue
        roundness = gm.analyze_mask(labels == i)["roundness"]["val"]
        color = color_of(roundness)
        colored[labels == i] = color[:3]
        axes[1].text(
            *centers[i],
            f"{roundness:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="black" if np.dot(color[:3], (0.3, 0.6, 0.1)) > 0.5 else "white",
        )
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[1].imshow(colored)
    for ax, title in zip(axes, ("Image", "Wadell roundness"), strict=True):
        ax.set_title(title, fontsize=13, color=INK)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "batch.png")


if __name__ == "__main__":
    draw_photos()
    draw_metrics()
    draw_grains()
