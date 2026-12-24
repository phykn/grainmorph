"""Draws the figures of the README: python assets/make_figures.py"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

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
    draw_metrics()
    draw_grains()
