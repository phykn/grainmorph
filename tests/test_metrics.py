import cv2
import numpy as np
import pytest

from grainmorph.metrics import (
    _measure_smoothed,
    compute_aspect_ratio,
    compute_circularity,
    compute_roundness,
    compute_sphericity,
    find_inscribed_circle,
)


def _draw_ellipse(angle):
    y, x = np.mgrid[:160, :180] - np.array([80, 90])[:, None, None]
    theta = np.deg2rad(angle)
    u = x * np.cos(theta) + y * np.sin(theta)
    v = y * np.cos(theta) - x * np.sin(theta)
    return ((u / 50) ** 2 + (v / 18) ** 2 <= 1).astype(np.uint8)


def _draw_disk(radius):
    y, x = np.ogrid[:50, :50]
    return ((x - 25) ** 2 + (y - 25) ** 2 <= radius**2).astype(np.uint8)


def _draw_rectangle(width, height, angle, radius=0.0):
    y, x = np.mgrid[:300, :300] - 149.5
    theta = np.deg2rad(angle)
    u = x * np.cos(theta) + y * np.sin(theta)
    v = y * np.cos(theta) - x * np.sin(theta)
    # radius is one value, or one per quadrant of (u, v).
    radius = np.choose((u < 0) + 2 * (v < 0), np.broadcast_to(radius, 4))
    u, v = np.abs(u), np.abs(v)
    du = np.maximum(u - width / 2 + radius, 0)
    dv = np.maximum(v - height / 2 + radius, 0)
    inside = (u <= width / 2) & (v <= height / 2) & (du**2 + dv**2 <= radius**2)
    return inside.astype(np.uint8)


@pytest.mark.parametrize("angle", [0, 30, 75])
def test_aspect_ratio_matches_ellipse_axes(angle):
    result = compute_aspect_ratio(_draw_ellipse(angle))

    ellipse = result["ellipse"]
    assert result["val"] == pytest.approx(50 / 18, rel=0.02)
    assert result["val"] == ellipse["major"] / ellipse["minor"]
    np.testing.assert_allclose(
        [ellipse["major"], ellipse["minor"]], [100, 36], rtol=0.02
    )
    np.testing.assert_allclose([ellipse["x"], ellipse["y"]], [90, 80], atol=0.1)
    assert (ellipse["angle"] - angle + 90) % 180 - 90 == pytest.approx(0, abs=0.5)


@pytest.mark.parametrize("angle", [0, 17, 45])
def test_aspect_ratio_of_rectangle_is_side_ratio(angle):
    assert compute_aspect_ratio(_draw_rectangle(200, 100, angle))["val"] == (
        pytest.approx(2, rel=0.01)
    )


@pytest.mark.parametrize("radius", [79, 110, 116, 125])
def test_aspect_ratio_of_disk_is_not_below_one(radius):
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    result = compute_aspect_ratio((x * x + y * y <= radius**2).astype(np.uint8))

    assert result["val"] >= 1
    assert result["ellipse"]["major"] >= result["ellipse"]["minor"]


def test_aspect_ratio_ignores_one_pixel_notch():
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[5:25, 10:50] = 1
    mask[5, 30] = 0

    assert compute_aspect_ratio(mask)["val"] == pytest.approx(2, rel=0.01)


def test_aspect_ratio_box_spans_the_pixel_edges():
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[5:25, 10:50] = 1

    ellipse = compute_aspect_ratio(mask)["ellipse"]

    np.testing.assert_allclose([ellipse["x"], ellipse["y"]], [29.5, 14.5])
    # A uniform ellipse with the rectangle's second moments has axes 4 * sd.
    np.testing.assert_allclose(
        [ellipse["major"], ellipse["minor"]], [80 / np.sqrt(3), 40 / np.sqrt(3)]
    )
    np.testing.assert_allclose(np.min(ellipse["bbox"], axis=0), [9.5, 4.5], atol=1e-9)
    np.testing.assert_allclose(np.max(ellipse["bbox"], axis=0), [49.5, 24.5], atol=1e-9)


@pytest.mark.parametrize("radius", [50, (20, 40, 60, 80)])
@pytest.mark.parametrize("angle", [0, 30, 60])
def test_roundness_of_rounded_square_is_corner_over_inscribed_radius(radius, angle):
    mask = _draw_rectangle(200, 200, angle, radius=radius)
    rows, cols = np.nonzero(mask)
    mask = mask[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    assert compute_roundness(mask)["val"] == pytest.approx(0.5, abs=0.02)


def test_roundness_separates_round_from_angular():
    star = np.zeros((200, 200), dtype=np.uint8)
    angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    radii = np.where(np.arange(10) % 2, 35, 90)
    points = np.stack([100 + radii * np.cos(angles), 100 + radii * np.sin(angles)], 1)
    cv2.fillPoly(star, [points.astype(np.int32)], 1)

    assert compute_roundness(_draw_disk(20))["val"] > 0.95
    assert compute_roundness(star)["val"] < 0.3
    assert compute_roundness(np.ones((1, 2), dtype=np.uint8)) is None


@pytest.mark.parametrize("angle", [0, 22.5, 45])
def test_circularity_of_square_is_pi_over_four_at_any_angle(angle):
    result = compute_circularity(_draw_rectangle(160, 160, angle))

    assert result["val"] == pytest.approx(np.pi / 4, rel=0.02)


def test_circularity_of_disk_is_one():
    assert compute_circularity(_draw_disk(20))["val"] == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("num", [1, 2, 3, 4, 9, 17, 18, 19, 20, 300])
def test_smoothed_length_matches_a_circular_convolution(num):
    points = np.random.default_rng(num).integers(0, 50, (num, 2), dtype=np.int32)
    lag = np.minimum(np.arange(num), num - np.arange(num))
    kernel = np.exp(-0.5 * lag**2)
    spectrum = np.fft.fft(kernel / kernel.sum())[:, None]
    smoothed = np.fft.ifft(np.fft.fft(points, axis=0) * spectrum, axis=0).real
    steps = np.roll(smoothed, -1, axis=0) - smoothed

    np.testing.assert_allclose(
        _measure_smoothed(points),
        np.linalg.norm(steps, axis=1).sum(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_sphericity_is_inscribed_over_enclosing_radius():
    mask = np.ones((21, 41), dtype=np.uint8)

    result = compute_sphericity(mask, 0.001)

    # The inscribed circle reaches the pixel edges; the enclosing circle passes
    # through the corner pixel centers.
    assert result["inscribed"] == {"x": 20.0, "y": 10.0, "r": 10.5}
    np.testing.assert_allclose(
        [result["enclosing"][key] for key in "xyr"],
        [20, 10, np.hypot(20, 10)],
        rtol=1e-4,
    )
    assert result["val"] == pytest.approx(10.5 / np.hypot(20, 10), rel=1e-4)
    assert compute_sphericity(np.ones((1, 1), dtype=np.uint8), 0.001) is None


def test_tied_inscribed_circles_resolve_by_shape():
    mask = np.zeros((90, 160), dtype=np.uint8)
    cv2.circle(mask, (30, 30), 20, 1, -1)
    cv2.circle(mask, (120, 30), 20, 1, -1)
    mask[25:36, 30:120] = 1
    mask[30:80, 115:126] = 1

    # The leg under the right disk pulls the centroid toward it.
    assert find_inscribed_circle(mask)["x"] == pytest.approx(120, abs=1)
    assert find_inscribed_circle(mask[:, ::-1].copy())["x"] == pytest.approx(39, abs=1)
