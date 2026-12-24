import cv2
import numpy as np
import pytest

from grainmorph.mask import (
    COVERED,
    _draw_runs,
    _find_runs,
    _resize_runs,
    prepare_mask,
)


def test_prepare_mask_keeps_largest_four_connected_component():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:10, 2:10] = 1
    mask[10:14, 10:14] = 1

    prepared, scale, offset_x, offset_y = prepare_mask(mask, 384)

    np.testing.assert_array_equal(prepared, np.ones((8, 8), dtype=np.uint8))
    assert (scale, offset_x, offset_y) == (1.0, 2.0, 2.0)


def test_prepare_mask_fills_holes_closed_by_four_connectivity():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[1:8, 1:8] = 1
    mask[3:6, 3:6] = 0
    mask[1, 1] = 0
    mask[2, 2] = 0

    prepared, *_ = prepare_mask(mask, 384)

    expected = np.ones((7, 7), dtype=np.uint8)
    expected[0, 0] = 0
    np.testing.assert_array_equal(prepared, expected)


def test_prepare_mask_keeps_notches_open_to_the_border():
    mask = np.ones((7, 7), dtype=np.uint8)
    mask[0:4, 3] = 0

    prepared, *_ = prepare_mask(mask, 384)

    np.testing.assert_array_equal(prepared, mask)


def test_prepare_mask_downscales_to_target_dim():
    mask = np.zeros((500, 400), dtype=np.uint8)
    mask[50:450, 100:300] = 1

    prepared, scale, offset_x, offset_y = prepare_mask(mask, 100)

    np.testing.assert_array_equal(prepared, np.ones((100, 50), dtype=np.uint8))
    assert (scale, offset_x, offset_y) == (4.0, 101.5, 51.5)


def test_prepare_mask_keeps_size_when_downscaling_would_split_it():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[50, :] = 1
    mask[:, 30] = 1

    prepared, scale, offset_x, offset_y = prepare_mask(mask, 8)

    np.testing.assert_array_equal(prepared, mask)
    assert (scale, offset_x, offset_y) == (1.0, 0.0, 0.0)


@pytest.mark.parametrize("density", [0.55, 0.65, 0.9])
def test_prepare_mask_matches_opencv_on_noise(density):
    rng = np.random.default_rng(0)
    for i in range(20):
        mask = (rng.random((60, 80)) < density).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h = stats[largest, :4]
        particle = labels[y : y + h, x : x + w] == largest
        flooded = np.pad(particle, 1).astype(np.uint8)
        cv2.floodFill(flooded, None, (0, 0), 2, flags=4)

        prepared, scale, offset_x, offset_y = prepare_mask(mask, 384)

        np.testing.assert_array_equal(
            prepared, flooded[1:-1, 1:-1] != 2, err_msg=str(i)
        )
        assert (scale, offset_x, offset_y) == (1.0, x, y)


@pytest.mark.parametrize("small_size", [(150, 90), (143, 88), (60, 47), (9, 5), (2, 2)])
def test_resize_matches_area_averaging(small_size):
    rng = np.random.default_rng(0)
    for sigma in (0.8, 4, 20):
        noise = cv2.GaussianBlur(rng.standard_normal((180, 300)), (0, 0), sigma)
        mask = (noise > 0).astype(np.uint8)

        runs = _resize_runs(_find_runs(mask), (300, 180), small_size)

        small = cv2.resize(
            mask.astype(np.float32), small_size, interpolation=cv2.INTER_AREA
        )
        np.testing.assert_array_equal(
            _draw_runs(runs, *small_size), small >= COVERED, err_msg=str(sigma)
        )


@pytest.mark.parametrize(
    "width, small_width, start, stop",
    [(10000, 9, 5555, 6111), (10000, 19, 3157, 3421), (51000, 7, 23521, 27163)],
)
def test_resize_rounds_like_opencv_at_the_threshold(width, small_width, start, stop):
    # Rounding to float32 takes one pixel of each to the other side.
    mask = np.zeros((2, width), dtype=np.uint8)
    mask[:, start:stop] = 1

    runs = _resize_runs(_find_runs(mask), (width, 2), (small_width, 2))

    small = cv2.resize(
        mask.astype(np.float32), (small_width, 2), interpolation=cv2.INTER_AREA
    )
    np.testing.assert_array_equal(_draw_runs(runs, small_width, 2), small >= COVERED)
