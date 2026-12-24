import contextlib
import gc
import weakref

import cv2
import numpy as np
import pytest

import grainmorph as gm
from grainmorph.metrics import compute_roundness


@pytest.mark.parametrize(
    "enabled",
    [
        (),
        ("aspect_ratio",),
        ("roundness",),
        ("circularity",),
        ("sphericity",),
        ("aspect_ratio", "roundness", "circularity", "sphericity"),
    ],
)
def test_metric_selection(enabled):
    mask = gm.utils.create_circle_mask((100, 100), (50, 50), 40)
    keys = ("aspect_ratio", "roundness", "circularity", "sphericity")

    results = gm.analyze_mask(mask, **{f"use_{key}": key in enabled for key in keys})

    assert set(results) == set(enabled)
    for key, result in results.items():
        if key == "aspect_ratio":
            assert result["val"] == pytest.approx(1.0, abs=0.01)
        else:
            assert 0.9 < result["val"] <= 1.0


def test_empty_mask_returns_none():
    assert gm.analyze_mask(np.zeros((8, 8), dtype=bool)) is None


@pytest.mark.parametrize("shape", [(0, 8), (8, 0)])
@pytest.mark.parametrize("dtype", [bool, np.uint8, np.float32])
def test_mask_without_pixels_returns_none(shape, dtype):
    assert gm.analyze_mask(np.zeros(shape, dtype=dtype)) is None


@pytest.mark.parametrize(
    ("mask", "error", "match"),
    [
        ([[0, 1]], TypeError, "numpy.ndarray"),
        (np.zeros((4, 4, 4)), ValueError, "mask must be 2D"),
        (np.array([[0, 2], [1, 0]]), ValueError, "binary with values in {0, 1}"),
        (np.array([[0.0, np.nan]]), ValueError, "binary with values in {0, 1}"),
        (np.array([["a", "b"]]), ValueError, "binary with values in {0, 1}"),
    ],
)
def test_rejects_invalid_mask(mask, error, match):
    with pytest.raises(error, match=match):
        gm.analyze_mask(mask)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (np.uint8, 2),
        (np.uint8, 255),
        (np.int8, -1),
        (np.int64, -1),
        (np.int64, 2**40),
        (np.float32, 0.5),
        (np.float32, -1),
        (np.float64, 1 + 1e-15),
        (np.float64, np.inf),
        (np.float64, np.nan),
    ],
)
def test_rejects_one_wrong_value_anywhere(dtype, value):
    for row in (0, 5, 9):
        mask = np.zeros((10, 12), dtype=dtype)
        mask[4:7, 3:8] = 1
        mask[row, 6] = value
        with pytest.raises(ValueError, match="binary with values in {0, 1}"):
            gm.analyze_mask(mask)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"eps": 0.0}, ValueError, "eps must be > 0"),
        ({"eps": np.nan}, ValueError, "eps must be > 0"),
        ({"eps": np.inf}, ValueError, "eps must be > 0"),
        ({"target_dim": 0}, ValueError, "target_dim must be > 0"),
        ({"target_dim": 1.5}, TypeError, "target_dim must be an integer"),
        ({"target_dim": True}, TypeError, "target_dim must be an integer"),
        ({"roundness_params": {"alpha": 0.1}}, ValueError, "unknown roundness_params"),
        ({"roundness_params": {"alpha_ratio": -1}}, ValueError, "finite and >= 0"),
        ({"roundness_params": {"beta_ratio": np.nan}}, ValueError, "finite and >= 0"),
    ],
)
def test_rejects_invalid_options(options, error, match):
    with pytest.raises(error, match=match):
        gm.analyze_mask(np.ones((8, 8), dtype=bool), **options)


@pytest.mark.parametrize("value", [255, 0.5, 1j])
def test_rejected_mask_is_freed_at_once(value):
    mask = np.full((20, 30), value)
    freed = weakref.ref(mask)

    gc.disable()
    try:
        with contextlib.suppress(ValueError):
            gm.analyze_mask(mask)
        del mask
        assert freed() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("dtype", ["?", "u1", "i4", "f2", "f4", "f8", "g", ">f4"])
def test_accepts_binary_dtypes(dtype):
    mask = np.zeros((20, 30), dtype=dtype)
    mask[5:14, 10:19] = 1

    results = gm.analyze_mask(mask, use_roundness=False)

    assert results["sphericity"]["inscribed"] == {"x": 14.0, "y": 9.0, "r": 4.5}


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int32, np.float32])
def test_particle_in_a_large_image(dtype):
    particle = gm.utils.create_star_mask((70, 70), (35, 35), 30, 15)
    image = np.zeros((900, 700), dtype=dtype)
    image[610:680, 128:198] = particle

    actual = gm.analyze_mask(image)

    expected = gm.analyze_mask(particle)
    for key in expected:
        assert actual[key]["val"] == expected[key]["val"]
    circle = expected["sphericity"]["inscribed"]
    assert actual["sphericity"]["inscribed"] == {
        "x": circle["x"] + 128,
        "y": circle["y"] + 610,
        "r": circle["r"],
    }


def test_accepts_bool_masks_with_any_nonzero_byte():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:14, 10:19] = np.arange(1, 82).reshape(9, 9)

    results = gm.analyze_mask(mask.view(bool))

    assert results == gm.analyze_mask(mask > 0)


def test_leaves_the_mask_unchanged():
    mask = gm.utils.create_star_mask((600, 600), (300, 300), 250, 100).astype(np.uint8)
    mask[300, 300] = 0
    original = mask.copy()

    gm.analyze_mask(mask)

    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize(
    ("size", "flatness", "expected"),
    [
        (40, 0.8, [1.50133832, 0.496677004, 0.853944645, 0.645637461]),
        (200, 0.9, [1.35238201, 0.397733654, 0.852000129, 0.71329763]),
        (200, 0.3, [3.85111713, 0.314168176, 0.514441184, 0.259491809]),
        (900, 0.7, [1.6847853, 0.518908937, 0.806020147, 0.58210099]),
    ],
)
def test_values_stay_those_of_version_0_5(size, flatness, expected):
    y, x = np.mgrid[:size, :size] - (size - 1) / 2
    y = y / flatness
    angle = np.arctan2(y, x)
    bumps = 0.12 * np.cos(2 * angle + 1) + 0.09 * np.cos(3 * angle + 2)
    bumps += 0.05 * np.cos(7 * angle) + 0.03 * np.cos(11 * angle + 4)
    mask = np.hypot(x, y) < 0.4 * size * (1 + bumps)

    results = gm.analyze_mask(mask)

    keys = ("aspect_ratio", "roundness", "circularity", "sphericity")
    values = [results[key]["val"] for key in keys]
    np.testing.assert_allclose(values, expected, rtol=1e-6)


def test_roundness_params_reach_the_metric():
    mask = gm.utils.create_star_mask((200, 200), (100, 100), 80, 40).astype(np.uint8)
    params = {"max_dev_thresh": 0.5, "alpha_ratio": 0.025, "beta_ratio": 0.0005}
    rows, cols = np.nonzero(mask)
    cropped = mask[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    results = gm.analyze_mask(mask, roundness_params=params)

    assert results["roundness"] == compute_roundness(cropped, **params)
    assert results["roundness"] != gm.analyze_mask(mask)["roundness"]


def test_roundness_params_may_be_arrays_of_one_element():
    mask = gm.utils.create_star_mask((200, 200), (100, 100), 80, 40)
    params = {"max_dev_thresh": 0.5, "circle_fit_thresh": 0.9, "alpha_ratio": 0.025}

    results = gm.analyze_mask(
        mask, roundness_params={key: np.array([v]) for key, v in params.items()}
    )

    assert results == gm.analyze_mask(mask, roundness_params=params)


def test_params_of_low_precision_give_the_value_of_version_0_5():
    mask = gm.utils.create_star_mask((200, 200), (100, 100), 80, 40)

    results = gm.analyze_mask(mask, roundness_params={"alpha_ratio": np.float16(0.05)})

    assert results["roundness"]["val"] == pytest.approx(0.0560893986, abs=1e-8)


def test_resize_restores_coordinates():
    mask = np.zeros((1000, 1000), dtype=bool)
    mask[100:900, 200:800] = True

    results = gm.analyze_mask(mask, use_roundness=False)

    inscribed = results["sphericity"]["inscribed"]
    assert inscribed["x"] == pytest.approx(500, abs=5)
    assert inscribed["r"] == pytest.approx(300, abs=3)
    enclosing = results["sphericity"]["enclosing"]
    np.testing.assert_allclose([enclosing["x"], enclosing["y"]], [499.5, 499.5], atol=2)
    assert enclosing["r"] == pytest.approx(500, abs=3)
    ellipse = results["aspect_ratio"]["ellipse"]
    np.testing.assert_allclose(np.min(ellipse["bbox"], axis=0), [200, 100], atol=2)
    np.testing.assert_allclose(np.max(ellipse["bbox"], axis=0), [799, 899], atol=2)
    assert ellipse["major"] == pytest.approx(800 * 2 / np.sqrt(3), rel=0.01)


@pytest.mark.parametrize("shape", [(1, 1000), (1000, 1)])
def test_one_pixel_wide_masks_are_not_resized(shape):
    results = gm.analyze_mask(np.ones(shape, dtype=bool), use_roundness=False)

    assert results["aspect_ratio"]["val"] == pytest.approx(1000)
    assert results["circularity"]["val"] < 0.01
    assert results["sphericity"]["enclosing"]["r"] == pytest.approx(499.5, abs=0.01)


def test_downscaled_circle_keeps_its_circularity():
    mask = gm.utils.create_circle_mask((560, 560), (280, 280), 260)

    results = gm.analyze_mask(mask, use_roundness=False, use_aspect_ratio=False)

    assert results["circularity"]["val"] > 0.99


def test_resize_keeps_thin_axis():
    mask = np.zeros((1200, 1200), dtype=bool)
    mask[100:1100, 550:553] = True
    options = {
        "use_roundness": False,
        "use_circularity": False,
        "use_sphericity": False,
    }

    resized = gm.analyze_mask(mask, **options)
    reference = gm.analyze_mask(mask, target_dim=2000, **options)

    np.testing.assert_allclose(
        resized["aspect_ratio"]["val"], reference["aspect_ratio"]["val"]
    )


@pytest.mark.parametrize("target_dim", [32, 384])
def test_results_follow_translation(target_dim):
    mask = gm.utils.create_ellipse_mask((100, 120), (50, 60), 35, 20)
    shifted = np.pad(mask, ((23, 500), (37, 0)))

    reference = gm.analyze_mask(mask, target_dim=target_dim)
    actual = gm.analyze_mask(shifted, target_dim=target_dim)

    for key in reference:
        np.testing.assert_allclose(actual[key]["val"], reference[key]["val"])
    for key in ("inscribed", "enclosing"):
        circle = actual["sphericity"][key]
        original = reference["sphericity"][key]
        np.testing.assert_allclose(
            [circle["x"], circle["y"], circle["r"]],
            [original["x"] + 37, original["y"] + 23, original["r"]],
        )
    ellipse = actual["aspect_ratio"]["ellipse"]
    original = reference["aspect_ratio"]["ellipse"]
    np.testing.assert_allclose(
        [ellipse["x"], ellipse["y"]], [original["x"] + 37, original["y"] + 23]
    )
    for key in ("major", "minor", "angle"):
        np.testing.assert_allclose(ellipse[key], original[key])
    np.testing.assert_allclose(ellipse["bbox"], np.add(original["bbox"], [37, 23]))


@pytest.mark.parametrize("size, seed", [(200, 0), (200, 1), (600, 2), (731, 3)])
def test_metrics_ignore_quarter_turns_and_mirroring(size, seed):
    noise = np.random.default_rng(seed).standard_normal((size, size))
    blob = cv2.GaussianBlur(noise, (0, 0), size / 12)
    mask = blob > 0.4 * blob.std()

    views = [np.rot90(m, k) for m in (mask, mask[:, ::-1]) for k in range(4)]
    results = [gm.analyze_mask(view) for view in views]

    for key in results[0]:
        values = [result[key]["val"] for result in results]
        np.testing.assert_allclose(values, values[0], rtol=1e-4, err_msg=key)


@pytest.mark.parametrize("shape", [(42, 86), (100, 200), (150, 200)])
def test_roundness_of_rectangle_ignores_quarter_turn(shape):
    values = [
        gm.analyze_mask(np.ones(size, dtype=bool))["roundness"]["val"]
        for size in (shape, shape[::-1])
    ]

    assert values[0] == pytest.approx(values[1], rel=1e-4)


@pytest.mark.parametrize("width, height", [(4000, 25), (4000, 60), (500, 20)])
def test_downscaling_keeps_thin_particles_accurate(width, height):
    mask = np.pad(np.ones((height, width), dtype=bool), 5)

    results = gm.analyze_mask(mask, use_roundness=False)

    ellipse = results["aspect_ratio"]["ellipse"]
    assert results["aspect_ratio"]["val"] == pytest.approx(width / height, rel=0.005)
    np.testing.assert_allclose(
        [ellipse["x"], ellipse["y"]], [5 + (width - 1) / 2, 5 + (height - 1) / 2]
    )
    assert results["sphericity"]["val"] == pytest.approx(
        height / np.hypot(width, height), rel=0.01
    )
