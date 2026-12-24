<h1 align="center">GrainMorph</h1>

<p align="center">Shape metrics for a single 2D binary particle mask.</p>

<p align="center">
  <a href="https://pypi.org/project/grainmorph/"><img src="https://img.shields.io/pypi/v/grainmorph" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
</p>

- **Wadell roundness**: mean corner radius divided by the inscribed circle radius [1, 2]
- **Circularity**: `4 * pi * area / perimeter^2`, with the perimeter measured on the outline after the pixel staircase is smoothed out
- **Sphericity**: inscribed circle radius divided by enclosing circle radius
- **Aspect ratio**: major axis divided by minor axis of the ellipse with the particle's area and second moments
- Synthetic test masks and a plot of the fitted circles and ellipse

## Install

```bash
pip install grainmorph
```

The measuring code is compiled with [numba](https://numba.pydata.org). The first
call after installing takes a few seconds to compile it, and the first call of every
later process about half a second to load it. The compiled code is stored next to the
package or, if that folder is read-only, in the user's cache folder. Where neither can
be written, every process compiles again unless `NUMBA_CACHE_DIR` names a folder that
can.

Numba no longer has wheels for Intel Macs. There, `pip install "grainmorph<=0.5.0"`
installs the last version without numba, which measures the same but more slowly.

## Analyze a mask

```python
import grainmorph as gm

mask = gm.utils.create_circle_mask((256, 256), (128, 128), 60)
results = gm.analyze_mask(mask)

print(results["roundness"]["val"])
print(results["circularity"]["val"])
print(results["sphericity"]["val"])
print(results["aspect_ratio"]["val"])
```

`mask` is a 2D `numpy.ndarray` of `bool` or numeric `{0, 1}` values; large ones are
read fastest as `bool` or `uint8`. The largest 4-connected component is measured with
its holes filled, and an empty mask returns `None`.

```python
{
  "roundness": {"val": float} | None,
  "circularity": {"val": float} | None,
  "sphericity": {
    "val": float,
    "inscribed": {"x": float, "y": float, "r": float},
    "enclosing": {"x": float, "y": float, "r": float},
  } | None,
  "aspect_ratio": {
    "val": float,
    "ellipse": {
      "major": float, "minor": float,
      "x": float, "y": float, "angle": float, "bbox": list[list[float]],
    },
  } | None,
}
```

Roundness, circularity, and sphericity are clipped to `0..1`, and aspect ratio is
`>= 1`. A metric is `None` when the geometry cannot be measured, as
roundness often is for very thin, pointed particles. Coordinates are
in pixels of the input mask. The ellipse `angle` is the direction of the major
axis in degrees from the x axis, with y pointing down.

Accuracy depends on size, counted here as the particle's longest extent in
pixels. On synthetic shapes with known answers, averaged over rotations and
sub-pixel placements:

- Aspect ratio comes within about 1% from 50 pixels across.
- Sphericity comes within about 2% from 50 pixels across and 1% from 100.
- Circularity comes within about 4% from 80 pixels across and 2% from 160.
  Smooth shapes read about 1% low; small or sharp-cornered ones read high.
- Roundness error follows the corner radius in pixels, measured after any
  downscaling to `target_dim`. Right-angle corners of 60 pixels or more come
  within about 0.03, of 30 pixels within about 0.05, and under 15 pixels read
  up to 0.17 high. Shorter arcs read higher: an octagon with corners of 0.4
  times its apothem reads about 0.15 high at 120 pixels and 0.05 at 380, and
  up to 0.45 high with corners of a few pixels. Fully round elongated shapes
  read low when small: a 2:1 stadium 60 pixels long reads 0.92. Sharp polygon
  corners read as rounded: about 0.08 for a square, 0.15 for a hexagon, and 0.23 for an octagon
  at 240 pixels, and about 1.5 times that at 120.
- Quarter turns and mirroring leave roundness of an irregular particle unchanged.
  Other rotations of one 200 pixels long scatter it by about 2% (standard
  deviation) when compact and 5% from 2:1 up, occasionally far more.
- The figures for aspect ratio, sphericity, and circularity hold up to about 2:1.
  For thinner particles the error follows the width in pixels, after any
  downscaling: aspect ratio and sphericity are off by about 5% at 5 pixels wide
  and 1 to 3% at 10.
- Masks only a few pixels across give meaningless values.

## Options

```python
results = gm.analyze_mask(
    mask,
    use_aspect_ratio=False,
    roundness_params={"max_dev_thresh": 0.5, "circle_fit_thresh": 0.9},
    eps=0.001,
    target_dim=384,
)
```

- `use_aspect_ratio`, `use_roundness`, `use_circularity`, `use_sphericity`: a metric set to `False` is left out of the result.
- `roundness_params`: overrides, each finite and `>= 0`, `max_dev_thresh` (0.3, boundary discretization), `circle_fit_thresh` (0.995, corner circle fitting), `alpha_ratio` (0.05) and `beta_ratio` (0.001, boundary smoothing).
- `eps`: sphericity is `None` when the enclosing circle radius is below this.
- `target_dim`: a particle longer than this is downscaled for speed, but not below 20 pixels (or `target_dim`, if smaller) on its short side, nor when that would split the particle; thin parts narrower than the downscale factor can vanish. A smaller value costs accuracy, and a larger one improves roundness on large particles. Coordinates stay in input pixels.

## Plot the result

```python
gm.utils.plot_analysis_results(mask, results)
```

## Create test masks

```python
shape = (256, 256)
circle = gm.utils.create_circle_mask(shape, (128, 128), 60)
ellipse = gm.utils.create_ellipse_mask(shape, (128, 128), 90, 50)
rectangle = gm.utils.create_rectangle_mask(shape, (60, 40), (200, 220))
square = gm.utils.create_square_mask(shape, (60, 60), 120)
pentagon = gm.utils.create_pentagon_mask(shape, (128, 128), 90)
star = gm.utils.create_star_mask(shape, (128, 128), 100, 40, num_points=5)
triangle = gm.utils.create_triangle_mask(shape, (30, 200), (220, 200), (128, 40))
```

Shapes are `(height, width)`, and centers and rectangle corners are `(y, x)`.
Triangle vertices are `(x, y)`.

```python
mask, info = gm.utils.create_particle_mask(
    (256, 256), (128, 128), radius=60, sphericity=0.85, roundness=0.5,
    seed=42, return_info=True,
)
print(info["roundness_achieved"], info["target_met"])
```

`create_particle_mask` roughens an ellipse until its measured roundness
approaches the target. `sphericity` sets the axis ratio of that ellipse before
roughening, so the measured sphericity differs and is usually lower. Roundness targets below about
0.35 are often not reached, and neither are targets above the roundness of the
smooth ellipse; `info["target_met"]` says whether one was.
`info["roundness_achieved"]` is the roundness `analyze_mask` gives for the
returned mask.

## Develop

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest -q
```

```bash
python -m ruff check --isolated .
```

```bash
python -m ruff format --isolated --check src tests
```

Pushing a `vX.Y.Z` tag publishes to PyPI. The tag must match the version in
`pyproject.toml`.

## License

MIT

## References

1. H. Wadell, "Volume, shape, and roundness of rock particles," The Journal of Geology, 40(5), 443-451, 1932.
2. J. Zheng and R. D. Hryciw, "Traditional soil particle sphericity, roundness and surface roughness by computational geometry," Géotechnique, 65(6), 494-506, 2015.
