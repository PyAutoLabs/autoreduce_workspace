"""
HST WFC3/IR: The Individual Exposures
=====================================

For F160W we recommend modeling the individual exposures rather than the drizzled mosaic
(`start_here.py` shows why). This script explains what **PyAutoReduce** gives you for each exposure,
and how to load it so that the geometry is right.

One thing to know before you start: **the detector's pixels are not square on the sky.** They are
about 0.121" tall and 0.136" wide. Loading an exposure with a single pixel scale of 0.128" stretches
the lens by about 12%, which a lens model can mistake for shear. The section __Pixel Scales__ shows
the two lines that avoid this.

__Contents__

- **Imports:** Import the required Python libraries.
- **Paths:** Anchor every path to the workspace root.
- **The Reduction:** The same call as `start_here.py`.
- **The Files:** What each exposure's folder holds.
- **Noise And Masked Pixels:** Independent noise, and how bad pixels are marked.
- **Sky:** The background subtracted from each exposure.
- **The PSF:** The STScI library PSF at the lens, at two samplings.
- **Pixel Scales:** One scale per axis, read from the manifest.
- **Where The Lens Is:** The small offset between exposures, and how well it is known.
- **Load Every Exposure:** Four datasets, ready to fit together.
- **Wrap Up:** Where to go next.

__Imports__
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from autoreduce import TargetSpec, reduce_target

"""
__Paths__

**PyAutoReduce** needs absolute paths, so everything is anchored to the workspace root.
"""
WORKSPACE = Path(__file__).resolve().parents[2]
CACHE_ROOT = WORKSPACE / "cache"  # Downloaded exposures, reused between runs.
OUTPUT_ROOT = WORKSPACE / "output"  # Reduced datasets, one folder per target.

"""
__The Reduction__

This is the same reduction as `start_here.py`, so it writes to the same folder and reuses the
downloaded exposures. `frame_products=True` is the setting that packages them.
"""
spec = TargetSpec(
    name="j0252+0039_f160w",  # Output folder name under output/.
    ra=43.188375,  # Right ascension in degrees.
    dec=0.666222,  # Declination in degrees.
    instrument="wfc3_ir",
    filter_name="F160W",
    proposal_ids=("11202",),  # The program that took the exposures.
    frame_products=True,
    validate_exposures=True,
)

reduce_target(spec, cache_root=CACHE_ROOT, output_root=OUTPUT_ROOT)
frames_dir = OUTPUT_ROOT / spec.name / "frames"

"""
__The Files__

`frames/` holds one folder per exposure, named after the exposure:

- `data.fits` and `noise_map.fits`: the image and its noise, in electrons per second.
- `psf.fits` and `psf_full.fits`: the PSF at the lens, as a small and a large stamp.
- `psf_oversampled.fits`: the same PSF with four samples per pixel.
- `dq.fits`: the detector's data-quality flags, untouched.
- `cr_mask.fits`: extra cosmic-ray pixels. It is empty for WFC3/IR, because the detector's own
  calibration already removes cosmic rays.

`frames/manifest.json` describes them all. `reduction.png` and `reduction.md` beside it are a summary
to look at.
"""
manifest = json.loads((frames_dir / "manifest.json").read_text())
for entry in manifest["frames"]:
    names = sorted(path.name for path in (frames_dir / entry["dir"]).iterdir())
    print(f"{entry['dir']} ({entry['exptime']:.0f} s): {', '.join(names)}")

"""
__Noise And Masked Pixels__

The noise map is the one Hubble's calibration made for the exposure. Nothing was resampled, so each
pixel's noise is independent of its neighbours, which is what a chi-squared assumes. The mosaic needs
a correction for this (`scripts/guides/noise_maps.py`); the exposures don't.

A bad pixel has its data set to zero and its noise set to 1e8, so it has no effect on a fit. You
don't need a separate mask for bad pixels. Two kinds of flagged pixel are kept as good, because the
mosaic keeps them too: hot pixels (flag 16) and infrared blobs (flag 512).
"""
entry = manifest["frames"][0]
folder = frames_dir / entry["dir"]
data = fits.getdata(folder / "data.fits").astype(float)
noise = fits.getdata(folder / "noise_map.fits").astype(float)
good = noise < manifest["dq_semantics"]["masked_noise_value"]
print(f"\nMasked pixels in {entry['dir']}: {np.sum(~good)} of {noise.size}")
print(f"Median noise: {np.median(noise[good]):.4f} e-/s")

"""
__Sky__

The sky in the infrared is bright and changes from one exposure to the next, so it is measured on
each exposure and subtracted. Only pixels away from the lens and from detected sources are used.

If your model is sensitive to the background, let it fit a small sky level for each exposure as well.
"""
print("\nSky subtracted (e-/s):")
for entry in manifest["frames"]:
    print(f"  {entry['dir']}: {entry['sky_subtracted']:.4f}, from {entry['n_sky_pixels']} pixels")

"""
__The PSF__

The PSF is the one STScI publishes for F160W, evaluated where the lens falls on the detector. It needs
no stars in your field.

`psf.fits` has one sample per pixel. That is coarse for a PSF only 1.1 pixels wide, so
`psf_oversampled.fits` gives the same PSF with four samples per pixel, for models that convolve on a
finer grid. Both already include the blurring by the detector's own pixels, so don't apply that twice.
"""
psf = entry["psf"]
print(f"\nPSF width: {psf['fwhm_pix']:.2f} pixels (full width at half maximum)")
print(f"Samples per pixel in {psf['oversampled_file']}: {psf['oversampling']}")

"""
Here is the first exposure. Grey pixels are masked.
"""
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
sigma = np.median(noise[good])
shown = np.where(good, np.arcsinh(data / (3 * sigma)), np.nan)
for axis in axes:
    axis.set_facecolor("grey")
axes[0].imshow(shown, origin="lower", cmap="magma")
axes[0].set_title("data")
image = axes[1].imshow(np.where(good, noise, np.nan), origin="lower", vmax=5 * sigma)
axes[1].set_title("noise map (e-/s)")
fig.colorbar(image, ax=axes[1], fraction=0.046)
fine = fits.getdata(folder / "psf_oversampled.fits").astype(float)
axes[2].imshow(np.arcsinh(fine / fine.max() * 1e3), origin="lower", cmap="magma")
axes[2].set_title("PSF, four samples per pixel (arcsinh)")
plot_path = frames_dir.parent / "plots" / "individual_exposure.png"
plot_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"Plot saved to: {plot_path}")

"""
__Pixel Scales__

The infrared detector is tilted to the light that reaches it, so its pixels cover rectangles of sky,
not squares. The manifest gives the exact mapping at the lens: `jacobian_arcsec_per_px` holds how far
east and north you move, in arcseconds, for a step of one pixel along x and along y.

The length of each step is the pixel scale along that axis. **PyAutoArray** and **PyAutoLens** take the
pair in (y, x) order.
"""


def pixel_scales_from(entry):
    """The exposure's (y, x) pixel scales in arcseconds."""
    (east_x, east_y), (north_x, north_y) = entry["registration"]["jacobian_arcsec_per_px"]
    return float(np.hypot(east_y, north_y)), float(np.hypot(east_x, north_x))


pixel_scales = pixel_scales_from(manifest["frames"][0])
print(f"\nPixel scales (y, x): {pixel_scales[0]:.4f}\", {pixel_scales[1]:.4f}\"")

"""
This script measures how much it matters. It takes every pixel within 2.5" of the lens, works out its
position from the pixel scales, and compares it with the position from the manifest's mapping. A
rotation is allowed, because the exposure keeps the orientation of the telescope.
"""


def largest_error(entry, scales, radius=2.5):
    """Largest position error in arcseconds within `radius` of the lens, after the best rotation."""
    size_y, size_x = manifest["frame_cutout_shape"]
    x_lens, y_lens = entry["target_pixel"]
    y, x = np.mgrid[:size_y, :size_x]
    steps = np.stack([(x - x_lens).ravel(), (y - y_lens).ravel()])
    sky = np.array(entry["registration"]["jacobian_arcsec_per_px"]) @ steps
    near = np.hypot(*sky) < radius
    sky, simple = sky[:, near], (steps * np.array([[scales[1]], [scales[0]]]))[:, near]
    u, _, vt = np.linalg.svd(sky @ simple.T)
    return float(np.hypot(*(u @ vt @ simple - sky)).max())


native = manifest["native_scale"]
print(f"Largest error with one scale, {native}\": {largest_error(entry, (native, native)):.3f}\"")
print(f"Largest error with a scale per axis: {largest_error(entry, pixel_scales):.3f}\"")

"""
With one scale, positions are wrong by up to about 0.14", more than a whole pixel. With a scale per
axis the error falls below 0.01".

__Where The Lens Is__

The telescope moves by a few pixels between exposures. Each cutout is centred on the pixel nearest
the lens, so the lens sits up to half a pixel from the centre, at a different place in each one.
`target_pixel` gives its position as (x, y), counting from zero.

`residual_error_px` says how well the exposures are aligned with each other, in pixels. It is a few
hundredths here. That sounds small, but a bright lens core is sensitive to it. So start each exposure's
offset from the position below, and let the model adjust it slightly. Keep the lens centre fixed while
you fit the offsets, because moving the lens and moving every exposure look the same to a model.
"""
print("\nLens position relative to the cutout centre, in pixels:")
centre_y, centre_x = ((size - 1) / 2 for size in manifest["frame_cutout_shape"])
for entry in manifest["frames"]:
    x, y = entry["target_pixel"]
    error = entry["registration"]["residual_error_px"]
    known = "the reference exposure" if error is None else f"aligned to {error:.3f} pixels"
    print(f"  {entry['dir']}: x {x - centre_x:+.3f}, y {y - centre_y:+.3f} ({known})")

"""
__Load Every Exposure__

Each exposure becomes its own dataset. Use `orientation="native"`, which keeps the pixels as the
detector recorded them. Turning them north-up would mean resampling, which is what we are avoiding.

`offset` is the lens position in arcseconds, in the (y, x) convention of **PyAutoArray**, where y
increases up the image and the first row of the array is at the top. In **PyAutoLens** it is the
starting value for `grid_offset` in a `DatasetModel`.

Angles and positions from your model will be in the detector's frame, not measured from north. The
exposures here were taken at the same telescope angle (`roll_deg` is close to zero), so they share
one frame.
"""
try:
    import autoarray as aa
except ImportError:
    aa = None
    print("\nPyAutoArray is not installed, so loading is skipped. Try `pip install autoarray`.")

if aa is not None:
    print()
    for entry in manifest["frames"]:
        folder = frames_dir / entry["dir"]
        scales = pixel_scales_from(entry)
        dataset = aa.Imaging.from_fits(
            data_path=folder / "data.fits",
            noise_map_path=folder / "noise_map.fits",
            psf_path=folder / "psf.fits",
            pixel_scales=scales,
            orientation="native",
        )
        x, y = entry["target_pixel"]
        offset = (-(y - centre_y) * scales[0], (x - centre_x) * scales[1])
        print(
            f"Loaded {entry['dir']}: {dataset.shape_native} pixels, offset "
            f"({offset[0]:+.4f}\", {offset[1]:+.4f}\"), roll {entry['registration']['roll_deg']:+.3f} deg"
        )

"""
__Wrap Up__

You have four datasets of the same lens, each with its own noise and PSF, and nothing resampled.

Where to go next:

- https://github.com/PyAutoLabs/autolens_workspace/tree/main/scripts/multi_dataset/features/same_wavelength:
  fit several exposures in one filter with a shared lens model.
- https://github.com/PyAutoLabs/autolens_workspace/tree/main/scripts/multi_dataset/features/dataset_offsets:
  include the offsets between exposures in the model.
- `scripts/hst_wfc3_ir/exposure_stars.py`: how well the PSF fits stars on these exposures.
- `scripts/hst_acs/individual.py`: the same products for ACS, with more on each manifest entry.

__Env__ (Developer Only)

ENV: network
"""
