"""
Start Here: HST WFC3/IR
=======================

This script reduces Hubble WFC3/IR F160W imaging of the strong lens SDSS J0252+0039, and says which
of the two products to model: the **individual exposures** or the **drizzled mosaic**.

**Our recommendation for F160W: model the individual exposures, and use the mosaic to look at.**

The reason is pixel size. An F160W pixel is 0.128" across, and the point spread function (PSF) is
only about 1.1 pixels wide at half its peak. A star's light changes so quickly from one pixel to the
next that combining exposures onto a new grid cannot preserve it. On the exposures, the PSF model
typically fits a bright star to 0.7% of its peak. On the mosaic, the same stars are missed by 2.5% to
3.7%, depending on the drizzle settings.

The evidence comes first below, and needs no download. The reduction follows.

__Contents__

- **Imports:** Import the required Python libraries.
- **Paths:** Anchor every path to the workspace root.
- **The Evidence:** The same stars fitted on the exposures and on the mosaic.
- **What We Tried Instead:** Other drizzle settings, and a PSF made from the field's own stars.
- **What This Does Not Show:** The limits of a test on stars.
- **The Reduction:** One call that makes the exposures and the mosaic.
- **Your Own Stars:** The same test, on the data you just reduced.
- **The Exposures:** Plot and load one exposure with its own PSF.
- **The Mosaic:** Plot and load the mosaic.
- **Wrap Up:** Where to go next.

__Imports__
"""
import csv
import json
import os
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
EVIDENCE = WORKSPACE / "dataset" / "hst_wfc3_ir" / "f160w_stars"

"""
__The Evidence__

A star is a point of light, so its image is the PSF. If the PSF model is right and the data are
sound, subtracting one from the other leaves noise. That makes stars the cleanest test of a
reduction, with no lens model involved.

We reduced three SLACS lens fields, each with four F160W exposures, and fitted every bright star
twice: on the exposures and on the mosaic. Both use the same PSF, the one STScI publishes for this
filter. For the mosaic it was drizzled in the same way as the data.

The **core residual** is the RMS of data minus model within two detector pixels of the star's centre,
divided by the star's peak. The results are stored with this workspace, so this section runs offline.
"""
with open(EVIDENCE / "stars.csv") as stream:
    ROWS = list(csv.DictReader(stream))


def core_residuals(reduction):
    """Core residuals (exposures, mosaic) of the stars that one reduction measured on both."""
    pairs = [
        (float(row["core_residual_exposures"]), float(row["core_residual_mosaic"]))
        for row in ROWS
        if row["reduction"] == reduction
        and row["core_residual_exposures"]
        and row["core_residual_mosaic"]
    ]
    return np.array(pairs).T


exposures, mosaic = core_residuals("default")
print(f"Stars fitted on both: {len(exposures)}")
print(f"Median core residual on the exposures: {100 * np.median(exposures):.2f}% of peak")
print(f"Median core residual on the mosaic:    {100 * np.median(mosaic):.2f}% of peak")
print(f"Stars fitted better on the exposures:  {np.sum(exposures < mosaic)} of {len(exposures)}")

"""
A few stars are fitted worse than this on the exposures too, up to about 5%. `exposure_stars.py` lists
every star.

The numbers hide what the failure looks like, so here is a typical star from each field.
The residuals share one colour scale, plus and minus 10% of the star's peak.

On the exposure the residual is close to blank. On the mosaic it has a pattern of neighbouring
positive and negative pixels. In a lens, that pattern would sit on top of the bright galaxy core,
where a model can mistake it for real structure.
"""
cutouts = np.load(EVIDENCE / "stars.npz")
labels = sorted({key.split("/")[0] for key in cutouts.files})


def peak(label, kind):
    """The model's peak: data minus residual is the model."""
    return float(np.max(cutouts[f"{label}/{kind}/data"] - cutouts[f"{label}/{kind}/residual"]))


def distance_from_typical(label):
    """How far a star's two core residuals are from the medians, as a sum of log ratios."""
    field, ra, dec = label.split("_")
    for row in ROWS:
        if row["reduction"] == "default" and (row["field"], f"{float(row['ra']):.5f}") == (field, ra):
            if f"{float(row['dec']):.5f}" == dec:
                ratio_exposures = float(row["core_residual_exposures"]) / np.median(exposures)
                ratio_mosaic = float(row["core_residual_mosaic"]) / np.median(mosaic)
                return abs(np.log(ratio_exposures)) + abs(np.log(ratio_mosaic))
    raise KeyError(label)


# In each field, the star nearest the median on both products.
typical = [
    min((label for label in labels if label.split("_")[0] == field), key=distance_from_typical)
    for field in sorted({label.split("_")[0] for label in labels})
]

fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for row_axes, label in zip(axes, typical):
    for offset, kind in ((0, "exposure"), (2, "mosaic")):
        scale = peak(label, kind)
        data = cutouts[f"{label}/{kind}/data"] / scale
        residual = cutouts[f"{label}/{kind}/residual"] / scale
        row_axes[offset].imshow(np.arcsinh(data / 0.02), origin="lower", cmap="magma")
        image = row_axes[offset + 1].imshow(
            100 * residual, origin="lower", cmap="RdBu_r", vmin=-10, vmax=10
        )
    row_axes[0].set_ylabel(label.split("_")[0])
for axis, title in zip(axes[0], ("exposure", "exposure residual", "mosaic", "mosaic residual")):
    axis.set_title(title)
for axis in axes.flat:
    axis.set_xticks([])
    axis.set_yticks([])
fig.colorbar(image, ax=axes, fraction=0.02, label="residual (% of peak)")

plot_dir = OUTPUT_ROOT / "hst_wfc3_ir_evidence"
plot_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(plot_dir / "stars_exposure_vs_mosaic.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"Plot saved to: {plot_dir / 'stars_exposure_vs_mosaic.png'}")

"""
__What We Tried Instead__

The mosaic is more convenient than four exposures, so we tried to rescue it:

- **Wider drops** (`final_pixfrac=1.0`), which smooth the coverage.
- **Coarser pixels**, 0.10" and 0.13" instead of 0.065", which resample less.
- **A PSF built from the field's own stars** (`psf_backend="epsf"`) instead of the STScI one, in case
  the PSF was at fault rather than the drizzle.

Each reduction finds its own stars, so every setting is compared with the default on the stars they
have in common.
"""
NAMES = {
    "pixfrac_1.0": '0.065", pixfrac 1.0',
    "scale_0.10": '0.10", pixfrac 1.0',
    "scale_0.13": '0.13", pixfrac 1.0',
    "field_star_psf": "PSF from field stars",
}


def mosaic_residuals(reduction):
    """Mosaic core residual of each star in one reduction, keyed by field and position."""
    return {
        (row["field"], row["ra"], row["dec"]): float(row["core_residual_mosaic"])
        for row in ROWS
        if row["reduction"] == reduction and row["core_residual_mosaic"]
    }


default = mosaic_residuals("default")
print(f"\nMedian core residual on the mosaic\n{'setting':<22} {'stars':>5} {'setting':>8} {'default':>8}")
for reduction, name in NAMES.items():
    tried = mosaic_residuals(reduction)
    common = sorted(set(tried) & set(default))
    ours = 100 * np.median([tried[star] for star in common])
    theirs = 100 * np.median([default[star] for star in common])
    print(f"{name:<22} {len(common):>5} {ours:>7.2f}% {theirs:>7.2f}%")

"""
Nothing comes close to the 0.7% of the exposures. Wider drops barely help. The best is 0.13" pixels,
about the size of the detector's own, and it still misses stars by 2.5%.

The PSF from field stars reaches 3.1%, even though it was tested on the stars it was built from. So a
better mosaic PSF is not the answer either. Don't use field stars for the exposures at all: at this
pixel size the PSF they give is far too wide, and it typically misses the same stars by more
than half their peak. The default STScI PSF is the one to use.

Two problems that made drizzled stars worse are already fixed in the default reduction. Exposures
that disagree by more than 0.1 pixels are aligned before they are combined. AstroDrizzle's own
cosmic-ray step is off, because it clipped the cores of bright stars. What is left is the resampling.

__What This Does Not Show__

- **It is about F160W.** Filters with a better-sampled PSF behave differently, so don't carry this
  over to ACS. See `scripts/hst_acs/start_here.py`.
- **Stars test the PSF, not a lens model.** We have fitted one lens, SDSS J1430+4105, with a simple
  model. Its core was fitted to 0.4% to 0.7% of the peak on the exposures, against 1.4% on the mosaic.
  More lenses and detailed models are still to come. The status line in this folder's `README.md`
  keeps stars and lenses apart.
- **The PSF is slightly worse at the lens.** Here it was evaluated at each star. The one shipped with
  an exposure is evaluated at the lens, where you need it.

__The Reduction__

One call makes both products. Every setting below is the default, except two:

- `frame_products=True` packages each exposure for modeling. Without it you only get the mosaic.
- `validate_exposures=True` repeats the star test above on your own data.

The first run downloads the exposures and calibration files from the archive, which can take twenty
minutes. After that it takes a few minutes. Set `AUTOREDUCE_OFFLINE=1` to stop here instead.
"""
if os.environ.get("AUTOREDUCE_OFFLINE") == "1":
    print("AUTOREDUCE_OFFLINE=1: the evidence ran, and the reduction was skipped.")
    raise SystemExit(0)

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

record = reduce_target(spec, cache_root=CACHE_ROOT, output_root=OUTPUT_ROOT)
out_dir = OUTPUT_ROOT / spec.name
print(f"Products written to: {out_dir}")

"""
__Your Own Stars__

`reduction.json` holds the star test for this field, and `reduction.png` draws it. When you reduce
your own target, look here first: if the stars on your exposures are typically fitted to about 1%,
your exposures behave like ours.

`pixels_per_fwhm` is the number behind all of this: how many detector pixels span the PSF. Two or
more is well sampled. F160W has about 1.1.
"""
validation = record["validation"]
native = validation["pixels_per_fwhm"]["native"]["pixels_per_fwhm"]
print(f"Detector pixels across the PSF: {native:.2f}")

common = validation["aliasing"].get("summary", {}).get("common")
if common and common["n_common"]:
    print(f"Stars in this field:   {common['n_common']}")
    print(f"Median, exposures:     {100 * common['exposures']['core_rms_frac']:.2f}% of peak")
    print(f"Median, mosaic:        {100 * common['drizzle']['core_rms_frac']:.2f}% of peak")
else:
    print("This field has no star bright enough for the test on both products.")

"""
__The Exposures__

**These are the products to model.** Each exposure has a folder under `frames/` holding its data,
noise map and PSF. Nothing has been resampled, so every pixel's noise is independent of its
neighbours.

`manifest.json` lists the exposures. `individual.py` in this folder explains every entry.
"""
frames_dir = out_dir / "frames"
manifest = json.loads((frames_dir / "manifest.json").read_text())
for entry in manifest["frames"]:
    print(f"{entry['dir']}: {entry['exptime']:.0f} s, {entry['n_masked_pixels']} pixels masked")

entry = manifest["frames"][0]
frame_dir = frames_dir / entry["dir"]


def plot_products(folder, title, path):
    """Plot the data, noise map and PSF in one folder."""
    data = fits.getdata(folder / "data.fits").astype(float)
    noise = fits.getdata(folder / "noise_map.fits").astype(float)
    psf = fits.getdata(folder / "psf.fits").astype(float)
    good = noise < 1.0e7  # Masked pixels carry a noise of 1e8.
    sigma = np.median(noise[good])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].imshow(np.arcsinh(data / (3 * sigma)), origin="lower", cmap="magma")
    axes[0].set_title(title)
    image = axes[1].imshow(np.where(good, noise, np.nan), origin="lower", vmax=5 * sigma)
    axes[1].set_title("noise map (e-/s)")
    fig.colorbar(image, ax=axes[1], fraction=0.046)
    axes[2].imshow(np.arcsinh(psf / psf.max() * 1e3), origin="lower", cmap="magma")
    axes[2].set_title("PSF (arcsinh)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Plot saved to: {path}")


plot_products(frame_dir, "one exposure", out_dir / "plots" / "start_here_exposure.png")

"""
Two things differ from loading a mosaic. The exposure keeps the orientation the telescope had, so it
is loaded with `orientation="native"`. And the detector's pixels are not square on the sky, so it
needs a pixel scale for each axis, read from the manifest. A single scale would stretch the lens by
about 12%; `individual.py` measures this.

Fit the exposures together, one dataset each, with a shared lens model:
https://github.com/PyAutoLabs/autolens_workspace/blob/main/scripts/imaging/data_preparation/hst_wfc3_ir_f160w.py
does this for SDSS J1430+4105.

Let the model shift each exposure a little. Their positions agree to a small fraction of a pixel,
and a bright lens core is sensitive to even that. Hold either the lens centre or the first
exposure's position fixed while you fit the shifts, because the two can trade off against each other.
"""
try:
    import autoarray as aa
except ImportError:
    aa = None
    print("PyAutoArray is not installed, so loading is skipped. Try `pip install autoarray`.")

if aa is not None:
    pixel_scales = tuple(entry["pixel_scales_arcsec"])  # (y, x)
    dataset = aa.Imaging.from_fits(
        data_path=frame_dir / "data.fits",
        noise_map_path=frame_dir / "noise_map.fits",
        psf_path=frame_dir / "psf.fits",
        pixel_scales=pixel_scales,
        orientation="native",
    )
    print(
        f"Loaded an exposure: {dataset.shape_native} pixels, "
        f"{pixel_scales[0]:.4f}\" by {pixel_scales[1]:.4f}\" each (y, x)"
    )

"""
__The Mosaic__

The mosaic combines the four exposures into one deeper, north-up image. Use it to look at the lens,
choose a mask and mark the positions of the lensed images. If you do model it, don't trust small
residuals in the lens core: the star test says they are there without any new physics.
"""
plot_products(out_dir, "mosaic", out_dir / "plots" / "start_here_mosaic.png")

if aa is not None:
    pixel_scale = record["package"]["pixel_scale"]
    dataset = aa.Imaging.from_fits(
        data_path=out_dir / "data.fits",
        noise_map_path=out_dir / "noise_map.fits",
        psf_path=out_dir / "psf.fits",
        pixel_scales=pixel_scale,
        orientation="wcs",  # North up.
    )
    print(f"Loaded the mosaic: {dataset.shape_native} pixels, {pixel_scale}\" each")

"""
__Wrap Up__

For F160W, model the exposures. The PSF is too narrow for the pixels, and drizzling leaves about 3% of
a star's peak unexplained where the exposures leave 0.7%.

Where to go next:

- https://github.com/PyAutoLabs/autolens_workspace/blob/main/scripts/imaging/data_preparation/hst_wfc3_ir_f160w.py:
  fit a lens model to the four exposures together.
- `scripts/hst_wfc3_ir/individual.py`: what is in each exposure's folder, and how to use it.
- `scripts/hst_wfc3_ir/exposure_stars.py`: reproduce the exposure star numbers from the archive.
- `scripts/hst_wfc3_ir/step_by_step.py`: how the infrared detector works, and each reduction stage.

__Env__ (Developer Only)

ENV: network
"""
