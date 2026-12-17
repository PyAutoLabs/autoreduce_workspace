"""
Start Here: HST ACS
===================

This script reduces Hubble ACS F814W imaging of the strong lens SDSS J0008-0004, and says which of
the two products to model: the **drizzled mosaic** or the **individual exposures**.

**Our recommendation for F814W: model the mosaic for now, and don't trust small residuals in bright,
compact parts of the lens.**

The reason for the second half is the point spread function (PSF). The mosaic comes with one PSF,
made at the lens. That PSF is right at its own position, but a bright star elsewhere on the mosaic is
typically missed by about 2.7% of its peak. On the exposures, the same stars are fitted to 0.8%.

So why not model the exposures? They are the better product for stars, but nobody has yet modeled a
lens on F814W exposures. Their pixels are also skewed on the sky, which **PyAutoLens** can't describe
yet, so positions near the lens would be wrong by up to about 0.12". `individual.py` explains this.

The evidence comes first below, and needs no download. The reduction follows.

__Contents__

- **Imports:** Import the required Python libraries.
- **Paths:** Anchor every path to the workspace root.
- **The Evidence:** The same stars fitted on the exposures and on the mosaic.
- **Why The Mosaic Is Worse:** The data are fine; one PSF is not enough.
- **Fainter Stars:** Where noise hides the difference.
- **What This Does Not Show:** The limits of a test on stars, and what is still open.
- **The Reduction:** One call, with the settings we recommend.
- **Checks:** The numbers to read after every reduction.
- **Your Own Stars:** The same test, on the data you just reduced.
- **The Mosaic:** Plot and load the dataset to model.
- **Wrap Up:** Where to go next.

__Imports__
"""
import csv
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
EVIDENCE = WORKSPACE / "dataset" / "hst_acs" / "f814w_stars"

"""
__The Evidence__

A star is a point of light, so its image is the PSF. If the PSF model is right and the data are
sound, subtracting one from the other leaves noise. That makes stars the cleanest test of a
reduction, with no lens model involved.

We reduced three SLACS lens fields, each with four F814W exposures, using the default settings. Every
star was fitted twice: on the exposures and on the mosaic. Both use the PSF that STScI publishes for
this filter. For the mosaic it was drizzled at the lens, in the same way as the data.

The **core residual** is the RMS of data minus model within two detector pixels of the star's centre,
divided by the star's peak. We start with every star whose peak has a signal-to-noise above 100 on
one exposure, where noise matters least. The results are stored with this workspace, so this
section runs offline.
"""
with open(EVIDENCE / "stars.csv") as stream:
    ROWS = list(csv.DictReader(stream))


def column(rows, name):
    """One column of the table as an array of numbers."""
    return np.array([float(row[name]) for row in rows])


bright = [row for row in ROWS if float(row["snr_exposure"]) >= 100]
exposures = column(bright, "core_residual_exposures")
mosaic = column(bright, "core_residual_mosaic")

print(f"Bright stars: {len(bright)}")
print(f"Median core residual on the exposures: {100 * np.median(exposures):.2f}% of peak")
print(f"Median core residual on the mosaic:    {100 * np.median(mosaic):.2f}% of peak")
print(f"Stars fitted better on the exposures:  {np.sum(exposures < mosaic)} of {len(bright)}")

"""
__Why The Mosaic Is Worse__

It is natural to blame the drizzle for damaging the data. We checked, and that is not what happens.

We made a new PSF for each bright star, drizzled at the star instead of at the lens, and fitted the
same mosaic pixels again. Nothing else changed.
"""
at_star = column(bright, "core_residual_mosaic_psf_at_star")

print("\nMedian core residual on the mosaic")
print(f"  with the PSF made at the lens: {100 * np.median(mosaic):.2f}% of peak")
print(f"  with a PSF made at each star:  {100 * np.median(at_star):.2f}% of peak")
print(f"  stars improved by their own PSF: {np.sum(at_star < mosaic)} of {len(bright)}")

"""
With its own PSF, every one of these stars is fitted better, and the typical residual falls from 2.7%
to about 1%, close to the exposures. A few stars stay above 2%.

So the mosaic's pixels are sound. The trouble is that a drizzled PSF is only exact where it was made.
Each exposure's pixels line up differently with the mosaic's from place to place, and the PSF changes
with them. A lens model uses one PSF for the whole image, so it can't follow that. On the exposures
nothing is resampled, so the problem doesn't arise.

This is not true of every filter. In our tests on WFC3/IR F160W, a PSF made at each star did not help.

Distance from the lens is not what matters. If it were, the stars nearest the lens would do best.
"""
FIELDS = {  # Right ascension and declination of each lens, in degrees.
    "slacs0252+0039": (43.188375, 0.666222),
    "slacs0946+1006": (146.736167, 10.114667),
    "slacs1430+4105": (217.517083, 41.099194),
}


def arcseconds_from_lens(row):
    """Distance of a star from the lens in its field."""
    ra, dec = FIELDS[row["field"]]
    across = (float(row["ra"]) - ra) * np.cos(np.radians(dec))
    return 3600 * np.hypot(across, float(row["dec"]) - dec)


distance = np.array([arcseconds_from_lens(row) for row in bright])
near = distance < np.median(distance)
print("\nMedian core residual on the mosaic, with the PSF made at the lens")
print(f"  nearer half ({distance[near].min():.0f}\" to {distance[near].max():.0f}\"):  "
      f"{100 * np.median(mosaic[near]):.2f}% of peak")
print(f"  farther half ({distance[~near].min():.0f}\" to {distance[~near].max():.0f}\"): "
      f"{100 * np.median(mosaic[~near]):.2f}% of peak")

"""
Here is a typical bright star from each field. The residuals share one colour scale, plus and minus
10% of the star's peak.

With the PSF made at the lens, the mosaic leaves neighbouring positive and negative pixels at the
star's centre. With the PSF made at the star, most of that goes. Isolated spots on an exposure are
most likely cosmic rays, which combining the exposures removes.
"""
cutouts = np.load(EVIDENCE / "stars.npz")


def label(row):
    """The name of a star's cutouts."""
    return f"{row['field']}_{row['ra']}_{row['dec']}"


def distance_from_typical(row):
    """How far a star's two core residuals are from the medians, as a sum of log ratios."""
    return abs(np.log(float(row["core_residual_exposures"]) / np.median(exposures))) + abs(
        np.log(float(row["core_residual_mosaic"]) / np.median(mosaic))
    )


PANELS = (
    ("exposure", "residual", "exposure"),
    ("mosaic", "residual", "mosaic,\nPSF at the lens"),
    ("mosaic", "residual_psf_at_star", "mosaic,\nPSF at the star"),
)

fig, axes = plt.subplots(3, 4, figsize=(12, 9.5))
for row_axes, field in zip(axes, FIELDS):
    star = label(min((r for r in bright if r["field"] == field), key=distance_from_typical))
    data = cutouts[f"{star}/mosaic/data"]
    row_axes[0].imshow(np.arcsinh(data / (0.02 * data.max())), origin="lower", cmap="magma")
    row_axes[0].set_ylabel(field)
    for axis, (product, residual, _) in zip(row_axes[1:], PANELS):
        # Data minus residual is the model, and its maximum is the star's peak.
        peak = np.max(cutouts[f"{star}/{product}/data"] - cutouts[f"{star}/{product}/{residual}"])
        image = axis.imshow(
            100 * cutouts[f"{star}/{product}/{residual}"] / peak,
            origin="lower",
            cmap="RdBu_r",
            vmin=-10,
            vmax=10,
        )
for axis, title in zip(axes[0], ("the star", *(panel[2] for panel in PANELS))):
    axis.set_title(title)
for axis in axes.flat:
    axis.set_xticks([])
    axis.set_yticks([])
fig.colorbar(image, ax=axes, fraction=0.02, label="residual (% of peak)")

plot_dir = OUTPUT_ROOT / "hst_acs_evidence"
plot_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(plot_dir / "stars_exposure_vs_mosaic.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"Plot saved to: {plot_dir / 'stars_exposure_vs_mosaic.png'}")

"""
__Fainter Stars__

The table below repeats the comparison for every brightness. The mosaic combines four exposures, so
it has about half the noise of one. For faint stars that matters more than the PSF, and the mosaic
wins.

The library picks stars by their width, so some compact galaxies slip in. They are extended, so the
PSF misses them badly on both products. We leave out sources missed by more than 8% on the exposures,
and print how many that is. Below a signal-to-noise of 15, noise alone can reach 8%, so most sources
are left out and that row is only a rough guide.
"""
print(f"\n{'signal-to-noise':<16} {'stars':>5} {'left out':>9} {'exposures':>10} {'mosaic':>8} {'exposures better':>17}")
for low, high in ((100, np.inf), (60, 100), (30, 60), (15, 30), (0, 15)):
    group = [row for row in ROWS if low <= float(row["snr_exposure"]) < high]
    kept = [row for row in group if float(row["core_residual_exposures"]) < 0.08]
    ours, theirs = column(kept, "core_residual_exposures"), column(kept, "core_residual_mosaic")
    name = f"above {low}" if high == np.inf else f"{low} to {high}"
    print(
        f"{name:<16} {len(kept):>5} {len(group) - len(kept):>9} {100 * np.median(ours):>9.2f}% "
        f"{100 * np.median(theirs):>7.2f}% {np.sum(ours < theirs):>11} of {len(kept)}"
    )

"""
__What This Does Not Show__

- **Stars are harsher than lenses.** A star is the sharpest thing on the image. Smooth light, such as
  most of a lens galaxy and its arcs, is less sensitive to a PSF error. Expect the problem in the
  galaxy's core and in compact lensed images.
- **No lens has been modeled on F814W exposures.** We can't say how much a lens model would gain.
- **Lens models on the mosaic are still being tested.** A known dark subhalo in SDSS J0946+1006 was
  recovered from an earlier version of this reduction, both with an older PSF and with an STScI library
  PSF made in much the same way as today's default. It has not been repeated with the PSF that
  **PyAutoReduce** itself now makes. With that PSF we have made one simple fit, of SDSS J1430+4105. Its
  Einstein radius, 1.464", agrees with the 1.465" of our detailed model.
- **Two puzzles are open.** In SDSS J1430+4105 stars are fitted less well than in the other fields,
  on the exposures too. And lens galaxy cores fit slightly worse on our mosaics than on the original
  SLACS ones.

The status line in this folder's `README.md` tracks what has been shown for stars and for lenses.

__The Reduction__

One call does everything: download, align, combine, noise map, PSF and packaging. The defaults are
the settings we recommend for F814W:

- **0.05" pixels**, the detector's own pixel size and the SLACS convention.
- **Drizzle drops of 0.8 pixels** with a square kernel (`final_pixfrac`, `final_kernel`).
- **The STScI PSF**, with the telescope's focus fitted to the field's own stars, drizzled like the
  data. It beats a PSF built from those stars in all three fields.
- **A noise map scaled to match blank sky.**

`dials.py` explains the choices and the alternatives, and `psf.py` covers the PSF. The one setting we
add is `validate_exposures=True`, which repeats the star test above on your own data.

The first run downloads the exposures and calibration files from the archive. Allow ten minutes to an
hour, depending on how busy the archive is. After that it takes a few minutes. Set `AUTOREDUCE_OFFLINE=1` to stop here instead.
"""
if os.environ.get("AUTOREDUCE_OFFLINE") == "1":
    print("AUTOREDUCE_OFFLINE=1: the evidence ran, and the reduction was skipped.")
    raise SystemExit(0)

spec = TargetSpec(
    name="slacs0008-0004",  # Output folder name under output/.
    ra=2.012333,  # Right ascension in degrees.
    dec=-0.068944,  # Declination in degrees.
    instrument="acs_wfc",
    filter_name="F814W",
    proposal_ids=("10886",),  # The SLACS program that took the exposures.
    validate_exposures=True,
)

record = reduce_target(spec, cache_root=CACHE_ROOT, output_root=OUTPUT_ROOT)
out_dir = OUTPUT_ROOT / spec.name
print(f"Products written to: {out_dir}")

"""
__Checks__

`reduce_target` returns a record of everything it did, also saved as `reduction.json`. For a quick
look, open `reduction.png` and `reduction.md` in the output folder. Three numbers are worth checking
every time:

- **Exposures combined.** Fewer than expected means some were rejected.
- **Weight uniformity.** How evenly the exposures cover the image. Above the limit, raise
  `final_pixfrac`.
- **PSF width.** F814W should be close to 1.8 mosaic pixels.
"""
coverage = record["drizzle"]["weight_uniformity"]
print(f"Exposures combined: {record['drizzle']['n_exposures']}")
print(f"Weight uniformity:  {coverage['wht_rms_over_median']:.3f} (limit {coverage['limit']})")
print(f"PSF width:          {record['psf']['fwhm_pix']:.2f} pixels")

"""
__Your Own Stars__

This is the star test for the field you just reduced. `reduction.png` draws it. If the stars on your
exposures are typically fitted to about 1%, your data behave like ours.

`pixels_per_fwhm` says how many detector pixels span the PSF. Two or more is well sampled. F814W has
about 1.5, better than the 1.1 of WFC3/IR F160W.
"""
validation = record["validation"]
native = validation["pixels_per_fwhm"]["native"].get("pixels_per_fwhm")
if native:
    print(f"Detector pixels across the PSF: {native:.2f}")

common = validation["aliasing"].get("summary", {}).get("common")
if common and common.get("n_common"):
    print(f"Stars in this field:   {common['n_common']}")
    print(f"Median, exposures:     {100 * common['exposures']['core_rms_frac']:.2f}% of peak")
    print(f"Median, mosaic:        {100 * common['drizzle']['core_rms_frac']:.2f}% of peak")
else:
    print("This field has no star bright enough for the test on both products.")

"""
__The Mosaic__

**This is the product to model.** The output folder holds:

- `data.fits`: the image, in electrons per second, north up.
- `noise_map.fits`: the noise in each pixel. Bad pixels carry a huge noise, so a fit ignores them and
  you need no separate mask for them.
- `psf.fits`: the PSF to use in a lens model.
- `psf_full.fits`: a larger cutout of the same PSF, for bright point sources.
"""
data = fits.getdata(out_dir / "data.fits").astype(float)
noise = fits.getdata(out_dir / "noise_map.fits").astype(float)
psf = fits.getdata(out_dir / "psf.fits").astype(float)
good = noise < 1.0e7  # Masked pixels carry a noise of 1e8.
sigma = np.median(noise[good])

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].imshow(np.arcsinh(data / (3 * sigma)), origin="lower", cmap="magma")
axes[0].set_title("data (arcsinh)")
image = axes[1].imshow(np.where(good, noise, np.nan), origin="lower", vmax=5 * sigma)
axes[1].set_title("noise map (e-/s)")
fig.colorbar(image, ax=axes[1], fraction=0.046)
axes[2].imshow(np.arcsinh(psf / psf.max() * 100), origin="lower", cmap="magma")
axes[2].set_title("PSF (arcsinh)")
for axis in axes:
    axis.set_xticks([])
    axis.set_yticks([])
fig.tight_layout()
plot_path = out_dir / "plots" / "start_here_products.png"
plot_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"Plot saved to: {plot_path}")

"""
The files load straight into **PyAutoLens** with `al.Imaging.from_fits`. Here we check that with
**PyAutoArray**, which takes the same inputs. The pixel scale comes from the record, so it can't
disagree with the data.
"""
try:
    import autoarray as aa
except ImportError:
    aa = None
    print("PyAutoArray is not installed, so loading is skipped. Try `pip install autoarray`.")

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

For F814W, model the mosaic for now. Its data are sound, but its one PSF leaves about 2.7% of a bright
star's peak unexplained away from the lens centre, so treat residuals of that size in a bright core
or a compact image as the PSF, not as new physics.

Where to go next:

- Fit a lens model to an F814W mosaic:
  https://github.com/PyAutoLabs/autolens_workspace/blob/main/scripts/imaging/data_preparation/hst_acs_f814w.py.
- `scripts/hst_acs/step_by_step.py`: the same reduction, one stage at a time.
- `scripts/hst_acs/psf.py`: how the PSF is made, and how to judge it.
- `scripts/hst_acs/dials.py`: the drizzle settings, and what other surveys chose.
- `scripts/hst_acs/individual.py`: the individual exposures, and what stops you modeling them today.
- `scripts/hst_acs/simulator.py`: add a fake lensed arc to real exposures and check it survives.
- `scripts/hst_wfc3_ir/start_here.py`: a filter where the exposures are the product to model.

__Env__ (Developer Only)

ENV: network
"""
