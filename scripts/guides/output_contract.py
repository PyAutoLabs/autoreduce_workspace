"""
Guides: The Output Contract
===========================

Every **PyAutoReduce** reduction writes one folder, `output/<target>/`. To see how a dataset was
reduced, and how good its PSF is on stars, you open two files in it:

- `reduction.png`: one quality sheet. The data, noise map, signal-to-noise, weight map, exposure
  footprints, the PSF, star stamps with their PSF model and residual, and blank sky against the
  noise map.
- `reduction.md`: the written report. It starts with how far this kind of reduction is proven
  (the maturity status of the instrument and filter), then a summary, the settings that differ
  from the defaults, any warnings, and what each stage did.

Everything else in the folder is for code: the FITS products a lens model loads, and
`reduction.json`, the full machine record both files are made from. This guide walks the two
files first, then each product, then the record.

This is a runnable script that operates on the output of `scripts/hst_acs/start_here.py`, the SLACS
J0008-0004 HST/ACS reduction. It needs no network itself: if you have not run `start_here.py`
yet, it prints a pointer and exits cleanly, and the prose still reads as documentation.

__Contents__

- **Imports:** Import the standard libraries and the **PyAutoReduce** pieces we use.
- **Paths:** Anchor to the workspace root and check the `start_here.py` output exists.
- **Open These Two Files:** `reduction.png` and `reduction.md`, and what each one holds.
- **The Dataset Folder:** Every file and folder a reduction leaves behind.
- **data.fits:** The science cutout: WCS, units (electrons/second vs MJy/sr), header keywords, and the strict-coverage cutout rule.
- **noise_map.fits:** The matching RMS map and the masked-by-noise convention (bad pixels carry noise 1e8, data zeroed).
- **weight.fits:** The weight (coverage) map on the same grid as the data.
- **psf.fits vs psf_full.fits:** Compact kernel for convolution vs extended wings, and the drizzled-PSF invariant.
- **reduction.json:** The machine record, block by block.
- **work/ and keep_work:** The working files, deleted after a successful reduction unless you keep them.
- **Regenerating The Pair:** `autoreduce.report(path)` rewrites both files without reducing again.
- **Frame Products:** The opt-in per-exposure tree, with its own `reduction.png` and `reduction.md`.
- **The Visibility Triplet:** What the contract becomes for ALMA: three `(N_vis, 2)` arrays.
- **Loading The Products:** `aa.Imaging.from_fits` with `orientation="wcs"`, guarded.
- **Wrap Up:** Summary and good places to checkout next.

__Imports__

Alongside the standard FITS libraries we import `autoreduce` itself, for `autoreduce.report`, and
`MASKED_NOISE_VALUE` from its public noise module: the sentinel the masked-by-noise convention is
built on.
"""

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import autoreduce
from autoreduce.noise.rms import MASKED_NOISE_VALUE

"""
__Paths__

We anchor to the workspace root and point at the dataset `scripts/hst_acs/start_here.py` produces. The
guard below keeps this guide honest: it never fabricates products, so without the `start_here.py`
output on disk there is nothing to inspect and we exit cleanly.
"""
WORKSPACE = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = WORKSPACE / "output"

TARGET = "slacs0008-0004"
out_dir = OUTPUT_ROOT / TARGET

if not (out_dir / "reduction.json").exists():
    print(
        f"No reduction found at {out_dir}.\n"
        "Run `python scripts/hst_acs/start_here.py` first (network + pyautoreduce[hst] required) — "
        "it produces the SLACS J0008-0004 dataset this guide inspects.\n"
        "Exiting cleanly; the prose in this file still reads as documentation."
    )
    sys.exit(0)

record = json.loads((out_dir / "reduction.json").read_text())

"""
__Open These Two Files__

Start here whenever you meet a reduced dataset, yours or someone else's.

**`reduction.png`** is the one picture to look at. Its panels answer the questions you would
otherwise ask of the FITS files one by one:

- **Data, noise map and signal-to-noise**, so you can see the lens and how deep the image is.
- **Weight map and exposure footprints**, so you can see where coverage is thinner (chip gaps,
  dithers, edges) and which exposures cover the target.
- **The PSF**, and **star stamps** showing each test star, the PSF model fitted to it and the
  residual. Clean residuals are the quickest sign the PSF is good enough to model with.
- **Blank sky against the noise map**, so you can check the noise map matches the real scatter.

**`reduction.md`** is the written report, in this order:

- **How far this kind of reduction is proven:** the maturity status of this instrument and
  filter, first, so you know how much to trust the rest.
- **At a glance:** the headline numbers, including the star tests of the PSF.
- **Settings that differ from the defaults**, and any **warnings**.
- **What each stage did:** acquire, align, drizzle, noise map, PSF, star tests, package (and
  frames, when you asked for them).
- **All settings**, what happened to the working files, and the software versions.

Both are made from `reduction.json` at the end of every reduction. Below we check they are there
and print the start of the report.
"""
png_path = out_dir / "reduction.png"
md_path = out_dir / "reduction.md"

for path in (png_path, md_path):
    print(f"{path.name}: {'present' if path.exists() else 'missing'} ({path})")

if md_path.exists():
    print("\nThe start of reduction.md:\n")
    print("\n".join(md_path.read_text(encoding="utf-8").splitlines()[:25]))
else:
    print(
        "This reduction is older than the two files. The Regenerating The Pair section below "
        "writes them from its reduction.json."
    )

"""
__The Dataset Folder__

Everything a reduction leaves in `output/<target>/`, the same for every imaging instrument in
the workspace:

- `reduction.png` and `reduction.md`: the two files for you to open (above).
- `data.fits`: float32 science cutout at the modeling pixel scale, WCS intact.
- `noise_map.fits`: the matching per-pixel RMS, correlated noise accounted for, masked pixels at 1e8.
- `psf.fits`: compact (default 21x21) unit-normalised PSF for fit convolution.
- `psf_full.fits`: extended (default 61x61) PSF carrying the wings.
- `weight.fits`: the weight (coverage) map, on the same grid as `data.fits`.
- `reduction.json`: the machine record (whose content `reduce_target` also returns).
- `validation/`: the star stamps behind the star tests, drawn on `reduction.png`.
- `frames/`: only when you asked for frame products, with their own `reduction.png` and `reduction.md`.
- `work/`: only when you set `keep_work=True`.

The `package` block of the record lists exactly which products shipped. On a Keck tier-A
reduction, for example, you would also see `psf_candidate_<i>.fits` epoch candidates here, and
with `frame_products=True` a `frames/manifest.json` entry.
"""
print(f"Products shipped for {TARGET}: {record['package']['products']}")
print(f"Everything in {out_dir.name}/: {sorted(p.name for p in out_dir.iterdir())}")

"""
__data.fits__

The science cutout. Three promises the header makes, and why each matters for modeling:

**Units.** `BUNIT` records the pixel units. For HST and Keck reductions this is electrons/second
(the drizzle combines in `cps` units), which is what **PyAutoLens** assumes when computing
physical quantities like magnitudes. JWST is the deliberate exception: NIRCam mosaics stay in
their native surface-brightness units of MJy/sr — flux work then goes through the pixel area,
and the `jwst_nircam` scripts spell out the conversion. Never assume; read `BUNIT` (or
`package.data_units` in the record).

**WCS.** The cutout keeps its world coordinate system, so the products remain on-sky addressable
— you can overlay catalogues, cross-match with survey cutouts, or check the target's position.
This is a deliberate deviation from legacy lens-modeling cutouts, whose stripped headers made
that impossible.

**Exposure metadata.** `EXPTIME`/`TEXPTIME`, `FILTER`, `INSTRUME` and `TELESCOP` ride along, so a
dataset found on disk two years from now identifies itself.

One packaging rule worth knowing: the cutout is taken in strict-coverage mode — if the requested
`cutout_shape` extends off the drizzled mosaic, packaging *raises* rather than padding with
garbage. Size the cutout to the coverage, not the other way round.
"""
data_hdu = fits.open(out_dir / "data.fits")[0]
data = data_hdu.data.astype(float)
header = data_hdu.header

print(f"data.fits shape: {data.shape}, dtype float32 on disk")
for key in ("BUNIT", "EXPTIME", "FILTER", "INSTRUME", "TELESCOP"):
    if key in header:
        print(f"  {key:8s} = {header[key]}")

wcs = WCS(header)
centre_world = wcs.pixel_to_world(data.shape[1] // 2, data.shape[0] // 2)
print(f"  Cutout centre on sky: {centre_world.to_string('decimal')} (deg)")

"""
__noise_map.fits__

The per-pixel RMS matching `data.fits` — the same shape, the same units, and with the drizzle's
correlated noise already accounted for. How depends on the instrument: on HST the background
level is measured on the mosaic's own blank sky (`TargetSpec.noise_calibration="empirical"`,
the default), and the Casertano factor R is recorded as a reference only; the Keck and JWST
noise maps are multiplied by R. The full derivation and closure checks live in
`scripts/guides/noise_maps.py`.

The convention that saves you a mask file downstream is **masked-by-noise**: any pixel the
pipeline rejected (an isolated dead or fully-rejected pixel in the resampled stack) is shipped
with its noise set to `MASKED_NOISE_VALUE` = 1e8 and its data zeroed. A chi-squared then ignores
those pixels automatically — no separate mask FITS, no mask surgery in **PyAutoLens**.

The policy behind it is deliberately strict, and recorded in the `bad_pixel_policy` block of the
record: only *isolated* bad pixels may be masked, never more than 0.5% of the cutout, and
never within 1.5" of the target — a structured defect, a bad fraction, or a bad pixel on the lens
itself fails the reduction loudly instead. Masking is a convenience for scattered singletons, not
a licence to paper over a broken reduction.
"""
noise_map = fits.getdata(out_dir / "noise_map.fits").astype(float)

masked = noise_map >= MASKED_NOISE_VALUE
print(f"noise_map.fits shape: {noise_map.shape}")
print(f"  Masked-by-noise pixels (noise = {MASKED_NOISE_VALUE:.0e}): {int(masked.sum())}")
print(f"  Data zeroed at every masked pixel: {bool(np.all(data[masked] == 0.0))}")
print(f"  Physical noise range: {noise_map[~masked].min():.3e} - {noise_map[~masked].max():.3e}")
print(f"  bad_pixel_policy block: {json.dumps(record['bad_pixel_policy'], indent=2)}")

"""
__weight.fits__

The weight map from the combine, cut to the same grid and WCS as `data.fits`. It is high where
many exposures overlap and low in chip gaps, at dither edges and where pixels were rejected. You
do not need it to fit a model: `noise_map.fits` already accounts for coverage. It is there so you
can see why the noise is higher in one part of the image than another, and it is drawn on
`reduction.png`.

A reduction made before `weight.fits` existed simply does not have it, so we check first.
"""
weight_path = out_dir / "weight.fits"
if weight_path.exists():
    weight_map = fits.getdata(weight_path).astype(float)
    print(f"weight.fits shape: {weight_map.shape} (same as data.fits: {weight_map.shape == data.shape})")
    print(f"  Weight range: {weight_map.min():.3e} - {weight_map.max():.3e}")
else:
    print("No weight.fits: this reduction was made before the weight map was shipped.")

"""
__psf.fits vs psf_full.fits__

Two PSFs ship with every imaging reduction, and the split is about convolution cost versus wing
science:

- `psf.fits` (default 21x21) is the compact kernel for fit convolution. Convolution cost scales
  with kernel area, and 21x21 captures the great majority of the blurring for these instruments
  — the size **PyAutoLens**'s data standards recommend.
- `psf_full.fits` (default 61x61) carries the extended wings, for science where scattered light
  at larger radii matters (bright-deflector contamination, photometry checks). Fit with the
  compact one; consult the full one.

Both are odd-shaped (so the PSF has a centre pixel — an even kernel shifts every model image by
half a pixel) and unit-normalised (so convolution conserves flux).

The invariant behind them is the one to remember: **the delivered PSF is the drizzled PSF**. The
star images it was built from went through the same kernel, pixfrac, scale and rotation as the
science mosaic, so the kernel describes the blurring actually present in `data.fits`. A PSF
processed differently from its data — however carefully made — describes a different image. (The
precedent runs deep: SLACS processed its Tiny Tim PSFs through the identical rectification as its
science frames; see Bolton et al. 2008, https://arxiv.org/abs/0805.1931.)
"""
psf = fits.getdata(out_dir / "psf.fits").astype(float)
psf_full = fits.getdata(out_dir / "psf_full.fits").astype(float)

for name, kernel in (("psf.fits", psf), ("psf_full.fits", psf_full)):
    ny, nx = kernel.shape
    peak = np.unravel_index(np.argmax(kernel), kernel.shape)
    print(
        f"{name}: shape {kernel.shape} (odd: {ny % 2 == 1 and nx % 2 == 1}), "
        f"sum = {kernel.sum():.6f}, peak at {peak} (centre: {(ny // 2, nx // 2)})"
    )

"""
__reduction.json__

The machine record: the reduction's lab notebook, and the same dictionary `reduce_target`
returned. `reduction.png` and `reduction.md` are made from it, so read those first; come here when
code needs a number, or when you want every detail. It answers, block by block, every "what
exactly produced this dataset?" question:

- **Envelope** — `written_at` and the software versions (autoreduce and the instrument stack)
  that produced the dataset. Reproducibility starts here: the pipeline is a pure function of
  spec + archive *given* these versions.
- **`target`** — the full `TargetSpec` as declared, every dial included. The spec is the
  reduction; this block is the reduction's definition.
- **`instrument`** — the adapter key (here `acs_wfc`).
- **`acquire`** — which exposures, from where: proposal/exposure identities and `n_exposures`.
  An audit of the stack starts by checking nothing unexpected joined it. For HST, each chip in
  `exposure_facts` also records the sky measured on it (`sky_measured`, `sky_scatter`) beside
  the header's `MDRIZSKY`, which by then holds the sky the science drizzle subtracted.
- **`align`** — the astrometric story. The HST pipeline starts from the archive's Gaia-tied WCS,
  measures how well the exposures agree from the sources they share, and shifts them only when
  they disagree by more than `alignment_tolerance_pix`. The offsets and the decision are recorded.
- **`centring`** — how far the lens light is from the cutout's centre, and whether that could be
  measured.
- **`drizzle`** — the combine: the resolved dial set, the weight-uniformity diagnostic (with its
  0.2 rule-of-thumb limit and verdict), the `correlated_noise_factor` R, and the CR method.
- **`noise`** — the recipe string (construction for HST/Keck, propagated-ERR for JWST), R again,
  the exposure time, and the empirical blank-sky RMS closure number.
- **`psf`** — method, stars used, and which drizzle pass fed star finding (`star_source_pass`).
- **`validation`** — the star tests: how well the PSF fits stars it was and was not built from.
  The stamps themselves are in `validation/`.
- **`bad_pixel_policy`** — how many pixels the masked-by-noise convention touched, and where.
- **`package`** — the shipped products, `cutout_shape`, `pixel_scale` and `data_units`: the
  three numbers a modeling script needs, read from the record rather than remembered.
- **`report`** — which of `reduction.png` and `reduction.md` were written, or the error if the
  report failed. A failed report never fails the reduction.

(On other paths, extra blocks appear in the same spirit: `calibrate`/`sky` for Keck's ground
stages, `inject` when synthetic-source injection ran, `frames` for frame products.)
"""
print(f"reduction.json blocks: {sorted(record.keys())}")
print(json.dumps(record["drizzle"], indent=2, default=str)[:1200])

"""
__work/ and keep_work__

While it runs, a reduction keeps its working files (intermediate mosaics, star lists, the inputs
to each stage) in `output/<target>/work/`. Once the reduction succeeds, `work/` is deleted:
everything worth keeping is already in the products and the record, and `work/` is by far the
largest thing in the folder.

To keep it, for example to inspect the full drizzled mosaic, set `keep_work=True` on the
`TargetSpec`. The working files section of `reduction.md` says which happened. A reduction that
fails leaves `work/` in place, so you can see where it stopped.
"""
print(f"work/ present: {(out_dir / 'work').is_dir()}, keep_work = {record['target'].get('keep_work', 'not recorded')}")

"""
__Regenerating The Pair__

`autoreduce.report(path)` writes `reduction.png` and `reduction.md` again from the folder's
`reduction.json`, without reducing again. Use it on a dataset reduced before the two files
existed, or after updating **PyAutoReduce** to get the newest report. It also writes the
`frames/` pair when frame products are present, and returns the paths it wrote.

So this guide does not rewrite your files on every run, we only call it when the pair is
missing. Call it yourself whenever you like.
"""
if not (png_path.exists() and md_path.exists()):
    written = autoreduce.report(out_dir)
    print(f"Wrote: {written}")
else:
    print(f"Both files present. To rewrite them: autoreduce.report({str(out_dir)!r})")

"""
__Frame Products__

Setting `frame_products=True` on a `TargetSpec` (HST, JWST and Keck) adds a second, parallel
output tree: every calibrated exposure chip packaged as its own modeling-ready dataset at
*native* pixel scale, under `output/<target>/frames/`:

- `frames/manifest.json` — the index (it records its own schema `version`): the frame cutout shape, native scale,
  data units, CR method, DQ semantics, and — per frame — the target's pixel position with the
  measured registration residuals and a reliability flag.
- `frames/<rootname>_chip<EXTVER>/` — per frame: `data.fits`, `noise_map.fits`, `dq.fits`,
  `cr_mask.fits`, and (with per-frame PSFs) `psf.fits`/`psf_full.fits`. With the STScI library
  PSF, the HST default, also `psf_oversampled.fits`: 4 samples per native pixel.
- `frames/reduction.png` and `frames/reduction.md` — the same pair for the frames: each chip's
  data and PSF, and how the frames were registered.

Why bother? Nothing in a native frame was resampled — so its noise is *uncorrelated* and needs no
Casertano factor, at the price of modeling several frames jointly instead of one mosaic. The
`individual.py` scripts (`scripts/hst_acs/individual.py`, `scripts/jwst_nircam/individual.py`)
walk the trade in full; the Keck variant differs honestly (outlier masks instead of DQ/CR files,
offset-based rather than WCS registration).

The default reduction above did not request frames, so we just report their absence.
"""
frames_manifest = out_dir / "frames" / "manifest.json"
if frames_manifest.exists():
    manifest = json.loads(frames_manifest.read_text())
    print(f"Frame products present: manifest version {manifest.get('version')}")
else:
    print("No frame products (frame_products=False for this reduction) — see individual.py scripts.")

"""
__The Visibility Triplet__

For ALMA the contract changes shape, because the modeling-ready dataset is not an image at all:
fitting interferometer data in the uv-plane keeps the noise independent and the likelihood
well-defined, so the products are the calibrated visibilities themselves —

- `data.fits` — the complex visibilities as an `(N_vis, 2)` array of (real, imaginary).
- `uv_wavelengths.fits` — the `(N_vis, 2)` baseline coordinates (u, v) in wavelengths.
- `noise_map.fits` — the `(N_vis, 2)` per-visibility sigma, derived as 1/sqrt(weight) — and with
  **no** Casertano factor, because nothing was resampled.

Diagnostic sidecars (antennas, scans, times, frequencies per spectral window) ride along, and the
triplet loads with `al.Interferometer.from_fits`. The `scripts/alma/` folder owns this branch.

__Loading The Products__

The contract's whole purpose: the products load directly, with the pixel scale read from the
record. The check below uses **PyAutoArray** with `orientation="wcs"`, so each file's WCS
sets the row order and the dataset comes out north up. **PyAutoLens** and **PyAutoGalaxy**
load the same files (`al.Imaging.from_fits`; see https://github.com/PyAutoLabs/autolens_workspace/blob/main/scripts/imaging/start_here.py).
The import is guarded — **PyAutoReduce** never depends on the modeling stack.
"""
try:
    import autoarray as aa
except ImportError:
    aa = None
    print(
        "PyAutoArray is not installed (pip install autoarray) — skipping the loading check. "
        "The products above are complete and ready for any machine that has it."
    )

if aa is not None:
    dataset = aa.Imaging.from_fits(
        data_path=out_dir / "data.fits",
        noise_map_path=out_dir / "noise_map.fits",
        psf_path=out_dir / "psf.fits",
        pixel_scales=record["package"]["pixel_scale"],
        orientation="wcs",  # north up: the default, kept explicit for the "native" config option.
    )
    print(
        f"Loaded {TARGET} north-up with PyAutoArray: shape {dataset.data.shape_native} at "
        f"{dataset.pixel_scales} arcsec/pix — no further data preparation needed."
    )

"""
__Wrap Up__

The contract in one breath: open `reduction.png` and `reduction.md` to see how a dataset was
reduced and how good its PSF is on stars. The FITS files load straight into **PyAutoLens**, with
conventions (masked-by-noise, odd unit-normalised drizzle-consistent PSFs, strict-coverage
cutouts) that remove every downstream preparation step, and `reduction.json` makes the whole
reduction auditable. Every instrument folder in this workspace ships this same contract; only the
physics that fills it changes.

The following locations of the workspace are good places to checkout next:

- `scripts/guides/noise_maps.py`: how `noise_map.fits` is constructed, and the closure checks that validate it.
- `scripts/guides/target_spec.py`: the declaration that produced everything this guide inspected.
- `scripts/hst_acs/individual.py`: the frame-products tree in practice.
- `scripts/alma/start_here.py`: the visibility triplet in practice.
- `autolens_workspace/scripts/imaging/data_preparation/start_here.py`: the modeling-side statement of these same standards.

This guide itself needs no network — it reads whatever `scripts/hst_acs/start_here.py` already produced,
and exits cleanly when that output is absent.
"""
