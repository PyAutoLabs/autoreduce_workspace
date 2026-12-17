"""
Step By Step: HST WFC3/IR
=========================

This script walks the WFC3/IR reduction stage by stage, teaching what happens to the data at
each step of the pipeline — as a *delta* against the ACS/WFC reference and the UVIS delta
folder beside this one. The drizzle/noise/PSF/packaging machinery is shared across all HST
channels and documented once in `hst_acs/step_by_step.py`; the UVIS-specific CCD story
(CTE, post-flash, `iref`) is in `hst_wfc3_uvis/step_by_step.py`. Here the focus is the parts
of the pipeline the infrared detector rewrites: the calibration chain that turns
non-destructive ramps into count-rate images, cosmic-ray handling split across two stages,
and what a fine output grid does to the noise.

If you have not read `hst_wfc3_ir/start_here.py`, do that first. It says which product to model
(the individual exposures, not the mosaic) and shows the evidence. This script explains how the
products are made.

__Contents__

- **Imports:** Import the required Python libraries.
- **Paths:** Anchor every path to the workspace root, absolutely.
- **A Different Detector:** HgCdTe, no shutter, and up-the-ramp readout.
- **IR Gotchas:** Persistence, blobs and undersampling.
- **Stage 1, Acquisition:** `_flt` products, `iref` references, and no CTE variant to choose.
- **Stage 2, Calibration:** The `calwf3` IR chain — from ramps to count-rate images.
- **Stage 3, Alignment:** Shared with ACS — cross-references only.
- **Stage 4, Drizzle:** Why `driz_cr` is off on CR-cleaned exposures, and what few dithers mean.
- **Stage 5, Noise:** The shared recipe on data that is already e-/s, with the fine-grid R.
- **Stage 6, PSF and Packaging:** The STScI library PSF, and how saturated stars are dropped.
- **The Reduction:** Run the pipeline and produce the evidence to read.
- **Reading the Evidence:** The WHT-uniformity reading and the per-stage provenance audit.
- **Units and Closure:** Confirm the e-/s contract from the headers and close the noise floor.
- **Wrap Up:** Summary of the script and next steps.

__Imports__

Alongside the **PyAutoReduce** entry points we import the adapter registry (to read the IR
channel's constants rather than hard-code them) and the public noise helpers demonstrated
standalone below.
"""
import json
from pathlib import Path

import numpy as np

from autoreduce import TargetSpec, reduce_target
from autoreduce import instruments
from autoreduce.noise.rms import casertano_r, empirical_background_rms

"""
__Paths__

Reductions read and write real data, so we anchor every path to the workspace root (the folder
containing `scripts/`). **PyAutoReduce** requires absolute paths: its drizzle step changes the
working directory internally, so relative paths would break.
"""
WORKSPACE = Path(__file__).resolve().parents[2]
CACHE_ROOT = WORKSPACE / "cache"      # downloaded exposures + CRDS references (re-used across runs)
OUTPUT_ROOT = WORKSPACE / "output"    # reduced datasets, one folder per target

RA, DEC = 43.188375, 0.666222  # SDSS J0252+0039 — the IR anchor field (see start_here.py).

IR = instruments.get("wfc3_ir")

print(f"wfc3_ir adapter: native {IR.native_scale}\"/pix, recommends {IR.recommended_final_scale}\"/pix")

"""
__A Different Detector__

WFC3/UVIS and ACS/WFC differ in plate scales and reference files; WFC3/IR differs in physics. It
is a HgCdTe photodiode array, not a CCD, and three consequences follow (the WFC3 Data Handbook,
https://hst-docs.stsci.edu/wfc3dhb, is the authoritative reference):

- **No shutter, MULTIACCUM readout.** The detector is read *non-destructively* many times while
  charge accumulates, "up the ramp". Each downloaded exposure is really a fitted slope: signal per
  second, from a whole sequence of reads.
- **Cosmic rays are rejected per exposure.** A hit appears as a jump in a pixel's ramp, so the
  calibration finds and excludes it within a single exposure. A CCD needs several overlapping
  exposures to do the same.
- **No CTE correction, no `_flc`.** No charge is transferred across the detector, so there is
  nothing to correct. The calibrated product is the plain `_flt`, already in electrons per second.

__IR Gotchas__

Keep three things in mind when you judge any WFC3/IR dataset:

- **Persistence:** a bright source observed earlier, even by a previous program, leaves a slowly
  fading afterglow in the pixels it saturated. A ghost arc in your field may be someone else's star
  from two orbits ago.
- **Blobs:** small regions of reduced sensitivity on the channel-select mechanism appear as soft
  dark spots. They are flagged in the DQ arrays and get no weight in the drizzle, so the mosaic has
  a hole there if the dithers never move the target off them.
- **Undersampling:** the native pixels are 0.128" wide and the F160W PSF is barely wider.
  Dithering plus drizzle onto a finer grid recovers some resolution (Fruchter & Hook 2002,
  https://ui.adsabs.harvard.edu/abs/2002PASP..114..144F), and the mosaic looks sharper for it. It
  does not give star cores that a single PSF describes, which is why `start_here.py` recommends
  modeling the exposures.

__Stage 1, Acquisition__

The acquire stage is the shared MAST machinery (`hst_acs/step_by_step.py`, Stage 1): query
the archive, filter to direct program observations — dropping the HAP duplicates, exactly as
demonstrated live in `hst_wfc3_uvis/step_by_step.py` — and download the calibrated exposures
into the per-target cache. The IR deltas:

- The calibrated product is the **`_flt`**, full stop. On the CCD channels you choose the
  CTE-corrected `_flc` over the uncorrected `_flt`; on IR *no CTE correction exists* —
  a HgCdTe array does not clock charge across the detector, so there is nothing to correct
  and no `_flc` variant in the archive. One entire class of systematics (and one entire
  decision) is simply absent.
- Reference files come from CRDS (https://hst-crds.stsci.edu) under the WFC3 environment key
  `iref`, shared with UVIS.

__Stage 2, Calibration__

The `calwf3` IR chain (WFC3 Data Handbook, https://hst-docs.stsci.edu/wfc3dhb; Python
tooling at https://wfc3tools.readthedocs.io) is where the infrared detector rewrites the
rules. Each raw IR exposure is a MULTIACCUM sequence — the detector read non-destructively
many times up the ramp — and calibration turns that sequence into one count-rate image:

- **Reference-pixel correction:** the detector's border pixels are blind to light and track
  the electronic bias level read by read; subtracting them removes drifts a CCD would handle
  with overscan.
- **Zero-read subtraction:** the first read is taken as the ramp's zero point and subtracted,
  removing pedestal structure present before integration effectively began.
- **Non-linearity correction:** HgCdTe pixels respond non-linearly as they fill; each read is
  corrected up to the saturation flag (the effective full well is ~78 ke-).
- **Dark subtraction:** a MULTIACCUM dark matched to the same read sequence is subtracted.
- **Ramp fitting (CRCORR):** the pipeline fits a slope — counts per second — to each pixel's
  reads, and here cosmic rays are caught: a CR hit is a *jump* between two reads, glaringly
  inconsistent with a smooth ramp, so the fit detects the discontinuity, splits the ramp at
  it, and estimates the rate from the clean segments.

The output `_flt` is therefore already in **electrons per second**, already largely
CR-cleaned, with an ERR extension and DQ flags — a fundamentally more processed object than
a CCD `_flt`/`_flc`, which is a single destructive read in electrons.

__Stage 3, Alignment__

Identical to the other HST channels: the pipeline measures how well the exposures agree from the
sources they share, and shifts them when they disagree by more than 0.1 native pixels. On WFC3/IR
that is common; all three SLACS F160W fields it was tested on needed it. See
`hst_acs/step_by_step.py` Stage 3.

__Stage 4, Drizzle__

The combination stage is the shared AstroDrizzle path (https://hst-docs.stsci.edu/drizzpac),
with two points that matter for IR:

- **`driz_cr` is off by default.** The ramp fit has already rejected the cosmic rays, and on this
  undersampled detector the median-stack flagging clips the cores of bright stars. On three
  SLACS F160W fields, switching it off on aligned exposures improved 19 of 21 stars. The cost is
  a little residue the ramp fit missed: one to three small artefacts per 18" cutout, none near
  the lenses. `cr_method="driz_cr"` switches the flagging back on.
- **Few dithers.** A fine grid is filled by exposures that land at different sub-pixel positions.
  This program took four, and the default settings (0.065" pixels, pixfrac 0.8) cover every pixel of
  the cutout. With fewer exposures, check the coverage: packaging refuses a cutout with a pixel
  that no exposure covered, and `final_pixfrac=1.0` or a coarser `final_scale` closes such gaps.

__Stage 5, Noise__

The recipe is the shared HST one (`guides/noise_maps.py`):

    sigma_i = sqrt(k^2 / W_i + max(N_i, 0) / t_exp)

with the Poisson term built from the source counts and the total exposure time, and the
background term from the IVM drizzle weights. Nothing in the formula changes for IR — the
mosaic is in e-/s either way (on CCDs the drizzle's `final_units='cps'` conversion made it
so; on IR the `_flt` arrived that way) — but the drizzle correlation changes a lot, and with it the Casertano **R**. At the
recommended 0.065"/pixel from 0.128" native, the scale ratio s ~ 0.51 is *smaller than the
pixfrac* (0.8), which puts the reduction on the fine-grid branch of the Casertano et al.
(2000, AJ 120, 2747) formula, where correlation grows steeply as the grid refines. Compute
both branches with the public helper:
"""
s = IR.recommended_final_scale / IR.native_scale
PIXFRAC = 0.8  # The TargetSpec default.

print(f"scale ratio s = {s:.3f} (fine-grid branch applies, since s < pixfrac = {PIXFRAC})")
print(f"R at s = 1.0 (native-scale CCD convention): {casertano_r(pixfrac=PIXFRAC, scale_ratio=1.0):.3f}")
print(f"R at s = {s:.3f} (this IR reduction)        : {casertano_r(pixfrac=PIXFRAC, scale_ratio=s):.3f}")

"""
The delivered noise map does not multiply by R. The noise stage measures k on the mosaic's
own blank sky (`TargetSpec.noise_calibration="empirical"`), so the map follows whatever
correlation this grid actually produced; R is recorded as `noise.casertano_r_reference`. If a
modeling analysis is noise-correlation sensitive (e.g. the surface-brightness-anomaly science
behind the UVIS anchor), read the measured correlation in `noise.blank_sky` alongside R.
k was validated on ACS/WFC F814W mosaics only; this is a WFC3 reduction, so read the
`noise.blank_sky` block (number of blocks, `sigma_5`, adjacent-pixel correlation) before trusting
the calibration on your own data.

__Stage 6, PSF and Packaging__

The PSF is the STScI library model for F160W (`psf_backend="stdpsf"`), rendered at the lens
position on every exposure and drizzled like the data. It is not measured from this field's stars.
`psf_backend="epsf"` or `"starred"` builds one from field stars instead; `hst_acs/psf.py` covers
those routes.

Those routes drop saturated stars differently on IR. On ACS and UVIS, a star is dropped when its
peak count rate comes close to the full well. On IR the ramp fit already marks saturated pixels in
the DQ array: bit 256 for full-well saturation and bit 2048 for signal already present in the
zeroth read. Stars that carry those bits are rejected, and no peak cut is applied.

Packaging is shared with every other imaging reduction (`guides/output_contract.py`): a strict
cutout, masked pixels carried in the noise map, and a refusal to ship non-finite noise.

__The Reduction__

Run the same spec as `start_here.py`, so a warm cache makes this fast and the two scripts share one
output folder.
"""
spec = TargetSpec(
    name="j0252+0039_f160w",  # Same name as start_here.py -> shared cache + output.
    ra=RA,  # Target right ascension in degrees.
    dec=DEC,  # Target declination in degrees.
    instrument="wfc3_ir",  # IR adapter: _flt (e-/s), no CTE, native 0.128"/pix.
    filter_name="F160W",
    proposal_ids=("11202",),  # The program that took the exposures.
    frame_products=True,  # Package each exposure for modeling.
    validate_exposures=True,  # Fit the field's stars on the exposures and on the mosaic.
)

print(
    "Running the J0252+0039 F160W reduction (cached exposures re-used if "
    "start_here.py ran first; otherwise the first run downloads from MAST "
    "and takes tens of minutes)..."
)

record = reduce_target(spec, cache_root=CACHE_ROOT, output_root=OUTPUT_ROOT)

out_dir = OUTPUT_ROOT / spec.name

"""
__Reading the Evidence__

The stages are internal to `reduce_target` (a reduction is one declared, reproducible unit),
so the audit runs on the provenance. First the acquisition and instrument blocks — confirm
the `_flt` product path and the exposure count; on a snapshot program expect a *small*
number.
"""
provenance = json.loads((out_dir / "reduction.json").read_text())

print(f"instrument block : {json.dumps(provenance['instrument'], indent=2)}")
print(f"n_exposures      : {provenance['acquire']['n_exposures']}")

"""
Next, the **WHT-uniformity diagnostic**: the RMS of the positive drizzle weights divided by their
median. STScI's rule of thumb is that a value above about 0.2 means the drops are too small for the
dither pattern.

- A well-dithered ACS program at pixfrac 0.8 measures about 0.07: smooth, uniform coverage.
- This field measures about 0.12, higher but acceptable. Four exposures give a less even depth, and
  the noise map shows it.
- Raising pixfrac to 1.0 only lowers it to about 0.11.
"""
print(f"drizzle block    : {json.dumps(provenance['drizzle'], indent=2)}")

"""
The noise block: the recorded `casertano_r_reference` should match the fine-grid
`casertano_r` computed by hand above, `background_scale` is the measured k, and
`empirical_background_rms` is the measured sky RMS
in e-/s. Both helpers are public, so we close the loop on the packaged cutout directly (the
cutout value differs slightly from the recorded full-mosaic value — same estimator,
different footprint):
"""
from astropy.io import fits

data = fits.getdata(out_dir / "data.fits").astype(float)

print(f"noise block                  : {json.dumps(provenance['noise'], indent=2)}")
print(f"R by hand (fine-grid branch) : {casertano_r(pixfrac=PIXFRAC, scale_ratio=s):.4f}")
print(f"empirical sky RMS (cutout)   : {empirical_background_rms(data):.5f} e-/s")

"""
Finally the PSF block — tier, star count, star-source pass — and the package block, whose
`pixel_scale` is what a **PyAutoLens** load consumes. Both contracts are the shared ones
(`hst_acs/psf.py`, `guides/output_contract.py`).
"""
print(f"psf block        : {json.dumps(provenance['psf'], indent=2)}")
print(f"package block    : {json.dumps(provenance['package'], indent=2)}")

"""
__Units and Closure__

Two final pieces of evidence, read straight off the products.

First, units. Stage 2 claimed the IR `_flt` arrives in electrons per second and the pipeline
keeps it that way (`final_units='cps'` is a no-op conversion for IR); the packaged header
should therefore carry `BUNIT` in count-rate units, with the total and per-exposure times
preserved alongside. This is worth checking on *every* dataset you hand to a lens model —
a units mistake at this stage silently rescales every flux the model infers.
"""
with fits.open(out_dir / "data.fits") as hdul:
    header = hdul[0].header

print(f"BUNIT   : {header.get('BUNIT', 'missing')}")
print(f"EXPTIME : {header.get('EXPTIME', 'missing')}")
print(f"TEXPTIME: {header.get('TEXPTIME', 'missing')}")

"""
Second, the noise-floor closure — the same check the UVIS anchor validates against its
published sigma_sky, run here as internal validation (no published IR anchor exists for this
field). In blank sky the noise recipe reduces to about k/sqrt(W), calibrated to `sigma_5`
(the scatter of 5 x 5 pixel sums divided by 5, in `noise.blank_sky`), so the noise map's faint
floor (5th percentile) over `sigma_5` should sit near 1. On a
few-dither IR mosaic expect the agreement to be looser than the UVIS case — the spatially
varying depth that the weight map records genuinely widens the noise distribution — but a
ratio far from unity would mean the noise map and the sky disagree, and that is a reduction
problem, not a statistic to explain away.
"""
noise = fits.getdata(out_dir / "noise_map.fits").astype(float)

sigma_5 = provenance["noise"]["blank_sky"]["sigma_5"]

closure = float(np.nanpercentile(noise, 5)) / sigma_5

print(f"noise floor / sigma_5: {closure:.3f}")

"""
__Wrap Up__

You have now seen the whole IR pipeline at stage resolution: an acquisition with no CTE
decision to make, a calibration chain that fits ramps instead of reading charge — rejecting
cosmic rays per exposure and delivering `_flt` files already in e-/s — a drizzle stage that
leaves cosmic rays to the ramp fit, a noise stage whose only IR novelty is the larger fine-grid R,
and the diagnostics (WHT uniformity, R, blank-sky noise) to read on your own data.

The following locations of the workspace are good places to checkout next:

- `scripts/hst_wfc3_ir/start_here.py`: which product to model, and the evidence.
- `scripts/hst_wfc3_ir/individual.py`: what is in each exposure's folder, and how to use it.
- `scripts/hst_acs/step_by_step.py`: the shared stage-by-stage reference (alignment,
  drizzle, PSF, packaging) this script deltas against.
- `scripts/hst_wfc3_uvis/step_by_step.py`: the CCD sibling — CTE, post-flash and the live
  MAST discovery idiom that works for both channels.
- `scripts/guides/noise_maps.py`: the noise recipe and both Casertano branches, derived.

__Env__ (Developer Only)

ENV: network
"""
