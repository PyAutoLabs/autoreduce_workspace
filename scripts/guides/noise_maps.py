"""
Guides: Noise Maps
==================

The noise map gets less attention than any other product of a reduction, yet your science
depends on it most: every chi-squared and every Bayesian evidence **PyAutoLens** computes trusts
it completely. This guide covers:

- the noise recipe for each data domain;
- why drizzled noise is correlated, and the Casertano factor that describes it;
- how **PyAutoReduce** measures the HST noise level on blank sky (`TargetSpec.noise_calibration`);
- the closure check that validates a finished noise map;
- how the result compares with the legacy SLACS noise maps.

Almost everything here runs offline. The noise helpers are pure functions, so the guide
demonstrates them on synthetic arrays. Only the final closure section reads real data (the
output of `scripts/hst_acs/start_here.py`), and it is skipped if that output is missing, so the script
always runs to the end.

__Contents__

- **Why Chi-Squared Cares:** A pixel likelihood assumes independent Gaussian noise, and resampling breaks that assumption.
- **Imports:** The public noise helpers and the instrument adapters.
- **The Recipes Per Domain:** HST measures its noise level on blank sky; Keck constructs, JWST reads and ALMA weights.
- **The Casertano Factor:** `casertano_r` across pixfrac values, including the fine-grid branch.
- **Measuring The Noise Level On Blank Sky:** `measure_background_scale` on synthetic correlated noise, and the three `noise_calibration` modes.
- **A Synthetic Construction:** `noise_map_from` on a toy mosaic.
- **The Masked-By-Noise Convention:** Bad pixels carry noise 1e8 so the likelihood ignores them.
- **Blank-Sky Closure:** Check a noise map against the sky it ships with, first on synthetic data and then on the real SLACS reduction if it exists.
- **A Few Per Cent Above Legacy:** How the calibrated maps compare with the legacy SLACS ones, and why the old recipe ran about 23% high.
- **Wrap Up:** Summary and good places to checkout next.

__Why Chi-Squared Cares__

A pixel-level likelihood is built on one assumption: that the noise map gives the RMS of
*independent* Gaussian noise in each pixel. Under that assumption chi-squared is calibrated,
posterior widths mean what they claim, and Bayesian evidence comparisons between lens models are
fair. Pixelized source reconstructions, the main tool for detecting substructure, depend on it
most of all.

Image resampling breaks the assumption. Drizzle (Fruchter & Hook 2002, PASP 114, 144,
https://ui.adsabs.harvard.edu/abs/2002PASP..114..144F) shares each input pixel among several
output pixels, so neighbouring output pixels carry common noise. The scatter of a single pixel
therefore *understates* the uncertainty of any structure larger than a pixel. The canonical
treatment is Casertano et al. (2000, AJ 120, 2747), whose appendix derives a scalar ratio R
between the noise of large-scale structure and the per-pixel RMS as a function of the drizzle
geometry; the DrizzlePac Handbook (https://hst-docs.stsci.edu/drizzpac, section 3.4) carries the
same analysis.

The lensing literature takes this seriously. The SL2S survey drizzled preserving native
orientation and pixel scale *explicitly* to avoid correlated noise (Gavazzi et al. 2012,
https://arxiv.org/abs/1202.3852); Bayer et al. treat drizzle-correlated noise explicitly in their
lens-modeling error budgets (https://arxiv.org/abs/1803.05952,
https://arxiv.org/abs/2302.00480).

For HST, **PyAutoReduce** does not apply a predicted factor. It *measures* the noise level of
the mosaic on blank sky, on 5 x 5 pixel scales, and scales the weight-map noise to match
(`TargetSpec.noise_calibration="empirical"`, the default). The section on measuring the noise
level below explains why. Two options avoid correlated noise altogether: per-exposure frame
products (nothing resampled; see the `individual.py` scripts) and the ALMA visibility branch
(fit in the uv-plane, where the noise is independent by construction).

__Imports__

The noise helpers are public **PyAutoReduce** API: `noise_map_from` is the construction recipe,
`measure_background_scale` the blank-sky measurement, `casertano_r` the analytic correlation
factor, `empirical_background_rms` the sigma-clipped sky RMS and `MASKED_NOISE_VALUE` the
masking sentinel. The instrument adapters supply the scale ratios the Casertano factor depends
on.
"""

import json
from pathlib import Path

import numpy as np

from autoreduce import instruments
from autoreduce.noise.rms import (
    MASKED_NOISE_VALUE,
    NOISE_CALIBRATIONS,
    casertano_r,
    empirical_background_rms,
    measure_background_scale,
    noise_map_from,
)

"""
__The Recipes Per Domain__

Each data domain gets one recipe, chosen by what the upstream pipeline reliably provides:

- **HST: construct, with a measured background scale.** AstroDrizzle emits a science mosaic
  (e-/s) and an inverse-variance (IVM) weight map W, so the pipeline constructs the RMS itself:

      sigma_i = sqrt( k^2 / W_i  +  max(sci_i - S, 0) / t_exp )

  The first term is the background variance encoded in the weight map, scaled by k, a single
  number measured on the mosaic's own blank sky (next sections). The second is the source's
  Poisson noise. S is the sky level left in the mosaic after sky subtraction, the median of the same
  blank sky, so leftover sky isn't counted as source. The term is floored at zero so that negative
  sky fluctuations add nothing. Without k and S this is the recipe of Bayer et al. (https://arxiv.org/abs/1803.05952, section 3.1).

- **Keck: construct, with the Casertano R.** The NIRC2 shift-and-add combine also emits a
  mosaic and an IVM weight, and its noise map is still R * sqrt(max(sci, 0) / t_exp + 1 / W),
  with R from `casertano_r`. The blank-sky calibration has not been carried over to Keck.

- **JWST: read, don't construct.** The calwebb_image3 resample step already propagates a full
  ERR array (Poisson + read noise + flat) through the drizzle, so the pipeline *reads* it and
  applies the Casertano R. Reconstructing what the observatory pipeline already did well would
  only add ways to be wrong. A consistency block guards against trusting a broken ERR.

- **ALMA: weights.** Each visibility carries a weight nominally equal to 1/sigma^2, so the
  per-visibility noise is sigma = 1/sqrt(weight), with **no** correlation factor, because nothing
  is resampled in the uv-plane. Whether archival weights are correctly scaled is a separate
  question: the uv-plane literature routinely recalibrates them against the visibility scatter
  (e.g. Hezaveh et al. 2016, https://arxiv.org/abs/1601.01388, section 2).
  `scripts/alma/step_by_step.py` covers it.

__The Casertano Factor__

`casertano_r(pixfrac, scale_ratio)` returns R for a drizzle with drop size `pixfrac` (p) onto an
output grid `scale_ratio` (s) times the native pixel. Two limits anchor the intuition: p = 1 at
s = 1 is plain shift-and-add, the most correlated case (R = 1.5); shrinking the drops toward
interlacing (p -> 0) removes the sharing and R -> 1.

R describes how correlated a drizzled mosaic is: on three real ACS F814W mosaics at the SLACS
settings (pixfrac 0.8, s = 1, R = 1.364) the measured ratio of 5 x 5 block noise to pixel RMS
was 1.37 to 1.39. The table below is the trade every HST reduction navigates at native output
scale (s = 1), the same numbers the `scripts/hst_acs/dials.py` trade study explores:
"""
print("Casertano R at s = 1.0 (output grid = native pixels):")
for pixfrac in (1.0, 0.8, 0.6, 0.4):
    print(f"  pixfrac {pixfrac:.1f}  ->  R = {casertano_r(pixfrac, 1.0):.3f}")

"""
Reading it: smaller drops correlate less (pixfrac 0.6 gives R = 1.25 against 1.36 at 0.8), but
they need a dither pattern rich enough to fill the coverage. The weight-uniformity diagnostic in
every provenance record checks exactly this: an RMS/median of the weight map above ~0.2 means
the drops are too small for the dithers.

There is a second branch worth respecting: when the output grid is *finer* than the drop
(s < p), correlation grows quickly. WFC3/IR reductions are in this fine-grid regime, because
the undersampled 0.128" native pixels are typically drizzled to ~0.065". The adapters carry the
native scales, so we can compute the real case:
"""
ir = instruments.get("wfc3_ir")
s_ir = ir.scale_ratio(ir.recommended_final_scale)  # s = 0.065 / 0.128
print(
    f"WFC3/IR at its recommended {ir.recommended_final_scale}\"/pix "
    f"(native {ir.native_scale}\"/pix, s = {s_ir:.3f}):"
)
for pixfrac in (1.0, 0.8):
    print(f"  pixfrac {pixfrac:.1f}  ->  R = {casertano_r(pixfrac, s_ir):.3f}")

"""
R well above the s = 1 values is the cost of recovering resolution from undersampled pixels.
A mosaic needs a noise map that accounts for it. For F160W there is a better option: model the
individual exposures, which are not resampled at all (`scripts/hst_wfc3_ir/start_here.py`).

Every HST reduction records R in `reduction.json` as `drizzle.correlated_noise_factor` and
`noise.casertano_r_reference`. In the default mode R is a reference value only; it is not
applied to the noise map.

__Measuring The Noise Level On Blank Sky__

Why not simply multiply the weight-map noise by R, as the recipe once did? Because the AstroDrizzle
IVM weight is not the per-pixel scatter of the output mosaic. On the three ACS F814W mosaics,
`1/sqrt(W)` sat 1.21 to 1.27 times above the blank-sky pixel RMS: the weight map already
carries most of the correlation, and R x IVM counts it twice. Those maps came out about 23%
above the measured noise, which made every chi-squared about 1.5 times too small.

So the default mode measures the noise instead. `measure_background_scale` masks sources and
the region within 6" of the lens, splits the remaining sky into 20 x 20 pixel blocks of near-uniform
weight, and in each block compares two numbers:

- `sigma_5`: the standard deviation of 5 x 5 pixel sums, divided by 5. This is the noise of an
  uncorrelated map that would give the same scatter on 5 x 5 pixel scales, the scales on which
  lensed arcs are fitted.
- the RMS of `1/sqrt(W)` over the same block.

It pools the ratio over all clean blocks into one number, k (`background_scale`), so that
`k / sqrt(W)` equals `sigma_5` on blank sky. If fewer than 200 clean blocks remain it raises
`InsufficientBlankSkyError`, whose message names `noise_calibration="ivm"` as the explicit
opt-out; it never falls back silently.

We can check the estimator on synthetic correlated noise. Smoothing white noise with a small
kernel mimics a drizzle (this kernel gives an adjacent-pixel correlation of about 0.2, close to
the real ACS mosaics). We give the weight map the *pixel* variance, so k should recover the
ratio of 5 x 5 block noise to pixel RMS, measured directly on the whole field:
"""
rng = np.random.default_rng(3)

from scipy.ndimage import convolve

field_shape = (500, 500)
kernel = np.array([[0.02, 0.1, 0.02], [0.1, 1.0, 0.1], [0.02, 0.1, 0.02]])
sky = convolve(rng.normal(0.0, 1.0, field_shape), kernel, mode="wrap")
sky *= 0.005 / sky.std()  # pixel RMS 0.005 e-/s
wht_field = np.full(field_shape, 1.0 / 0.005**2)  # weight = 1 / pixel variance

sums5 = sky[:500, :500].reshape(100, 5, 100, 5).sum(axis=(1, 3))
truth = float(sums5.std() / 5 / sky.std())

blank_sky = measure_background_scale(
    sky, wht_field, target_xy=(250.0, 250.0), pixel_scale=0.05
)
print(f"sigma_5 / pixel RMS, whole field     : {truth:.3f}")
print(f"k from measure_background_scale      : {blank_sky['background_scale']:.3f}")
print(f"clean 20 x 20 blocks used            : {blank_sky['n_blocks']}")
print(f"adjacent-pixel correlation (x, y)    : "
      f"{blank_sky['adjacent_corr_x']:.3f}, {blank_sky['adjacent_corr_y']:.3f}")

"""
The two agree to about a per cent. Here k comes out close to R, because this synthetic weight
map is exactly the pixel variance. On the real ACS F814W mosaics k was 1.13, 1.17 and 1.10 for
the three lenses, well below R = 1.364, because the AstroDrizzle weight map already carries
most of the correlation.

The dictionary also records `sigma_10` and an autocorrelation cross-check, all written to
`reduction.json` under `noise.blank_sky`. The noise on scales larger than 5 pixels keeps rising
(`sigma_10` is above `sigma_5`). That rise comes from background structure (faint sources, sky,
flat-field residuals), which a per-pixel noise map should not absorb, so it is recorded but not
calibrated to.

`TargetSpec.noise_calibration` chooses how the HST map uses all this:
"""
print(f"noise_calibration modes: {NOISE_CALIBRATIONS}")

"""
- `"empirical"` (default): `sqrt(k^2/W + max(sci - S,0)/t)` with k and S measured as above.
- `"ivm"`: k = 1 and no R, the plain weight-map noise (about 11% below `sigma_5` on ACS F814W).
  Use it when a field has too little blank sky to measure k.
- `"ivm_times_r"`: the old `R * sqrt(max(sci,0)/t + 1/W)`, kept so existing datasets can be
  re-derived bit for bit.

`noise.correlated_noise_factor` in `reduction.json` is the factor *applied* to the map: 1.0
unless the mode is `"ivm_times_r"`.

The calibration was validated on three ACS/WFC F814W SLACS mosaics (four ~525 s exposures,
pixfrac 0.8, 0.05"). The method measures each mosaic's own noise, so it should carry over to
other exposure times and lenses, but it has not yet been checked on WFC3/UVIS or WFC3/IR data.
Check `noise.blank_sky` in the record of any new reduction.

__A Synthetic Construction__

The recipe is a pure function, so we can watch it work on a toy mosaic: flat sky with a bright
source, a uniform weight map and 1000 seconds of exposure, at the SLACS settings.
"""
shape = (61, 61)
sigma_sky = 0.005                                   # e-/s background RMS
exptime = 1000.0                                    # seconds
wht = np.full(shape, 1.0 / sigma_sky**2)            # IVM weight: inverse background variance
sci = rng.normal(0.0, sigma_sky, shape)             # blank sky ...
sci[28:33, 28:33] += 5.0                            # ... plus a bright source (e-/s)

k = blank_sky["background_scale"]

noise = noise_map_from(sci, wht, exptime=exptime, background_scale=k)

print(f"Blank-sky corner noise, empirical (k = {k:.3f}): {noise[:10, :10].mean():.4f} e-/s "
      f"(k * sigma_sky = {k * sigma_sky:.4f})")
print(f"Source-peak noise:      {noise[30, 30]:.4f} e-/s (Poisson term now dominates)")

"""
Blank sky lands at k * sigma_sky. It sits slightly above that, because positive sky fluctuations
add a small Poisson term; the floor at zero only removes the negative ones. On the source the
Poisson term sqrt(sci/exptime) takes over, and k does not touch it: k scales only the background
term.

Note also what the function refuses to do: zero or negative weights propagate as NaN, and the
packaging stage fails loudly if any land inside the cutout. A hole in the coverage is a problem
to fix, never a pixel to patch silently.

__The Masked-By-Noise Convention__

The one sanctioned exception to that loudness: *isolated* dead or fully-rejected pixels, which
are routine in deep resampled stacks, ship with their noise set to `MASKED_NOISE_VALUE` and the
data zeroed, so any chi-squared ignores them without a separate mask file. The policy is strict:
scattered single pixels only, a bounded fraction, never near the target, and every masked pixel
is counted in the provenance (`scripts/guides/output_contract.py` inspects the block).
"""
print(f"MASKED_NOISE_VALUE = {MASKED_NOISE_VALUE:.0e}  (effectively infinite noise)")

"""
__Blank-Sky Closure__

How do you *validate* a noise map? Close the loop against the data it ships with: the noise
level the map claims for blank sky must match the noise the mosaic actually shows on the scales
we calibrate to. For a correlated mosaic that means `sigma_5`, not the per-pixel RMS. On the
synthetic field, with the weight map scaled by the measured k:
"""
field_noise = noise_map_from(sky, wht_field, exptime=exptime, background_scale=k)
sigma5_field = truth * sky.std()

print(f"sigma_5 of the field:          {sigma5_field:.5f} e-/s")
print(f"Median noise-map level:        {np.median(field_noise):.5f} e-/s")
print(f"Closure ratio (want ~1):       {np.median(field_noise) / sigma5_field:.3f}")

"""
On real data the measurement is recorded for you: every HST provenance carries
`noise.background_scale` and `noise.blank_sky` (with `sigma_5`). Keck records its
`empirical_background_rms`, and the JWST read-don't-construct path records an equivalent
`sky_over_err_floor` consistency ratio. A large disagreement there means the upstream ERR model
and the sky disagree, which must be investigated, never absorbed. If you have run
`scripts/hst_acs/start_here.py`, we can read the real SLACS reduction:
"""
WORKSPACE = Path(__file__).resolve().parents[2]
out_dir = WORKSPACE / "output" / "slacs0008-0004"

if (out_dir / "reduction.json").exists():
    from astropy.io import fits

    record = json.loads((out_dir / "reduction.json").read_text())
    noise_block = record["noise"]
    real_noise = fits.getdata(out_dir / "noise_map.fits").astype(float)
    physical = real_noise[real_noise < MASKED_NOISE_VALUE]

    print(f"SLACS J0008-0004: mode = {noise_block.get('mode')}, "
          f"k = {noise_block.get('background_scale')}, "
          f"Casertano R (reference) = {noise_block.get('casertano_r_reference')}")
    sigma5_real = noise_block.get("blank_sky", {}).get("sigma_5")
    if sigma5_real:
        floor_real = float(np.nanpercentile(physical, 5))
        print(f"  blank-sky sigma_5 = {sigma5_real:.3e} e-/s")
        print(f"  noise-map floor (5th percentile) / sigma_5: {floor_real / sigma5_real:.3f} "
              "(near 1; the cutout is not all blank sky)")
    else:
        print("  no blank_sky block in this record: it predates noise_calibration; re-run "
              "scripts/hst_acs/start_here.py")
else:
    print(
        "Real-data closure skipped: no output at output/slacs0008-0004 — run "
        "scripts/hst_acs/start_here.py (network required) to produce it. Everything above ran offline."
    )

"""
__A Few Per Cent Above Legacy__

If you compare a **PyAutoReduce** HST noise map with a legacy lens-modeling dataset of the same
target, expect it to be a few per cent higher. On three SLACS lenses, the calibrated maps sat
2 to 5% above the legacy ones in a 0.5" to 3" annulus around the lens.

Older reductions with the `"ivm_times_r"` recipe ran about 30% above legacy. That was
the double-counting described above, not a more honest error budget: those maps were about 23%
above the measured blank-sky noise. Posteriors from models fitted to the old maps are wider than
the data justify, and their chi-squared values are about 1.5 times too small.

__Wrap Up__

One recipe per domain; for HST a background scale k measured on the mosaic's own blank sky, with
the Casertano R recorded as a reference; loud failure where the coverage breaks; a strict
masking convention for the cases that can be survived; and a closure check that ties the
shipped map back to the shipped sky. When a noise map passes all of that, the chi-squared
downstream can be trusted, which is the reason any of this exists.

The following locations of the workspace are good places to checkout next:

- `scripts/hst_acs/dials.py`: the R-vs-pixfrac trade on real data, the weight-uniformity limit
  and the `noise_calibration` setting.
- `scripts/hst_acs/individual.py`: frame products, the option with no correlated noise.
- `scripts/alma/step_by_step.py`: visibility weights, and why they get recalibrated before modeling.
- `scripts/guides/output_contract.py`: where the noise map sits in the full product contract.

This guide needs no network: the demonstrations are synthetic, and the single real-data section
is skipped cleanly when `scripts/hst_acs/start_here.py` has not been run.
"""
