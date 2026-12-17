# hst_wfc3_ir

<!-- maturity:start -->
> Maturity: F160W mosaic — stars failed, lensing failed; F160W exposures — stars passed, lensing in research (see autoreduce/maturity.yaml).
<!-- maturity:end -->

Reductions of imaging from Hubble's WFC3 infrared channel.

**For F160W, model the individual exposures and use the mosaic to look at.** The pixels are so coarse
(0.128") that drizzling spoils the cores of stars, while the exposures leave them intact.
`start_here.py` shows the evidence.

Read in order:

1. `start_here.py`: which product to model and why, then one reduction of the lens SDSS J0252+0039
   that makes both. The evidence needs no download.
2. `individual.py`: what is in each exposure's folder, and how to use it.
3. `exposure_stars.py`: how well the STScI library PSF fits stars on the individual exposures of
   three SLACS fields. This is the evidence behind the "stars passed" status of the F160W exposures.
4. `step_by_step.py`: how the infrared detector works, and what each reduction stage does.

The reductions need network access (MAST and CRDS) and the `[hst]` extra, which installs drizzlepac.
What all the Hubble cameras share is explained in `scripts/hst_acs/`.
