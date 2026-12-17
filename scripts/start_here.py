"""
Start Here
==========

**PyAutoReduce** turns telescope data from public archives into datasets you can model with **PyAutoLens** and
**PyAutoGalaxy**. This script is the map: find your telescope below, then open its own `start_here.py`.

It runs in seconds and downloads nothing.

__Contents__

- **Find Your Instrument:** Where to start for each telescope, and how far each reduction has been proven.
- **Which Product To Model:** The combined image or the individual exposures.
- **Why The Reduction Matters:** The two files that decide how good a lens model can be.
- **How Every Reduction Works:** Describe the target, make one call, then open two files.
- **Wrap Up:** Where to go next.

__Find Your Instrument__

<!-- maturity:start -->
| Data           | Start here                            | Reduction       | Stars        | Lensing      |
| -------------- | ------------------------------------- | --------------- | ------------ | ------------ |
| HST ACS        | `scripts/hst_acs/start_here.py`       | F814W mosaic    | in research  | in research  |
| HST ACS        | `scripts/hst_acs/start_here.py`       | F814W exposures | in research  | unresearched |
| HST WFC3 UVIS  | `scripts/hst_wfc3_uvis/start_here.py` | all             | unresearched | unresearched |
| HST WFC3 IR    | `scripts/hst_wfc3_ir/start_here.py`   | F160W mosaic    | failed       | failed       |
| HST WFC3 IR    | `scripts/hst_wfc3_ir/start_here.py`   | F160W exposures | passed       | in research  |
| JWST NIRCam    | `scripts/jwst_nircam/start_here.py`   | all             | unresearched | unresearched |
| Keck NIRC2     | `scripts/keck_nirc2/start_here.py`    | all             | unresearched | unresearched |
| ALMA           | `scripts/alma/start_here.py`          | all             | unresearched | unresearched |
| Survey cutouts | `scripts/surveys/start_here.py`       | all             | unresearched | unresearched |
<!-- maturity:end -->

A reduction is tested twice. **Stars** asks whether the point spread function (PSF) fits stars in the data.
**Lensing** asks whether the dataset works in a real lens model. A person decides each result:

- **passed**: it meets the standard, and a script in this workspace reproduces the result.
- **in research**: there is evidence, but not enough yet.
- **failed**: it was tested and is not good enough to model.
- **unresearched**: nobody has checked it. The scripts are there to use, but check the results yourself.

The table is made from **PyAutoReduce**'s own record.

Each telescope needs its own software. **PyAutoReduce** is not on PyPI yet, so install it from GitHub:

- Hubble: `pip install "pyautoreduce[hst] @ git+https://github.com/PyAutoLabs/PyAutoReduce"`.
- Keck: the same command with `[keck]` in place of `[hst]`.
- JWST: the same command without the brackets, and the `jwst` package, which is STScI's own pipeline.
- ALMA: the same command without the brackets, and `pip install casatools casatasks`.

__Which Product To Model__

Telescopes take several exposures of a target. A reduction can combine them into one image, called the **mosaic**, or
keep the **individual exposures** separate, each with its own PSF. Which one to model depends on the instrument:

- **Hubble ACS, F814W: the mosaic, for now.** Its one PSF is made at the lens, and it typically misses bright stars
  elsewhere by about 2.7% of their peak. The exposures fit the same stars to 0.8%, but nobody has modeled a lens on
  them yet. See `scripts/hst_acs/start_here.py`.
- **Hubble WFC3/IR, F160W: the individual exposures.** The pixels are so large that combining exposures loses detail.
  Bright stars typically fit to 0.7% of their peak on the exposures, and are missed by 2.5% to 3.7% on the mosaic.
  See `scripts/hst_wfc3_ir/start_here.py`.
- **Everything else: not tested yet.** The scripts make a mosaic by default, apart from ALMA, which has no image to
  combine, and the survey cutouts, which are for looking at and not for modeling.

Both tested scripts show their evidence before they download anything, so you can check the numbers yourself.

__Why The Reduction Matters__

A lens model is compared with your data one pixel at a time. Two files decide whether that comparison is fair:

- **The PSF** describes how the telescope blurs the sky. If it is wrong, the model leaves residuals on the arcs, and
  those can look like dark matter substructure that isn't there.
- **The noise map** says how uncertain each pixel is. If it is wrong, so are the errors on everything you measure.
  Combining exposures makes this harder, because neighbouring pixels end up sharing the same noise.

__How Every Reduction Works__

You don't write a pipeline. You describe the target in a `TargetSpec`, and pass it to `reduce_target`. The same
description gives the same dataset, so for a sample of lenses you can save one small file per target and reduce them
all again later (see `dataset/README.md`).

This one describes the Hubble ACS lens that `scripts/hst_acs/start_here.py` reduces. To reduce your own, change the
name, the coordinates and the proposal.
"""
from autoreduce import TargetSpec, maturity

spec = TargetSpec(
    name="slacs0008-0004",  # Names the output folder.
    ra=2.012333,  # Degrees.
    dec=-0.068944,  # Degrees.
    instrument="acs_wfc",
    filter_name="F814W",
    proposal_ids=("10886",),  # Only use exposures from this Hubble programme.
)

print(f"{spec.name}: {spec.instrument} {spec.filter_name}")

"""
You can ask for the status of a reduction from Python too. This reads the record in the version of **PyAutoReduce**
you have installed.
"""
for row in maturity(instrument="hst_acs", filter="F814W"):
    print(f"{row.filter} {row.product}: stars {row.bar1_stars.label}, lensing {row.bar2_lensing.label}")

"""
To run the reduction you would add the lines below. They are not run here, because the first run downloads the
exposures. That can take from ten minutes to an hour.

```python
from autoreduce import reduce_target

record = reduce_target(spec, cache_root=CACHE_ROOT, output_root=OUTPUT_ROOT)
```

Both folders must be absolute paths. Downloads are kept in the first, so a second run is much faster. The dataset
goes in a folder named after the target in the second. For Hubble, JWST and Keck images there are two files to open
there:

- `reduction.png`: the data, the noise map, the PSF, and how well the PSF fits stars, on one page.
- `reduction.md`: a written report of what was done, starting with how far this kind of reduction is proven.

The files a model loads are `data.fits`, `noise_map.fits` and `psf.fits`. ALMA and the survey cutouts write different
files, which their own scripts explain. If something goes wrong, such as a noise map with missing values, the
reduction stops with an error and doesn't hand you a bad dataset.

__Wrap Up__

Open the `start_here.py` for your telescope from the table above. These guides apply to all of them:

- `scripts/guides/output_contract.py`: every file a reduction writes, and how to load them.
- `scripts/guides/noise_maps.py`: how the noise is measured, and why combined exposures need care.
- `scripts/guides/target_spec.py`: every setting in a `TargetSpec`.
- `scripts/guides/fits_contract.py`: which way up the images are.

Once you have a dataset, model it with **PyAutoLens**:
https://github.com/PyAutoLabs/autolens_workspace/blob/main/scripts/imaging/start_here.py.
"""
