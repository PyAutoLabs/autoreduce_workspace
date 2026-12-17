# guides/

Cross-instrument guides: the concepts every reduction in this workspace shares, independent of
which telescope the data came from. Read them after `scripts/start_here.py`, in this order:

- `output_contract.py` — what a reduced dataset folder holds: the two files to open,
  `reduction.png` and `reduction.md`, then the products (`data.fits`, `noise_map.fits`,
  `psf.fits`, `psf_full.fits`, `weight.fits`, `reduction.json`) in depth: headers, units, the
  masked-by-noise convention, `work/` and `keep_work`, regenerating the pair with
  `autoreduce.report`, frame products, the ALMA visibility triplet, and loading into **PyAutoLens**. Runs
  offline on the output of `scripts/hst_acs/start_here.py` (clean-exits with a message if that hasn't
  run yet).
- `noise_maps.py` — the noise story: the per-domain recipes, the Casertano correlated-noise
  factor across pixfrac values, the blank-sky noise calibration (`noise_calibration`, k and
  `sigma_5`), closure diagnostics, and why chi-squared needs honest uncorrelated noise. Mostly runs offline; the real-data closure section is guarded.
- `target_spec.py` — every `TargetSpec` dial annotated, spec-YAML round-trips,
  `dataclasses.replace` variants, and the validation guard rails. Runs fully offline.
- `fits_contract.py` — the sky frame of every product: north up, east left, one unrotated WCS
  across `data.fits` and `noise_map.fits`, the `sky_frame` block of `reduction.json`, why
  `PYROWS` is never written, loading with **PyAutoArray**'s default `orientation="wcs"` (and the
  `orientation="native"` escape hatch), frame products,
  and how to recognise legacy `rot90` SLACS and free-angle F160W frames. Runs offline (the real
  `j0252+0039_f390w` check is skipped without that output).
