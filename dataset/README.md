# dataset/

**No FITS is ever committed to this repository** — the `.gitignore` enforces it. Reduced
products (`data.fits`, `noise_map.fits`, `psf.fits`, `psf_full.fits`, `reduction.json`) land in
`output/<target>/` at runtime, and downloaded exposures live in `cache/`; both directories are
gitignored and created by the scripts.

Two folders hold the star measurements behind a `start_here.py`, so its evidence section needs no
download. Each has a table (`stars.csv`) and small image cutouts (`stars.npz`):

- `hst_acs/f814w_stars/`, for `scripts/hst_acs/start_here.py`, made by
  `tools/build_f814w_star_evidence.py`.
- `hst_wfc3_ir/f160w_stars/`, for `scripts/hst_wfc3_ir/start_here.py`, made by
  `tools/build_f160w_star_evidence.py`.

Everything else here is a **per-target `TargetSpec` YAML file** that you may add for your own
targets. A spec file is the declarative input of a reduction — load it with
`TargetSpec.from_yaml(path)` and pass it to `reduce_target` (see
`scripts/guides/target_spec.py` for every dial). An example:

```yaml
# dataset/slacs0008-0004.yaml
name: slacs0008-0004
ra: 2.012333
dec: -0.068944
proposal_ids: [10886]
cutout_shape: [281, 281]
final_pixfrac: 0.6
```

```python
from autoreduce import TargetSpec, reduce_target

spec = TargetSpec.from_yaml("dataset/slacs0008-0004.yaml")
record = reduce_target(spec, cache_root=CACHE_ROOT, output_root=OUTPUT_ROOT)
```

Keeping one YAML per target makes a sample reproducible: the pipeline is a pure function of the
spec plus the archive, so committing the spec (never the FITS) is enough to reproduce the
dataset.
