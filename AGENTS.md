# PyAutoReduce Workspace — Agent Instructions

This is the tutorial and example workspace for **PyAutoReduce**, a Python library that reduces raw
archival telescope data (HST, JWST, Keck-AO, ALMA, survey cutout services) into modeling-ready
FITS datasets, which **PyAutoLens** and **PyAutoGalaxy** read. Read this file directly for the
canonical, agent-agnostic instructions for this repo.

## Repository Structure

- `scripts/` — Runnable Python tutorial scripts, organised by instrument:
  - `start_here.py` — the map: the status table of every instrument (generated), which product to model,
    and how every reduction works. Runs offline; it reduces nothing.
  - `guides/` — cross-instrument guides: `output_contract.py` (the four-file + `reduction.json`
    contract), `noise_maps.py` (noise recipes + the Casertano correlated-noise factor),
    `target_spec.py` (every `TargetSpec` dial; runs offline), `fits_contract.py` (the north-up
    sky frame and the `orientation="wcs"` load; runs offline).
  - `hst_acs/`, `hst_wfc3_uvis/`, `hst_wfc3_ir/` — HST reductions (AstroDrizzle path).
  - `jwst_nircam/` — JWST NIRCam reductions (calwebb_image3 path; MJy/sr units).
  - `keck_nirc2/` — Keck NIRC2 LGS-AO reductions (ground-based calibrate/sky stages, native combine).
  - `alma/` — ALMA visibility extraction (uv-plane datasets for `Interferometer.from_fits`).
  - `surveys/` — survey cutout fetching (colour context only, never modeling data).
- `config/` — build/CI configuration only; **PyAutoReduce** itself needs no config YAML.
- `dataset/` — per-target `TargetSpec` YAML files, plus the star evidence: `hst_acs/f814w_stars/` (built
  by `tools/build_f814w_star_evidence.py`) and `hst_wfc3_ir/f160w_stars/` (built by
  `tools/build_f160w_star_evidence.py`); FITS is never committed.
- `output/`, `cache/` — reduction products and downloaded exposures (gitignored, created at runtime).

## Running Scripts

Scripts are run **from the workspace root**:

```bash
python scripts/hst_acs/start_here.py
```

Path logic inside scripts does not depend on the cwd — every script anchors paths to the
workspace root via `Path(__file__).resolve().parents[...]`, because **PyAutoReduce**'s drizzle
step changes the working directory internally and requires absolute paths.

**Almost every script needs network access and a heavy instrument stack** (MAST/KOA/ALMA archive
downloads, drizzlepac / jwst / casatools). First runs of a target download exposures into
`cache/` (re-used afterwards) and write products into `output/<target>/`. Both directories are
gitignored. The exceptions that run offline are `scripts/start_here.py`, `scripts/guides/target_spec.py` and most of
`scripts/guides/noise_maps.py`. `scripts/hst_acs/start_here.py` and `scripts/hst_wfc3_ir/start_here.py`
run their evidence sections offline and stop before the reduction when `AUTOREDUCE_OFFLINE=1` is set.

### Standard imports

```python
from autoreduce import TargetSpec, reduce_target
```

The public surface is exactly these two names plus the documented helpers
(`autoreduce.instruments`, `autoreduce.validation`, `autoreduce.noise.rms`). The canonical idiom
— build a frozen `TargetSpec`, call `reduce_target`, read the returned provenance dict, load the
FITS off disk — is shown in `scripts/hst_acs/start_here.py`; read that rather than relying on a recipe
here.

## Style Contract

Every script is a long-form narrated tutorial in the PyAuto workspace house style:

- Module docstring with the title underlined with `=`, framing paragraphs, and a `__Contents__`
  bullet list.
- Every prose block is a bare triple-quoted `"""__Section__"""` docstring at module level. **No
  `# ----` banner comments.** Inline `#` is reserved for short line-level notes and trailing
  per-kwarg explanations in constructor calls.
- Second person, present tense; **PyAutoReduce** / **PyAutoLens** bolded on every mention; papers
  cited inline with arXiv IDs; honest caveats are first-class sections.
- Scripts close with `__Wrap Up__` and, where the script needs network, a final
  `__Env__ (Developer Only)` section containing the bare line `ENV: network`.

## Testing

`smoke_tests.txt` is the curated smoke list. Most entries are commented out, with the reason, because
they need archive network access plus a heavy dependency stack. CI runs the offline scripts
(`.github/workflows/smoke_tests.yml`). CI also runs `config/build/check_imports.py`, which fails
if any script imports `autolens`, `autogalaxy` or `autofit` (PyAutoReduce#102). `config/build/profile_smoke.yaml` carries only writable
cache-dir defaults; `config/build/no_run.yaml` is empty apart from its conventions.

## Bulk-edit safety

When editing the same region across many scripts in one pass (adding a section, renaming a
symbol, updating an import block), only rewrite the targeted region. **Never produce a whole-file
write unless you have read the entire current contents of that file** — a whole-file write based
on a header skim silently deletes every section below the header. Prefer targeted edits over
whole-file writes.

## Hard Boundaries

- Workspace scripts consume the **public** `autoreduce` API (`TargetSpec`, `reduce_target`, the
  documented helpers) and optionally `autoarray` for loading the finished products. They **never
  import private `_`-prefixed autoreduce functions** — the pipeline stages are internal, and the
  step-by-step scripts teach them by reading the evidence out of `reduction.json` and the `work/`
  directory, not by calling them.
- Scripts never import `autolens`, `autogalaxy` or `autofit` (`config/build/check_imports.py`
  enforces this in CI). They may import `autoarray` to load and inspect the products, always
  guarded with `try/except ImportError`, and load imaging with `orientation="wcs"`. The reduction
  itself never depends on the modeling stack (**PyAutoReduce** imports none of the four). Point
  readers to **PyAutoLens** in prose, with a link, not with an import.
- No FITS is ever committed; `output/` and `cache/` stay out of git.

## Related Repos

The PyAutoReduce stack (all on the `PyAutoLabs` GitHub org):

- https://github.com/PyAutoLabs/PyAutoReduce — the library this workspace demonstrates.
- https://github.com/PyAutoLabs/PyAutoLens — strong-lens modeling; loads these products via
  `al.Imaging.from_fits` / `al.Interferometer.from_fits`.
- https://github.com/PyAutoLabs/PyAutoGalaxy — galaxy-morphology modeling; same input format.
- https://github.com/PyAutoLabs/autolens_workspace — the modeling workspace these datasets feed;
  its `data_preparation` examples state the standards every product here satisfies.
- https://github.com/PyAutoLabs/PyAutoHands — notebook generation + CI tooling.

<!-- repos_sync:history:begin -->
## Never rewrite history

Never rewrite pushed history on any repo with a remote — no `git init` over a
tracked repo, no force-push to `main`, no fresh-start "Initial commit", no
`filter-repo` / `filter-branch` / `rebase -i` on pushed branches. To get a
clean tree: `git fetch origin && git reset --hard origin/main && git clean -fd`.
<!-- repos_sync:history:end -->

<!-- repos_sync:deliverable:begin -->
## Sessions end at their deliverable

A session ends when it reports its deliverable — never arm anything that
outlives the turn to wait for CI, a review or a merge: no `send_later`, no
`subscribe_pr_activity`, `CronCreate`, `ScheduleWakeup`, `/loop`, `RemoteTrigger`
create/update/run, or `Monitor` or background loop on GitHub. Judge once, report,
stop; the human re-runs `/prm` (or the batch review) when it is green. The one
exception, the shift cockpit's stream: PyAutoMind `policy/shift_cockpit_watch.md`.
Measured: five batch members armed hourly check-ins on 2026-08-31, and a mobile
`/prm` re-armed a 60-minute `send_later` all night on 2026-09-03, draining usage.
<!-- repos_sync:deliverable:end -->

<!-- repos_sync:filing:begin -->
## Where to file

Questions, help with code or an analysis, ideas, bug reports and results from a
user or collaborator — or an agent acting for one — go to
<https://github.com/orgs/PyAutoLabs/discussions> in the matching category
(Help & Questions, Ideas & Proposals, Bugs & Errors, Show and tell;
Announcements is maintainers-only), never to this repo's Issues. An agent never
runs `gh issue create` for such a report: it drafts the title, category and
body and hands them to the human (sessions cannot create Discussions). Only the
development flow — Mind prompt → `/start_dev` → `/create_issue` → one issue per
task → PR — opens issues here. Why: `PyAutoMind/policy/community_surface.md`.
<!-- repos_sync:filing:end -->

<!-- repos_sync:standards:begin -->
## Shared standards

Before changing a shared interface, consult the applicable
[organism standard](https://github.com/PyAutoLabs/PyAutoBrain/blob/main/docs/standards.md)
on demand, identify affected consumers, and validate their adoption. Change
generated guidance at its canonical source and regenerate.
<!-- repos_sync:standards:end -->
