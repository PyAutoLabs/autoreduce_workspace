"""
Build the committed F160W star evidence, `dataset/hst_wfc3_ir/f160w_stars/`.

`scripts/hst_wfc3_ir/start_here.py` shows how well stars are fitted on the exposures and on the
mosaic. It reads the small files written here, so that section needs no download. Rerun this when
the library's F160W star results change:

    python tools/build_f160w_star_evidence.py --cache <cache root> --output <empty folder>

It reduces three SLACS fields five ways (about 30 minutes once the exposures are downloaded) and
writes:

- `stars.csv`: one row per star and reduction, with the core residual on the exposures (median over
  the exposures) and on the mosaic.
- `stars.npz`: cutouts of each star for the default reduction, data and residual, on one exposure
  (the one whose core residual is closest to the star's median) and on the mosaic.

Stars are matched between reductions by sky position, because their numbering changes. Which sources
count as stars comes from the list in `scripts/hst_wfc3_ir/exposure_stars.py`.
"""
import argparse
import ast
import csv
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
DESTINATION = WORKSPACE / "dataset" / "hst_wfc3_ir" / "f160w_stars"
EXPOSURE_STARS = WORKSPACE / "scripts" / "hst_wfc3_ir" / "exposure_stars.py"

REDUCTIONS = {
    "default": {},
    "pixfrac_1.0": {"final_pixfrac": 1.0},
    "scale_0.10": {"final_scale": 0.10, "final_pixfrac": 1.0, "cutout_shape": (181, 181)},
    "scale_0.13": {"final_scale": 0.13, "final_pixfrac": 1.0, "cutout_shape": (141, 141)},
    "field_star_psf": {"psf_backend": "epsf"},
}


def listed():
    """`FIELDS`, `SOURCES` and `MATCH_ARCSEC` of `exposure_stars.py`, read without running it."""
    values = {}
    for node in ast.parse(EXPOSURE_STARS.read_text()).body:
        name = getattr(node.targets[0], "id", None) if isinstance(node, ast.Assign) else None
        if name in ("FIELDS", "SOURCES", "MATCH_ARCSEC"):
            values[name] = ast.literal_eval(node.value)
    return values["FIELDS"], values["SOURCES"], values["MATCH_ARCSEC"]


def star_rows(record, field, sources, match_arcsec):
    """Yield (source index, exposure rows, mosaic row or None) for each listed star in a record."""
    validation = record["validation"]
    rows = validation["aliasing"].get("rows", [])
    for star in validation["stars_used"]:
        for index, (name, ra, dec, *_rest, is_star) in enumerate(sources):
            offset = 3600.0 * np.hypot((star["ra"] - ra) * np.cos(np.radians(dec)), star["dec"] - dec)
            if name != field or not is_star or offset > match_arcsec:
                continue
            mine = [row for row in rows if row["star"] == star["star"]]
            exposures = [row for row in mine if row["kind"] == "exposure"]
            mosaic = [row for row in mine if row["kind"] == "drizzle"]
            yield index, exposures, (mosaic[0] if mosaic else None)


def main():
    from autoreduce import TargetSpec, reduce_target

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fields, sources, match_arcsec = listed()
    table, cutouts = [], {}
    for reduction, settings in REDUCTIONS.items():
        for field, (ra, dec) in fields.items():
            output_root = (args.output / reduction).resolve()
            record = reduce_target(
                TargetSpec(
                    name=field,
                    ra=ra,
                    dec=dec,
                    instrument="wfc3_ir",
                    filter_name="F160W",
                    proposal_ids=("11202",),
                    validate_exposures=True,
                    **settings,
                ),
                cache_root=args.cache.resolve(),
                output_root=output_root,
            )
            stamps = np.load(output_root / field / record["validation"]["stamps_file"])
            for index, exposures, mosaic in star_rows(record, field, sources, match_arcsec):
                cores = [row["core_rms_frac"] for row in exposures]
                core = float(np.median(cores)) if cores else None
                table.append(
                    {
                        "reduction": reduction,
                        "field": field,
                        "ra": sources[index][1],
                        "dec": sources[index][2],
                        "n_exposures": len(exposures),
                        "core_residual_exposures": "" if core is None else f"{core:.5f}",
                        "core_residual_mosaic": "" if mosaic is None else f"{mosaic['core_rms_frac']:.5f}",
                    }
                )
                if reduction != "default" or core is None or mosaic is None:
                    continue
                shown = min(exposures, key=lambda row: abs(row["core_rms_frac"] - core))
                label = f"{field}_{sources[index][1]:.5f}_{sources[index][2]:.5f}"
                for kind, key in (
                    ("exposure", f"aliasing/exposure/{shown['star']}/{shown['image']}"),
                    ("mosaic", f"aliasing/drizzle/{mosaic['star']}"),
                ):
                    cutouts[f"{label}/{kind}/data"] = stamps[f"{key}/data"].astype(np.float32)
                    cutouts[f"{label}/{kind}/residual"] = stamps[f"{key}/resid"].astype(np.float32)

    DESTINATION.mkdir(parents=True, exist_ok=True)
    with open(DESTINATION / "stars.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    np.savez_compressed(DESTINATION / "stars.npz", **cutouts)
    print(f"{len(table)} rows, {len(cutouts) // 4} stars with cutouts -> {DESTINATION}")


if __name__ == "__main__":
    main()
