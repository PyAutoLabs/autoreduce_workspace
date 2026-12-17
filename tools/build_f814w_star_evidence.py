"""
Build the committed F814W star evidence, `dataset/hst_acs/f814w_stars/`.

`scripts/hst_acs/start_here.py` shows how well stars are fitted on the exposures and on the mosaic.
It reads the small files written here, so that section needs no download. Rerun this when the
library's F814W star results change:

    python tools/build_f814w_star_evidence.py --cache <cache root> --output <empty folder>

It reduces three SLACS fields with the default settings, then drizzles the PSF again at each bright
star (one to two hours once the exposures are downloaded) and writes:

- `stars.csv`: one row for every source the library selected as a star and fitted on both products,
  with its brightness and its core residual on the exposures (medians over the exposures) and on the
  mosaic. Nothing is left out, so faint sources and some compact galaxies are in the table.
  Stars brighter than `BRIGHT_SNR` also have the mosaic residual left by a PSF drizzled at the star
  itself, instead of the dataset's own PSF, which is drizzled at the lens.
- `stars.npz`: cutouts of those bright stars, data and residual, on one exposure (the one whose core
  residual is closest to the star's median) and on the mosaic with each PSF.
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
DESTINATION = WORKSPACE / "dataset" / "hst_acs" / "f814w_stars"

# Name: right ascension and declination in degrees.
FIELDS = {
    "slacs0252+0039": (43.188375, 0.666222),
    "slacs0946+1006": (146.736167, 10.114667),
    "slacs1430+4105": (217.517083, 41.099194),
}

# Signal-to-noise of a star's peak on one exposure. The library's own star test uses the same cut.
BRIGHT_SNR = 100.0


class PsfAtStar:
    """
    Fit mosaic stars with the library PSF drizzled at the star, using one field's finished reduction.

    The exposures, focus, sky levels and drizzle settings are those of the reduction, so the only
    thing that differs from the dataset's own PSF is the position.
    """

    def __init__(self, record, spec, cache_root, out_dir):
        from astropy.io import fits

        from autoreduce import instruments
        from autoreduce.noise.rms import noise_map_from
        from autoreduce.psf import stdpsf
        from autoreduce.validation.star_validation import mosaic_image

        self.record, self.work = record, out_dir / "work"
        self.adapter = instruments.get(spec.instrument)
        self.spec = spec.resolve_psf_backend(self.adapter)[0]
        psf = record["psf"]

        stem = f"{spec.name}_{spec.filter_name}".lower()
        sci_path, wht_path = (
            next(p for p in sorted(self.work.glob(f"{stem}*{end}")) if "_starpass" not in p.name)
            for end in ("_sci.fits", "_wht.fits")
        )
        sci = fits.getdata(sci_path).astype(float)
        self.header = fits.getheader(sci_path)
        noise = noise_map_from(
            sci=sci,
            wht=fits.getdata(wht_path).astype(float),
            exptime=record["noise"]["exptime"],
            background_scale=record["noise"]["background_scale"],
            sky_level=record["noise"]["source_sky_level"],
        )
        self.image = mosaic_image(sci, noise, self.header)

        # An exposure that had to be realigned has a corrected copy in work/aligned.
        self.exposures = []
        for name in sorted(psf["focus_per_exposure"]):
            aligned = sorted((self.work / "aligned").rglob(name))
            self.exposures.append((aligned or sorted((cache_root / spec.name).rglob(name)))[0])

        library = stdpsf.read_library(stdpsf.library_dir(cache_root) / psf["library"]["file"])
        self.models = {}
        for name, focus in psf["focus_per_exposure"].items():
            blend = focus["blend"]
            cube = stdpsf.blend_cube(library, blend["a"], blend["b"], blend["w"])
            for chip in (1, 2):
                self.models[name, chip] = stdpsf.chip_model(cube, library, chip, 2)

    def fit(self, row):
        """Refit the star of one mosaic row of the library's star test; returns the fit."""
        from autoreduce.psf import stdpsf
        from autoreduce.validation import star_tests

        ra, dec = self.image.pixel_to_world(row["x"] + row["dx"], row["y"] + row["dy"])[0]
        mosaic, *_ = stdpsf.drizzle_library_psf(
            self.exposures,
            self.spec,
            self.adapter,
            self.header,
            lambda name, chip: self.models[name, chip],
            (float(ra), float(dec)),
            self.work / "psf_at_star",
            ivm_sky=stdpsf.ivm_sky_chips(self.record["drizzle"]),
        )
        stamp = self.image.stamp(row["x"], row["y"], star_tests.ALIASING_HALF_NATIVE)
        wide = np.s_[stamp.iy - 30 : stamp.iy + 31, stamp.ix - 30 : stamp.ix + 31]
        psf = star_tests.kernel_psf(mosaic[wide])
        # The kernel already sits at the star, so the fitted shift starts from the stamp's centre pixel.
        return star_tests.fit_star(
            stamp.data,
            stamp.var,
            lambda dx, dy: psf(stamp, stamp.ix, stamp.iy, dx, dy),
            centre=stamp.centre,
            bad=stamp.bad,
            r_fit=star_tests.R_FIT_NATIVE,
            r_core=star_tests.R_CORE_NATIVE,
            r_peak=star_tests.R_PEAK_NATIVE,
        )


def main():
    from autoreduce import TargetSpec, reduce_target

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    table, cutouts = [], {}
    for field, (ra, dec) in FIELDS.items():
        spec = TargetSpec(
            name=field,
            ra=ra,
            dec=dec,
            instrument="acs_wfc",
            filter_name="F814W",
            proposal_ids=("10886",),
            validate_exposures=True,
            keep_work=True,  # PsfAtStar reads the full mosaic; deleted below.
        )
        out_dir = args.output.resolve() / field
        record = reduce_target(
            spec, cache_root=args.cache.resolve(), output_root=args.output.resolve()
        )
        at_star = PsfAtStar(record, spec, args.cache.resolve(), out_dir)
        validation = record["validation"]
        stamps = np.load(out_dir / validation["stamps_file"])
        for star in validation["stars_used"]:
            rows = [row for row in validation["aliasing"]["rows"] if row["star"] == star["star"]]
            exposures = [row for row in rows if row["kind"] == "exposure"]
            mosaic = [row for row in rows if row["kind"] == "drizzle"]
            if not exposures or not mosaic:
                continue
            core = float(np.median([row["core_rms_frac"] for row in exposures]))
            snr = float(np.median([row["peak_snr"] for row in exposures]))
            own = at_star.fit(mosaic[0]) if snr >= BRIGHT_SNR else None
            table.append(
                {
                    "field": field,
                    "ra": f"{star['ra']:.6f}",
                    "dec": f"{star['dec']:.6f}",
                    "n_exposures": len(exposures),
                    "snr_exposure": f"{snr:.1f}",
                    "core_residual_exposures": f"{core:.5f}",
                    "core_residual_mosaic": f"{mosaic[0]['core_rms_frac']:.5f}",
                    "core_residual_mosaic_psf_at_star": f"{own['core_rms_frac']:.5f}" if own else "",
                }
            )
            print(table[-1], flush=True)
            if own is None:
                continue
            shown = min(exposures, key=lambda row: abs(row["core_rms_frac"] - core))
            label = f"{field}_{star['ra']:.6f}_{star['dec']:.6f}"
            for kind, key in (
                ("exposure", f"aliasing/exposure/{star['star']}/{shown['image']}"),
                ("mosaic", f"aliasing/drizzle/{star['star']}"),
            ):
                cutouts[f"{label}/{kind}/data"] = stamps[f"{key}/data"].astype(np.float32)
                cutouts[f"{label}/{kind}/residual"] = stamps[f"{key}/resid"].astype(np.float32)
            cutouts[f"{label}/mosaic/residual_psf_at_star"] = own["resid"].astype(np.float32)
        shutil.rmtree(out_dir / "work")

    DESTINATION.mkdir(parents=True, exist_ok=True)
    with open(DESTINATION / "stars.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    np.savez_compressed(DESTINATION / "stars.npz", **cutouts)
    print(f"{len(table)} rows, {len(cutouts) // 5} stars with cutouts -> {DESTINATION}")


if __name__ == "__main__":
    main()
