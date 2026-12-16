"""
HST WFC3/IR: How Well Does The PSF Fit Stars On The Exposures?
==============================================================

WFC3/IR pixels are 0.128" wide, so they undersample the F160W PSF. Drizzling such data blurs
star cores in a way no single PSF describes: drizzled F160W stars keep residuals of a few percent
of their peak. Fitting the individual exposures avoids the resampling, and this script measures
how much better that is.

It reduces three SLACS fields and fits the STScI library PSF to every bright star on every
exposure. The answer, with the default settings, is a typical core residual of about 0.7% of the
star's peak. This is the script the maturity record names as the evidence for the F160W exposures
(`autoreduce/maturity.yaml`, in **PyAutoReduce**).

It needs network access (MAST, CRDS, the STScI PSF library and Gaia) and the `[hst]` extra.

__Contents__

- **Imports:** Import **PyAutoReduce** and the other libraries we need.
- **Paths:** Anchor the cache and output locations to the workspace root.
- **The Fields:** Three SLACS lenses observed in F160W.
- **The Sources:** The 22 bright sources, and why four are not counted.
- **Run:** Reduce each field and fit its stars on the exposures.
- **Results:** The residual of every source, and the medians.
- **Reading The Numbers:** What the result does and does not say.

__Imports__
"""
from pathlib import Path

import numpy as np

from autoreduce import TargetSpec, reduce_target

"""
__Paths__

**PyAutoReduce** needs absolute paths, so everything is anchored to the workspace root.
"""
WORKSPACE = Path(__file__).resolve().parents[2]
CACHE_ROOT = WORKSPACE / "cache"
OUTPUT_ROOT = WORKSPACE / "output" / "exposure_stars"

"""
__The Fields__

Each lens has four F160W exposures from program 11202.
"""
FIELDS = {
    "slacs1430+4105": (217.517083, 41.099194),
    "slacs0946+1006": (146.736167, 10.114667),
    "slacs0252+0039": (43.188375, 0.666222),
}

"""
__The Sources__

A compact galaxy can pass for a star at this pixel size, and it would fail the fit for a reason
that has nothing to do with the PSF. So each bright source was checked in a sharper image. The
number below is its concentration in ACS F814W: the light within 1.5 pixels of the centre divided
by the light within 6 pixels. A source is counted as a star when:

- its concentration is at least 0.50 (the stars have 0.53 to 0.60); or
- it has no usable F814W image, and Gaia sees it move. One source is outside the F814W field, and
  three are so saturated there that the ratio means nothing.

The values are stored here because measuring them means downloading the F814W data as well.

Columns: field, RA, Dec, F814W concentration, Gaia DR3 match, counted as a star.
"""
SOURCES = [
    ("slacs1430+4105", 217.49939, 41.08983, 0.60, "G 20.3, 16.1 +- 0.8 mas/yr", True),
    ("slacs1430+4105", 217.52160, 41.09193, 0.57, "none", True),
    ("slacs1430+4105", 217.52829, 41.09433, 0.30, "none", False),
    ("slacs1430+4105", 217.54532, 41.09847, 0.30, 'G 21.2, 0.59" away', False),
    ("slacs1430+4105", 217.53637, 41.10037, 0.56, "none", True),
    ("slacs1430+4105", 217.51485, 41.10066, 0.58, "G 19.3, 21.3 +- 0.3 mas/yr", True),
    ("slacs1430+4105", 217.51696, 41.10304, 0.58, "G 19.8, 19.7 +- 0.4 mas/yr", True),
    ("slacs1430+4105", 217.51735, 41.11125, 0.58, "none", True),
    ("slacs0946+1006", 146.73205, 10.09742, 0.54, "G 18.9, 3.2 +- 0.4 mas/yr", True),
    ("slacs0946+1006", 146.74398, 10.11547, 0.57, "G 20.4, 12.3 +- 1.3 mas/yr", True),
    ("slacs0946+1006", 146.73085, 10.11951, 0.58, "G 19.3, 21.4 +- 0.7 mas/yr", True),
    ("slacs0946+1006", 146.74433, 10.12051, 0.47, "none", False),
    ("slacs0252+0039", 43.18971, 0.64950, 0.59, "G 20.5, 16.7 +- 2.2 mas/yr", True),
    ("slacs0252+0039", 43.19353, 0.65571, None, "G 15.1, 0.6 +- <0.05 mas/yr", True),  # Saturated.
    ("slacs0252+0039", 43.19806, 0.65915, 0.57, "none", True),
    ("slacs0252+0039", 43.19168, 0.66484, 0.56, "none", True),
    ("slacs0252+0039", 43.19337, 0.66870, None, "G 14.3, 10.2 +- <0.05 mas/yr", True),  # Saturated.
    ("slacs0252+0039", 43.17157, 0.66993, None, "G 19.1, 1.8 +- 0.4 mas/yr", True),  # Outside F814W.
    ("slacs0252+0039", 43.19245, 0.67089, 0.53, "none", True),
    ("slacs0252+0039", 43.19221, 0.67498, 0.47, "none", False),
    ("slacs0252+0039", 43.18687, 0.68464, None, "G 16.3, 14.4 +- 0.1 mas/yr", True),  # Saturated.
    ("slacs0252+0039", 43.18804, 0.68597, 0.56, "G 20.8", True),
]
MATCH_ARCSEC = 0.3  # A measured source this close to a listed one is the same source.
MIN_SNR = 100.0  # Median peak signal-to-noise on the exposures.

"""
__Run__

Every setting is the default apart from `validate_exposures=True`, which fits each star on each
exposure with the library PSF evaluated at that star's own detector position. The default PSF for
HST is the STScI library, and the default WFC3/IR drizzle leaves cosmic rays to the ramp fit.

The **core residual** of a star is the RMS of data minus model within 2 pixels of its centre,
divided by the model's peak. A star seen on several exposures gets the median.
"""


def measure(field):
    """Reduce one field; return (ra, dec, n_exposures, snr, core_residual) per bright source."""
    ra, dec = FIELDS[field]
    record = reduce_target(
        TargetSpec(
            name=field,
            ra=ra,
            dec=dec,
            instrument="wfc3_ir",
            filter_name="F160W",
            proposal_ids=("11202",),
            validate_exposures=True,
        ),
        cache_root=CACHE_ROOT,
        output_root=OUTPUT_ROOT,
    )
    validation = record["validation"]
    if "rows" not in validation["aliasing"]:
        raise RuntimeError(f"{field}: the exposure star fits did not run: {validation['aliasing']}")
    measured = []
    for star in validation["stars_used"]:
        rows = [
            row
            for row in validation["aliasing"]["rows"]
            if row["star"] == star["star"] and row["kind"] == "exposure"
        ]
        if not rows:
            continue
        snr = float(np.median([row["peak_snr"] for row in rows]))
        if snr > MIN_SNR:
            core = float(np.median([row["core_rms_frac"] for row in rows]))
            measured.append((star["ra"], star["dec"], len(rows), snr, core))
    return measured


print("Reducing three fields: one to two minutes each once the exposures are downloaded.")
measurements = {field: measure(field) for field in FIELDS}

"""
__Results__

Each measured source is matched to the list above by position. A bright source that is not in the
list is printed and not counted, so a change in the star finder cannot go unnoticed.
"""
counted, everything, found = [], [], set()
print(f"\n{'field':<15} {'RA':>10} {'Dec':>9} {'S/N':>4} {'exp':>3} {'core residual':>13}  F814W  Gaia")
for field, measured in measurements.items():
    for ra, dec, n_exposures, snr, core in measured:
        match = None
        for index, (name, ra0, dec0, *_rest) in enumerate(SOURCES):
            separation = 3600.0 * np.hypot((ra - ra0) * np.cos(np.radians(dec)), dec - dec0)
            if name == field and separation < MATCH_ARCSEC:
                match = index
        line = f"{field:<15} {ra:10.5f} {dec:9.5f} {snr:4.0f} {n_exposures:3d} {100 * core:12.2f}%"
        if match is None:
            print(f"{line}  not in the list, so not counted")
            continue
        found.add(match)
        concentration, gaia, is_star = SOURCES[match][3:]
        everything.append(core)
        if is_star:
            counted.append(core)
        shown = "none" if concentration is None else f"{concentration:.2f}"
        print(f"{line}  {shown:>5}  {gaia}{'' if is_star else '  NOT COUNTED: not compact'}")

missing = [source[:3] for index, source in enumerate(SOURCES) if index not in found]
print(f"\nListed sources not measured in this run: {missing if missing else 'none'}")
if counted:
    print(f"Stars counted: {len(counted)}")
    print(f"Median core residual: {100 * np.median(counted):.2f}% of peak")
    print(f"At 1.22% or below: {sum(core <= 0.01225 for core in counted)} of {len(counted)}")
    print(f"Median with the sources not counted included: {100 * np.median(everything):.2f}%")

"""
__Reading The Numbers__

On 2026-12-16 this gave 18 stars with a median of 0.73%, fourteen of them at 1.22% or below. Counting
the four sources left out moves the median to 0.76%, so the result does not rest on that choice.

Four stars are worse, and are counted. Two are at 1.5% and 2.0%. The other two are:

- one in slacs0252+0039, at about 3.5%;
- the G = 18.9 star in slacs0946+1006, at about 4.6%. Its central pixel reads low on the exposures,
  and the cause is not known.

Two limits:

- The PSF here is evaluated at each star. The PSF shipped with a frame is the one at the lens, where
  it is needed. On ten of these stars that one gave about 1.3%.
- Stars test the PSF, not a lens model. The record keeps the lensing bar separate.

To package the exposures themselves for modeling, set `frame_products=True`
(see `scripts/hst_acs/individual.py`).
"""
