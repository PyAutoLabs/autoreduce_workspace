"""
Guides: The FITS Contract (North Up, East Left)
===============================================

Every image **PyAutoReduce** writes has a fixed sky frame, so whatever loads it never has to
guess. `data.fits` and `noise_map.fits` are **north up, east left**. RA decreases along the
columns, so +x is west. Dec increases up the rows on disk, so row 0 is the south edge. The WCS is
complete and unrotated: CD1_1 < 0, CD2_2 > 0, and no off-diagonal terms. Both files carry the
same WCS. This guide shows the contract, the `reduction.json` block that records it, and the
**PyAutoArray** load that reads it, `aa.Imaging.from_fits(..., orientation="wcs")`. That north-up
load has been **PyAutoArray**'s default since 2026.12.14.1.

The contract is written down in **PyAutoReduce**'s `docs/design/fits_contract.md`. It is the
producer side of the north-up imaging epic, whose default `orientation="wcs"` load resolves the
frame from the WCS and refuses any file it cannot place: a rotated WCS, east-positive columns, or
no WCS at all.

This script runs offline. The first half builds a small synthetic product with the same cutout
writer the pipeline uses, so it always runs. The second half loads a real reduction,
`output/j0252+0039_f390w/` (WFC3/UVIS F390W), if you have it on disk, and skips cleanly if not.

__Contents__

- **Imports:** Standard libraries, plus **PyAutoReduce**'s public cutout writer and frame facts.
- **The Contract:** What each product promises about its frame.
- **A Synthetic Product:** A star at a known RA/Dec, cut and written exactly as the pipeline does.
- **Frame Facts:** The `sky_frame` block of `reduction.json`.
- **Loading North Up:** The default `orientation="wcs"` load puts the star where the sky says.
- **The PYROWS Card:** Why **PyAutoReduce** never writes it.
- **A Real Reduction:** The same load on `j0252+0039_f390w`, recovering a compact source to within a pixel.
- **Frame Products:** Per-exposure products are in the detector frame; how they declare it.
- **Recognising Legacy Frames:** Old SLACS `rot90(..., 3)` data and the free-angle legacy F160W.
- **Known Deviations:** Keck/NIRC2 and SDSS products that do not meet the contract yet.
- **Wrap Up:** Summary and where to go next.

__Imports__

`make_cutout` and `write_fits` are the functions the package stage uses to write `data.fits` and
`noise_map.fits`. `frame_facts` reads the frame back from a header in pure astropy.
**PyAutoArray** is optional: the loading sections are skipped, with a message, when it is not
installed. The reduction itself never depends on it.
"""

import json
import os
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u

from autoreduce.package import frame_facts
from autoreduce.package.cutout import make_cutout, write_fits

try:
    import autoarray as aa
except ImportError:
    aa = None

WORKSPACE = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = WORKSPACE / "output"
GUIDE_DIR = OUTPUT_ROOT / "guides" / "fits_contract"
GUIDE_DIR.mkdir(parents=True, exist_ok=True)

"""
__The Contract__

For every imaging reduction (HST ACS, WFC3/UVIS, WFC3/IR, JWST NIRCam):

- `data.fits` and `noise_map.fits` are north up, east left. The celestial matrix
  `[[east/dx, east/dy], [north/dx, north/dy]]` has CD1_1 < 0, CD2_2 > 0, and off-diagonal terms
  below 1e-6 of the diagonal, the same tolerance **PyAutoArray** applies.
- The WCS is complete: `RA---TAN` / `DEC--TAN`, `CRVAL`, `CRPIX` and the matrix. The cutout writer
  emits the matrix as `PCi_j` with `CDELTi`, which describes the same matrix as `CDi_j` cards.
- `data.fits` and `noise_map.fits` carry the same WCS.
- `BUNIT` gives the units: electrons/second for HST and Keck, MJy/sr for JWST.
  `reduction.json` records the pixel scale.
- `psf.fits` and `psf_full.fits` are kernels, not sky images, so they carry no WCS. Their rows and
  columns run the same way as `data.fits`. Inside `aa.Imaging.from_fits`, a companion file with
  no WCS follows the data's row order, which is right for them. A kernel loaded on its own has no
  WCS and no `PYROWS` card, so the default load refuses it: pass `orientation="native"`.

AstroDrizzle gets this frame from `final_rot=0`, and the JWST resample step from `rotation=0`.
The package stage then cuts both products from that one grid.

__A Synthetic Product__

We make a small north-up mosaic around a made-up target, using the same kind of header
AstroDrizzle writes. We add a star 0.6 arcsec east and 1.0 arcsec north of the target. Then we
cut and write `data.fits` and `noise_map.fits` with the pipeline's own writer.
"""
ra, dec = 150.1, 2.2
pixel_scale = 0.05  # arcsec / pixel, the ACS/WFC final scale
east, north = 0.6, 1.0  # the star's offset from the target, arcsec

mosaic_header = fits.Header()
mosaic_header["CTYPE1"], mosaic_header["CTYPE2"] = "RA---TAN", "DEC--TAN"
mosaic_header["CRVAL1"], mosaic_header["CRVAL2"] = ra, dec
mosaic_header["CRPIX1"], mosaic_header["CRPIX2"] = 151.0, 91.0  # far from the cutout, as in real mosaics
mosaic_header["CD1_1"], mosaic_header["CD2_2"] = -pixel_scale / 3600.0, pixel_scale / 3600.0
mosaic_header["CD1_2"], mosaic_header["CD2_1"] = 0.0, 0.0
mosaic_header["BUNIT"] = "ELECTRONS/S"
mosaic_wcs = WCS(mosaic_header)

star = SkyCoord(ra, dec, unit="deg").spherical_offsets_by(east * u.arcsec, north * u.arcsec)


def gaussian(shape, x, y, flux, sigma=1.5):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    g = np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2.0 * sigma**2)))
    return flux * g / g.sum()


shape = (200, 260)
rng = np.random.default_rng(1)
mosaic = rng.normal(0.0, 0.01, shape)
sx, sy = mosaic_wcs.world_to_pixel_values(star.ra.deg, star.dec.deg)
mosaic += gaussian(shape, float(sx), float(sy), flux=50.0)
# A fainter galaxy on the target and a second source, so the field is not symmetric: the legacy
# frame recognition below needs more than one point source to tell rotations apart.
gx, gy = mosaic_wcs.world_to_pixel_values(ra, dec)
mosaic += gaussian(shape, float(gx), float(gy), flux=20.0, sigma=3.0)
mosaic += gaussian(shape, float(gx) - 15.0, float(gy) - 6.0, flux=10.0)
noise = np.full(shape, 0.01)

data_cut, data_header, center_xy = make_cutout(mosaic, mosaic_header, ra, dec, (61, 61))
noise_cut, noise_header, _ = make_cutout(noise, mosaic_header, ra, dec, (61, 61))
write_fits(data_cut, data_header, GUIDE_DIR / "data.fits")
write_fits(noise_cut, noise_header, GUIDE_DIR / "noise_map.fits")

"""
On a north-up, east-left grid the star is `east / pixel_scale` pixels to the **left** of the
target and `north / pixel_scale` pixels **up**, toward higher FITS rows. We work that out by hand
and compare it with what the written WCS says.
"""
tx, ty = center_xy
expected = (tx - east / pixel_scale, ty + north / pixel_scale)
wx, wy = WCS(data_header).world_to_pixel_values(star.ra.deg, star.dec.deg)
print(f"star, worked out by hand: (x, y) = ({expected[0]:.3f}, {expected[1]:.3f})")
print(f"star, from the WCS:       (x, y) = ({float(wx):.3f}, {float(wy):.3f})")
assert abs(float(wx) - expected[0]) < 0.01 and abs(float(wy) - expected[1]) < 0.01

"""
__Frame Facts__

Every imaging `reduction.json` has a `sky_frame` block. The package stage fills it by reading
back the headers it has just written. It records the orientation, the matrix and its signs, the
position angle of +y (0 for north up), the pixel scale, the units, whether the two products share
one WCS, whether the pixels were actually resampled onto that WCS, and a final `conforms`
verdict.
"""
facts = frame_facts.mosaic_frame_record(data_header, noise_header, combine_backend="astrodrizzle")
print(json.dumps({k: facts[k] for k in ("orientation", "pixel_scale_arcsec", "y_axis_pa_deg",
                                         "hdus_agree", "conforms")}, indent=2))
assert facts["orientation"] == "north_up_east_left" and facts["conforms"]

"""
__Loading North Up__

North up is **PyAutoArray**'s default `.fits` load. `aa.Imaging.from_fits` reads the WCS, checks
that it is unrotated and east-left, and flips the rows so that memory row 0 is north. In
**PyAutoArray**'s north-up frame, +y is north and +x is west, so the star sits at
`(y, x) = (north, -east)` arcsec from the target.

The load below still passes `orientation="wcs"`. It is the default, kept explicit so the script
also works if your config sets `fits: default_orientation: native`.

`orientation="native"` is the escape hatch. It keeps the rows as they are on disk, which puts
the star south of the target. That is the mirror image the contract exists to prevent, so use it
only for files that are not north up, such as frame products and Keck/NIRC2 mosaics.
"""


def light_peak_yx(array_2d, pixel_scales):
    """The (y, x) arcsec of the brightest pixel's 5x5 light-weighted centroid."""
    native = np.asarray(array_2d.native)
    row, col = np.unravel_index(np.argmax(native), native.shape)
    box = np.clip(native[row - 2 : row + 3, col - 2 : col + 3], 0.0, None)
    rr, cc = np.mgrid[row - 2 : row + 3, col - 2 : col + 3]
    r, c = (rr * box).sum() / box.sum(), (cc * box).sum() / box.sum()
    ny, nx = native.shape
    return ((ny - 1) / 2.0 - r) * pixel_scales, (c - (nx - 1) / 2.0) * pixel_scales


def target_yx(header, shape, pixel_scales, ra_target, dec_target):
    """The (y, x) arcsec of the target RA/Dec in the north-up frame (rows flipped)."""
    x, y = WCS(header).world_to_pixel_values(ra_target, dec_target)
    ny, nx = shape
    row = ny - 1 - float(y)  # the north-up load flips the rows
    return ((ny - 1) / 2.0 - row) * pixel_scales, (float(x) - (nx - 1) / 2.0) * pixel_scales


if aa is None:
    print("PyAutoArray is not installed: skipping the loading sections (pip install autoarray).")
else:
    imaging = aa.Imaging.from_fits(
        data_path=GUIDE_DIR / "data.fits",
        noise_map_path=GUIDE_DIR / "noise_map.fits",
        pixel_scales=pixel_scale,
        orientation="wcs",  # north up: the default, kept explicit for the "native" config option.
    )
    print("sky frame:", imaging.data.header.sky_frame)
    peak_y, peak_x = light_peak_yx(imaging.data, pixel_scale)
    t_y, t_x = target_yx(data_header, data_cut.shape, pixel_scale, ra, dec)
    print(f"star relative to the target: (y, x) = ({peak_y - t_y:.3f}, {peak_x - t_x:.3f}) arcsec,"
          f" expected ({north:.3f}, {-east:.3f})")
    assert imaging.data.header.sky_frame == "north_up"
    assert abs((peak_y - t_y) - north) < 0.25 * pixel_scale
    assert abs((peak_x - t_x) + east) < 0.25 * pixel_scale

"""
__The PYROWS Card__

When **PyAutoArray** writes a file, it stamps `PYROWS = 'NATIVE'` on it. The card means "these
rows are already in memory order, so load me unflipped". **PyAutoArray** refuses
`orientation="wcs"` or `"north_up"` on a file carrying it, because flipping it would mirror the
image. A **PyAutoReduce** product is an ordinary FITS image whose WCS decides its frame, so
**PyAutoReduce never writes the card**. Stamping it would be false, and it would block the very
import the products are made for. If you re-save a product with **PyAutoArray** after a north-up
load, **PyAutoArray** adds the card itself, and that is correct.
"""
assert frame_facts.PYROWS_KEY not in fits.getheader(GUIDE_DIR / "data.fits")

"""
__A Real Reduction__

`output/j0252+0039_f390w/` is a WFC3/UVIS F390W reduction at 0.0396 arcsec per pixel. About 2.2
arcsec west and 2.5 arcsec south of the lens there is a compact source. Its centroid was measured
on 2026-12-12 at RA 43.1877589, Dec 0.6655306. On a north-up load it must sit at
`(y, x) = (-2.489, +2.218)` arcsec from the target, to within a pixel. The rows are flipped and
the result is not mirrored. If the directory is missing, this section is skipped. Set
`AUTOREDUCE_OUTPUT_ROOT` to read it from another workspace checkout (read only).
"""
real_dir = Path(os.environ.get("AUTOREDUCE_OUTPUT_ROOT", OUTPUT_ROOT)) / "j0252+0039_f390w"
SOURCE_RA, SOURCE_DEC = 43.1877589, 0.6655306

if aa is None or not (real_dir / "data.fits").exists():
    print(f"Skipping the real-reduction check: {real_dir} (or PyAutoArray) is not available.")
else:
    record = json.loads((real_dir / "reduction.json").read_text())
    ra_target, dec_target = record["target"]["ra"], record["target"]["dec"]
    scale = record["package"]["pixel_scale"]
    header = fits.getheader(real_dir / "data.fits")
    print("real product:", frame_facts.frame_facts_from(header)["orientation"])

    imaging = aa.Imaging.from_fits(
        data_path=real_dir / "data.fits",
        noise_map_path=real_dir / "noise_map.fits",
        psf_path=real_dir / "psf.fits",
        pixel_scales=scale,
        orientation="wcs",  # north up: the default, kept explicit for the "native" config option.
    )
    target = SkyCoord(ra_target, dec_target, unit="deg")
    e_off, n_off = target.spherical_offsets_to(SkyCoord(SOURCE_RA, SOURCE_DEC, unit="deg"))
    expected_yx = (n_off.to_value(u.arcsec), -e_off.to_value(u.arcsec))

    native = np.asarray(imaging.data.native)
    ny, nx = native.shape
    t_y, t_x = target_yx(header, (ny, nx), scale, ra_target, dec_target)
    guess_row = int(round((ny - 1) / 2.0 - (t_y + expected_yx[0]) / scale))
    guess_col = int(round((nx - 1) / 2.0 + (t_x + expected_yx[1]) / scale))
    box = np.clip(native[guess_row - 3 : guess_row + 4, guess_col - 3 : guess_col + 4]
                  - np.median(native), 0.0, None)
    rr, cc = np.mgrid[guess_row - 3 : guess_row + 4, guess_col - 3 : guess_col + 4]
    row, col = (rr * box).sum() / box.sum(), (cc * box).sum() / box.sum()
    found_yx = ((ny - 1) / 2.0 - row) * scale - t_y, (col - (nx - 1) / 2.0) * scale - t_x
    print(f"compact source, found:    (y, x) = ({found_yx[0]:.3f}, {found_yx[1]:.3f}) arcsec")
    print(f"compact source, expected: (y, x) = ({expected_yx[0]:.3f}, {expected_yx[1]:.3f}) arcsec")
    assert imaging.data.header.sky_frame == "north_up"
    assert abs(found_yx[0] - expected_yx[0]) < scale and abs(found_yx[1] - expected_yx[1]) < scale

"""
__Frame Products__

With `frame_products=True`, a reduction also writes per-exposure products under `frames/`.
These stay in the **detector frame**: rotated, possibly flipped, and with non-square pixels
(WFC3/IR is 0.1357 x 0.1214 arcsec). The default `orientation="wcs"` load refuses them, so load
one with an explicit `orientation="native"`. Each frame declares its frame in two places:

- the header WCS of each frame cutout (the exposure's SIP WCS);
- `frames/manifest.json`, through `target_pixel`, `registration.jacobian_arcsec_per_px` (a 2x2
  matrix of east and north arcsec per native pixel at the target, in the same convention as the
  mosaic matrix above) and `registration.roll_deg` (the roll relative to the reference frame).
  Manifests written before version 3 have only `target_pixel`.

The Jacobian is a linear map, so use it near the target and not across the whole cutout:
`registration.jacobian_error_px` gives its largest error within 3.5 arcsec and at the cutout
corners. On ACS F814W these are about 0.08 and 0.5 native pixels. Keck NIRC2 frames record no
Jacobian, because their header WCS is not trusted.

The consumer is `aa.DatasetModel` (joint inversion), not the north-up import.

__Recognising Legacy Frames__

Datasets made before **PyAutoReduce** are not north up, and their stripped headers do not say so:

- **Legacy SLACS** (F814W and similar) are `rot90(north_up, 3)` plus a roll of 1 to 3 pixels:
  a source at `(y, x)` in the legacy file is at `(x, -y)` in the north-up one when both are loaded
  with `orientation="native"`, and at `(-x, -y)` when the north-up file is loaded by default. To recognise one, cross-correlate it against a
  **PyAutoReduce** reduction of the same lens at the four 90-degree rotations, allowing a small
  roll. The best match names the frame.
- **The legacy F160W** is a free-angle affine (theta = 306.77 degrees, flipped), not a multiple
  of 90 degrees. Score the orientation on model residuals and scan the angle freely.

A fit to a legacy dataset and a fit to a **PyAutoReduce** product will show rotated shears and
moved subhalo positions. That is expected. The north-up imaging epic's phase 4 dataset audit goes
through the shipped real datasets one by one, among them slacs1430 and cosmos_web_ring. Check that
audit before reusing a legacy dataset.

The recognition step, on the synthetic product above:
"""
legacy = np.rot90(data_cut, 3)  # what a legacy SLACS file looks like on disk
legacy = np.roll(legacy, 2, axis=1)  # plus its small roll
scores = []
for k in range(4):
    candidate = np.rot90(legacy, -k)
    if candidate.shape != data_cut.shape:
        scores.append(-np.inf)
        continue
    spectrum = np.fft.fft2(data_cut) * np.conj(np.fft.fft2(candidate))
    scores.append(float(np.abs(np.fft.ifft2(spectrum)).max()))
best = int(np.argmax(scores))  # rot90(legacy, -k) is north up when legacy = rot90(north_up, k)
print(f"legacy frame recognised as rot90(north_up, {best}) (scores {np.round(scores, 1)})")
assert best == 3

"""
__Known Deviations__

Two products do not meet the contract yet. The library's conformance test marks both as strict
expected failures:

- **Keck/NIRC2 mosaics** keep their pixels in the detector orientation (the rotator angle is
  not applied to them). Their header WCS is rotated to match, using the position angle from the
  header rotator keywords. Eight cluster frames solved against Gaia DR3 agree with it to 0.1 degrees,
  though its offset is uncertain for data from 2015-04-13 to the end of 2018. `CRVAL` is placed at the
  grid centre by assumption. When the position angle cannot be derived, the products carry no
  sky WCS at all. Either way the default `orientation="wcs"` load refuses them, so load them
  with an explicit `orientation="native"`. Their `reduction.json` records `conforms: false` and where the
  position angle came from.
- **SDSS survey cutouts** pass through the SDSS frame's scan-aligned, rotated WCS. **PyAutoArray**
  refuses them, which is correct. Survey cutouts are colour context, never modelling data.

__Wrap Up__

- Imaging products are north up and east left, with one complete, unrotated WCS shared across
  `data.fits` and `noise_map.fits`. They load north up by default (`orientation="wcs"`).
- `orientation="native"` keeps the rows as on disk. Use it for frame products, Keck/NIRC2
  mosaics and standalone PSF kernels.
- `reduction.json` records the frame under `sky_frame`, including a `conforms` verdict.
- **PyAutoReduce** never writes `PYROWS`.
- Frame products stay in the detector frame and declare it through the header WCS and the frames
  manifest.
- Legacy SLACS and legacy F160W data are in other frames. Recognise the frame before you compare
  fits.

Next: `output_contract.py` for the rest of each product, and **PyAutoReduce**'s
`docs/design/fits_contract.md` for the full contract.
"""
