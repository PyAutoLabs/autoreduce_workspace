# PyAutoReduce Workspace

Example scripts for preparing telescope observations for modeling with **PyAutoLens** and **PyAutoGalaxy**. Start with the map of the instruments, then explore the examples for yours.

## Getting Started

- **[Start with the map](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/start_here.py)** — find your telescope, see how far its reduction has been proven, and choose which data to model.
- **[Follow a full reduction](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_acs/start_here.py)** — take Hubble ACS imaging from archival exposures to a dataset ready for modeling.
- **[Explore PyAutoReduce](https://github.com/PyAutoLabs/PyAutoReduce)** — find the library and installation information.
- **[Read the guides](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/guides)** — learn about target settings, noise maps and the files a reduction produces.

See [Find Your Examples](#find-your-examples) below to choose where to start.

You can read the examples without running them. Running a reduction requires the instrument’s software, network access and space for downloaded exposures; the first run can take minutes to hours.

## Find Your Examples

Examples live in `scripts/`, grouped by instrument.

<!-- maturity:start -->
| I want to… | Start here | Status |
|---|---|---|
| Reduce Hubble ACS imaging | [HST ACS](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/hst_acs) | F814W mosaic: stars in research, lensing in research; F814W exposures: stars in research, lensing unresearched |
| Reduce Hubble WFC3 ultraviolet or visible imaging | [HST WFC3 UVIS](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/hst_wfc3_uvis) | Unresearched |
| Reduce Hubble WFC3 infrared imaging | [HST WFC3 IR](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/hst_wfc3_ir) | F160W mosaic: stars failed, lensing failed; F160W exposures: stars passed, lensing in research |
| Reduce James Webb NIRCam imaging | [JWST NIRCam](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/jwst_nircam) | Unresearched |
| Reduce Keck adaptive-optics imaging | [Keck NIRC2](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/keck_nirc2) | Unresearched |
| Prepare ALMA interferometer data | [ALMA](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/alma) | Unresearched |
| Download survey images for visual context | [Survey cutouts](https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/surveys) | Unresearched |
<!-- maturity:end -->

Each instrument folder has a README explaining its examples. Reduced datasets are written to `output/`; downloaded exposures and reference files are stored in `cache/`.

Survey cutouts provide visual context around a target; they are not prepared for scientific model fitting.

## Understand Your Results

Each reduced dataset folder has two files for you to open: `reduction.png`, one sheet of pictures showing the data, noise, PSF and how well the PSF fits stars, and `reduction.md`, a written report of how the dataset was reduced, starting with how far this kind of reduction has been proven. If a dataset was reduced before these files existed, `autoreduce.report(path)` writes them.

For imaging reductions, the files a model loads are a science image, a noise map and a point spread function (PSF), which describes how the telescope blurs the image. A reduction record, `reduction.json`, stores every setting and processing detail.

The [output guide](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/guides/output_contract.py) explains these files, the different outputs for individual exposures and interferometer data, and how to load them for modeling.

## Community and Contributing

Ask questions, suggest improvements and share your work in [PyAutoLabs Discussions](https://github.com/orgs/PyAutoLabs/discussions), or chat with us on [Slack](https://join.slack.com/t/pyautolens/shared_invite/zt-2cufp4eyf-fXfgMxRGuvg~bMrI3uOAxg).

## License

See the [PyAutoReduce license](https://github.com/PyAutoLabs/PyAutoReduce/blob/main/LICENSE).
