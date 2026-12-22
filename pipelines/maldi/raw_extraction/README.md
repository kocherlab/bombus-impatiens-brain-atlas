# maldi — imzML MSI region & ion-image pipeline

Tools for working with SCiLS-exported imzML mass-spectrometry imaging data
(Princeton samples `princeton_80524`, `princeton_80642`): extract per-pixel
peptide ion images, and hand-draw + name anatomical regions in napari.

## Layout

```
raw_extraction/
├── slurm_extract.py      # parallel per-pixel extraction: peptide windows + TIC -> parquet/h5/PNG
├── extract_80524.sh      # SLURM batch wrapper (stage .ibd to node-local disk, then extract)
├── build_cache.py        # parse the 1.2 GB .imzML XML once -> compact offset table
├── export_draw_image.py  # build native-res multi-channel TIFF (TIC + peptides) for napari
├── seg_grid.py           # auto-segment sections -> label TIFF + names JSON (the figure's path)
├── import_regions.py     # map labels -> pixels: pixel_regions parquet, region stats, crops
├── regionlib.py          # pure functions (label->pixel, stats, crop); unit-tested
├── test_regionlib.py
├── cache/                # offsets_<sample>.parquet (offset table), cache_<sample>.npz
├── data/                 # raw .7z + extracted .ibd/.imzML (gitignored, ~290 GB)
└── ion_out/              # generated ion images, feature tables (gitignored)
```

## Key facts about the data

- **Centroided / processed** imzML: each pixel stores a peak list (m/z + intensity),
  not a continuous spectrum. You can only read intensities at *picked* peaks.
- **No named regions** in the imzML (they lived in the SCiLS `.slx`); draw them here.
- Pixel grid 2484 × 1013, 20 µm square pixels, 533,563 on-tissue pixels (80524).
- Targets: sNPF v1 @ m/z 974.5891 (SPSLRLRF-amide), Tk2 @ m/z 993.4757
  (APMGFQGMR-amide), both [M+H]+: the data are positive ion mode. Every spectrum
  of the export carries the cvParam "negative scan", which is a label of the
  export and not the polarity. Mass accuracy scatters
  ~±20 ppm, so ±15 ppm is tight; ±30 ppm captures more. Tolerance is configurable.
- **m/z only.** The export has no ion-mobility dimension, so an ion image is the
  signal in an m/z window and can include isobaric ions.
- **Alignment channels are landmarks, not identifications.** `channel_spec.json`
  holds, besides the two readouts, 213 `align` channels (precursor isoform x
  adduct) that only give PASTE3 its features. It was built from
  `data/panel/_superseded/Bombus_MALDI_targets.tsv`, whose amidated and
  [M+Na]+/[M+K]+ masses are wrong and whose fragments are cut at every Lys/Arg
  (README there; `_superseded/` is not part of the public repository). `data/panel/Bombus_MALDI_targets.tsv` has the recomputed
  masses (`fix_target_masses.py`). A spec built from it changes the alignment
  features, so using it means re-extracting both `.ibd` files and repeating
  steps 2 to 4 below, then re-pinning `ion_out.md5` and re-rendering the two
  MALDI figures.

## Usage

```bash
source .venv/bin/activate

# 1. Extract ion images (sNPF, Tk2) + TIC for a sample (SLURM)
bash ../../../config/sbatch.sh extract_80524.sh 15   # 15 = ppm tolerance
#   -> ion_out/ionimg_princeton_80524_ppm15.png   (sNPF + Tk2 by x,y)
#   -> ion_out/features_princeton_80524_ppm15.parquet   (per-pixel, cached)
#   -> ion_out/ionimg_princeton_80524_ppm15.h5          (arrays incl. TIC)

# 2. Build the drawing image, then draw regions LOCALLY in napari
python export_draw_image.py ion_out/features_princeton_80524_ppm15.parquet \
    princeton_80524 ion_out/draw_princeton_80524.tif ion_out/draw_princeton_80524.json
#   (the figure's regions come from seg_grid.py instead)
#   -> labels_draw_princeton_80524.tif + regions_draw_princeton_80524.json

# 3. Import the drawn regions
python import_regions.py ion_out/features_princeton_80524_ppm15.parquet \
    labels_draw_princeton_80524.tif regions_draw_princeton_80524.json \
    princeton_80524 ion_out/regions
#   -> pixel_regions / region_stats parquet + per-region cropped images
```

## Setup and provenance (bimp-st Fig. neuropeptide_spatial)

`scripts/neuropeptides/fig_neuropeptide_spatial.py` reads
`ion_out/aligned_panel_princeton_{80524,80642}.h5ad`. `ion_out/`, `data/`,
`cache/` and `.venv` are gitignored and live only in the checkout that ran
the pipeline (site key `data_repo`, `bimp_st.site`).

- **Worktree or second checkout:** link them, never copy:

  ```bash
  M=$(PYTHONPATH=src .venv/bin/python -m bimp_st.site data_repo)/pipelines/maldi/raw_extraction
  ln -s $M/ion_out pipelines/maldi/raw_extraction/ion_out
  ```

- **Check the inputs:** `ion_out.md5` (tracked) holds the md5 of every file the
  figure reads and of their upstream inputs (panel parquets, per-section slices,
  offset caches, channel specs), plus the sizes of the raw imzML/ibd files.
  `cd pipelines/maldi/raw_extraction && md5sum -c ion_out.md5`
  (the `#` header lines are reported as improperly formatted; every file line
  must say OK).
- **Rebuild from raw** (`data` -> the SCiLS imzML export, site key `maldi_raw`;
  `.venv` -> an environment with the packages its scripts import):
  1. `python build_cache.py data/Princeton_imzmls/princeton_<id>.imzML cache/...`
     (offset tables);
  2. `bash config/sbatch.sh pipelines/maldi/raw_extraction/extract_panel_<id>.sh` -> `ion_out/panel_princeton_<id>.parquet`;
  3. `seg_grid.py` (section regions) then `make_slices.py` ->
     `ion_out/slices_princeton_<id>/slice_###.h5ad`; the MALDI figure panels were built with a cap of 4000 random pixels per section, so pass `4000` as the sixth argument of `make_slices.py` (its default is no cap; `bimp_st.maldi.SECTION_SUBSAMPLE`);
  4. `bash config/sbatch.sh pipelines/maldi/raw_extraction/align_panel_<id>.sh` (PASTE3, `maldi_alignment.py align --method both
     --seed 5`) -> `ion_out/aligned_panel_princeton_<id>.h5ad`. With `both` the
     pairwise fit is only cached; the output is the center alignment.
  A rebuild is checked against `ion_out.md5`.

## Family extraction (SI figure `maldi_anatomy_{worker,queen}`)

`figS_maldi_anatomy_<caste>` draws single sections, not the aligned mean of
panel A, and every number on it traces to the raw imzML through tracked code:

```
raw imzML/ibd (site key maldi_raw, Princeton_imzmls/princeton_<id>.*)
 -> build_cache.py            cache/offsets_<id>.parquet             pinned in ion_out.md5
 -> seg_grid.py, import_regions.py   ion_out/regions/pixel_regions_*.parquet   pinned in family_out.md5
 -> make_slices.py, paste_align.py   ion_out/aligned_panel_*.h5ad   pinned in ion_out.md5
                                     (section order z_slice, slide -> aligned rigid transform)
 -> extract_family.py         ion_out/family/family_<id>.{parquet,json}   pinned in family_out.md5
 -> denovo_scan.py            ion_out/family/denovo_{,targets_}<id>.tsv   pinned in family_out.md5
                              (untargeted foci-vs-rest scan; cited for "no focal SIFamide /
                               allatostatin peak")
 -> scripts/neuropeptides/si_maldi_anatomy.py   results/figures/si/figS_maldi_anatomy_<caste>.{png,pdf}
                                     (PDFs pinned in family_out.md5; registered in
                                      scripts/paper/manuscript_figure_registry.py)
```

All parameters (the 5 ppm node grid, the four peptide families and their
adduct/oxidation members, the 3-node core and flank windows, member selection,
the sections shown, floors/caps/gammas/sigmas, the colours) are in one block,
`src/bimp_st/maldi_family.py`; the extractor, the generator, the printed note
and the caption (`maldi_family.caption`) all read it.

Rerun (SLURM; one job per slide, each stages the ~100 GB `.ibd` to node-local
disk once, runs the extraction twice and fails unless the two outputs are
byte-identical):

```bash
cd pipelines/maldi/raw_extraction && md5sum -c ion_out.md5   # inputs unchanged
cd ../../..
bash config/sbatch.sh pipelines/maldi/raw_extraction/extract_family.sh 80642
bash config/sbatch.sh pipelines/maldi/raw_extraction/extract_family.sh 80524
# after both finish (the scan reads the family parquet; also run twice, byte-identical):
bash config/sbatch.sh pipelines/maldi/raw_extraction/denovo_scan.sh 80642
bash config/sbatch.sh pipelines/maldi/raw_extraction/denovo_scan.sh 80524
cd pipelines/maldi/raw_extraction && md5sum -c family_out.md5   # pins
cd ../../.. && PYTHONPATH=src:scripts .venv/bin/python scripts/neuropeptides/si_maldi_anatomy.py
```

The extraction is CPU-pinned like the other published results (the AMD `main`
partition; `extract_family.sh` exports the same `NPY_DISABLE_CPU_FEATURES` and
`OPENBLAS_CORETYPE` as `generate_all_figures.sh`). Selection of the family
members and their apexes uses the even-z sections only, so the odd sections
never inform which peaks are summed.

Adding a focal ion: put its name and m/z in `SINGLE_IONS` (or a family in
`FAMILIES`) in `maldi_family.py`, re-run `extract_family.sh` (new
`<name>_core`/`<name>_flank` columns), and list the column in `BLOCKS` (a viridis
row) or `OVERLAY_CHANNELS` to draw it. `ion996` (m/z 996.572) and `ion1012`
(1012.545) are extracted this way (untargeted-scan hits, identity open) but not
drawn.
