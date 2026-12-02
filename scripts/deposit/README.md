# Public data deposit

This directory builds the public data deposit: a staging tree of symlinks to the
source files, small tracked files copied as bytes, files written by the two
exporters, and manifests. The builder copies this README into the root of every
staging tree.

## What the deposit holds

| staging path | record | contents | source |
|---|---|---|---|
| `geo/snrna/fastq/<well>/` | GEO + SRA | snRNA-seq FASTQs, four GEM wells (queen and worker multiplexed on-chip) | site key `snrna_source` |
| `geo/snrna/processed/<well>/<sample>/` | GEO | Cell Ranger 10.0.0 filtered and raw matrices, metrics, CellBender output | `snrna_source` |
| `geo/snrna/processed/atlas/` | GEO | the three snRNA reference objects with display-name labels, `snrna_reference_labels.csv.gz` (the unresolved cluster prints as `Unknown`) | written by `export_snrna_reference.py` from `paths.SN_*` and `data/annotations/snrna_reference/labels.csv.gz` |
| `geo/xenium/<brain>/` | GEO | the 32 Xenium Onboard Analysis output bundles (directories; tar before upload) | `data/<run>/` of this checkout or `data_repo` |
| `zenodo/Z1_atlas/public/` | Zenodo Z1 | release-ready atlas objects (below) | written by `export_public_objects.py` |
| `zenodo/Z1_atlas/source_as_is/` | Zenodo Z1 (to decide) | the canonical Tangram ensemble, its first seed and two seed fits, the central / optic / stitched comparator runs, run sidecars, region flags | `paths.CANONICAL_TANGRAM`, `paths.CANONICAL_CENTRAL` / `_OPTIC` / `_STITCHED`, `results/nine_region/` |
| `zenodo/Z1_atlas/annotations_v4/` | Zenodo Z1 | hand-drawn region GeoJSONs (QuPath pixels, 0.2125 um per pixel) and their README | tracked `data/annotations/<brain>/v4/` |
| `zenodo/Z1_atlas/panel/` | Zenodo Z1 | probe to BIMP v4.3 crosswalk, gene names, the panel design | tracked `data/panel/` |
| `zenodo/Z2_maldi/` | Zenodo Z2 | processed MALDI-MSI objects and volumes; raw imzML | `pipelines/maldi/`, site key `maldi_raw` |
| `zenodo/Z3_resources/figure_source_data/` | Zenodo Z3 | the tables the figures plot and the quoted numbers are recomputed from (ten-seed means where the quoted numbers read them), per-region caste effects from single-pass expression | `results/` |
| `zenodo/Z3_resources/supplementary_data/` | Zenodo Z3 | every Supplementary Data CSV and `SUPPLEMENTARY_DATA.md` | `manuscript_figure_registry.SUPPLEMENTARY_DATA` |
| `zenodo/Z3_resources/microct/`, `webviz_bundle` | Zenodo Z3 | micro-CT volume (third party; needs permission), the web viewer's data export | `data/microct/`, `viewer/pages/data/` |
| `ncbi/` | NCBI | BIMP_v4 assembly, OGS v4.3 GTF, candidate assembly reads | `snrna_source`, site key `genomes_dir` |
| `MANIFEST.tsv` (and one per record) | | staging path, source, size, md5 (`pending` / `deferred` where not computed), description | written by `build_staging.py` |
| `geo_metadata_draft.tsv` | | draft GEO sample sheet (8 snRNA + 32 Xenium samples) | `build_staging.py` |

### The public atlas objects (`zenodo/Z1_atlas/public/`)

| file | what it is |
|---|---|
| `bimp_atlas_xenium_public.h5ad` | both brains, every atlas cell x the panel genes |
| `queen_atlas_9region_public.h5ad`, `worker_atlas_9region_public.h5ad` | the per-brain objects (own Leiden as `leiden_brain`, UMAP), 101 panel probes |
| `tangram_labels_public.parquet` | per cell: canonical `cell_type`, and `tangram_cell_type__<run>` of the canonical ensemble, two seed fits and the central / optic / stitched runs |
| `EXPORT_REPORT.json`, `README_EXPRESSION.md` | counts and checks behind every step; what `X` and the coordinates hold |

In every exported h5ad:

- **Labels.** `obs['cell_type']` is the canonical label: the expression-only
  `cluster_labels.hierarchical_vote` over the Leiden clusters of the combined
  atlas, on the corrected Tangram ensemble (`paths.CANONICAL_TANGRAM`), checked
  equal cell for cell to `results/labels/<canonical tag>/cell_labels.parquet`.
  `obs['tangram_cell_type']` is the per-cell Tangram call. Values are display
  names: the unresolved reference cluster prints as `Unknown`, an undecided
  cluster as `Mixed`.
- **Expression.** `X` is one `normalize_total(1e4)` + `log1p` pass of
  `layers['counts']` (integer counts), rebuilt at export
  (`uns['bimp_norm']['passes'] == 1`). The per-brain source objects store an X
  normalised more than once; the export never ships it.
- **Coordinates.** `obsm['spatial_aligned']` is the seed-consensus PASTE3 frame
  (`alignment_method` `robust_s0-9`), in Xenium pixels: multiply by 0.2125 for
  microns. It stacks one brain's sections by a rigid rotation and translation
  each; it is not slide coordinates. `obsm['spatial_um']` holds the raw section
  coordinates in microns, joined on `(slice_name, cell_id)`; the export checks
  on every section that pairwise distances agree. `obs['z_level']` orders the
  sections.
- **Regions.** `in_<region>` for the eight regions of `nine_region_common`,
  nullable: NA means the section was not traced, never False.
- **Names.** `obs_names` are `<brain>__<slice_name>__<cell_id>` (unique); the
  source index is kept in `obs['source_obs_name']`.

## Versions

The deposit is built from whatever `bimp_st.paths` names as canonical at the
commit it runs from; nothing names a run tag by hand. At the time of writing that
is the Tangram ensemble `canon2_sq_ens10` (labels in `results/labels/canon2_sq_ens10/`),
its combined object `results/spatial_combined/canon2/` (Leiden 2.2, single-pass
X), the comparator runs `canon2_sq_{central,optic}_s42` and `canon2_sq_stitched`,
the eight-region flags of `annotations_v4`, and the robust alignment
`robust_s0-9`. Superseded objects (`results/tangram/_superseded`, the `g2_R2`
and column-fix runs, imputed objects) are never staged; `build_staging.py`
refuses a plan that names one.

## Rebuild

Set the site keys first (`config/site.example.toml`): `deposit_staging`,
`snrna_source`, `genomes_dir`, `maldi_raw`, and the two GEO metadata values
`snrna_individuals_per_sample` and `snrna_instrument`. The launcher checks all of
them, and that every linked source is present, before it exports anything.

Into a new, empty root (the exporters and the builder refuse to overwrite an
older tree; a link that points elsewhere stops the build):

```bash
# 1. plan: sources, sizes, what changes against the current tree (read-only);
#    a MISSING line marked REQUIRED will stop step 2
PYTHONPATH=src:scripts .venv/bin/python scripts/deposit/build_staging.py --dry-run
PYTHONPATH=src:scripts .venv/bin/python scripts/deposit/export_public_objects.py

# 2. keys + sources, export, stage, check (Slurm, ~128 GB, a few hours)
BIMP_DEPOSIT_STAGING=/path/to/new_root BIMP_MANUSCRIPT=/path/to/latex_sources \
  bash config/sbatch.sh scripts/deposit/run_deposit_exports.sh

# 3. re-check at any time (read-only)
PYTHONPATH=src:scripts .venv/bin/python scripts/deposit/check_staging.py --root /path/to/new_root
```

Every item of the plan is required. `build_staging.py` writes nothing and exits
non-zero while a source or an exporter output is missing, except the items in
`staging_layout.KNOWN_NOT_PRODUCED` (today: `zenodo/Z3_resources/webviz_bundle`,
the viewer export, not yet re-run from the canonical object) and any passed
with `--allow-missing`. Small text files (`.json`, `.csv`, `.tsv`, `.txt`, `.md`,
`.yaml`, under 5 MB) that name an absolute path on this cluster are staged as
copies with the path cut back to its repository-relative tail (`results/...`)
or to its file name. Today that applies to three figure-source JSONs
(`fig_s_tangram_confidence_stats.json`, `loocv_null_canon2_sq/summary.json`,
`loocv_canon2_sq/combined_clustered_loocv_run.json`) and to the Cell Ranger
`config.csv` files.

Run it after the producers of the staged tables have rerun: a figure source or
Supplementary Data file is staged as it stands in `results/`.

## Left out

Figure-source tables the deposit does not stage:

| file (under `results/`) | on disk | why |
|---|---|---|
| `reframe/celltype_anatomy/blast_radius_crosstab.csv` | no | never produced at the canonical labels; a diagnostic of `optic_glia_vote_diagnostic.py`, read by no figure or quoted number |
| `reframe/celltype_anatomy/counts_cluster_vote.csv` | no | never produced at the canonical labels; a cache of `celltype_anatomy_sankey.py`, read by no registry entry or quoted number |
| `reframe/snrna_region_feasibility/celltype_x_compartment_crosstab.csv` | no | never produced; read by no figure or quoted number |
| `reframe/celltype_3d_adjacency/enrichment_diff_3d_minus_2d.csv` | yes | analysis no figure or quoted number reads |
| `reframe/celltype_3d_adjacency/global_freq.csv` | yes | as above |
| `reframe/celltype_3d_adjacency/self_adjacency.csv` | yes | as above |
| `figures/fig2/regional_abundance.csv` | yes | read only by `caste_de/regional_degs_panels.py`, which no published figure or quoted number uses |

Also not staged: superseded objects (`results/tangram/_superseded`, the legacy
configuration and its column-fix runs), the imputed-expression objects (22-51 GB
each, reproducible from the mapping), the per-crop h5ads (each embeds its
morphology image; the exports carry their micron coordinates), and the per-brain
atlas objects as stored (their X is normalised more than once; the exporter
writes them with X rebuilt).

## Checks (`check_staging.py`)

- `manifest`: every manifest row resolves (no broken link), every exporter
  output is there, no path or source names a superseded object, and every item
  of the rebuilt plan is present (a missing source fails unless it is in
  `KNOWN_NOT_PRODUCED`).
- `labels`: every exported label is a canonical display name; none is `Other`,
  the unresolved cluster's internal key or the unlabeled sentinel; the atlas was
  built from `paths.CANONICAL_TANGRAM` and carries no superseded column.
- `single_pass`: `X` of each exported object equals one pass from its counts on
  a seeded row sample (`normalize.require_single_pass`); objects staged as they
  are declare their X a Tangram input and carry `layers['counts']`.
- `supp_data`: each staged Supplementary Data file has the md5 of the
  copy in the LaTeX sources (the submodule, or the clone `BIMP_MANUSCRIPT` names).
- `paths`: no staged small text file names an absolute path on this cluster or
  a home directory. The manifests and the GEO sheet, the tree's bookkeeping,
  are not scanned; their `source_path` column is absolute by design, so do not
  upload them as they are.

## Scripts

- `staging_layout.py`: what the deposit holds, shared by the three scripts below.
- `build_staging.py`: the staging tree, manifests and GEO sheet; `--dry-run`
  prints the plan.
- `export_public_objects.py`: the release-ready atlas objects and label table.
- `export_snrna_reference.py`, `snrna_reference_labels.py`: the snRNA objects
  and their tracked label table.
- `check_staging.py`: the four checks above.
- `run_deposit_exports.sh`: the Slurm launcher for the whole rebuild.
- `supplementary_data_csvs.py`, `sd_cellranger_qc.py`, `sd_egapx_inputs.py`,
  `export_numbered_si.py`: the Supplementary Data and journal copies.
