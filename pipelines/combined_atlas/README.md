# Combined atlas pipeline

Combines the aligned queen and worker atlases into one object, clusters it, maps
snRNA-seq cell types onto it with Tangram2, and runs the queen-worker
differential analysis.

## Pipeline

```
[queen aligned_clustered] + [worker aligned_clustered]
    → combine → cluster ─┬→ differential
                          └→ tangram, tangram_loocv   (only with --config out_tag=<new tag>)
```

The default target writes nothing under `results/`. Tangram rules run the
recipe chosen by the configuration grid (sqrt of the depth-normalized counts on
both sides, uniform spatial prior, reference-side `cluster_density_within`,
`lambda_d` 1, 500 epochs, cluster mode) under a new tag; the untagged basename
and the protected tags (`bimp_st.paths.PROTECTED_TANGRAM_TAGS`: the canonical ensemble and the legacy `g2_R2_s42`) are
refused. The canonical labels are the mean over seeds 42-51 of that recipe's
per-cell cluster probabilities, voted with `hierarchical_vote`:
`scripts/identity/run_canonical_rebuild.sh` (stages `prep`, `fit` as a 10-task
array, `ensemble`) builds them under `bimp_st.paths.REBUILT_TANGRAM`. The
shared profiles rerun on mtime only, so editing a shell line does not schedule
a rebuild of the canonical `data/combined_clustered.h5ad`.

## Scripts

| File | Purpose | CLI |
|------|---------|-----|
| `combined_analysis.py` | Combine brains, cluster, differential | Typer: `combine`, `cluster`, `differential` |
| `tangram_mapping.py` | Tangram cell type mapping + validation | Typer: `train`, `qc`, `cross-validate` |



## Usage

```bash
# Combine, cluster, differential
uvx --from snakemake --with snakemake-executor-plugin-slurm snakemake --profile ../../config/profiles/slurm

# A new single-seed Tangram run (the grid's recipe, another seed)
uvx --from snakemake --with snakemake-executor-plugin-slurm snakemake --profile ../../config/profiles/slurm --config out_tag=g2_R2_s43 tangram_seed=43

# Requires both per-brain pipelines to have completed first
```

## Output

| File | Description |
|------|-------------|
| `data/combined_clustered.h5ad` | Combined cells from both brains, clustered |
| `results/tangram/combined_clustered_<tag>_tangram.h5ad` | + Tangram cell type predictions (the legacy canonical run, tag `g2_R2_s42`, came from `tangram_mapping.py train` via `scripts/identity/run_tangram_remap_grid*.sh`; load it with `bimp_st.paths.load_tangram`) |
| `results/tangram/loocv_<tag>/` | gene-imputation leave-one-out CV (`tangram_loocv`) |

`tangram_mapping.py qc` is not a rule: it writes fixed, untagged PNGs into
`results/tangram_qc/` whatever the tag.
