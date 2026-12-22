# Rebuilding and deploying the web atlas

The live site is **https://kocherlab.github.io/bombus-impatiens-brain-atlas/**. It is served from three places:

| What | Where | Size | Put there by |
|---|---|---|---|
| the page, cells (`base*.bin`), manifests, histology sections and stains, drawings, fonts | `gh-pages` branch → GitHub Pages | ~70 MB | `deploy/gh-pages.sh` |
| per-gene files (9,710: 100 measured + 9,610 inferred) | Cloudflare Worker `bimp-st-genes` → https://bimp-st-genes.kocherlab.workers.dev | ~3.3 GB | `deploy/cloudflare.sh genes` |
| high-resolution histology tiles (both brains, 4 stains, ~0.85 µm/px) | Cloudflare Worker `bimp-st-tiles` → https://bimp-st-tiles.kocherlab.workers.dev | ~350 MB, 17k files | `deploy/cloudflare.sh tiles` |

GitHub Pages caps a site at 1 GB, which is why the genes and tiles live on Cloudflare (free plan:
static assets, no bandwidth cap, at most 20,000 files of at most 25 MiB per Worker). Only the
copies of the manifests on `gh-pages` point at Cloudflare; the local `pages/data/` keeps relative
paths, so a local build works offline. `pages/data/` itself is gitignored on every source branch.

## Rebuild, in order

Steps 1–4 make data and run on a cluster through Slurm; nothing heavier than `ls`, `squeue` or
`rsync` runs on the login node. Jobs are submitted with `bash config/sbatch.sh`, which takes the
partition and QOS for each job class from `config/profiles/slurm/sbatch.env`. Each folder's
README has the exact submission lines.

1. **Cells and measured genes** — `export_data.py --pages` writes `pages/data/base.bin`, the lite
   and hero tiers' source, the 100 measured genes and `manifest.json`. Cell types are the
   expression-only cluster vote on the canonical Tangram run (`bimp_st.paths`).
2. **Inferred genes** — `tools/gene_projection/` (README there): project the canonical Tangram
   mapping onto the snRNA reference, keep genes detected in ≥1% of cells of at least one snRNA
   cell type (plus every panel and neuropeptide gene), and export them as lazy per-gene files.
3. **Gene names** — `python3 viewer/gene_names.py viewer/pages/data` fills each gene's bee
   name, fly ortholog and search aliases from `data/panel/bimp_v43_gene_names.csv` (built by
   `tools/gene_orthologs.py`; see `data/panel/README_gene_names.md`). `export_data.py` does this
   itself; run it by hand after copying a manifest from elsewhere.
4. **Histology** — `tools/histology_slurm/` (README there): the DAPI section stack, the stain
   composites, then the tile pyramid (a Slurm array, one task per brain).

Copy results back with `rsync -rlt` (not `-a`: the cluster's directory modes fail on the Mac), and
copy the gene folder on its own: a whole-`pages/data` sync also brings back the cluster's
`manifest.json` and wipes the names from step 3.

5. **Build** — `node viewer/build-pages.mjs` writes `pages/index.html`, the hero tier
   (`base-hero.bin`, every queen cell of the lite tier) and copies `assets/`.
6. **Check locally** —
   ```bash
   node viewer/tools/serve.mjs viewer/pages        # http://127.0.0.1:8765/
   node viewer/test/smoke-site.mjs                     # home, every cell, histology, six named genes
   ```

## Deploy

```bash
npx wrangler login                       # once per machine (Cloudflare account; subdomain "kocherlab")
viewer/deploy/cloudflare.sh all      # or: tiles | genes — only when that data changed
viewer/deploy/gh-pages.sh            # builds, commits to a temporary gh-pages worktree, stops
viewer/deploy/gh-pages.sh --push     # …and pushes; the site updates in a minute or two
node viewer/test/smoke-site.mjs https://kocherlab.github.io/bombus-impatiens-brain-atlas/
```

`cloudflare.sh` refuses to upload genes unless every file the manifest lists is present and
non-empty. `gh-pages.sh` names the source commit in its commit message.

**Histology gate.** `gh-pages.sh` and `cloudflare.sh tiles|tiles-hq|all` first run
`tools/check_histology.py` on `pages/data` and stop if it fails. It reads `histo/manifest.json`,
`histo/registration.json` and `histo_stains/stains_check.json` and fails when any section has a
DAPI correlation `dapi_r` below 0.5, a residual DAPI shift `|dapi_shift_um|` above 10 µm, no
`stains_check.json` row, or a fraction of at least 0.05 of the atlas cells at its z level outside its
image `bounds`; a fraction above 0.005 is only a warning, since the overview canvas can clip a
strip of tissue at a section edge (thresholds: the constants at the top of the script). The bounds
check reads the atlas the manifest records (`frame.atlas`, as recorded or under this checkout or the
`data_repo` checkout) and never substitutes another; when it is not found, pass
`HISTOLOGY_CHECK_ARGS="--atlas <h5ad>"`, or `HISTOLOGY_CHECK_ARGS=--no-bounds` to skip it on purpose
(the report says so). The scripts run the gate with `PYTHON`, else the repo's `.venv/bin/python`,
else `python3`; it needs Python 3.9 or newer with h5py and numpy, and the scripts stop with a
message otherwise. Run it by hand after the histology export, before copying anything back:

```bash
PYTHONPATH=src .venv/bin/python viewer/tools/check_histology.py --data viewer/pages/data [--json]
```

## Things that have bitten

- **Never run `wrangler` from `viewer`.** With no config file it "auto-configures" the
  folder (writes `wrangler.jsonc`, adds itself to `package.json`) and starts deploying all of
  `pages/` as a Worker. `cloudflare.sh` runs it from a temporary staging folder instead.
- **A root-owned `~/.npm` cache** breaks `npx wrangler` with `EACCES`/`EEXIST`; set
  `NPM_CONFIG_CACHE` to a folder you own, or `sudo chown -R $(id -u) ~/.npm`.
- **Cross-origin timing hides status codes**: in the browser's resource timing, a Cloudflare tile
  or gene shows status 0 unless the server sends `Timing-Allow-Origin`. That is not a failure;
  fetch it directly to check.
- **The live gene count is a checked number**: a number check reads the deployed
  manifest, so changing the inferred set changes a checked value.
- **A site build can point the site back at superseded gene files, with no error.** The inferred
  genes of the canonical mapping are served as `genes/c<NNNN>.b4`, and the deployed manifest says
  `inferredMapping: canonical`. The exporter names its files `genes/i<NNNN>.b4`, the names of the
  superseded mapping's files, which the Worker still serves; and a gene file is only valid with
  the `hi` scale of the manifest entry naming it. So a site built from a local `pages/data` must
  take its gene entries from the deployed manifest. `gh-pages.sh` does that
  (`deploy/site_genes.py overlay`; `GENES_MANIFEST=<manifest.json>` names another source) and then
  runs `site_genes.py check`, which stops the build unless the manifest keeps the canonical
  inferred genes, every gene entry and every section's tiles of the site it replaces, and holds
  no absolute path (`frame.atlas` is cut to its `results/...` part).
- **`manifest.version` names the cells, not the genes.** `index.html` carries the lite index of
  one version; a manifest with another version makes the 100,000-cell tier (phones) drop its
  index. A change to gene entries alone keeps the version.

## New inferred gene files without a data rebuild

When only the inferred genes change (a new projection), the site is not rebuilt:

1. `tools/gene_projection/stage_gene_files.py` (Slurm) checks the fresh export against the
   deployed set and writes the Worker bundle (every served file plus the new ones under new
   names) and the site's two gene files (`site_fragment/data/manifest.json`, `inferred_meta.json`).
2. `deploy/publish_genes.template.sh` uploads the bundle; the live site is unaffected, since its
   manifest still names the old files.
3. `deploy/combine_site.py --site <the deployed tree or a candidate built on it> --genes
   <fragment manifest> --inferred-meta <fragment inferred_meta> [--page pages] --out <dir>`
   writes the candidate site and its md5 list, and refuses a result that fails the check above.
   Publish that tree as one commit.

`inferred_meta.json` from the fragment pairs the canonical identity with the `c*` names: it is a
site file, never an exporter cache for a local `pages/data`.

## Higher-resolution tiles: measured sizes and Cloudflare limits

Size estimates from `export_tiles.py --estimate` (sections 3 and 14 of each brain, 3 levels, 512 px WebP;
Slurm job, ~1.5 h, writes nothing but the estimate). Today's tiles are `--upscale 4`.

| `--upscale` | µm/px queen / worker | DAPI only | all four stains | tiles per section (L0/L1/L2) |
|---|---|---|---|---|
| 4 (deployed) | 0.68 / ~0.68 | 30 / 33 MB | 152 / 181 MB | worker 52 / 15 / 4 |
| 8 | 0.44 / 0.34 | 68 / 76 MB | 405 / 512 MB | queen 153–159 / 43–47 / 13–14, worker 181–183 / 52 / 15 |

8× costs about three times the bytes and over three times the files of 4×. Bytes are not the constraint; the free-plan
**20,000 files per Worker** is: `bimp-st-tiles` already holds ~17k, so any higher-resolution set needs
its own Worker (extrapolated, not measured: DAPI-only 8× is roughly 19–20k files, so two Workers to be
safe; all stains at 8× or native resolution is several Workers). Measured for the DAPI-only sets that
were built: 8× is 14,946 files / 133 MB (one Worker); native is 41,267 files / 253 MB (three Workers).

**Native resolution** (Xenium is 0.2125 µm/px): `--upscale 16` for the queen (0.22-0.23 µm/px) and
`--upscale 12` for the worker (0.217–0.221 µm/px; 16 would oversample it to 0.166). At 8× the queen was
2×2-binned (0.44 µm/px) and the worker already unbinned (0.33), so native is a clear gain for the queen
(chromatin texture resolves) and a modest one for the worker. Registration is unchanged: native level 1
has the 8× level-0 grid for the queen and matches it pixel for pixel (r 0.999, zero shift).
Per section, queen ~775 tiles (L0/L1/L2 ~580/158/45) and ~4.6 MB, worker ~515 (~385/105/30) and ~3 MB;
the 8× set has 2.0 / 1.9 MB. Exact counts come from the overview alpha alone: queen 23,267, worker
18,000, so 41,267 files and three Workers of ≤19,000.

### Building the native DAPI tiles

1. **Export** (Slurm, one task per section, day class, 4 cpu, 24 GB; measured peak 8.7 GB queen, 5 GB
   worker): `bash config/sbatch.sh viewer/tools/histology_slurm/05_tiles_native.sbatch`, with
   `DATA_REPO`, `ATLAS`, `PY` and either `DATA_OUT` or `HISTO` (read only) plus `NATIVE_OUT` set as
   needed. Pass `ATLAS` explicitly: `env.sh` greps `TANGRAM_REL = "..."` from `viewer/export_data.py`,
   where it is now an f-string, so the default comes out empty. The per-brain stretch (6 sample sections: ~50 min queen, ~27 min worker) is
   computed once into `histo_tiles_native_stretch.json` by the first task of each brain, the other tasks
   wait for it; then a section takes ~8 min (queen) or ~5 min (worker). With the stretch already cached, the 65-task array ran in 15 min wall (02:29-02:44, 2026-12-01; max 9 min, 5.8 GB per task).
2. **Shard**: `python3 viewer/tools/shard_hq_tiles.py <data> --tiles-dir histo_tiles_native --prefix native`
   (`--dry-run` prints the plan and checks every tile without writing). Hosts are
   `https://bimp-st-tiles-native<n>.kocherlab.workers.dev/`; `cloudflare.sh` does not yet have a
   `tiles-native` target.

### All four stains at native resolution

The other three stains are exported the same way, one stain per run, each into its own folder
(`histo_tiles_native_<stain>/`): `STAIN=boundary bash config/sbatch.sh
viewer/tools/histology_slurm/05_tiles_native.sbatch` (then `rna18s`, `smavim`). Every plane is sampled
from the same per-crop image through the same transform as DAPI, so a per-stain run reproduces the
bytes of a joint one, and the stains share DAPI's frame, levels and `have` masks. Then

    python3 viewer/tools/shard_stain_tiles.py --tiles dapi=<dir> --tiles boundary=<dir> \
        --tiles rna18s=<dir> --tiles smavim=<dir> --out <shards> --manifest <data>/histo/manifest.json

checks the four sets against one another (same levels, every tile present, none empty), cuts whole
sections into shards of at most 19,000 files, the same cut for every stain, and gives each section
one tile `path` whose host carries `{key}`: `https://bimp-st-tiles-all-{key}-<n>.kocherlab.workers.dev/`.
Each shard folder is a complete Worker bundle (tiles, `_headers`, and an `.assetsignore` that lists
`.wrangler`). Measured: 4 × 40,976 tiles, 1,879 MB (DAPI 256, boundary 684, 18S 406, interior 533),
three cuts, twelve Workers.

In the viewer, stains add in linear light and a stain without tiles for a section is read from the
section's own image inside the tile pass, so a section with DAPI-only tiles still shows every stain
on show. `node viewer/test/stain-blend.mjs` checks both cases on synthetic tiles (saturated DAPI
under two half-section stains) at every tile level.

The export runs on Slurm (`tools/histology_slurm/03_tiles.sbatch`), but the cluster holds no
Cloudflare credentials and no `wrangler`, so the upload (`cloudflare.sh`) is run from a machine with
`npx wrangler login`, or on a compute node with an API token in `CLOUDFLARE_API_TOKEN`. The account's
plan cannot be read from here; `npx wrangler whoami` and the dashboard show it.

### Building and deploying the 8× DAPI tiles (not yet deployed; the export had not finished when this was written)

Each step is a separate command; none of this touches the live `bimp-st-tiles` Worker or the 4× tiles.

1. **Export** (Slurm, one task per brain, own folder `histo_tiles_hq/`, day class, 64 GB):
   `mkdir -p viewer/tools/histology_slurm/logs && bash config/sbatch.sh viewer/tools/histology_slurm/04_tiles_hq.sbatch`
   (from the repo root; in a worktree set `DATA_REPO` and `DATA_OUT` as for the other steps). It runs
   `export_tiles.py --upscale 8 --stains dapi --url-dir histo_tiles_hq`.
2. **Merge and shard** after copying `histo/`, `histo_stains/`, `histo_tiles/` and `histo_tiles_hq/` into `pages/data/`:
   `python3 viewer/tools/histology_slurm/merge_manifest.py` then
   `python3 viewer/tools/shard_hq_tiles.py`. The second cuts whole sections into shards of at most
   19,000 files (`histo_tiles_hq_shards/hq<n>/`) and gives each section its own tile `path` on
   `https://bimp-st-tiles-hq<n>.kocherlab.workers.dev/`. Run them in that order: `merge_manifest.py`
   rewrites every section's tiles back to the 4× set.
3. **Check locally** (`serve.mjs`, `smoke-site.mjs`) before any upload. Sections with HQ tiles show only
   DAPI at full resolution; the other stains stay at overview resolution there.
4. **Upload**: `viewer/deploy/cloudflare.sh tiles-hq` creates one Worker per shard. It needs either
   `npx wrangler login`, or `CLOUDFLARE_API_TOKEN` (the "Edit Cloudflare Workers" token template) and
   `CLOUDFLARE_ACCOUNT_ID` in the environment; it is not part of `all`. wrangler 4.86 installs and
   dry-runs on the cluster (`--dry-run` needs no login).
5. **Publish**: `viewer/deploy/gh-pages.sh --push`. Per-section HQ paths are already absolute URLs
   and are kept as they are.
