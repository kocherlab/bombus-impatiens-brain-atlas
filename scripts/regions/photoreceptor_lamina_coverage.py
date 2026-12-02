"""Does the queen > worker photoreceptor share track lamina coverage of the sections?

Per section (cluster-vote labels of the canonical run): the share of cells voted
Photoreceptors and the share flagged in the lamina. Reports the caste difference of
the section means against the mean within-brain SD (the ratio the composition
paragraph uses), and an OLS of the photoreceptor share on lamina share plus a
caste term (sections of one brain per caste: descriptive, the P value is
optimistic). Writes per_section.csv and summary.json to
results/reframe/photoreceptor_coverage/.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/regions/photoreceptor_lamina_coverage.py
"""

import json

import anndata as ad
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from bimp_st.nine_region_common import attach_region_flags
from bimp_st.paths import CANONICAL_TANGRAM_TAG, RESULTS, SPATIAL_COMBINED

OUT = RESULTS / "reframe" / "photoreceptor_coverage"
LABELS = RESULTS / "labels" / CANONICAL_TANGRAM_TAG / "cell_labels.parquet"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = ad.read_h5ad(SPATIAL_COMBINED, backed="r")
    obs = a.obs[["slice_name", "cell_id", "brain"]].reset_index(drop=True)
    b = ad.AnnData(obs=obs)
    attach_region_flags(b, regions=["lamina"])
    o = b.obs
    lab = pd.read_parquet(LABELS)
    key = o["slice_name"].astype(str) + "|" + o["cell_id"].astype(str)
    lk = lab["slice_name"].astype(str) + "|" + lab["cell_id"].astype(str)
    vote = pd.Series(lab["cluster_vote"].astype(str).values, index=lk.values)
    o["pr"] = vote.reindex(key.values).values == "Photoreceptors"
    o["lam"] = o["in_lamina"].astype("boolean").fillna(False).astype(bool)
    g = o.groupby("slice_name", observed=True)
    sec = pd.DataFrame(
        {
            "brain": g["brain"].first().astype(str),
            "pr_share": g["pr"].mean(),
            "lamina_share": g["lam"].mean(),
        }
    )
    sec.to_csv(OUT / "per_section.csv")
    q, w = sec[sec.brain == "queen"], sec[sec.brain == "worker"]
    sd = (q.pr_share.std(ddof=1) + w.pr_share.std(ddof=1)) / 2
    sec["worker"] = (sec.brain == "worker").astype(int)
    m = smf.ols("pr_share ~ lamina_share + worker", data=sec).fit()
    s = dict(
        n_sections_queen=len(q),
        n_sections_worker=len(w),
        pr_pct_queen=100 * q.pr_share.mean(),
        pr_pct_worker=100 * w.pr_share.mean(),
        sd_ratio=abs(q.pr_share.mean() - w.pr_share.mean()) / sd,
        ols_worker_pp=100 * float(m.params["worker"]),
        ols_worker_p=float(m.pvalues["worker"]),
        ols_lamina_coef=float(m.params["lamina_share"]),
        ols_lamina_p=float(m.pvalues["lamina_share"]),
    )
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    assert np.isfinite(list(s.values())).all()


if __name__ == "__main__":
    main()
