"""OvaLLM core: pull the TCGA ovarian cohort from cBioPortal and analyze it.

I keep the analysis code here, separate from the Streamlit app, so I can
test it and also run it from the command line. The app just displays
whatever these functions return.

Data: Ovarian Serous Cystadenocarcinoma (TCGA, PanCancer Atlas) via the
public cBioPortal API. No key needed. A snapshot gets cached in data/ so
the app still works offline and the tests are not at the mercy of the API.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://www.cbioportal.org/api"
STUDY = "ov_tcga_pan_can_atlas_2018"
SNAPSHOT = Path(__file__).parent / "data" / "tcga_ov_snapshot.json"

# Genes I look at. Mix of the usual high-grade serous ovarian cancer
# suspects: TP53 is altered in almost every case, BRCA1/2 and friends
# matter for PARP inhibitors, and MYC/CCNE1/MECOM are common amplifications.
GENES = {
    "TP53": 7157, "BRCA1": 672, "BRCA2": 675, "NF1": 4763, "RB1": 5925,
    "CDK12": 51755, "PIK3CA": 5290, "KRAS": 3845, "ARID1A": 8289,
    "PTEN": 5728, "MYC": 4609, "CCNE1": 898, "AKT2": 208, "MECOM": 2122,
    "RAD51C": 5889, "PALB2": 79728,
}

CLINICAL_FIELDS = [
    "AGE", "AJCC_PATHOLOGIC_TUMOR_STAGE", "GRADE",
    "OS_MONTHS", "OS_STATUS", "PFS_MONTHS", "PFS_STATUS",
    "FRACTION_GENOME_ALTERED", "TMB_NONSYNONYMOUS",
]


def _post(path: str, body: dict, params: dict | None = None) -> list:
    r = requests.post(f"{API}{path}", json=body, params=params, timeout=90)
    r.raise_for_status()
    return r.json()


def _get(path: str, params: dict | None = None):
    r = requests.get(f"{API}{path}", params=params, timeout=90)
    r.raise_for_status()
    return r.json()


def fetch_snapshot() -> dict:
    """Download the cohort and save a trimmed snapshot to data/.

    Only keeps what the app uses: which samples have a mutation or a
    high-level copy number change in each panel gene, plus a few clinical
    fields per patient. The raw API responses are way bigger than needed.
    """
    entrez = list(GENES.values())
    by_entrez = {v: k for k, v in GENES.items()}

    # Mutation denominator is the sequenced sample list, CNA denominator is
    # the CNA sample list. They differ, so frequencies need the right one.
    n_sequenced = _get(f"/sample-lists/{STUDY}_cnaseq")["sampleCount"]
    n_cna = _get(f"/sample-lists/{STUDY}_cna")["sampleCount"]
    n_patients = _get(f"/studies/{STUDY}")["allSampleCount"]

    mutations = _post(
        f"/molecular-profiles/{STUDY}_mutations/mutations/fetch",
        {"entrezGeneIds": entrez, "sampleListId": f"{STUDY}_all"},
        {"projection": "SUMMARY"},
    )
    cna = _post(
        f"/molecular-profiles/{STUDY}_gistic/discrete-copy-number/fetch",
        {"entrezGeneIds": entrez, "sampleListId": f"{STUDY}_cna"},
        {"discreteCopyNumberEventType": "ALL", "projection": "SUMMARY"},
    )
    clinical_rows = _get(
        f"/studies/{STUDY}/clinical-data",
        {"clinicalDataType": "PATIENT", "projection": "SUMMARY",
         "pageSize": 100000},
    )

    alterations = {g: {"mutated": set(), "cna": set()} for g in GENES}
    for m in mutations:
        alterations[by_entrez[m["entrezGeneId"]]]["mutated"].add(m["sampleId"])
    for c in cna:
        # GISTIC discrete calls run -2..2. Only +/-2 (deep deletion /
        # high-level amplification) counts here, otherwise half the genome
        # looks "altered" in a tumor type this aneuploid.
        if abs(c["alteration"]) >= 2:
            alterations[by_entrez[c["entrezGeneId"]]]["cna"].add(c["sampleId"])

    clinical: dict[str, dict] = {}
    for row in clinical_rows:
        if row["clinicalAttributeId"] in CLINICAL_FIELDS:
            clinical.setdefault(row["patientId"], {})[
                row["clinicalAttributeId"]] = row["value"]

    snapshot = {
        "study": STUDY,
        "fetched": date.today().isoformat(),
        "n_patients": n_patients,
        "n_sequenced": n_sequenced,
        "n_cna": n_cna,
        "alterations": {
            g: {"mutated": sorted(v["mutated"]), "cna": sorted(v["cna"])}
            for g, v in alterations.items()
        },
        "clinical": clinical,
    }
    SNAPSHOT.parent.mkdir(exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot))
    return snapshot


def load_snapshot() -> dict:
    if not SNAPSHOT.exists():
        return fetch_snapshot()
    return json.loads(SNAPSHOT.read_text())


def patient_of(sample_id: str) -> str:
    # TCGA barcodes: TCGA-13-0724-01 is a sample from patient TCGA-13-0724.
    return "-".join(sample_id.split("-")[:3])


def alteration_table(snap: dict) -> pd.DataFrame:
    """One row per gene: mutated %, CNA %, either % (of profiled samples)."""
    rows = []
    for gene, alt in snap["alterations"].items():
        mut, cna = set(alt["mutated"]), set(alt["cna"])
        rows.append({
            "gene": gene,
            "mutated_n": len(mut),
            "mutated_pct": 100 * len(mut) / snap["n_sequenced"],
            "cna_n": len(cna),
            "cna_pct": 100 * len(cna) / snap["n_cna"],
            "either_n": len(mut | cna),
        })
    df = pd.DataFrame(rows).sort_values("either_n", ascending=False)
    return df.reset_index(drop=True)


def altered_patients(snap: dict, gene: str) -> set[str]:
    alt = snap["alterations"][gene]
    return {patient_of(s) for s in alt["mutated"] + alt["cna"]}


def clinical_frame(snap: dict) -> pd.DataFrame:
    df = pd.DataFrame.from_dict(snap["clinical"], orient="index")
    df.index.name = "patient"
    for col in ["AGE", "OS_MONTHS", "PFS_MONTHS",
                "FRACTION_GENOME_ALTERED", "TMB_NONSYNONYMOUS"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def cohort_summary(snap: dict) -> dict:
    df = clinical_frame(snap)
    stages = Counter(
        s.replace("Stage ", "").strip()
        for s in df.get("AJCC_PATHOLOGIC_TUMOR_STAGE", pd.Series(dtype=str))
        .dropna()
    )
    # a few patients have a status but no follow-up time; survival needs both
    os_df = df.dropna(subset=["OS_MONTHS", "OS_STATUS"]) \
        if {"OS_MONTHS", "OS_STATUS"} <= set(df) else df.iloc[0:0]
    os_status = os_df.get("OS_STATUS", pd.Series(dtype=str))
    return {
        "n_patients": snap["n_patients"],
        "n_sequenced": snap["n_sequenced"],
        "n_cna": snap["n_cna"],
        "median_age": float(df["AGE"].median()) if "AGE" in df else None,
        "stages": dict(sorted(stages.items())),
        "deaths": int(os_status.str.startswith("1").sum()),
        "with_os": int(len(os_status)),
        "median_os_months": float(df["OS_MONTHS"].median())
        if "OS_MONTHS" in df else None,
    }


def kaplan_meier(times: np.ndarray, events: np.ndarray):
    """KM survival curve. events: 1 = died, 0 = censored.

    Returns (times, survival) step points starting at (0, 1).
    Written by hand because pulling in lifelines for one curve felt like
    overkill, and I wanted to actually understand the estimator.
    """
    order = np.argsort(times)
    times, events = np.asarray(times)[order], np.asarray(events)[order]
    out_t, out_s = [0.0], [1.0]
    at_risk = len(times)
    surv = 1.0
    i = 0
    while i < len(times):
        t = times[i]
        died = int(((times == t) & (events == 1)).sum())
        censored = int(((times == t) & (events == 0)).sum())
        if died:
            surv *= 1 - died / at_risk
            out_t.append(float(t))
            out_s.append(surv)
        at_risk -= died + censored
        i += died + censored
    return np.array(out_t), np.array(out_s)


def median_survival(times: np.ndarray, events: np.ndarray) -> float | None:
    t, s = kaplan_meier(times, events)
    below = t[s <= 0.5]
    return float(below[0]) if len(below) else None


def log_rank(t1, e1, t2, e2) -> float:
    """Two-group log-rank test, returns the p-value.

    Standard O-minus-E over variance formulation. Fine for a quick look;
    I would not publish off this without checking against a real library.
    """
    t1, e1, t2, e2 = map(np.asarray, (t1, e1, t2, e2))
    event_times = np.sort(np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]])))
    o_minus_e = 0.0
    var = 0.0
    for t in event_times:
        n1, n2 = (t1 >= t).sum(), (t2 >= t).sum()
        d1 = ((t1 == t) & (e1 == 1)).sum()
        d2 = ((t2 == t) & (e2 == 1)).sum()
        n, d = n1 + n2, d1 + d2
        if n <= 1 or d == 0:
            continue
        o_minus_e += d1 - d * n1 / n
        var += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
    if var == 0:
        return 1.0
    z = o_minus_e / math.sqrt(var)
    # two-sided p from the normal approximation
    return float(math.erfc(abs(z) / math.sqrt(2)))


def survival_by_gene(snap: dict, gene: str) -> dict:
    """Overall survival, altered vs not altered, for one gene."""
    df = clinical_frame(snap).dropna(subset=["OS_MONTHS", "OS_STATUS"])
    altered = altered_patients(snap, gene)
    df["altered"] = df.index.isin(altered)
    df["event"] = df["OS_STATUS"].str.startswith("1").astype(int)
    groups = {}
    for label, sub in [("altered", df[df.altered]),
                       ("not_altered", df[~df.altered])]:
        groups[label] = {
            "n": len(sub),
            "times": sub["OS_MONTHS"].to_numpy(),
            "events": sub["event"].to_numpy(),
            "median": median_survival(sub["OS_MONTHS"].to_numpy(),
                                      sub["event"].to_numpy()),
        }
    a, b = groups["altered"], groups["not_altered"]
    groups["p_value"] = (
        log_rank(a["times"], a["events"], b["times"], b["events"])
        if a["n"] >= 5 and b["n"] >= 5 else None
    )
    return groups


def cooccurrence(snap: dict, genes: list[str]) -> pd.DataFrame:
    """How often pairs of genes are altered in the same patient."""
    sets = {g: altered_patients(snap, g) for g in genes}
    return pd.DataFrame(
        [[len(sets[a] & sets[b]) for b in genes] for a in genes],
        index=genes, columns=genes,
    )


def evidence_brief(snap: dict, gene: str | None = None) -> str:
    """A plain-English summary built only from numbers computed above.

    This is template-generated, not an LLM writing freely. That is on
    purpose for now: every claim traces back to a number I can check.
    llm_prompt() below exports the same numbers for an actual LLM.
    """
    s = cohort_summary(snap)
    table = alteration_table(snap)
    top = table.iloc[0]
    lines = [
        "# OvaLLM evidence brief: TCGA ovarian serous cystadenocarcinoma",
        "",
        f"Cohort: {s['n_patients']} patients "
        f"({s['n_sequenced']} sequenced, {s['n_cna']} with copy-number data), "
        f"median age {s['median_age']:.0f}. "
        f"Overall survival data for {s['with_os']} patients, "
        f"{s['deaths']} deaths recorded.",
        "",
        "## Most altered genes in the panel",
    ]
    for _, r in table.head(6).iterrows():
        lines.append(
            f"- {r.gene}: mutated in {r.mutated_pct:.1f}% of sequenced "
            f"samples, high-level copy-number change in {r.cna_pct:.1f}%."
        )
    lines += [
        "",
        f"{top.gene} is the standout, which is expected: TP53 mutation is "
        "basically a defining feature of high-grade serous ovarian cancer.",
    ]
    if gene:
        g = survival_by_gene(snap, gene)
        a, b = g["altered"], g["not_altered"]

        def fmt(m):
            return f"{m:.1f} months" if m is not None else "not reached"

        lines += [
            "",
            f"## Survival by {gene} status",
            f"- Altered: {a['n']} patients, median OS {fmt(a['median'])}.",
            f"- Not altered: {b['n']} patients, median OS {fmt(b['median'])}.",
        ]
        if g["p_value"] is not None:
            lines.append(
                f"- Log-rank p = {g['p_value']:.3f} (unadjusted, one gene "
                "at a time, so treat anything borderline as noise)."
            )
    lines += [
        "",
        "## Caveats",
        "- One cohort (TCGA), mostly advanced-stage disease. Not a "
        "population sample.",
        "- Altered does not mean driver, and mutation plus CNA are lumped "
        "together in the survival split.",
        "- Research/learning tool only. Nothing here is clinical advice.",
        "",
        f"Snapshot fetched {snap['fetched']} from cBioPortal "
        f"({snap['study']}).",
    ]
    return "\n".join(lines)


def llm_prompt(snap: dict, gene: str | None = None) -> str:
    """Prompt + computed numbers, for pasting into an LLM.

    The numbers go in the prompt so the model summarizes evidence instead
    of recalling (or inventing) statistics about ovarian cancer.
    """
    return (
        "You are helping summarize genomic evidence for a research project. "
        "Use ONLY the numbers below, flag uncertainty, and do not add "
        "statistics from memory.\n\n"
        + evidence_brief(snap, gene)
        + "\n\nWrite: (1) a 3-sentence summary, (2) what looks biologically "
        "interesting and why, (3) what you would check next before "
        "believing any of it."
    )


if __name__ == "__main__":
    snap = fetch_snapshot() if not SNAPSHOT.exists() else load_snapshot()
    print(evidence_brief(snap, gene="BRCA1"))
