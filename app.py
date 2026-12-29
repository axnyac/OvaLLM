"""Streamlit front end for OvaLLM. Run: streamlit run app.py"""

import matplotlib.pyplot as plt
import streamlit as st

import ovallm

st.set_page_config(page_title="OvaLLM", layout="wide")
st.title("OvaLLM")
st.caption(
    "Exploring the TCGA ovarian cancer cohort: which genes are altered, "
    "whether that tracks with survival, and a short evidence brief I can "
    "actually trace back to numbers. Data from cBioPortal "
    "(Ovarian Serous Cystadenocarcinoma, TCGA PanCancer Atlas)."
)


@st.cache_data
def get_snapshot():
    return ovallm.load_snapshot()


snap = get_snapshot()
summary = ovallm.cohort_summary(snap)
table = ovallm.alteration_table(snap)

tab_cohort, tab_gene, tab_brief = st.tabs(
    ["Cohort", "Gene explorer", "Evidence brief"])

with tab_cohort:
    cols = st.columns(4)
    cols[0].metric("Patients", summary["n_patients"])
    cols[1].metric("Sequenced", summary["n_sequenced"])
    cols[2].metric("Median age", f"{summary['median_age']:.0f}")
    cols[3].metric("Deaths recorded",
                   f"{summary['deaths']} / {summary['with_os']}")
    st.caption(
        "Stage mix: " + ", ".join(
            f"{k}: {v}" for k, v in summary["stages"].items())
        + ". Mostly advanced disease, which is typical for this cancer "
        "and also a limit of the cohort."
    )

    st.subheader("How often is each gene altered?")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot = table.sort_values("either_n")
    ax.barh(plot.gene, plot.mutated_pct, label="Mutated")
    ax.barh(plot.gene, plot.cna_pct, left=plot.mutated_pct,
            label="High-level copy-number change")
    ax.set_xlabel("% of profiled samples (mutation and CNA denominators "
                  "differ, so treat the stack as approximate)")
    ax.legend(frameon=False)
    st.pyplot(fig)
    st.dataframe(table.round(1), use_container_width=True)

with tab_gene:
    gene = st.selectbox("Gene", list(ovallm.GENES),
                        index=list(ovallm.GENES).index("BRCA1"))
    groups = ovallm.survival_by_gene(snap, gene)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, name in [("altered", f"{gene} altered"),
                        ("not_altered", f"{gene} not altered")]:
        g = groups[label]
        if g["n"]:
            t, s = ovallm.kaplan_meier(g["times"], g["events"])
            # step-post so the curve drops at the event time, not before
            ax.step(t, s, where="post", label=f"{name} (n={g['n']})")
    ax.set_xlabel("Months")
    ax.set_ylabel("Overall survival")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    st.pyplot(fig)

    def fmt(m):
        return f"{m:.1f} months" if m is not None else "not reached"

    st.write(
        f"Median survival: altered {fmt(groups['altered']['median'])}, "
        f"not altered {fmt(groups['not_altered']['median'])}."
    )
    if groups["p_value"] is not None:
        st.caption(
            f"Log-rank p = {groups['p_value']:.3f}. Unadjusted and one "
            "gene at a time, with small altered groups for most genes, so "
            "I read this as hypothesis-generating at best."
        )

with tab_brief:
    gene = st.selectbox("Include survival split for", ["(none)"]
                        + list(ovallm.GENES), index=2)
    chosen = None if gene == "(none)" else gene
    brief = ovallm.evidence_brief(snap, chosen)
    st.markdown(brief)
    st.download_button("Download brief (.md)", brief,
                       file_name="ovallm_brief.md")
    with st.expander("Prompt version for an LLM"):
        st.caption(
            "The brief above is template-generated from computed numbers, "
            "not written by a model. This prompt packages the same numbers "
            "so an LLM summarizes evidence instead of inventing stats."
        )
        st.code(ovallm.llm_prompt(snap, chosen), language="markdown")
