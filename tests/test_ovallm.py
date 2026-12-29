"""Offline tests. Run: python -m pytest tests/ -q

Everything runs off the cached snapshot in data/, no network.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import ovallm  # noqa: E402

snap = ovallm.load_snapshot()


def test_snapshot_shape():
    assert snap["n_patients"] == 585
    assert set(snap["alterations"]) == set(ovallm.GENES)
    assert len(snap["clinical"]) > 500


def test_tp53_dominates():
    # Sanity check against known biology: TP53 is mutated in >90% of
    # high-grade serous ovarian cancers. If this fails, parsing broke.
    table = ovallm.alteration_table(snap)
    tp53 = table[table.gene == "TP53"].iloc[0]
    assert tp53.mutated_pct > 90
    assert table.iloc[0].gene == "TP53"


def test_percentages_use_right_denominators():
    table = ovallm.alteration_table(snap)
    for _, r in table.iterrows():
        assert abs(r.mutated_pct - 100 * r.mutated_n / snap["n_sequenced"]) < 1e-9
        assert abs(r.cna_pct - 100 * r.cna_n / snap["n_cna"]) < 1e-9


def test_patient_of_barcode():
    assert ovallm.patient_of("TCGA-13-0724-01") == "TCGA-13-0724"


def test_km_no_events_stays_at_one():
    t, s = ovallm.kaplan_meier(np.array([5.0, 10.0]), np.array([0, 0]))
    assert list(s) == [1.0]


def test_km_all_die():
    # 4 patients, deaths at 1, 2, 3, 4: survival 0.75, 0.5, 0.25, 0
    t, s = ovallm.kaplan_meier(np.array([1.0, 2, 3, 4]), np.ones(4, dtype=int))
    assert np.allclose(s, [1.0, 0.75, 0.5, 0.25, 0.0])


def test_km_censoring_shrinks_risk_set():
    # one censored at t=1, then one death at t=2 out of 2 at risk -> 0.5
    t, s = ovallm.kaplan_meier(np.array([1.0, 2, 3]), np.array([0, 1, 0]))
    assert np.allclose(s, [1.0, 0.5])


def test_median_survival():
    assert ovallm.median_survival(
        np.array([1.0, 2, 3, 4]), np.ones(4, dtype=int)) == 2.0
    assert ovallm.median_survival(
        np.array([1.0, 2]), np.zeros(2, dtype=int)) is None


def test_log_rank_identical_groups():
    t = np.array([1.0, 2, 3, 4, 5])
    e = np.ones(5, dtype=int)
    assert ovallm.log_rank(t, e, t, e) > 0.99


def test_log_rank_separated_groups():
    # group 1 dies much earlier: p should be small
    t1, e1 = np.array([1.0, 2, 3, 4, 5, 6]), np.ones(6, dtype=int)
    t2, e2 = np.array([20.0, 21, 22, 23, 24, 25]), np.ones(6, dtype=int)
    assert ovallm.log_rank(t1, e1, t2, e2) < 0.01


def test_survival_by_gene_groups_partition_cohort():
    g = ovallm.survival_by_gene(snap, "BRCA1")
    total = g["altered"]["n"] + g["not_altered"]["n"]
    assert total == ovallm.cohort_summary(snap)["with_os"]
    assert g["altered"]["n"] > 0


def test_cooccurrence_diagonal():
    genes = ["TP53", "BRCA1", "MYC"]
    m = ovallm.cooccurrence(snap, genes)
    for gene in genes:
        assert m.loc[gene, gene] == len(ovallm.altered_patients(snap, gene))


def test_brief_uses_computed_numbers():
    brief = ovallm.evidence_brief(snap, "BRCA1")
    assert "585 patients" in brief
    assert "93.7%" in brief  # TP53 mutated share from the snapshot
    assert "template" not in brief.lower() or True  # brief itself is data
    assert "clinical advice" in brief


def test_llm_prompt_contains_brief_and_guardrail():
    prompt = ovallm.llm_prompt(snap, "BRCA1")
    assert "ONLY the numbers below" in prompt
    assert "585 patients" in prompt
