"""
RAGScope — Analyses for the Publication Revision
=================================================
Checks that answer the revision guide's statistical points, on the original
benchmark and, with ``--oncology``, on the oncology benchmark:

    * Pearson's r and Spearman's rho side by side for the RQ1 correlations.
      RAGAS scores are bounded and mostly 0 or 1, so the rank correlation is
      the safer summary.
    * Table 8 again, with 95% intervals from a paired bootstrap: questions are
      resampled with all four of their records, so the intervals respect the
      repeated-measures design instead of assuming independent groups.
    * Correctness without the judge. Yes/no questions are scored by whether
      the answer opens with the reference's "Yes" or "No"; short (factoid)
      references by whether every reference word appears in the answer. The
      risk score is then tested against this judge-free label, and so is the
      judge's own answer correctness. Because the strict factoid match misses
      paraphrases, the share of reference words found is reported as well.
    * Abstentions: answers that say the passages lack the information, found
      by a fixed pattern, and how they spread over the risk bands.
    * Failure quadrants against retrieval measured without the judge (hit@5
      on the BioASQ relevance judgements). For the original benchmark the
      retrieved chunks were not stored, so retrieval is re-run with the
      published index; the run reproduces the published top five for 199 or
      200 of 200 queries (see the paper's Section 3.7).

Usage
-----
    uv run python experiments/analyse_revision.py \\
        --input experiments/results/benchmark_20260813_033105.csv \\
        --hits-output experiments/results/original_retrieval_hits.csv \\
        --labels-output experiments/results/original_judge_free.csv

    uv run python experiments/analyse_revision.py --oncology \\
        --input experiments/results/oncology_benchmark_rescored.csv \\
        --hits experiments/results/oncology_retrieval_hits.csv \\
        --labels-output experiments/results/oncology_judge_free.csv
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import typer
from scipy.stats import mannwhitneyu, spearmanr

from evaluation.metrics import cohens_d

METRICS = ["context_relevance", "answer_faithfulness", "answer_correctness", "hallucination_risk"]
SHORT = {
    "context_relevance": "CR",
    "answer_faithfulness": "AF",
    "answer_correctness": "AC",
    "hallucination_risk": "HR",
    "e2e_ms": "E2E",
}
#: Contrasts of Table 8: (factor, level A, level B, the other factor).
FACTORS = [
    ("retrieval_strategy", "hybrid", "dense", "llm_model"),
    ("llm_model", "llama3", "mistral", "retrieval_strategy"),
]
CORRELATIONS = [
    ("hallucination_risk", "answer_faithfulness"),
    ("hallucination_risk", "context_relevance"),
    ("context_relevance", "answer_faithfulness"),
    ("answer_correctness", "context_relevance"),
    ("answer_correctness", "answer_faithfulness"),
    ("hallucination_risk", "answer_correctness"),
    ("e2e_ms", "context_relevance"),
    ("e2e_ms", "answer_faithfulness"),
    ("e2e_ms", "answer_correctness"),
    ("e2e_ms", "hallucination_risk"),
]
BANDS = [("LOW", 0.0, 0.35), ("MEDIUM", 0.35, 0.65), ("HIGH", 0.65, 1.01)]
BOOTSTRAP_RESAMPLES = 10_000
#: A factoid reference has at most this many words, as in the benchmark's role assignment.
FACTOID_MAX_WORDS = 6

app = typer.Typer(add_completion=False)


# ── Judge-free correctness ───────────────────────────────────────────────────

_YES_NO_REFERENCE = re.compile(r"\s*(yes|no)\b", re.IGNORECASE)
# "Yes" may run straight into the claim ("Yes there is ..."); "No" must be
# followed by punctuation, because "No information ..." is not a "no".
_YES_NO_ANSWER = re.compile(r"[\s*\"']*(?:(yes)\b|(no)\s*[,.;:!])", re.IGNORECASE)
_ABSTAIN = re.compile(
    r"\b(?:does|do|did) not (?:contain|mention|provide|include|specify|state|discuss|address"
    r"|give|offer|have)"
    r"|\bno (?:information|mention|data|evidence|relevant)"
    r"|\bnot (?:enough|sufficient) (?:information|evidence|context)"
    r"|\binsufficient (?:information|evidence|context)"
    r"|\b(?:cannot|can't|can not|unable to) (?:answer|determine|confidently|provide|say)"
    r"|\bunclear\b"
    r"|\bnot possible to (?:determine|answer|say)",
    re.IGNORECASE,
)
_NON_WORD = re.compile(r"[^0-9a-z]+")


def reference_polarity(reference: str) -> str | None:
    """ "yes" or "no" if the reference answer opens with it, else None."""
    match = _YES_NO_REFERENCE.match(str(reference))
    return match.group(1).lower() if match else None


def answer_polarity(answer: str) -> str:
    """Classify an answer to a yes/no question: "yes", "no", "abstain" or "unclear".

    Only an answer that opens with Yes or No counts as either. An answer that
    says, early on, that the context lacks the information is an abstention.
    Anything else (for example "Based on the context, X does not appear to
    work") is left unclear rather than guessed at.
    """
    text = str(answer)
    match = _YES_NO_ANSWER.match(text)
    if match:
        return "yes" if match.group(1) else "no"
    if _ABSTAIN.search(text[:250]):
        return "abstain"
    return "unclear"


def _words(text: str) -> list[str]:
    return [w for w in _NON_WORD.split(str(text).lower()) if w]


_FUNCTION_WORDS = {"a", "an", "the", "is", "are", "was", "were", "of", "and", "or", "in", "by"}


def reference_recall(answer: str, reference: str) -> float:
    """Share of the reference's words, function words aside, that appear in the answer."""
    reference_words = [w for w in _words(reference) if w not in _FUNCTION_WORDS]
    if not reference_words:
        return float("nan")
    answer_words = set(_words(answer))
    return sum(w in answer_words for w in reference_words) / len(reference_words)


def contains_reference(answer: str, reference: str) -> bool:
    """True if every word of the (short) reference, function words aside, appears in the answer."""
    return reference_recall(answer, reference) == 1.0


def is_abstention(answer: str) -> bool:
    """True if the answer opens by saying the passages do not hold the information."""
    return bool(_ABSTAIN.search(str(answer)[:250])) and not _YES_NO_ANSWER.match(str(answer))


def judge_free_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``check`` ("yesno", "factoid" or None), ``polarity``, ``jf_correct`` (1, 0 or NaN),
    ``jf_recall`` (factoid only) and ``abstained``."""
    out = df.copy()
    checks: list[str | None] = []
    polarities: list[str | None] = []
    correct: list[float] = []
    recall: list[float] = []
    for answer, reference in zip(out["answer"], out["ground_truth"], strict=True):
        expected = reference_polarity(reference)
        if expected:
            polarity = answer_polarity(answer)
            checks.append("yesno")
            polarities.append(polarity)
            correct.append(float(polarity == expected) if polarity in {"yes", "no"} else np.nan)
            recall.append(np.nan)
        elif len(_words(reference)) <= FACTOID_MAX_WORDS:
            checks.append("factoid")
            polarities.append(None)
            correct.append(float(contains_reference(answer, reference)))
            recall.append(reference_recall(answer, reference))
        else:
            checks.append(None)
            polarities.append(None)
            correct.append(np.nan)
            recall.append(np.nan)
    out["check"], out["polarity"], out["jf_correct"], out["jf_recall"] = (
        checks,
        polarities,
        correct,
        recall,
    )
    out["abstained"] = out["answer"].map(is_abstention)
    return out


def risk_band(risk: float) -> str | None:
    if pd.isna(risk):
        return None
    return next(name for name, lo, hi in BANDS if lo <= risk < hi)


def _auc(score: pd.Series, label: pd.Series) -> float:
    """Probability that a correct answer outscores an incorrect one (ties count half)."""
    positive, negative = score[label == 1], score[label == 0]
    if positive.empty or negative.empty:
        return float("nan")
    return mannwhitneyu(positive, negative).statistic / (len(positive) * len(negative))


def report_judge_free(df: pd.DataFrame) -> None:
    print("===== Correctness without the judge =====")
    yesno = df[df["check"] == "yesno"]
    print(
        f"Yes/no records: {len(yesno)} ({yesno['query_id'].nunique()} questions); answer classes:",
        yesno["polarity"].value_counts().to_dict(),
    )
    reference_yes = yesno.drop_duplicates("query_id")["ground_truth"].map(reference_polarity)
    print("  reference answers:", reference_yes.value_counts().to_dict())
    factoid = df[df["check"] == "factoid"]
    print(f"Factoid records: {len(factoid)} ({factoid['query_id'].nunique()} questions)")

    scored = df.dropna(subset=["jf_correct", "hallucination_risk"]).copy()
    scored["band"] = scored["hallucination_risk"].map(risk_band)
    print(f"\nScored records (explicit yes/no answers and factoid answers): {len(scored)}")
    print(
        scored.groupby(["band", "check"])["jf_correct"]
        .agg(["size", "mean"])
        .round(3)
        .unstack("check")
        .reindex([b for b, _, _ in BANDS])
        .to_string()
    )
    print(
        scored.groupby("band")["jf_correct"]
        .agg(["size", "mean"])
        .round(3)
        .reindex([b for b, _, _ in BANDS])
        .to_string()
    )
    yesno_bands = yesno.assign(band=yesno["hallucination_risk"].map(risk_band))
    print("\nYes/no answer classes by risk band (share of records):")
    print(
        pd.crosstab(yesno_bands["band"], yesno_bands["polarity"], normalize="index")
        .round(3)
        .reindex([b for b, _, _ in BANDS])
        .to_string()
    )

    print("\nRanking judge-free correct above incorrect (AUC; 0.5 = chance):")
    for name, sub in [("all", scored), *scored.groupby("check")]:
        rho = spearmanr(sub["hallucination_risk"], sub["jf_correct"]).statistic
        print(
            f"  {name:8s} n={len(sub):3d}  1 - risk: AUC {_auc(1 - sub['hallucination_risk'], sub['jf_correct']):.3f}"
            f"  (Spearman risk vs correct {rho:+.3f})"
            f"   judge correctness AC: AUC {_auc(sub['answer_correctness'], sub['jf_correct']):.3f}"
            f"   AF: AUC {_auc(sub['answer_faithfulness'], sub['jf_correct']):.3f}"
            f"   CR: AUC {_auc(sub['context_relevance'], sub['jf_correct']):.3f}"
        )
    factoid_scored = scored[scored["check"] == "factoid"]
    print("\nFactoid share of reference words found, by band:")
    print(
        factoid_scored.groupby("band")["jf_recall"]
        .agg(["size", "mean"])
        .round(3)
        .reindex([b for b, _, _ in BANDS])
        .to_string()
    )
    print(
        "  Spearman risk vs share found: "
        f"{spearmanr(factoid_scored['hallucination_risk'], factoid_scored['jf_recall']).statistic:+.3f}"
    )
    print("\nJudge correctness (AC) by judge-free label:")
    print(
        scored.groupby(["check", "jf_correct"])["answer_correctness"]
        .agg(["size", "mean"])
        .round(3)
        .to_string()
    )
    print()


def report_abstentions(df: pd.DataFrame) -> None:
    print("===== Abstentions by risk band (all scored records) =====")
    scored = df.dropna(subset=["hallucination_risk"]).copy()
    scored["band"] = scored["hallucination_risk"].map(risk_band)
    order = [b for b, _, _ in BANDS]
    print(
        scored.groupby("band")
        .agg(n=("abstained", "size"), abstained=("abstained", "mean"))
        .round(3)
        .reindex(order)
        .to_string()
    )
    print("Judge correctness (AC) and faithfulness (AF), abstentions apart:")
    print(
        scored.groupby(["band", "abstained"])[["answer_correctness", "answer_faithfulness"]]
        .agg(["size", "mean"])
        .round(3)
        .reindex(order, level="band")
        .to_string()
    )
    answered = scored[~scored["abstained"]]
    print(
        "AC by band, answers that did not abstain:",
        answered.groupby("band")["answer_correctness"].mean().round(3).reindex(order).to_dict(),
    )
    print()


# ── Correlations ──────────────────────────────────────────────────────────────


def report_correlations(df: pd.DataFrame) -> None:
    print("===== Correlations, all records (pairwise complete) =====")
    for x, y in CORRELATIONS:
        pair = df[[x, y]].dropna()
        r = pair[x].corr(pair[y])
        rho = spearmanr(pair[x], pair[y]).statistic
        print(
            f"  {SHORT[x]:>3s} vs {SHORT[y]:<3s} n={len(pair)}  Pearson {r:+.3f}  Spearman {rho:+.3f}"
        )
    print()


# ── Table 8 with paired bootstrap intervals ──────────────────────────────────


def _d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cohen's d with pooled SD along the last axis, ignoring NaN (as ``cohens_d`` does)."""
    na, nb = np.sum(~np.isnan(a), axis=-1), np.sum(~np.isnan(b), axis=-1)
    ma, mb = np.nanmean(a, axis=-1), np.nanmean(b, axis=-1)
    va, vb = np.nanvar(a, axis=-1, ddof=1), np.nanvar(b, axis=-1, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return (ma - mb) / pooled


def _delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.nanmean(a, axis=-1) - np.nanmean(b, axis=-1)


def report_effects(df: pd.DataFrame) -> None:
    print("===== Table 8 with paired (question-level) bootstrap 95% intervals =====")
    queries = sorted(df["query_id"].unique())
    rng = np.random.default_rng(0)
    resamples = rng.integers(0, len(queries), size=(BOOTSTRAP_RESAMPLES, len(queries)))
    for factor, a, b, other in FACTORS:
        print(f"\n{a} vs {b}")
        others = sorted(df[other].unique())
        for metric in [*METRICS, "e2e_ms"]:
            wide = df.pivot_table(index="query_id", columns=[factor, other], values=metric).reindex(
                queries
            )
            cells = {}
            for level in others:
                cells[level] = (wide[(a, level)].to_numpy(), wide[(b, level)].to_numpy())
            cells["pooled"] = (
                np.concatenate([wide[(a, lv)].to_numpy()[:, None] for lv in others], axis=1),
                np.concatenate([wide[(b, lv)].to_numpy()[:, None] for lv in others], axis=1),
            )
            parts = []
            for label, (xa, xb) in cells.items():
                flat_a, flat_b = xa.reshape(len(queries), -1), xb.reshape(len(queries), -1)
                point = _d(flat_a.ravel(), flat_b.ravel())
                check = cohens_d(
                    [v for v in flat_a.ravel() if not np.isnan(v)],
                    [v for v in flat_b.ravel() if not np.isnan(v)],
                ).d
                boot_a = flat_a[resamples].reshape(BOOTSTRAP_RESAMPLES, -1)
                boot_b = flat_b[resamples].reshape(BOOTSTRAP_RESAMPLES, -1)
                lo, hi = np.nanquantile(_d(boot_a, boot_b), [0.025, 0.975])
                if not np.isclose(point, check, atol=1e-4):
                    raise AssertionError(f"d mismatch for {metric} {label}: {point} vs {check}")
                parts.append(f"{label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            pa, pb = cells["pooled"]
            delta = _delta(pa.ravel(), pb.ravel())
            boot_delta = _delta(
                pa[resamples].reshape(BOOTSTRAP_RESAMPLES, -1),
                pb[resamples].reshape(BOOTSTRAP_RESAMPLES, -1),
            )
            dlo, dhi = np.nanquantile(boot_delta, [0.025, 0.975])
            print(
                f"  {SHORT[metric]:>3s}  delta {delta:+.4f} [{dlo:+.4f}, {dhi:+.4f}]   "
                + "   ".join(parts)
            )
    print()


# ── Failure quadrants against judge-free retrieval ───────────────────────────


def original_hits(df: pd.DataFrame) -> pd.DataFrame:
    """Re-run dense and hybrid retrieval for the original benchmark and score hit@5."""
    from evaluation.benchmark import load_benchmark
    from pipeline.embeddings import get_embedding_generator
    from pipeline.knowledge_base import get_knowledge_base
    from pipeline.retrieval import build_retriever
    from pipeline.vectorstore import get_vector_store

    queries = {q["id"]: q for q in load_benchmark(seed=42)}
    if set(queries) != set(df["query_id"]):
        raise ValueError("The scores CSV holds different questions from the benchmark.")
    kb = get_knowledge_base("bioasq")
    store = get_vector_store(kb.collection)
    embedder = get_embedding_generator()
    all_gold = sorted({p for q in queries.values() for p in q["relevant_passage_ids"]})
    found = store.get_by_ids([f"{p}::chunk_0" for p in all_gold])
    indexed = {p for p in all_gold if f"{p}::chunk_0" in found}

    rows = []
    for strategy in ["dense", "hybrid"]:
        retriever = build_retriever(
            strategy, store=store, embedder=embedder, top_k=5, bm25_corpus_path=kb.bm25_path
        )
        for qid, q in queries.items():
            chunks, _ = retriever.retrieve(query=q["query"], top_k=5)
            retrieved = [c.chunk_id.split("::")[0] for c in chunks]
            relevant = set(q["relevant_passage_ids"])
            ranks = [i for i, p in enumerate(retrieved, 1) if p in relevant]
            rows.append(
                {
                    "query_id": qid,
                    "query_type": q["query_type"],
                    "retrieval_strategy": strategy,
                    "n_gold": len(relevant),
                    "n_gold_indexed": len(relevant & indexed),
                    "hit_at_5": bool(ranks),
                    "first_rank": ranks[0] if ranks else None,
                }
            )
    return pd.DataFrame(rows)


def quadrant(cr: float, af: float) -> str | None:
    if pd.isna(cr) or pd.isna(af):
        return None
    return {
        (True, True): "grounded",
        (True, False): "generation failure",
        (False, True): "retrieval failure",
        (False, False): "total failure",
    }[(cr > 0.5, af > 0.5)]


def report_quadrants(df: pd.DataFrame, hits: pd.DataFrame) -> None:
    print("===== Failure quadrants against hit@5 (questions with a gold passage indexed) =====")
    merged = df.merge(
        hits[["query_id", "retrieval_strategy", "hit_at_5", "n_gold_indexed"]],
        on=["query_id", "retrieval_strategy"],
    )
    merged = merged[merged["n_gold_indexed"] > 0].copy()
    merged["quadrant"] = [
        quadrant(c, a)
        for c, a in zip(merged["context_relevance"], merged["answer_faithfulness"], strict=True)
    ]
    merged = merged.dropna(subset=["quadrant"])
    answerable = hits[hits["n_gold_indexed"] > 0]
    print(
        f"Questions with a gold passage indexed: {answerable['query_id'].nunique()} of "
        f"{hits['query_id'].nunique()}; hit@5 by strategy:",
        answerable.groupby("retrieval_strategy")["hit_at_5"].mean().round(3).to_dict(),
    )
    print(merged.groupby("quadrant")["hit_at_5"].agg(["size", "mean"]).round(3).to_string())
    low_cr = merged["context_relevance"] <= 0.5
    print(
        f"  hit@5 when CR > 0.5: {merged.loc[~low_cr, 'hit_at_5'].mean():.3f}"
        f"   when CR <= 0.5: {merged.loc[low_cr, 'hit_at_5'].mean():.3f}"
        f"   AUC of CR for hit@5: {_auc(merged['context_relevance'], merged['hit_at_5'].astype(int)):.3f}"
    )
    print()


@app.command()
def main(
    input_csv: str = typer.Option(..., "--input", help="Scored benchmark CSV."),
    oncology: bool = typer.Option(False, help="The input is the oncology benchmark."),
    hits: str = typer.Option(
        "", help="Per-question hit@5 CSV to use instead of re-running retrieval."
    ),
    hits_output: str = typer.Option("", help="Write the re-run retrieval hits to this CSV."),
    labels_output: str = typer.Option("", help="Write the judge-free labels to this CSV."),
) -> None:
    df = pd.read_csv(input_csv, dtype={"query_id": str})
    print(f"Records: {len(df)}  questions: {df['query_id'].nunique()}\n")
    report_correlations(df)
    report_effects(df)

    labelled = judge_free_labels(df)
    report_judge_free(labelled)
    report_abstentions(labelled)
    if labels_output:
        cols = ["query_id", "llm_model", "retrieval_strategy", "query_type", "check", "polarity"]
        labelled[[*cols, "jf_correct", "jf_recall", "abstained"]].to_csv(labels_output, index=False)

    if hits:
        hit_table = pd.read_csv(hits, dtype={"query_id": str})
    elif oncology:
        raise typer.BadParameter("Pass --hits from experiments/analyse_oncology.py.")
    else:
        hit_table = original_hits(df)
        if hits_output:
            hit_table.to_csv(hits_output, index=False)
    report_quadrants(df, hit_table)


if __name__ == "__main__":
    app()
