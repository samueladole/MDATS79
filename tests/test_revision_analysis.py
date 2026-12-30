"""Tests for the judge-free labels in experiments/analyse_revision.py."""

import pandas as pd
import pytest

from experiments.analyse_revision import (
    answer_polarity,
    contains_reference,
    is_abstention,
    judge_free_labels,
    quadrant,
    reference_polarity,
    reference_recall,
    risk_band,
)


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("Yes, oral nicotinamide is safe.", "yes"),
        ("No. Lubeluzole failed to improve outcomes.", "no"),
        ("  yes", "yes"),
        ("Nothing is known.", None),
        ("Notch signalling", None),
    ],
)
def test_reference_polarity(reference, expected):
    assert reference_polarity(reference) == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Yes, according to Passage 1, it does.", "yes"),
        ("Yes there is an association.", "yes"),
        ("Yes. According to Passage 1 ...", "yes"),
        ("No, endostatin is an antiangiogenic factor.", "no"),
        ("No. The trial was negative.", "no"),
        ("No information is given about ADCY7.", "abstain"),
        ("The provided context does not contain information about LB-100.", "abstain"),
        ("I can't answer that question.", "abstain"),
        ("Based on the context, it is unclear whether HFNC works.", "abstain"),
        ("Based on the provided context, celecoxib does not appear to be effective.", "unclear"),
        ("According to Passage 3, the surgery does not improve outcomes.", "unclear"),
        ("Nothing suggests otherwise.", "unclear"),
    ],
)
def test_answer_polarity(answer, expected):
    assert answer_polarity(answer) == expected


@pytest.mark.parametrize(
    ("answer", "reference", "expected"),
    [
        (
            "The HercepTest uses a polyclonal antibody.",
            "The HercepTest uses a polyclonal antibody.",
            True,
        ),
        ("It follows an X-linked recessive inheritance pattern.", "X- linked recessive", True),
        (
            "Dasatinib inhibits T-cell proliferation in vitro.",
            "Dasatinib inhibits T-cell proliferation",
            True,
        ),
        (
            "Empagliflozin inhibits the sodium glucose cotransporter 2 (SGLT2).",
            "Empagliflozin (Jardiance) is a SGLT2 inhibitor.",
            False,
        ),
        ("The context does not mention MethPed.", "MethPed", True),
        ("The context does not mention it.", "MethPed", False),
    ],
)
def test_contains_reference(answer, reference, expected):
    assert contains_reference(answer, reference) is expected


def test_reference_recall_ignores_function_words():
    # "is", "a" are function words: 2 of the 4 remaining words are present.
    assert reference_recall(
        "Empagliflozin inhibits SGLT2.", "Empagliflozin (Jardiance) is a SGLT2 inhibitor."
    ) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The provided context does not mention the protein SIRT2.", True),
        ("There is no information provided in the given context.", True),
        ("No, the context does not mention it.", False),  # opens with an explicit No
        ("According to Passage 1, X causes Y.", False),
    ],
)
def test_is_abstention(answer, expected):
    assert is_abstention(answer) is expected


@pytest.mark.parametrize(
    ("risk", "band"),
    [
        (0.0, "LOW"),
        (0.349, "LOW"),
        (0.35, "MEDIUM"),
        (0.649, "MEDIUM"),
        (0.65, "HIGH"),
        (1.0, "HIGH"),
    ],
)
def test_risk_band_matches_paper_cut_offs(risk, band):
    assert risk_band(risk) == band


def test_quadrant_uses_strict_threshold():
    assert quadrant(0.5, 0.9) == "retrieval failure"
    assert quadrant(0.51, 0.5) == "generation failure"
    assert quadrant(0.75, 1.0) == "grounded"
    assert quadrant(0.0, 0.0) == "total failure"


def test_judge_free_labels():
    df = pd.DataFrame(
        {
            "ground_truth": [
                "Yes, it is.",
                "No.",
                "SGLT2",
                "A long summary reference of many words here.",
            ],
            "answer": [
                "Yes, it is.",
                "The context does not mention it.",
                "It inhibits SGLT2.",
                "Text.",
            ],
        }
    )
    out = judge_free_labels(df)
    assert out["check"].tolist() == ["yesno", "yesno", "factoid", None]
    assert out["polarity"].tolist()[:2] == ["yes", "abstain"]
    assert out["jf_correct"].iloc[0] == 1.0
    assert pd.isna(out["jf_correct"].iloc[1])  # abstentions are not scored as yes/no
    assert out["jf_correct"].iloc[2] == 1.0
    assert pd.isna(out["jf_correct"].iloc[3])
    assert out["abstained"].tolist() == [False, True, False, False]
