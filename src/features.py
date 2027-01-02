from __future__ import annotations

import pandas as pd

TARGET_COL = "compatible"
DROP_COLS = [
    "pair_id",
    "a_love_language",
    "b_love_language",
    "compatibility_score",
    "relationship_longevity_months",
]
PAIR_STEMS = [
    "age",
    "education",
    "location",
    "career_field",
    "career_ambition",
    "openness",
    "extraversion",
    "agreeableness",
    "conscientiousness",
    "chronotype",
    "spontaneity",
    "emotional_expressiveness",
]


def build_symmetric_features(
    frame: pd.DataFrame,
    pair_stems: list[str] | None = None,
    feature_order: list[str] | None = None,
) -> pd.DataFrame:
    stems = pair_stems or PAIR_STEMS
    work = frame.drop(columns=DROP_COLS + [TARGET_COL], errors="ignore")
    feats: dict[str, pd.Series] = {}

    for stem in stems:
        col_a, col_b = f"a_{stem}", f"b_{stem}"
        s_a, s_b = work[col_a], work[col_b]

        if pd.api.types.is_numeric_dtype(s_a) and pd.api.types.is_numeric_dtype(s_b):
            feats[f"{stem}_abs_diff"] = (s_a - s_b).abs()
            feats[f"{stem}_mean"] = (s_a + s_b) / 2.0
        else:
            norm_a = s_a.astype(str).str.strip().str.lower()
            norm_b = s_b.astype(str).str.strip().str.lower()
            feats[f"{stem}_same"] = (norm_a == norm_b).astype(int)

    X = pd.DataFrame(feats, index=work.index)
    if feature_order:
        X = X.reindex(columns=feature_order)
    return X