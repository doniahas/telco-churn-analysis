"""Customer segments: readable business rules, and K-Means as a comparison.

Neither method sees the churn label or any leaking column. Churn is compared
between segments only after the segments are fixed.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from telco_churn.features import check_model_columns
from telco_churn.modeling import SEED
from telco_churn.validation import INTERNET_ADDONS

NEW_CUSTOMER_MONTHS = 12

# Fixed order, from least to most committed. Used in every chart and export.
SEGMENTS = {
    "New fiber, monthly": "Month-to-month, fiber, tenure up to 12 months",
    "Established fiber, monthly": "Month-to-month, fiber, tenure above 12 months",
    "New DSL/cable, monthly": "Month-to-month, DSL or cable, tenure up to 12 months",
    "Established DSL/cable, monthly": "Month-to-month, DSL or cable, tenure above 12 months",
    "Phone only, monthly": "Month-to-month, no internet service",
    "One-year contract": "One-year contract, any service",
    "Two-year contract": "Two-year contract, any service",
}


def assign_segments(df: pd.DataFrame) -> pd.Series:
    """Place each customer in exactly one business segment."""
    monthly = df["Contract"].eq("Month-to-Month")
    new = df["Tenure in Months"] <= NEW_CUSTOMER_MONTHS
    fiber = df["Internet Type"].eq("Fiber Optic")
    phone_only = df["Internet Type"].eq("None")
    names = list(SEGMENTS)
    segment = np.select(
        [
            df["Contract"].eq("One Year"),
            df["Contract"].eq("Two Year"),
            monthly & phone_only,
            monthly & fiber & new,
            monthly & fiber,
            monthly & new,
            monthly,
        ],
        [names[5], names[6], names[4], names[0], names[1], names[2], names[3]],
        default="Unassigned",
    )
    if (segment == "Unassigned").any():
        raise ValueError("Some customers have an unknown contract type")
    return pd.Series(
        pd.Categorical(segment, categories=names, ordered=True), index=df.index, name="Segment"
    )


def addon_count(df: pd.DataFrame) -> pd.Series:
    """Number of internet add-ons a customer has (0 to 8)."""
    return df[list(INTERNET_ADDONS)].eq("Yes").sum(axis=1).rename("Add-ons")


# --- K-Means ---------------------------------------------------------------------------------

CLUSTER_SOURCES = [
    "Tenure in Months",
    "Monthly Charge",
    "Avg Monthly GB Download",
    "Avg Monthly Long Distance Charges",
    "Number of Referrals",
    "Age",
]


def cluster_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the numeric behaviour features used for clustering.

    K-Means needs meaningful distances, so contract and other categories are left
    out. Internet add-ons enter as one count instead of eight yes/no columns.
    """
    check_model_columns(CLUSTER_SOURCES)
    return df[CLUSTER_SOURCES].assign(**{"Add-ons": addon_count(df)})


def fit_kmeans(features: pd.DataFrame, clusters: int, seed: int = SEED):
    """Standardise the features and fit K-Means."""
    model = make_pipeline(StandardScaler(), KMeans(clusters, n_init=10, random_state=seed))
    return model.fit(features)


def evaluate_kmeans(
    features: pd.DataFrame, cluster_counts=range(2, 9), *, repeats: int = 20, seed: int = SEED
) -> pd.DataFrame:
    """Return quality and stability for several numbers of clusters.

    Stability is the average adjusted Rand index between the full solution and
    solutions fitted on random 80% samples (1 = identical groups).
    """
    rng = np.random.default_rng(seed)
    rows = {}
    for clusters in cluster_counts:
        model = fit_kmeans(features, clusters, seed)
        labels = model.predict(features)
        agreement = []
        for _ in range(repeats):
            sample = features.sample(frac=0.8, random_state=int(rng.integers(1 << 31)))
            other = fit_kmeans(sample, clusters, seed).predict(features)
            agreement.append(adjusted_rand_score(labels, other))
        rows[clusters] = {
            "silhouette": silhouette_score(model[0].transform(features), labels),
            "inertia": model[-1].inertia_,
            "stability": float(np.mean(agreement)),
            "stability_min": float(np.min(agreement)),
            "smallest_share": float(np.bincount(labels).min() / len(labels)),
        }
    return pd.DataFrame(rows).T.rename_axis("clusters")
