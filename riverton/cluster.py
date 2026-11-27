"""Stretch task: assign unlabeled residents to A, B, C, or NEW.

The NEW rule has two parts. A resident is NEW when they sit farther from every
segment centroid than 95 percent of labeled residents sit from their own centroid.
A resident is also NEW when a four-group fit has an impure group and they are
closer to that group than to any of the three segment centroids.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from riverton.config import SEED
from riverton.paths import REPORTS

NUMERIC = [
    "age",
    "income_band",
    "institutional_trust",
    "issue_concern",
    "cost_sensitivity",
    "peer_influence",
    "baseline_support",
]
CATEGORICAL = ["housing", "area", "education", "primary_media"]
SEGMENTS = ["A", "B", "C"]


def _matrix(frame: pd.DataFrame, medians: pd.Series, modes: pd.Series, columns: list[str] | None = None):
    numeric = frame[NUMERIC].copy()
    for column in NUMERIC:
        numeric[column] = numeric[column].fillna(medians[column])
    categorical = pd.DataFrame({column: frame[column].fillna(modes[column]).astype(str) for column in CATEGORICAL})
    encoded = pd.get_dummies(categorical, columns=CATEGORICAL)
    combined = pd.concat([numeric.reset_index(drop=True), encoded.reset_index(drop=True)], axis=1)
    if columns is None:
        return combined, list(combined.columns)
    for column in columns:
        if column not in combined.columns:
            combined[column] = 0
    return combined[columns], columns


def _match(clusters: np.ndarray, labels: pd.Series) -> dict[int, str]:
    cost = np.zeros((3, 3))
    label_values = labels.to_numpy()
    for cluster in range(3):
        for index, segment in enumerate(SEGMENTS):
            cost[cluster, index] = -np.sum((clusters == cluster) & (label_values == segment))
    rows, cols = linear_sum_assignment(cost)
    return {int(row): SEGMENTS[col] for row, col in zip(rows, cols)}


def _purity(clusters: np.ndarray, labels: pd.Series) -> dict[int, float]:
    scores = {}
    label_values = labels.to_numpy()
    for cluster in sorted(set(clusters.tolist())):
        mask = clusters == cluster
        if mask.sum() == 0:
            scores[int(cluster)] = 0.0
            continue
        shares = [(label_values[mask] == segment).mean() for segment in SEGMENTS]
        scores[int(cluster)] = float(max(shares))
    return scores


def assign_unlabeled(respondents: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    labeled = respondents.loc[respondents["segment"].isin(SEGMENTS)].copy()
    unlabeled = respondents.loc[respondents["segment"].isna()].copy()
    medians = labeled[NUMERIC].median()
    modes = labeled[CATEGORICAL].mode(dropna=True).iloc[0]
    labeled_x, columns = _matrix(labeled, medians, modes)
    unlabeled_x, _ = _matrix(unlabeled, medians, modes, columns)
    scaler = StandardScaler()
    labeled_z = scaler.fit_transform(labeled_x)
    unlabeled_z = scaler.transform(unlabeled_x)

    seeds = (SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4)
    seed_labels = []
    seed_beyond = []
    seed_fourth = []
    reference = None
    for seed in seeds:
        model = KMeans(n_clusters=3, random_state=seed, n_init=10)
        clusters = model.fit_predict(labeled_z)
        mapping = _match(clusters, labeled["segment"])
        distances = np.linalg.norm(labeled_z - model.cluster_centers_[clusters], axis=1)
        threshold = float(np.percentile(distances, 95))
        model4 = KMeans(n_clusters=4, random_state=seed, n_init=10)
        clusters4 = model4.fit_predict(labeled_z)
        purity = _purity(clusters4, labeled["segment"])
        impure = {cluster for cluster, score in purity.items() if score < 0.5}
        three = np.linalg.norm(unlabeled_z[:, None, :] - model.cluster_centers_[None, :, :], axis=2)
        nearest3 = three.argmin(axis=1)
        dist3 = three.min(axis=1)
        four = np.linalg.norm(unlabeled_z[:, None, :] - model4.cluster_centers_[None, :, :], axis=2)
        nearest4 = four.argmin(axis=1)
        dist4 = four.min(axis=1)
        beyond = dist3 > threshold
        fourth = np.array(
            [int(nearest4[index]) in impure and dist4[index] < dist3[index] for index in range(len(unlabeled))]
        )
        labels = np.array([mapping[int(cluster)] for cluster in nearest3])
        seed_labels.append(labels)
        seed_beyond.append(beyond)
        seed_fourth.append(fourth)
        if seed == SEED:
            reference = {
                "clusters": clusters,
                "clusters4": clusters4,
                "mapping": mapping,
                "threshold": threshold,
                "purity": purity,
                "impure": impure,
                "single": np.where(beyond | fourth, "NEW", labels),
            }
    beyond_votes = np.vstack(seed_beyond).mean(axis=0)
    fourth_votes = np.vstack(seed_fourth).mean(axis=0)
    label_votes = np.vstack(seed_labels)
    assigned = []
    for index in range(len(unlabeled)):
        if beyond_votes[index] > 0.5 or fourth_votes[index] > 0.5:
            assigned.append("NEW")
            continue
        values, counts = np.unique(label_votes[:, index], return_counts=True)
        assigned.append(str(values[counts.argmax()]))
    moved = int(np.sum(np.array(assigned) != reference["single"]))
    clusters = reference["clusters"]
    clusters4 = reference["clusters4"]
    mapping = reference["mapping"]
    threshold = reference["threshold"]
    purity = reference["purity"]
    impure = reference["impure"]

    result = pd.DataFrame(
        {"respondent_id": unlabeled["respondent_id"].to_numpy(), "assigned_segment": assigned}
    ).sort_values("respondent_id")

    train_index, test_index = train_test_split(
        np.arange(len(labeled)),
        test_size=0.25,
        random_state=SEED,
        stratify=labeled["segment"],
    )
    holdout_model = KMeans(n_clusters=3, random_state=SEED, n_init=10)
    holdout_model.fit(labeled_z[train_index])
    holdout_map = _match(holdout_model.labels_, labeled.iloc[train_index]["segment"])
    test_dist = np.linalg.norm(
        labeled_z[test_index][:, None, :] - holdout_model.cluster_centers_[None, :, :],
        axis=2,
    )
    predicted_cluster = test_dist.argmin(axis=1)
    predicted = [holdout_map[int(cluster)] for cluster in predicted_cluster]
    actual = labeled.iloc[test_index]["segment"].to_numpy()
    accuracy = float(np.mean(np.array(predicted) == actual))

    matched_full = np.array([mapping[int(cluster)] for cluster in clusters])
    metrics = {
        "rule": (
            "Five KMeans seeds each apply the single-seed rule: NEW if distance to the nearest "
            "of the three segment centroids exceeds the 95th percentile of labeled residents' "
            "distances to their own centroid, or if a four-group fit has a group with no segment "
            "majority of 50 percent and the resident is closer to that group. The resident is NEW "
            "only when that flag is true in most seeds. Otherwise the segment is the majority vote."
        ),
        "seeds": list(seeds),
        "labels_moved_vs_single_seed": moved,
        "threshold": threshold,
        "silhouette_k3": float(silhouette_score(labeled_z, clusters)),
        "silhouette_k4": float(silhouette_score(labeled_z, clusters4)),
        "adjusted_rand_k3": float(adjusted_rand_score(labeled["segment"], clusters)),
        "labeled_match_accuracy": float(np.mean(matched_full == labeled["segment"].to_numpy())),
        "holdout_match_accuracy": accuracy,
        "k4_purity": {str(key): value for key, value in purity.items()},
        "impure_clusters": sorted(impure),
        "counts": result["assigned_segment"].value_counts().to_dict(),
        "n_unlabeled": int(len(result)),
    }
    (REPORTS / "cluster_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    lines = [
        "# Unlabeled residents",
        "",
        metrics["rule"],
        "",
        f"Labeled match accuracy after assigning clusters to A, B, and C: {metrics['labeled_match_accuracy']:.3f}.",
        f"Holdout match accuracy: {metrics['holdout_match_accuracy']:.3f}.",
        f"Silhouette, 3 groups: {metrics['silhouette_k3']:.3f}. Silhouette, 4 groups: {metrics['silhouette_k4']:.3f}.",
        f"Adjusted Rand index against true labels: {metrics['adjusted_rand_k3']:.3f}.",
        f"Distance threshold (95th percentile): {metrics['threshold']:.3f}.",
        f"Assignments: {metrics['counts']}.",
        f"Labels that differ from the single seed-{SEED} rule: {metrics['labels_moved_vs_single_seed']}.",
        "",
    ]
    if impure:
        lines.append(
            "The four-group fit has a group without a segment majority. Residents closer to that group are marked NEW."
        )
    else:
        lines.append(
            "The four-group fit does not produce a stable group without a segment majority. "
            "NEW is therefore the far tail of the three known segments, not a fourth audience we can name."
        )
    (REPORTS / "cluster.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result, metrics
