# Unlabeled residents

Five KMeans seeds each apply the single-seed rule: NEW if distance to the nearest of the three segment centroids exceeds the 95th percentile of labeled residents' distances to their own centroid, or if a four-group fit has a group with no segment majority of 50 percent and the resident is closer to that group. The resident is NEW only when that flag is true in most seeds. Otherwise the segment is the majority vote.

Labeled match accuracy after assigning clusters to A, B, and C: 0.911.
Holdout match accuracy: 0.927.
Silhouette, 3 groups: 0.136. Silhouette, 4 groups: 0.127.
Adjusted Rand index against true labels: 0.738.
Distance threshold (95th percentile): 4.975.
Assignments: {'A': 301, 'B': 151, 'C': 87, 'NEW': 61}.
Labels that differ from the single seed-42 rule: 0.

The four-group fit does not produce a stable group without a segment majority. NEW is therefore the far tail of the three known segments, not a fourth audience we can name.
