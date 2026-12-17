import numpy as np

LARGEST_ALLOWED_SHARE = 0.90
SMALLEST_ALLOWED_SHARE = 0.01


def cluster_shares(labels):
    sizes = np.unique(labels, return_counts=True)[1]
    return sizes / sizes.sum()


def passes_size_guard(labels, expected_clusters=None):
    shares = cluster_shares(labels)
    has_two_clusters = len(shares) > 1
    no_empty_cluster = expected_clusters is None or len(shares) == expected_clusters
    no_giant_cluster = shares.max() <= LARGEST_ALLOWED_SHARE
    no_tiny_cluster = shares.min() >= SMALLEST_ALLOWED_SHARE
    return bool(has_two_clusters and no_empty_cluster and no_giant_cluster and no_tiny_cluster)


def rank_candidates(table):
    allowed = table[table["passes_size_guard"]].copy()
    if allowed.empty:
        allowed = table.copy()
    silhouette_rank = allowed["silhouette"].rank(ascending=False)
    davies_bouldin_rank = allowed["davies_bouldin"].rank(ascending=True)
    calinski_harabasz_rank = allowed["calinski_harabasz"].rank(ascending=False)
    allowed["rank_sum"] = silhouette_rank + davies_bouldin_rank + calinski_harabasz_rank
    return allowed.sort_values(["rank_sum", "clusters", "silhouette"], ascending=[True, True, False])


def pick_best(table):
    return rank_candidates(table).index[0]
