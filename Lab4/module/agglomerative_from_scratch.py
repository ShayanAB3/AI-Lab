from sklearn.metrics.pairwise import cosine_distances
import numpy as np

def agglomerative_from_scratch(X, n_clusters=3, linkage='average'):
    D = cosine_distances(X)
    clusters = [[i] for i in range(len(X))]

    dist_fn = {'single': np.min, 'complete': np.max, 'average': np.mean}[linkage]

    while len(clusters) > n_clusters:
        min_d, pair = np.inf, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = dist_fn(D[np.ix_(clusters[i], clusters[j])])
                if d < min_d:
                    min_d, pair = d, (i, j)

        i, j = sorted(pair)
        clusters.append(clusters[i] + clusters[j])
        clusters.pop(j)
        clusters.pop(i)

    labels = np.zeros(len(X), int)
    for cid, cl in enumerate(clusters):
        labels[cl] = cid
    return labels
