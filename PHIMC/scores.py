"""Clustering evaluation metrics. ======= 聚类评价指标 =========

Provides :func:`evaluate`, which returns the full metric bundle
(accuracy, NMI, purity, F-score, precision, recall, ARI) used throughout the
project. The label-mapping step (Hungarian / Munkres) aligns predicted
cluster ids with ground-truth class ids before metric computation.
"""

import numpy as np
from sklearn import metrics
from sklearn.metrics import adjusted_rand_score
from munkres import Munkres
from scipy.optimize import linear_sum_assignment


def calculate_cost_matrix(c, n_clusters):
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for j in range(n_clusters):
        s = np.sum(c[:, j])
        for i in range(n_clusters):
            t = c[i, j]
            cost_matrix[j, i] = s - t
    return cost_matrix


def get_cluster_labels_from_indices(indices):
    n_clusters = len(indices)
    cluster_labels = np.zeros(n_clusters)
    for i in range(n_clusters):
        cluster_labels[i] = indices[i][1]
    return cluster_labels


def get_y_preds(y_true, cluster_assignments, n_clusters):
    confusion_matrix = metrics.confusion_matrix(y_true, cluster_assignments, labels=None)
    cost_matrix = calculate_cost_matrix(confusion_matrix, n_clusters)
    indices = Munkres().compute(cost_matrix)
    kmeans_to_true_cluster_labels = get_cluster_labels_from_indices(indices)

    if np.min(cluster_assignments) != 0:
        cluster_assignments = cluster_assignments - np.min(cluster_assignments)
    y_pred = kmeans_to_true_cluster_labels[cluster_assignments]
    return y_pred


def fmetric(y_true, y_pred, n_clusters):
    y_pred_ajusted = get_y_preds(y_true, y_pred, n_clusters)
    f_score = metrics.f1_score(y_true, y_pred_ajusted, average="weighted")
    precision = metrics.precision_score(y_true, y_pred_ajusted, average="weighted")
    recall = metrics.recall_score(y_true, y_pred_ajusted, average="macro")
    return f_score, precision, recall


def purity_score(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner

    return metrics.accuracy_score(y_true, y_voted_labels)


def cluster_acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    d = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = np.array(ind).T
    acc = sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size
    return acc


def evaluate(truth, prediction):
    """Compute the full clustering metric bundle.

    Returns
    -------
    Tuple[float, ...]
        ``(acc, nmi, purity, fscore, precision, recall, ari)``.
    """
    unique = np.unique(truth)
    n_clusters = np.size(unique, axis=0)
    nmi = metrics.normalized_mutual_info_score(truth, prediction)
    acc = cluster_acc(truth, prediction)
    purity = purity_score(truth, prediction)
    ari = adjusted_rand_score(truth, prediction)
    fscore, precision, recall = fmetric(truth, prediction, n_clusters)

    acc = float(np.round(acc, 4))
    nmi = float(np.round(nmi, 4))
    purity = float(np.round(purity, 4))
    fscore = float(np.round(fscore, 4))
    precision = float(np.round(precision, 4))
    recall = float(np.round(recall, 4))
    ari = float(np.round(ari, 4))
    return acc, nmi, purity, fscore, precision, recall, ari
