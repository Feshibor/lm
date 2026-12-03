import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    feature = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    order = np.argsort(feature, kind="stable")
    values = feature[order]
    positions = np.flatnonzero(values[1:] != values[:-1])
    if positions.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None
    thresholds = values[positions] / 2 + values[positions + 1] / 2
    left_size = positions + 1
    right_size = feature.size - left_size
    positive = np.cumsum(target[order], dtype=float)
    left_p = positive[positions] / left_size
    right_p = (positive[-1] - positive[positions]) / right_size
    ginis = -(left_size * 2 * left_p * (1 - left_p)
              + right_size * 2 * right_p * (1 - right_p)) / feature.size
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = np.bincount(sub_y).argmax()
        if (np.all(sub_y == sub_y[0])
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(sub_y) < self._min_samples_split
                or len(sub_y) < 2 * self._min_samples_leaf):
            return
        feature_best, threshold_best, gini_best, split_best = None, None, -np.inf, None
        for feature, feature_type in enumerate(self.feature_types):
            categories = None
            if feature_type == "real":
                feature_vector = np.asarray(sub_X[:, feature], dtype=float)
            else:
                categories, inverse, counts = np.unique(
                    sub_X[:, feature], return_inverse=True, return_counts=True)
                rates = np.bincount(inverse, weights=sub_y) / counts
                category_order = np.argsort(rates, kind="stable")
                ranks = np.empty(len(categories), dtype=int)
                ranks[category_order] = np.arange(len(categories))
                feature_vector = ranks[inverse]
                categories = categories[category_order]
            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if thresholds.size == 0:
                continue
            left_sizes = np.searchsorted(np.sort(feature_vector), thresholds, side="left")
            valid = ((left_sizes >= self._min_samples_leaf)
                     & (len(sub_y) - left_sizes >= self._min_samples_leaf))
            if not np.any(valid):
                continue
            candidates = np.flatnonzero(valid)
            best = candidates[np.argmax(ginis[valid])]
            if ginis[best] > gini_best:
                feature_best, gini_best = feature, ginis[best]
                threshold = thresholds[best]
                split_best = feature_vector < threshold
                threshold_best = (threshold if categories is None
                                  else categories[np.arange(len(categories)) < threshold].tolist())
        if feature_best is None:
            return
        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            go_left = (float(value) < node["threshold"] if "threshold" in node
                       else value in node["categories_split"])
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self._min_samples_split = 2 if self.min_samples_split is None else self.min_samples_split
        self._min_samples_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_node(x, self._tree) for x in X])

    def get_depth(self):
        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))

        return depth(self._tree)
