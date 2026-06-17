
import numpy as np
from dataset_preprocess import preproc_ds
import matplotlib
import matplotlib.pyplot as plt

csv_f = './airfoil_self_noise.dat'
data = np.loadtxt(csv_f, dtype=np.float32, skiprows=1)
data = preproc_ds(data,rdp=False)
a, _ = data.shape
b = a
a *= 0.15
a = int(a)
b -= 2*a
print('total data:',data.shape)
train_d = data[:b]
valid_d = data[b:b+a]
test_d = data[b+a:b+2*a]

print('train:',train_d.shape)
print('valid:',valid_d.shape)
print('test:',test_d.shape)

class DecisionTreeRegressorOwn:
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.tree = None

    def fit(self, X, y):
        self.n_features = X.shape[1]

        if self.max_features is None:
            self.max_features = self.n_features
        elif self.max_features == "sqrt":
            self.max_features = max(1, int(np.sqrt(self.n_features)))
        elif self.max_features == "log2":
            self.max_features = max(1, int(np.log2(self.n_features)))

        self.tree = self._build_tree(X, y, depth=0)

    def predict(self, X):
        return np.array([self._predict_one(row, self.tree) for row in X])

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape

        # stopping conditions
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or np.var(y) == 0
        ):
            return {
                "type": "leaf",
                "value": np.mean(y)
            }

        feature_indices = np.random.choice(
            n_features,
            self.max_features,
            replace=False
        )

        best_feature, best_threshold, best_mse = self._best_split(X, y, feature_indices)

        if best_feature is None:
            return {
                "type": "leaf",
                "value": np.mean(y)
            }

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold

        left_tree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_tree = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return {
            "type": "node",
            "feature": best_feature,
            "threshold": best_threshold,
            "left": left_tree,
            "right": right_tree
        }

    def _best_split(self, X, y, feature_indices):
        best_feature = None
        best_threshold = None
        best_mse = float("inf")

        for feature in feature_indices:
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                left_y = y[left_mask]
                right_y = y[right_mask]

                mse = self._split_mse(left_y, right_y)

                if mse < best_mse:
                    best_mse = mse
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_mse

    def _split_mse(self, left_y, right_y):
        n_left = len(left_y)
        n_right = len(right_y)
        n_total = n_left + n_right

        left_mse = np.mean((left_y - np.mean(left_y)) ** 2)
        right_mse = np.mean((right_y - np.mean(right_y)) ** 2)

        return (n_left / n_total) * left_mse + (n_right / n_total) * right_mse

    def _predict_one(self, row, tree):
        if tree["type"] == "leaf":
            return tree["value"]

        feature = tree["feature"]
        threshold = tree["threshold"]

        if row[feature] <= threshold:
            return self._predict_one(row, tree["left"])
        else:
            return self._predict_one(row, tree["right"])


class RandomForestRegressorOwn:
    def __init__(
        self,
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        max_features="sqrt",
        sample_ratio=1.0,
        random_state=None
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.sample_ratio = sample_ratio
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.trees = []
        n_samples = X.shape[0]
        bootstrap_size = int(n_samples * self.sample_ratio)

        for i in range(self.n_estimators):
            # bootstrap sampling: randomly choose rows with replacement
            indices = np.random.choice(
                n_samples,
                bootstrap_size,
                replace=True
            )

            X_sample = X[indices]
            y_sample = y[indices]

            tree = DecisionTreeRegressorOwn(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features
            )

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

            print(f"Tree {i + 1}/{self.n_estimators} trained")

    def predict(self, X):
        # predictions shape: (n_trees, n_samples)
        predictions = np.array([tree.predict(X) for tree in self.trees])

        # regression random forest averages tree outputs
        return np.mean(predictions, axis=0)

x_train = train_d[:, :-1]
y_train = train_d[:, -1]

x_valid = valid_d[:, :-1]
y_valid = valid_d[:, -1]


model = RandomForestRegressorOwn(
    n_estimators=100,
    max_depth=8,
    min_samples_split=5,
    max_features="sqrt",
    sample_ratio=1.0,
    random_state=42
)

model.fit(x_train, y_train)

train_pred = model.predict(x_train)
valid_pred = model.predict(x_valid)

train_mse = np.mean((y_train - train_pred) ** 2)
valid_mse = np.mean((y_valid - valid_pred) ** 2)
id = [i for i in range(len(valid_pred))]
print(id)

print("Train MSE:", train_mse)
print("Validation MSE:", valid_mse)