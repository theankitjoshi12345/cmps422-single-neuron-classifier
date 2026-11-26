"""Run the CMPS 422 single-neuron experiments. Requires NumPy,
Matplotlib, and scikit-learn. Run with: python main.py
"""
import json
from statistics import median
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

SEEDS = (42, 7, 19, 73, 101)
TRIALS = (
    (1, 0.1, "sigmoid"), (10, 0.1, "sigmoid"),
    (100, 0.1, "sigmoid"), (500, 0.1, "sigmoid"),
    (100, 0.001, "sigmoid"), (100, 0.01, "sigmoid"),
    (100, 1.0, "sigmoid"), (100, 0.1, "tanh"),
    (100, 0.1, "softsign"),
)
FINAL = (100, 0.1, "sigmoid")


class Neuron:
    def __init__(self, epochs, rate, activation):
        self.epochs = epochs
        self.rate = rate
        self.activation = activation

    def forward(self, X):
        z = X @ self.weights + self.bias
        if self.activation == "sigmoid":
            return np.exp(-np.logaddexp(0, -z))
        if self.activation == "tanh":
            return (1 + np.tanh(z)) / 2
        return (1 + z / (1 + np.abs(z))) / 2

    def derivative(self, score):
        if self.activation == "sigmoid":
            return score * (1 - score)
        centered = 2 * score - 1
        if self.activation == "tanh":
            return (1 - centered ** 2) / 2
        return (1 - np.abs(centered)) ** 2 / 2

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        for _ in range(self.epochs):
            score = self.forward(X)
            delta = 2 * (score - y) * self.derivative(score)
            grad_weights = X.T @ delta / len(y)
            grad_bias = delta.mean()
            self.weights -= self.rate * grad_weights
            self.bias -= self.rate * grad_bias
        return self

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)


def accuracy(model, X, y):
    return float(np.mean(model.predict(X) == y))


def benchmark(factory, X_fit, y_fit, X_test, y_test, repeats=25):
    # Warm up each fit/test path. Report medians in milliseconds.
    model = factory().fit(X_fit, y_fit)
    accuracy(model, X_test, y_test)
    fit_times, test_times = [], []
    for _ in range(repeats):
        candidate = factory()
        start = perf_counter_ns()
        candidate.fit(X_fit, y_fit)
        fit_times.append(perf_counter_ns() - start)
        start = perf_counter_ns()
        accuracy(candidate, X_test, y_test)
        test_times.append(perf_counter_ns() - start)
    return model, [median(fit_times) / 1e6, median(test_times) / 1e6]


def plot_boundary(model, X_fit, y_fit, X_test, y_test):
    all_X = np.vstack((X_fit, X_test))
    low, high = all_X.min(axis=0) - 0.4, all_X.max(axis=0) + 0.4
    xx, yy = np.meshgrid(np.linspace(low[0], high[0], 250),
                         np.linspace(low[1], high[1], 250))
    z = model.weights[0] * xx + model.weights[1] * yy + model.bias
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.contourf(xx, yy, z, levels=[z.min(), 0, z.max()],
                colors=["#e1effa", "#fce9da"])
    ax.contour(xx, yy, z, levels=[0], colors=["#192533"], linewidths=1.6)
    for label, color in [(0, "#14649b"), (1, "#ad4c17")]:
        ax.scatter(*X_fit[y_fit == label].T, c=color, s=12, alpha=0.48,
                   label=f"Train class {label}")
        ax.scatter(*X_test[y_test == label].T, c=color, s=20, marker="x",
                   label=f"Test class {label}")
    ax.set(xlabel="Feature 1", ylabel="Feature 2")
    ax.legend(loc="upper right", ncols=2, fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig("decision_boundary.png", dpi=180)
    plt.close(fig)


def main():
    X, y = make_classification(
        n_samples=300, n_features=2, n_informative=2, n_redundant=0,
        n_clusters_per_class=1, class_sep=2.0, random_state=42,
    )
    trials = {str(trial): [] for trial in TRIALS}
    runs = []
    for seed in SEEDS:
        X_fit, X_test, y_fit, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed,
        )
        X_sub, X_val, y_sub, y_val = train_test_split(
            X_fit, y_fit, test_size=0.2, random_state=seed, stratify=y_fit,
        )
        for trial in TRIALS:
            neuron = Neuron(*trial).fit(X_sub, y_sub)
            scores = neuron.forward(X_val)
            trials[str(trial)].append([
                float(np.mean((scores >= 0.5) == y_val)),
                float(np.mean((scores - y_val) ** 2)),
            ])
        neuron, neuron_ms = benchmark(
            lambda: Neuron(*FINAL), X_fit, y_fit, X_test, y_test,
        )
        svm, svm_ms = benchmark(
            lambda: SVC(kernel="linear", C=1.0), X_fit, y_fit, X_test, y_test,
        )
        runs.append({
            "seed": seed,
            "neuron_accuracy": accuracy(neuron, X_test, y_test),
            "svm_accuracy": accuracy(svm, X_test, y_test),
            "neuron_ms": neuron_ms, "svm_ms": svm_ms,
            "neuron_cm": confusion_matrix(y_test, neuron.predict(X_test),
                                          labels=[0, 1]).tolist(),
            "svm_cm": confusion_matrix(y_test, svm.predict(X_test),
                                       labels=[0, 1]).tolist(),
        })
        if seed == 42:
            plot_boundary(neuron, X_fit, y_fit, X_test, y_test)
            runs[-1]["boundary"] = [*map(float, neuron.weights), float(neuron.bias)]
    print(json.dumps({"validation_trials": trials, "test_runs": runs}, indent=2))


if __name__ == "__main__":
    main()
