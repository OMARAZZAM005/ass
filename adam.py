# File: Adam.ipynb

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score

data = load_iris()
X = data.data[:, 2:4]

k = 3
lr = 0.1
epochs = 100
batch_size = 150

rng = np.random.default_rng(42)
centroids = X[rng.choice(len(X), k, replace=False)].copy()

beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8

m = np.zeros_like(centroids)
v = np.zeros_like(centroids)
t = 0

for epoch in range(epochs):
    shuffled = X[rng.permutation(len(X))]

    for start in range(0, len(X), batch_size):
        batch = shuffled[start:start + batch_size]

        distances = np.sum((batch[:, None] - centroids) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)

        grad = np.zeros_like(centroids)
        for j in range(k):
            points = batch[labels == j]
            grad[j] = 2 * np.sum(centroids[j] - points, axis=0) / len(batch)

        t += 1

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2

        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)

        centroids -= lr * m_hat / (np.sqrt(v_hat) + epsilon)

labels = np.argmin(np.sum((X[:, None] - centroids) ** 2, axis=2), axis=1)

score = silhouette_score(X, labels)
print("Silhouette Score:", round(score, 4))

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("K-Means - Adam")
plt.show()

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.scatter(centroids[:, 0], centroids[:, 1],
            color="red", marker="X", s=150, label="Centroids")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("K-Means - Adam")
plt.legend()
plt.show()
