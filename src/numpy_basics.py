"""Day 3: NumPy and linear algebra: matrix operations and Euclidean distance."""
import time

import numpy as np

from csv_summary import EmailDataset, tokenize, STOPWORDS


# ---------- Part 1: operations from scratch ----------

def dot_scratch(a, b):
    """Dot product with a plain loop."""
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def transpose_scratch(A):
    A = np.asarray(A)
    T = np.zeros((A.shape[1], A.shape[0]))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            T[j, i] = A[i, j]
    return T


def matmul_scratch(A, B):
    """Matrix multiplication with three loops (no @ or np.dot)."""
    A, B = np.asarray(A), np.asarray(B)
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"Shapes {A.shape} and {B.shape} are not compatible")
    result = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            for k in range(A.shape[1]):
                result[i, j] += A[i, k] * B[k, j]
    return result


def euclidean_scratch(a, b):
    """Euclidean distance with a loop: sqrt(sum((a_i - b_i)^2))."""
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


# ---------- Part 2: vectorized versions ----------

def euclidean_numpy(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.sqrt(np.sum((a - b) ** 2))


def pairwise_euclidean(X):
    """Distance between every pair of rows using broadcasting."""
    diff = X[:, None, :] - X[None, :, :]      # shape (n, n, features)
    return np.sqrt((diff ** 2).sum(axis=2))   # shape (n, n)


def cosine_similarity_matrix(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    Xn = X / norms
    return Xn @ Xn.T


# ---------- Part 3: apply to the email dataset ----------

def build_bow(rows):
    """Bag-of-words matrix: one row per email, one column per word."""
    docs = [[w for w in tokenize(r["body"]) if w not in STOPWORDS] for r in rows]
    vocab = sorted({w for doc in docs for w in doc})
    index = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(rows), len(vocab)))
    for d, doc in enumerate(docs):
        for w in doc:
            X[d, index[w]] += 1
    return X, vocab


def main():
    # --- verify scratch code against NumPy ---
    A = np.array([[1, 2, 3], [4, 5, 6]])
    B = np.array([[7, 8], [9, 10], [11, 12]])
    assert np.allclose(matmul_scratch(A, B), A @ B)
    assert np.allclose(transpose_scratch(A), A.T)
    assert np.isclose(dot_scratch([1, 2, 3], [4, 5, 6]), np.dot([1, 2, 3], [4, 5, 6]))
    a, b = np.array([1, 2, 3]), np.array([4, 6, 8])
    assert np.isclose(euclidean_scratch(a, b), euclidean_numpy(a, b))
    print("All scratch implementations match NumPy.")
    print("A @ B =\n", matmul_scratch(A, B))
    print("Euclidean distance:", euclidean_scratch(a, b))

    # --- vectorization speed test ---
    x = np.random.rand(1_000_000)
    y = np.random.rand(1_000_000)
    t0 = time.perf_counter(); euclidean_scratch(x, y); loop_t = time.perf_counter() - t0
    t0 = time.perf_counter(); euclidean_numpy(x, y); vec_t = time.perf_counter() - t0
    print(f"\nLoop: {loop_t:.4f}s | Vectorized: {vec_t:.4f}s | Speed-up: {loop_t / vec_t:.0f}x")

    # --- broadcasting demo: standardize columns ---
    M = np.array([[1.0, 200.0], [2.0, 400.0], [3.0, 600.0]])
    standardized = (M - M.mean(axis=0)) / M.std(axis=0)
    print("\nStandardized (broadcasting):\n", standardized)

    # --- email vectors, distances and similarity ---
    rows = EmailDataset("data/emails_sample.csv").load().rows
    X, vocab = build_bow(rows)
    print(f"\nEmail matrix shape: {X.shape} ({X.shape[0]} emails, {X.shape[1]} words)")

    D = pairwise_euclidean(X)
    S = cosine_similarity_matrix(X)
    np.fill_diagonal(D, np.inf)

    print("\nClosest email to each email (by Euclidean distance):")
    for i, row in enumerate(rows):
        j = int(np.argmin(D[i]))
        print(f"  {row['subject']} [{row['label']}] -> {rows[j]['subject']} [{rows[j]['label']}]"
              f" (distance {D[i, j]:.2f}, cosine {S[i, j]:.2f})")


if __name__ == "__main__":
    main()