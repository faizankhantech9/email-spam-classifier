"""Day 18: a neural network from scratch in NumPy: forward pass, backpropagation, gradient updates."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from model_utils import FIG, REPORTS, load_data, scores

DOCS = REPORTS.parent / "docs"
log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


ACT = {
    "relu": (lambda z: np.maximum(0.0, z), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1.0 - sigmoid(z))),
}


def bce(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class MLP:
    """One hidden layer: input -> hidden (activation) -> 1 output (sigmoid)."""

    def __init__(self, n_in, n_hidden, activation="relu", seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, 1))
        self.b2 = np.zeros(1)
        self.act, self.dact = ACT[activation]

    def params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.act(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.p = sigmoid(self.z2)
        return self.p.ravel()

    def backward(self, y):
        n = len(y)
        dz2 = (self.p - y.reshape(-1, 1)) / n          # sigmoid + cross-entropy gives (p - y)
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T                           # send the error back to the hidden layer
        dz1 = da1 * self.dact(self.z1)                  # through the activation function
        dW1 = self.X.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def train(net, Xtr, ytr, Xva, yva, epochs=40, lr=0.05, batch=128, seed=0):
    rng = np.random.default_rng(seed)
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    n = len(ytr)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            net.forward(Xtr[idx])
            grads = net.backward(ytr[idx])
            for k, p in net.params().items():
                p -= lr * grads[k]                      # gradient descent update
        hist["train_loss"].append(bce(ytr, net.forward(Xtr)))
        pva = net.forward(Xva)
        hist["val_loss"].append(bce(yva, pva))
        hist["val_acc"].append(float(((pva >= 0.5) == yva).mean()))
    return hist


def gradient_check(activation, seed=3, n=20, n_in=6, n_hidden=5):
    """Compare backpropagation with numerical gradients (finite differences)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_in))
    y = rng.integers(0, 2, n).astype(float)
    net = MLP(n_in, n_hidden, activation, seed=seed)
    net.forward(X)
    grads = net.backward(y)
    worst = 0.0
    for name, arr in net.params().items():
        flat = arr.ravel()
        for i in rng.choice(flat.size, size=min(5, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + 1e-5
            lp = bce(y, net.forward(X))
            flat[i] = old - 1e-5
            lm = bce(y, net.forward(X))
            flat[i] = old
            numeric = (lp - lm) / 2e-5
            analytic = grads[name].ravel()[i]
            worst = max(worst, abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic)))
    return worst


def train_perceptron(X, y, epochs=25, lr=0.1):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            err = yi - int(xi @ w + b > 0)
            w += lr * err * xi
            b += lr * err
    return float((((X @ w + b) > 0).astype(int) == y).mean())


def draw_network(path):
    layers = [("Input\n100 features", 6), ("Hidden layer\n32 neurons (ReLU)", 8), ("Output\n1 neuron (sigmoid)", 1)]
    xs = [0.12, 0.5, 0.88]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    pos = []
    for x, (label, n) in zip(xs, layers):
        ys = np.linspace(0.2, 0.85, n) if n > 1 else np.array([0.5])
        pos.append([(x, y) for y in ys])
        ax.text(x, 0.06, label, ha="center", fontsize=10)
    for a, b in zip(pos[:-1], pos[1:]):
        for x1, y1 in a:
            for x2, y2 in b:
                ax.plot([x1, x2], [y1, y2], color="gray", alpha=0.3, lw=0.6, zorder=1)
    for layer in pos:
        ax.scatter([p[0] for p in layer], [p[1] for p in layer], s=350, c="lightblue", edgecolors="black", zorder=3)
    ax.text(0.31, 0.95, "z1 = X @ W1 + b1,  a1 = ReLU(z1)", ha="center", fontsize=9)
    ax.text(0.69, 0.95, "z2 = a1 @ W2 + b2,  p = sigmoid(z2)", ha="center", fontsize=9)
    ax.text(0.5, 1.02, "Forward pass: data flows left to right. Backpropagation sends gradients right to left.",
            ha="center", fontsize=9, style="italic")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    fence = "`" * 3

    note("Day 18 report: neural network foundations from scratch")

    # ---------- 1. Perceptron and XOR ----------
    X_gate = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    acc_or = train_perceptron(X_gate, np.array([0, 1, 1, 1]))
    acc_xor = train_perceptron(X_gate, np.array([0, 1, 1, 0]))
    xor_net = MLP(2, 4, "tanh", seed=1)
    y_xor = np.array([0, 1, 1, 0], dtype=float)
    for _ in range(5000):
        xor_net.forward(X_gate)
        grads = xor_net.backward(y_xor)
        for k, p in xor_net.params().items():
            p -= 0.5 * grads[k]
    xor_pred = xor_net.forward(X_gate)
    acc_xor_mlp = float(((xor_pred >= 0.5) == y_xor).mean())
    note("\n1) Perceptron: one neuron that draws a single straight line")
    note(f"   OR gate accuracy: {acc_or * 100:.0f}% (a straight line is enough)")
    note(f"   XOR gate accuracy: {acc_xor * 100:.0f}% (no single line separates XOR)")
    note(f"   Same XOR with a hidden layer (4 tanh neurons): {acc_xor_mlp * 100:.0f}%, "
         f"probabilities {np.round(xor_pred, 2).tolist()}")
    note("   Hidden layers plus non-linear activations are what let a network learn curved boundaries.")

    # ---------- 2. Activation functions ----------
    z = np.linspace(-6, 6, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, (f, df) in ACT.items():
        axes[0].plot(z, f(z), label=name)
        axes[1].plot(z, df(z), label=name)
    axes[0].set_title("Activation functions")
    axes[1].set_title("Their derivatives (used in backpropagation)")
    for ax in axes:
        ax.set_xlabel("z")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "day18_activations.png", dpi=150)
    plt.close()
    note("\n2) Activation functions saved to reports/figures/day18_activations.png")
    note("   ReLU: max(0, z), cheap and does not squash large values. Sigmoid: squashes to 0..1 (used for the output probability).")
    note("   Tanh: squashes to -1..1. Sigmoid and tanh have tiny derivatives for large |z|, which slows learning (vanishing gradients).")

    # ---------- 3. Worked example with real numbers ----------
    ex = MLP(2, 2, "relu")
    ex.W1 = np.array([[0.5, -0.3], [0.2, 0.8]])
    ex.b1 = np.array([0.1, -0.1])
    ex.W2 = np.array([[0.7], [-0.5]])
    ex.b2 = np.array([0.05])
    x_ex, y_ex = np.array([[1.0, 2.0]]), np.array([1.0])
    p_ex = ex.forward(x_ex)
    loss_before = bce(y_ex, p_ex)
    g = ex.backward(y_ex)
    snap = {"z1": ex.z1.round(4).tolist(), "a1": ex.a1.round(4).tolist(), "z2": ex.z2.round(4).tolist()}
    for k, p in ex.params().items():
        p -= 0.1 * g[k]
    loss_after = bce(y_ex, ex.forward(x_ex))
    worked = (
        f"Input x = [1.0, 2.0], true label y = 1 (spam), learning rate 0.1\n"
        f"Forward:  z1 = x @ W1 + b1 = {snap['z1']}\n"
        f"          a1 = ReLU(z1)    = {snap['a1']}\n"
        f"          z2 = a1 @ W2 + b2 = {snap['z2']}\n"
        f"          p  = sigmoid(z2)  = {p_ex.round(4).tolist()}  -> loss = {loss_before:.4f}\n"
        f"Backward: dz2 = p - y = {np.round(p_ex - y_ex, 4).tolist()}\n"
        f"          dW2 = a1^T @ dz2 = {g['W2'].round(4).tolist()}, db2 = {g['b2'].round(4).tolist()}\n"
        f"          dz1 = (dz2 @ W2^T) * ReLU'(z1) = {(((p_ex - y_ex).reshape(-1, 1)) @ np.array([[0.7, -0.5]]) * (np.array(snap['z1']) > 0)).round(4).tolist()}\n"
        f"          dW1 = x^T @ dz1 = {g['W1'].round(4).tolist()}, db1 = {g['b1'].round(4).tolist()}\n"
        f"Update:   W = W - 0.1 * gradient for every weight and bias\n"
        f"Result:   loss {loss_before:.4f} -> {loss_after:.4f} after ONE update"
    )
    note("\n3) Worked example (2 inputs, 2 hidden neurons, 1 output)")
    note("\n".join("    " + line for line in worked.splitlines()))

    # ---------- 4. Gradient check ----------
    note("\n4) Gradient check: backpropagation vs numerical gradients (relative error)")
    checks = {name: gradient_check(name) for name in ACT}
    for name, err in checks.items():
        note(f"    {name:<8} worst relative error = {err:.2e}  ({'OK' if err < 1e-5 else 'CHECK'})")
    note("   Tiny errors mean the chain-rule formulas in backward() are correct.")

    # ---------- 5. Train on email features ----------
    d = load_data()
    n_text = d["n_text"]
    y_tr, y_va = d["y_train"].astype(float), d["y_val"].astype(float)
    svd = TruncatedSVD(n_components=100, random_state=42).fit(d["X_train"][:, :n_text])
    scaler = StandardScaler().fit(svd.transform(d["X_train"][:, :n_text]))
    Ztr = scaler.transform(svd.transform(d["X_train"][:, :n_text])).astype(np.float64)
    Zva = scaler.transform(svd.transform(d["X_val"][:, :n_text])).astype(np.float64)
    note(f"\n5) Training on email features: {Ztr.shape[0]} train / {Zva.shape[0]} validation emails, "
         "100 compressed word features (SVD), fitted on train only")

    runs, hists = [], {}
    for act in ["relu", "tanh", "sigmoid"]:
        net = MLP(100, 32, act, seed=0)
        hists[act] = train(net, Ztr, y_tr, Zva, y_va)
        prob = net.forward(Zva)
        runs.append({"model": f"MLP 100-32-1 ({act})", **scores(y_va, (prob >= 0.5).astype(int), prob),
                     "final_train_loss": hists[act]["train_loss"][-1],
                     "final_val_loss": hists[act]["val_loss"][-1]})
        note(f"   {act}: validation accuracy {hists[act]['val_acc'][-1]:.4f} after 40 epochs")
    ref = LogisticRegression(C=10, max_iter=2000).fit(Ztr, y_tr)
    ref_prob = ref.predict_proba(Zva)[:, 1]
    runs.append({"model": "Logistic regression (same 100 features)", **scores(y_va, (ref_prob >= 0.5).astype(int), ref_prob)})
    table = pd.DataFrame(runs).set_index("model")
    note("\n   Results on the validation set")
    block(table.round(4))
    table.round(4).to_csv(REPORTS / "day18_mlp_results.csv")
    note("   Earlier on these same 100 compressed features: LinearSVC F1 0.970 and RBF SVM F1 0.978 (Day 13).")
    note("   The network is small and trained with plain gradient descent, so it is a learning exercise, not the final model.")

    # ---------- 6. Figures ----------
    draw_network(FIG / "day18_network_diagram.png")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for act, h in hists.items():
        axes[0].plot(h["train_loss"], label=act)
        axes[1].plot(h["val_loss"], label=act)
        axes[2].plot(h["val_acc"], label=act)
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation loss")
    axes[2].set_title("Validation accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "day18_training_curves.png", dpi=150)
    plt.close()
    note("\n6) Saved day18_network_diagram.png and day18_training_curves.png in reports/figures/")

    # ---------- 7. Technical note ----------
    relu = table.loc["MLP 100-32-1 (relu)"]
    ref_row = table.loc["Logistic regression (same 100 features)"]
    tech = f"""# Day 18 Technical Note: Forward Pass and Gradient Updates in a Neural Network

Intern: Faizan | Teztecch 30-Day AI/ML Internship
Project: AI-Powered Intelligent Email Classification & Spam Detection System

## 1. From perceptron to neural network
A perceptron is one neuron: it multiplies each input by a weight, adds a bias and outputs 1 if the total is above 0. It can only draw one straight line. In my test it learned the OR gate ({acc_or * 100:.0f}% accuracy) but could not learn XOR ({acc_xor * 100:.0f}%). Adding one hidden layer with a non-linear activation solved XOR ({acc_xor_mlp * 100:.0f}%), which is why neural networks stack layers.

## 2. The network used here
![Network diagram](../reports/figures/day18_network_diagram.png)

Input: 100 compressed word features (TF-IDF reduced with SVD) -> hidden layer: 32 neurons with ReLU -> output: 1 neuron with sigmoid, giving the probability that the email is spam.

## 3. Forward pass
{fence}
z1 = X @ W1 + b1        (weighted sum for the hidden layer)
a1 = ReLU(z1)           (activation: negative values become 0)
z2 = a1 @ W2 + b2       (weighted sum for the output)
p  = sigmoid(z2)        (probability of spam, between 0 and 1)
L  = -mean( y*log(p) + (1-y)*log(1-p) )     (binary cross-entropy loss)
{fence}

## 4. Backpropagation (chain rule, right to left)
{fence}
dz2 = (p - y) / n               (sigmoid + cross-entropy simplify to this)
dW2 = a1^T @ dz2      db2 = sum(dz2)
da1 = dz2 @ W2^T                (error sent back to the hidden layer)
dz1 = da1 * ReLU'(z1)           (passes only where the neuron was active)
dW1 = X^T @ dz1       db1 = sum(dz1)
{fence}

## 5. Gradient descent update
{fence}
W = W - learning_rate * dW        (same for b1, b2, W2)
{fence}
Each update moves every weight a small step in the direction that lowers the loss. Training repeats this over mini-batches of 128 emails for 40 epochs with a learning rate of 0.05.

## 6. Worked example with real numbers
{fence}
{worked}
{fence}

## 7. Checking the maths
I compared the backpropagation gradients with numerical gradients computed by finite differences. The worst relative errors were: ReLU {checks['relu']:.1e}, tanh {checks['tanh']:.1e}, sigmoid {checks['sigmoid']:.1e}. Values this small confirm the chain-rule formulas are correct.

## 8. Results on the email data
{fence}
{table.round(4).to_string()}
{fence}
![Training curves](../reports/figures/day18_training_curves.png)

With ReLU the network reached a validation accuracy of {relu['accuracy'] * 100:.2f}% and an F1 of {relu['f1']:.4f}, compared with an F1 of {ref_row['f1']:.4f} for logistic regression on the same 100 features.

## 9. Activation functions
![Activations](../reports/figures/day18_activations.png)

ReLU is cheap and does not saturate for positive values. Sigmoid and tanh flatten out for large inputs, so their derivatives become tiny and learning slows (vanishing gradients). Sigmoid is still the right choice for the final output, because it turns a score into a probability.

## 10. Limits
This network is small and written from scratch to understand the mechanics. It runs on 100 compressed features, so it cannot beat the linear models that see all 20,000 words. Days 19 and 20 use PyTorch for proper training, regularization and checkpoints.
"""
    (DOCS / "day18_technical_note.md").write_text(tech, encoding="utf-8")
    note("\nSaved docs/day18_technical_note.md, the technical note for submission.")
    note("The test set was NOT used today.")

    (REPORTS / "day18_nn_from_scratch.md").write_text("\n".join(log), encoding="utf-8")
    print("Saved reports/day18_nn_from_scratch.md and day18_mlp_results.csv")


if __name__ == "__main__":
    main()