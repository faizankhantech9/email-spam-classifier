"""Builds notebooks/day19_20_pytorch_colab.ipynb, to be run on Google Colab."""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


md("""
# Days 19 and 20: Neural Networks in PyTorch and Deep Learning Regularization
**Project:** AI-Powered Intelligent Email Classification & Spam Detection System

- **Day 19:** tensors, Dataset/DataLoader, loss functions, optimizers (SGD, Adam), training and validation loops, loss and accuracy curves
- **Day 20:** dropout, batch normalization, weight decay, early stopping, learning rate scheduling and best-model checkpoints

**Before running:** Runtime -> Change runtime type -> T4 GPU. Then run the cells from top to bottom.
""")

code(r'''
import sys
import torch
print("Python", sys.version.split()[0])
print("PyTorch", torch.__version__, "| GPU available:", torch.cuda.is_available())
''')

code(r'''
import copy, os, time, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from google.colab import files

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN = (256, 64) if torch.cuda.is_available() else (128, 32)
for folder in ["out/reports/figures", "out/models", "ckpt"]:
    os.makedirs(folder, exist_ok=True)
print("Using device:", device, "| hidden layers:", HIDDEN)
if device.type == "cpu":
    print("WARNING: no GPU found. Training will be slow. Use Runtime -> Change runtime type -> T4 GPU.")
''')

md("""
## Step 1: Load the data
Upload `train.csv` and `val.csv` from your laptop folder `data/processed`. These are the same train and validation splits created on Day 8. The test set is not used.
""")

code(r'''
uploaded = files.upload()
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")
for df in (train_df, val_df):
    df["subject"] = df["subject"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
print("Train:", train_df.shape, "| Validation:", val_df.shape)
print("Spam share: train %.1f%%, validation %.1f%%" % (
    (train_df["label"] == "spam").mean() * 100, (val_df["label"] == "spam").mean() * 100))
train_df.head()
''')

md("""
## Step 2: Turn emails into numbers
10,000 TF-IDF word features plus 7 numeric style features (log-transformed and standardized). Everything is fitted on the training set only, to avoid leakage.
""")

code(r'''
def numeric_features(df):
    text, subj = df["text"], df["subject"]
    chars = text.str.len().clip(lower=1)
    return pd.DataFrame({
        "text_words": text.str.split().str.len().fillna(0),
        "chars": text.str.len(),
        "upper_ratio": text.str.count(r"[A-Z]") / chars,
        "digit_ratio": text.str.count(r"[0-9]") / chars,
        "exclaim_count": text.str.count("!"),
        "url_count": text.str.count(r"\bURL\b"),
        "subject_words": subj.str.split().str.len().fillna(0),
    })

tfidf = TfidfVectorizer(max_features=10000, min_df=5, max_df=0.95, sublinear_tf=True,
                        stop_words="english", dtype=np.float32)
Xt_tr = tfidf.fit_transform(train_df["text"])
Xt_va = tfidf.transform(val_df["text"])
num_tr = np.log1p(numeric_features(train_df).to_numpy())
num_va = np.log1p(numeric_features(val_df).to_numpy())
scaler = StandardScaler().fit(num_tr)
X_tr = np.hstack([Xt_tr.toarray(), scaler.transform(num_tr)]).astype(np.float32)
X_va = np.hstack([Xt_va.toarray(), scaler.transform(num_va)]).astype(np.float32)
y_tr = (train_df["label"] == "spam").astype(np.float32).to_numpy()
y_va = (val_df["label"] == "spam").astype(np.float32).to_numpy()
del Xt_tr, Xt_va
print("Feature matrix:", X_tr.shape, X_va.shape)
''')

md("""
## Step 3: Tensors and autograd
A tensor is PyTorch's array type: it can live on a GPU and remembers how it was computed, so gradients come for free.
""")

code(r'''
a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("a @ a =\n", a @ a, "| shape:", a.shape, "| dtype:", a.dtype)

w = torch.tensor(2.0, requires_grad=True)
loss = (w * 3 - 1) ** 2          # loss = (3w - 1)^2
loss.backward()                  # autograd computes d loss / d w
print("autograd gradient:", w.grad.item(), "| by hand: 2*(3*2-1)*3 =", 2 * (3 * 2 - 1) * 3)

X_tr_t = torch.from_numpy(X_tr)
print("Email tensor:", X_tr_t.shape, X_tr_t.dtype, "| on device:", X_tr_t.device)
''')

md("""
## Step 4: Dataset and DataLoader
A `Dataset` returns one email and its label. A `DataLoader` groups them into shuffled mini-batches.
""")

code(r'''
class EmailDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

train_loader = DataLoader(EmailDataset(X_tr, y_tr), batch_size=256, shuffle=True)
val_loader = DataLoader(EmailDataset(X_va, y_va), batch_size=1024, shuffle=False)
sub = np.random.default_rng(SEED).choice(len(y_tr), 5000, replace=False)
train_eval_loader = DataLoader(EmailDataset(X_tr[sub], y_tr[sub]), batch_size=1024, shuffle=False)

xb, yb = next(iter(train_loader))
print("One batch:", xb.shape, yb.shape, "| batches per epoch:", len(train_loader))
''')

md("""
## Step 5: The model
A multi-layer perceptron. It outputs a raw score (a logit). `BCEWithLogitsLoss` applies the sigmoid inside the loss, which is more numerically stable. The model has switches for dropout and batch normalization, used on Day 20.
""")

code(r'''
class SpamMLP(nn.Module):
    def __init__(self, n_in, hidden=(256, 64), dropout=0.0, batchnorm=False):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)

def make_model(**kwargs):
    torch.manual_seed(SEED)
    return SpamMLP(X_tr.shape[1], hidden=HIDDEN, **kwargs)

demo = make_model()
print(demo)
print("Trainable parameters:", sum(p.numel() for p in demo.parameters()))
''')

md("""
## Step 6: Training and validation loops
Each epoch: for every mini-batch, `zero_grad()`, forward pass, loss, `backward()` and `optimizer.step()`. Then the model is evaluated in `eval()` mode (dropout off) on the validation set and on a fixed 5,000-email slice of the training set, so train and validation losses are comparable.
""")

code(r'''
criterion = nn.BCEWithLogitsLoss()

def evaluate(model, loader, criterion):
    model.eval()
    total, probs, ys = 0.0, [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total += criterion(logits, yb).item() * len(yb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(yb.cpu().numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    return total / len(ys), probs, ys

def metrics_from(probs, ys, thr=0.5):
    ys = ys.astype(int)
    pred = (probs >= thr).astype(int)
    ham = ys == 0
    return {"accuracy": accuracy_score(ys, pred),
            "precision": precision_score(ys, pred, zero_division=0),
            "recall": recall_score(ys, pred, zero_division=0),
            "f1": f1_score(ys, pred, zero_division=0),
            "roc_auc": roc_auc_score(ys, probs),
            "false_pos_rate": float(((pred == 1) & ham).sum() / max(int(ham.sum()), 1))}

def fit(model, optimizer, epochs, scheduler=None, patience=None, ckpt_path=None, label="model", config=None):
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val, best_epoch, best_state, bad = float("inf"), 0, None, 0
    model.to(device)
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        tr_loss, tr_p, tr_y = evaluate(model, train_eval_loader, criterion)
        va_loss, va_p, va_y = evaluate(model, val_loader, criterion)
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        hist["train_acc"].append(float(((tr_p >= 0.5) == tr_y).mean()))
        hist["val_acc"].append(float(((va_p >= 0.5) == va_y).mean()))
        hist["lr"].append(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va_loss)
            else:
                scheduler.step()
        if va_loss < best_val - 1e-4:
            best_val, best_epoch, bad = va_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt_path:
                torch.save({"state_dict": best_state, "epoch": epoch, "val_loss": va_loss,
                            "config": config or {}}, ckpt_path)
        else:
            bad += 1
        print(f"{label[:28]:<28} | epoch {epoch:>2}/{epochs} | train loss {tr_loss:.4f} | "
              f"val loss {va_loss:.4f} | val acc {hist['val_acc'][-1]:.4f} | lr {hist['lr'][-1]:.5f}")
        if patience is not None and bad >= patience:
            print(f"Early stopping at epoch {epoch}: no improvement for {patience} epochs (best epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    hist.update(best_epoch=best_epoch, best_val_loss=best_val, epochs_run=epoch,
                seconds=time.time() - start)
    return hist
''')

md("""
# Day 19: Training a multi-layer network and comparing optimizers
Same model and data, three optimizers: plain SGD, SGD with momentum, and Adam. After each run the model is set back to its best epoch (lowest validation loss).
""")

code(r'''
opt_specs = {
    "SGD lr=0.1": lambda p: torch.optim.SGD(p, lr=0.1),
    "SGD momentum 0.9 lr=0.05": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
    "Adam lr=0.001": lambda p: torch.optim.Adam(p, lr=1e-3),
}
EPOCHS19 = 12
runs19, hist19 = [], {}
for name, make_opt in opt_specs.items():
    model = make_model()
    h = fit(model, make_opt(model.parameters()), EPOCHS19, label=name)
    hist19[name] = h
    va_loss, probs, ys = evaluate(model, val_loader, criterion)
    runs19.append({"optimizer": name, "best_epoch": h["best_epoch"], "val_loss": va_loss,
                   **metrics_from(probs, ys), "seconds": h["seconds"]})
''')

code(r'''
colors = ["tab:blue", "tab:orange", "tab:green"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for (name, h), c in zip(hist19.items(), colors):
    ep = range(1, len(h["val_loss"]) + 1)
    axes[0].plot(ep, h["train_loss"], "--", color=c, label=f"{name} (train)")
    axes[0].plot(ep, h["val_loss"], "-", color=c, label=f"{name} (validation)")
    axes[1].plot(ep, h["val_acc"], color=c, label=name)
axes[0].set_title("Loss per epoch: three optimizers")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Binary cross-entropy loss")
axes[0].legend(fontsize=7)
axes[1].set_title("Validation accuracy per epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("out/reports/figures/day19_optimizers.png", dpi=150)
plt.show()

h = hist19["Adam lr=0.001"]
ep = range(1, len(h["val_loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(ep, h["train_loss"], label="train")
axes[0].plot(ep, h["val_loss"], label="validation")
axes[0].set_title("Adam: loss curve")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[1].plot(ep, h["train_acc"], label="train")
axes[1].plot(ep, h["val_acc"], label="validation")
axes[1].set_title("Adam: accuracy curve")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
plt.tight_layout()
plt.savefig("out/reports/figures/day19_curves.png", dpi=150)
plt.show()

res19 = pd.DataFrame(runs19).set_index("optimizer").round(4)
res19.to_csv("out/reports/day19_optimizers.csv")
res19
''')

md("""
### What to look for
Training loss falls steadily, while validation loss reaches a minimum and then rises. That is overfitting: the network starts memorizing the training emails. Adam usually converges fastest. Day 20 fights the overfitting.
""")

md("""
# Day 20: Regularization, early stopping, learning rate scheduling and checkpoints
Five variants of the same network. **Gap** = validation loss minus training loss (evaluation mode). A smaller gap at the best epoch means better generalization. Every run saves its best checkpoint to a file.
""")

code(r'''
defaults = dict(dropout=0.0, batchnorm=False, opt="adam", sched=False, patience=None, epochs=30)
variants = {
    "Baseline (no regularization)": dict(),
    "Dropout 0.5": dict(dropout=0.5),
    "Batch normalization": dict(batchnorm=True),
    "Weight decay (AdamW 0.1)": dict(opt="adamw"),
    "Combined + LR schedule + early stopping": dict(dropout=0.3, batchnorm=True, opt="adamw",
                                                    sched=True, patience=5, epochs=40),
}
runs20, hist20, models20, cfgs = [], {}, {}, {}
for i, (name, cfg) in enumerate(variants.items()):
    c = {**defaults, **cfg}
    model = make_model(dropout=c["dropout"], batchnorm=c["batchnorm"])
    if c["opt"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
             if c["sched"] else None)
    meta = {"input_dim": X_tr.shape[1], "hidden": list(HIDDEN), "dropout": c["dropout"],
            "batchnorm": c["batchnorm"], "variant": name}
    h = fit(model, opt, c["epochs"], scheduler=sched, patience=c["patience"],
            ckpt_path=f"ckpt/variant{i}.pt", label=name, config=meta)
    hist20[name], models20[name], cfgs[name] = h, model, meta
    va_loss, probs, ys = evaluate(model, val_loader, criterion)
    b = h["best_epoch"] - 1
    runs20.append({"variant": name, "epochs_run": h["epochs_run"], "best_epoch": h["best_epoch"],
                   "val_loss_best": h["val_loss"][b], "train_loss_best": h["train_loss"][b],
                   "gap_at_best": h["val_loss"][b] - h["train_loss"][b],
                   "gap_at_end": h["val_loss"][-1] - h["train_loss"][-1],
                   **metrics_from(probs, ys), "seconds": h["seconds"]})
''')

code(r'''
best_name = res20["val_loss_best"].idxmin()
best_idx = list(variants).index(best_name)
print("Best variant by validation loss:", best_name)

torch.save({**cfgs[best_name], "state_dict": {k: v.cpu() for k, v in models20[best_name].state_dict().items()},
            "val_loss": float(res20.loc[best_name, "val_loss_best"])}, "out/models/nn_best_checkpoint.pt")

ckpt = torch.load("out/models/nn_best_checkpoint.pt", map_location=device, weights_only=False)
reloaded = SpamMLP(ckpt["input_dim"], hidden=tuple(ckpt["hidden"]), dropout=ckpt["dropout"],
                   batchnorm=ckpt["batchnorm"]).to(device)
reloaded.load_state_dict(ckpt["state_dict"])
va_loss2, probs2, ys2 = evaluate(reloaded, val_loader, criterion)
print(f"Reloaded checkpoint: validation loss {va_loss2:.4f} (saved: {ckpt['val_loss']:.4f}), "
      f"accuracy {metrics_from(probs2, ys2)['accuracy']:.4f}")
print("Checkpoint size: %.1f MB" % (os.path.getsize("out/models/nn_best_checkpoint.pt") / 1e6))

src = val_df["source"].to_numpy()
per_source = pd.DataFrame({s: metrics_from(probs2[src == s], ys2[src == s]) for s in np.unique(src)}).T.round(4)
print("\nBest network per dataset (validation set):")
per_source
''')

md("""
### Write the reports and download everything
""")

code(r'''
fence = "`" * 3
r19 = res19.to_string()
r20 = res20.to_string()
ps = per_source.to_string()
best_row = res20.loc[best_name]
base_row = res20.loc["Baseline (no regularization)"]

report19 = f"""# Day 19 Report: Multi-layer neural network in PyTorch

Data: 10,000 TF-IDF features + 7 style features, {X_tr.shape[0]} training and {X_va.shape[0]} validation emails.
Model: MLP {X_tr.shape[1]} -> {HIDDEN[0]} -> {HIDDEN[1]} -> 1 (ReLU), BCEWithLogitsLoss, mini-batches of 256, {EPOCHS19} epochs.
Tools used: tensors, Dataset, DataLoader, optimizers, training and validation loops.

## Optimizer comparison (validation set, best epoch)
{fence}
{r19}
{fence}

Curves: reports/figures/day19_optimizers.png and day19_curves.png.
Training loss keeps falling while validation loss bottoms out and rises, which is overfitting and is addressed on Day 20.
The test set was not used.
"""

report20 = f"""# Day 20 Report: Regularization, early stopping and checkpoints

Five variants of the same network. Gap = validation loss minus training loss.

{fence}
{r20}
{fence}

Best variant by validation loss: {best_name} (best epoch {int(best_row['best_epoch'])}, validation loss {best_row['val_loss_best']:.4f}, gap {best_row['gap_at_best']:.4f}).
Baseline for comparison: validation loss {base_row['val_loss_best']:.4f}, gap at the end of training {base_row['gap_at_end']:.4f}.

Best checkpoint: models/nn_best_checkpoint.pt (reloaded and verified, validation loss {va_loss2:.4f}).

Per dataset (validation set):
{fence}
{ps}
{fence}

Curves: reports/figures/day20_regularization.png. The test set was not used.
These scores come from old datasets and still contain dataset shortcuts, so they overstate real-world accuracy.
"""
open("out/reports/day19_pytorch.md", "w").write(report19)
open("out/reports/day20_dl_regularization.md", "w").write(report20)

zip_path = "day19_20_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk("out"):
        for f in fs:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, "out"))
print(report19)
print(report20)
files.download(zip_path)
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
Path("notebooks").mkdir(exist_ok=True)
nbformat.write(nb, "notebooks/day19_20_pytorch_colab.ipynb")
print("Created notebooks/day19_20_pytorch_colab.ipynb")