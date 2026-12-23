import os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from src import data as d
from src.data import CLASSES
from src.models import MODELS, FREEZE_EPOCHS, build_model, set_backbone_trainable

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- data ----------
def eval_transform():
    for n in ("eval_transforms", "val_transforms", "test_transforms"):
        if hasattr(d, n): return getattr(d, n)()
    raise AttributeError("no eval transform found in data.py")

def make_loader(csv, split, train, bs, subset=None):
    tf = d.train_transforms() if train else eval_transform()
    ds = d.MRIDataset(csv, split, tf)
    if subset:   # tiny test: use only a few images
        ds = Subset(ds, list(range(0, len(ds), max(1, len(ds) // subset)))[:subset])
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=2, pin_memory=True)

def class_weights(csv):
    """Rare classes get a bigger weight, so the model cannot ignore them."""
    df = pd.read_csv(csv); df = df[df["split"] == "train"]
    counts = df["label"].value_counts().sort_index().reindex(range(4), fill_value=1)
    return torch.tensor(len(df) / (4 * counts.values), dtype=torch.float32)

@torch.no_grad()
def predict(model, loader):
    """Returns true labels and predicted labels (no learning here)."""
    model.eval(); ys, ps = [], []
    for x, y in loader:
        out = model(x.to(DEVICE))
        ys += y.tolist(); ps += out.argmax(1).cpu().tolist()
    return np.array(ys), np.array(ps)

# ---------- training ----------
def train(csv, model_name, run_name, epochs=15, lr=None, subset=None):
    cfg = MODELS[model_name]
    bs, heavy = cfg["batch"], cfg["heavy"]
    use_amp = cfg["amp"] and DEVICE == "cuda"
    lr = lr or {"vgg16": 2e-5}.get(model_name, 1e-4 if heavy else 3e-4)
    run_dir = f"outputs/runs/{run_name}"; os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(42)

    train_loader = make_loader(csv, "train", True, bs, subset)
    val_loader = make_loader(csv, "val", False, bs, subset)
    model = build_model(model_name).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(csv).to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_f1 = [], -1
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if heavy:                       # first epochs: only the new last layer learns
            set_backbone_trainable(model, epoch > FREEZE_EPOCHS)

        model.train(); total_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=use_amp):
                out = model(x).float()
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            total_loss += loss.item() * len(y); n += len(y)
            correct += (out.argmax(1) == y).sum().item()
        train_loss, train_acc = total_loss / n, correct / n
        if not np.isfinite(train_loss):
            raise RuntimeError("loss is nan - stop and check")

        # quiz on the val images (never used for learning)
        model.eval(); v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                v_loss += loss_fn(model(x).float(), y).item() * len(y); v_n += len(y)
        y_true, y_pred = predict(model, val_loader)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=v_loss / v_n,
                   train_acc=train_acc, val_acc=(y_true == y_pred).mean(),
                   val_f1=val_f1, seconds=time.time() - t0)
        history.append(row)
        print(f"epoch {epoch}/{epochs} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {row['val_loss']:.3f} acc {row['val_acc']:.3f} F1 {val_f1:.3f} | {row['seconds']:.0f}s")

        if val_f1 > best_f1:            # keep the best epoch, chosen on val
            best_f1 = val_f1
            torch.save(model.state_dict(), f"{run_dir}/best.pt")
        pd.DataFrame(history).to_csv(f"{run_dir}/history.csv", index=False)

    json.dump(dict(model=model_name, epochs=epochs, batch=bs, lr=lr, amp=use_amp,
                   best_val_f1=best_f1), open(f"{run_dir}/config.json", "w"))

# ---------- graphs ----------
def plot_history(run_name):
    h = pd.read_csv(f"outputs/runs/{run_name}/history.csv")
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set_title("Loss (lower is better)")
    ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.val_acc, label="val")
    ax[1].set_title("Accuracy")
    ax[2].plot(h.epoch, h.val_f1, color="green", label="val F1")
    ax[2].set_title("Val macro-F1")
    ax[3].bar(h.epoch, h.seconds); ax[3].set_title(f"Seconds per epoch (total {h.seconds.sum()/60:.1f} min)")
    for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
    for a in ax[:3]: a.legend()
    fig.suptitle(run_name); plt.tight_layout(); plt.show()

    last = h.iloc[-1]; gap = last.train_acc - last.val_acc
    if last.train_acc < 0.85 and last.val_acc < 0.85:
        print("UNDERFITTING: both accuracies are low. Try more epochs or a higher learning rate.")
    elif gap > 0.05 or last.val_loss > h.val_loss.min() * 1.10:
        print(f"OVERFITTING: train acc {last.train_acc:.3f} vs val acc {last.val_acc:.3f}.")
    else:
        print("GOOD FIT: train and val are close.")

def plot_compare(runs):
    """runs = {"model name": "run name"}"""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    names, mins = [], []
    for name, run in runs.items():
        h = pd.read_csv(f"outputs/runs/{run}/history.csv")
        ax[0].plot(h.epoch, h.val_f1, label=name); names.append(name); mins.append(h.seconds.sum() / 60)
    ax[0].set_title("Val macro-F1 per epoch"); ax[0].legend(); ax[0].set_xlabel("epoch")
    ax[1].bar(names, mins); ax[1].set_title("Total training time (min)")
    for a in ax: a.grid(alpha=.3)
    plt.tight_layout(); plt.show()

# ---------- final test (run only at the very end) ----------
def final_test(csv, runs):
    """runs = {"model name": "run name"}. Prints per-class results and plots train/val/test accuracy."""
    rows = []
    for name, run in runs.items():
        model = build_model(name, pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(f"outputs/runs/{run}/best.pt", map_location=DEVICE))
        row = {"model": name}
        for split in ["train", "val", "test"]:
            y, p = predict(model, make_loader(csv, split, False, MODELS[name]["batch"]))
            row[split + "_acc"] = (y == p).mean()
            if split == "test":
                row["test_f1"] = f1_score(y, p, average="macro")
                print("=====", name, "(test)")
                print(classification_report(y, p, target_names=CLASSES, digits=3))
                print(confusion_matrix(y, p))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")
    print(df.round(3))
    df[["train_acc", "val_acc", "test_acc"]].plot.bar(figsize=(10, 4), ylim=(df.iloc[:, :3].min().min() - 0.05, 1.01))
    plt.title("Train vs Val vs Test accuracy (big train-test gap = overfitting)")
    plt.grid(alpha=.3); plt.xticks(rotation=0); plt.tight_layout(); plt.show()
    return df
