#!/usr/bin/env python3
"""Train a tiny pure-numpy MLP (40->32->32->5) for degraded shape classification.

Exports little-endian binary weights to `core/trace/src/shape_ai/shape_mlp.bin`
and evaluation summary to `training/shape_mlp_report.json`.
"""

import csv
import json
import os
import struct
import sys
import numpy as np

N_FEAT = 40
N_CLASSES = 5
CLASS_NAMES = ["Free", "Ellipse", "Rect", "RoundedRect", "Polygon"]


def load_csv(path):
    xs = []
    ys = []
    strict_cls = []
    deg_flags = []
    subtypes = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ys.append(int(row["label"]))
            strict_cls.append(int(row["strict_class"]))
            deg_flags.append(int(row["deg_flags"]))
            subtypes.append(row["subtype"])
            xs.append([float(row[f"f{k}"]) for k in range(N_FEAT)])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(strict_cls, dtype=np.int64),
        np.asarray(deg_flags, dtype=np.int64),
        subtypes,
    )


def softmax(logits):
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def forward(x, params):
    (W1, b1), (W2, b2), (W3, b3) = params
    z1 = x @ W1.T + b1
    a1 = np.maximum(0.0, z1)
    z2 = a1 @ W2.T + b2
    a2 = np.maximum(0.0, z2)
    logits = a2 @ W3.T + b3
    return logits, (x, z1, a1, z2, a2)


def loss_and_grads(x, y, params, class_weights, l2):
    logits, (x, z1, a1, z2, a2) = forward(x, params)
    probs = softmax(logits)
    n = x.shape[0]
    sw = class_weights[y]
    sw_sum = float(np.sum(sw))
    ce = -np.sum(sw * np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))) / sw_sum

    (W1, b1), (W2, b2), (W3, b3) = params
    reg = 0.5 * l2 * (np.sum(W1 * W1) + np.sum(W2 * W2) + np.sum(W3 * W3))
    loss = ce + reg

    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits *= (sw / sw_sum)[:, None]

    dW3 = dlogits.T @ a2 + l2 * W3
    db3 = np.sum(dlogits, axis=0)

    da2 = dlogits @ W3
    dz2 = da2 * (z2 > 0.0)
    dW2 = dz2.T @ a1 + l2 * W2
    db2 = np.sum(dz2, axis=0)

    da1 = dz2 @ W2
    dz1 = da1 * (z1 > 0.0)
    dW1 = dz1.T @ x + l2 * W1
    db1 = np.sum(dz1, axis=0)

    grads = [(dW1, db1), (dW2, db2), (dW3, db3)]
    return float(loss), grads


def nll_with_temp(logits, y, T):
    probs = softmax(logits / T)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))


def confusion_matrix(y_true, y_pred):
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main():
    train_path = sys.argv[1] if len(sys.argv) > 1 else "training/data/shape_train.csv"
    val_path = sys.argv[2] if len(sys.argv) > 2 else "training/data/shape_val.csv"
    test_path = sys.argv[3] if len(sys.argv) > 3 else "training/data/shape_test.csv"
    out_bin = "core/trace/src/shape_ai/shape_mlp.bin"
    out_report = "training/shape_mlp_report.json"

    print(f"Loading CSVs:\n  train={train_path}\n  val={val_path}\n  test={test_path}")
    X_tr, y_tr, _, _, _ = load_csv(train_path)
    X_va, y_va, _, _, _ = load_csv(val_path)
    X_te, y_te, strict_te, deg_te, sub_te = load_csv(test_path)
    print(f"Shapes: train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}")

    mean = X_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr.std(axis=0), 1e-6).astype(np.float32)

    X_tr_n = ((X_tr - mean) / std).astype(np.float64)
    X_va_n = ((X_va - mean) / std).astype(np.float64)
    X_te_n = ((X_te - mean) / std).astype(np.float64)

    counts = np.bincount(y_tr, minlength=N_CLASSES).astype(np.float64)
    class_weights = counts.sum() / (N_CLASSES * np.maximum(counts, 1.0))
    print("Train class counts:", counts.astype(int).tolist())
    print("Class weights:", np.round(class_weights, 3).tolist())

    rng = np.random.default_rng(42)
    dims = [N_FEAT, 32, 32, N_CLASSES]
    params = []
    for din, dout in zip(dims[:-1], dims[1:]):
        scale = np.sqrt(2.0 / din)
        W = rng.normal(0.0, scale, size=(dout, din)).astype(np.float64)
        b = np.zeros(dout, dtype=np.float64)
        params.append([W, b])

    # Adam state
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    lr = 2e-3
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    l2 = 1e-4
    batch_size = 256
    max_epochs = 200
    patience = 15
    t_step = 0

    best_val_loss = float("inf")
    best_params = None
    best_epoch = 0
    bad_epochs = 0

    n_tr = len(X_tr_n)
    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            loss, grads = loss_and_grads(X_tr_n[idx], y_tr[idx], params, class_weights, l2)
            tr_loss_sum += loss
            n_batches += 1
            t_step += 1
            bc1 = 1.0 - beta1**t_step
            bc2 = 1.0 - beta2**t_step
            for li in range(3):
                for pi in range(2):
                    g = grads[li][pi]
                    m[li][pi] = beta1 * m[li][pi] + (1.0 - beta1) * g
                    v[li][pi] = beta2 * v[li][pi] + (1.0 - beta2) * (g * g)
                    mh = m[li][pi] / bc1
                    vh = v[li][pi] / bc2
                    params[li][pi] -= lr * mh / (np.sqrt(vh) + eps)

        va_logits, _ = forward(X_va_n, params)
        va_loss = nll_with_temp(va_logits, y_va, 1.0)
        va_acc = float(np.mean(np.argmax(va_logits, axis=1) == y_va))

        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_params = [[W.copy(), b.copy()] for W, b in params]
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or bad_epochs == 0 and epoch % 5 == 0:
            print(
                f"epoch {epoch:3d} | tr_loss={tr_loss_sum/n_batches:.4f} "
                f"| va_nll={va_loss:.4f} | va_acc={va_acc:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )

        if bad_epochs >= patience:
            print(f"Early stop at epoch {epoch} (best epoch {best_epoch}, va_nll={best_val_loss:.4f})")
            break

    params = best_params

    # Temperature calibration on validation set
    va_logits, _ = forward(X_va_n, params)
    grid = np.linspace(0.5, 5.0, 451)
    best_T = 1.0
    best_cal_nll = float("inf")
    for T in grid:
        nll = nll_with_temp(va_logits, y_va, float(T))
        if nll < best_cal_nll:
            best_cal_nll = nll
            best_T = float(T)
    va_probs = softmax(va_logits / best_T)
    va_pred = np.argmax(va_probs, axis=1)
    va_acc = float(np.mean(va_pred == y_va))
    va_cm = confusion_matrix(y_va, va_pred)
    print(f"\nCalibration: T={best_T:.3f}, va_nll {best_val_loss:.4f} -> {best_cal_nll:.4f}, va_acc={va_acc:.4f}")

    # Test evaluation
    te_logits, _ = forward(X_te_n, params)
    te_probs = softmax(te_logits / best_T)
    te_pred = np.argmax(te_probs, axis=1)
    te_conf = np.max(te_probs, axis=1)
    te_acc = float(np.mean(te_pred == y_te))
    te_cm = confusion_matrix(y_te, te_pred)

    print(f"\nTest accuracy: {te_acc:.4f}")
    print("Test confusion matrix (rows=true, cols=pred):")
    header = "            " + " ".join(f"{name:>11s}" for name in CLASS_NAMES)
    print(header)
    for i, name in enumerate(CLASS_NAMES):
        row = " ".join(f"{te_cm[i, j]:11d}" for j in range(N_CLASSES))
        print(f"{name:>11s} {row}")

    thresholds = [0.90, 0.92, 0.95, 0.97]
    prec_report = {}
    for thr in thresholds:
        print(f"\nPrecision & count on test at confidence >= {thr:.2f}:")
        thr_map = {}
        for c in range(1, N_CLASSES):
            mask = (te_pred == c) & (te_conf >= thr)
            n_pred = int(np.sum(mask))
            n_ok = int(np.sum(y_te[mask] == c))
            prec = (n_ok / n_pred) if n_pred > 0 else 0.0
            n_true = int(np.sum(y_te == c))
            rec = n_ok / max(n_true, 1)
            thr_map[CLASS_NAMES[c]] = {"pred": n_pred, "ok": n_ok, "precision": prec, "recall": rec}
            print(f"  {CLASS_NAMES[c]:>11s}: {n_ok:4d}/{n_pred:4d}  prec={prec*100:6.2f}%  rec={rec*100:5.2f}%")
        prec_report[f"{thr:.2f}"] = thr_map

    # Export binary model
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(b"SMLP")
        f.write(struct.pack("<II", 1, 3))
        for W, b in params:
            W32 = W.astype(np.float32)
            b32 = b.astype(np.float32)
            dout, din = W32.shape
            f.write(struct.pack("<II", din, dout))
            f.write(W32.tobytes(order="C"))
            f.write(b32.tobytes(order="C"))
        f.write(mean.astype(np.float32).tobytes(order="C"))
        f.write(std.astype(np.float32).tobytes(order="C"))
        f.write(struct.pack("<f", float(best_T)))

    size_bytes = os.path.getsize(out_bin)
    print(f"\nExported {out_bin} ({size_bytes} bytes)")

    # Print reference test vector (using float32 weights just like Rust does!)
    ref_x = X_te[0].astype(np.float32)
    ref_xn = ((ref_x - mean) / std).astype(np.float32)
    z = ref_xn
    for li, (W, b) in enumerate(params):
        z = W.astype(np.float32) @ z + b.astype(np.float32)
        if li < 2:
            z = np.maximum(0.0, z)
    ref_logits = z / np.float32(best_T)
    ref_logits = ref_logits - np.max(ref_logits)
    ref_e = np.exp(ref_logits)
    ref_probs = ref_e / np.sum(ref_e)
    print("\nREF_FEAT = [")
    for k in range(0, N_FEAT, 8):
        print("    " + ", ".join(f"{float(v):.6f}" for v in ref_x[k : k + 8]) + ",")
    print("]")
    print("REF_PROBS = [" + ", ".join(f"{float(v):.7f}" for v in ref_probs) + "]")

    report = {
        "best_epoch": best_epoch,
        "val_nll_raw": best_val_loss,
        "val_nll_cal": best_cal_nll,
        "val_accuracy": va_acc,
        "val_confusion": va_cm.tolist(),
        "temperature": best_T,
        "test_accuracy": te_acc,
        "test_confusion": te_cm.tolist(),
        "test_precision_by_threshold": prec_report,
        "model_bytes": size_bytes,
        "ref_feat": [float(v) for v in ref_x],
        "ref_probs": [float(v) for v in ref_probs],
    }
    with open(out_report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {out_report}")


if __name__ == "__main__":
    main()
