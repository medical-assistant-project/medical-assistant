"""Step 1: download PneumoniaMNIST, train the small CNN, save it, and export sample images.

Run once:   python train_cnn.py
It downloads the dataset by itself and works on a normal laptop without a GPU.
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch import nn

from assistant import config
from assistant.cnn import LABELS, SmallCNN

SEED = 42


def load_split(split):
    from medmnist import PneumoniaMNIST
    (config.DATA / "medmnist").mkdir(parents=True, exist_ok=True)
    d = PneumoniaMNIST(split=split, download=True, size=config.IMAGE_SIZE, root=str(config.DATA / "medmnist"))
    return d.imgs, d.labels.ravel().astype(int)


def tensors(images, labels):
    x = torch.from_numpy(images.astype(np.float32) / 255.0)[:, None]
    return (x - 0.5) / 0.5, torch.from_numpy(labels)


def probabilities(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(model(b), 1)[:, 1] for b in x.split(256)]).numpy()


def small_changes(x):
    """Random shift and brightness, so the model does not memorise exact pixels."""
    dx, dy = np.random.randint(-4, 5, 2)
    x = torch.roll(x, (int(dy), int(dx)), dims=(2, 3))
    return (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1)) + 0.2 * (torch.rand(len(x), 1, 1, 1) - 0.5)).clamp(-1, 1)


def main(epochs, data=load_split):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    x, y = tensors(*data("train"))
    xv, yv = tensors(*data("val"))
    counts = torch.bincount(y, minlength=2).float()
    print(f"Training images: {len(y)} (normal {int(counts[0])}, pneumonia {int(counts[1])})")

    model = SmallCNN()
    # There are more pneumonia images than normal ones, so mistakes on 'normal' weigh more.
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss_fn(model(small_changes(x[idx])), y[idx]).backward()
            optimizer.step()
        pred = probabilities(model, xv) >= 0.5
        score = f1_score(yv, pred, average="macro")
        print(f"Epoch {epoch:2d}: validation F1 = {score:.3f}")
        if score > best:                      # keep the best epoch, chosen on VALIDATION data only
            best, best_state = score, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(best_state, config.MODEL_PATH)

    # Final score on the TEST images, which were never used for any choice above.
    images, labels = data("test")
    p = probabilities(model, tensors(images, labels)[0])
    pred = (p >= 0.5).astype(int)
    result = {"test_images": len(labels), "f1_pneumonia": round(f1_score(labels, pred), 4),
              "f1_macro": round(f1_score(labels, pred, average="macro"), 4),
              "accuracy": round(float((pred == labels).mean()), 4), "auc": round(roc_auc_score(labels, p), 4),
              "confusion_matrix_rows_true_cols_predicted": confusion_matrix(labels, pred).tolist(),
              "epochs": epochs, "best_validation_f1": round(best, 4)}
    config.MODEL_METRICS.write_text(json.dumps(result, indent=2))
    print("\nTest results:", json.dumps(result, indent=2))

    # Six random test images of each class for the demo and the evaluation (not hand-picked).
    config.IMAGES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for value, name in enumerate(LABELS):
        for n, i in enumerate(rng.choice(np.where(labels == value)[0], 6, replace=False), 1):
            Image.fromarray(images[i]).save(config.IMAGES / f"{name}_{n}.png")
    print(f"\nSaved the model to {config.MODEL_PATH} and 12 sample images to {config.IMAGES}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    main(parser.parse_args().epochs)
