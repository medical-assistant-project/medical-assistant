"""The small image model (CNN) and Grad-CAM."""
import io

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from . import config

LABELS = ["normal", "pneumonia"]       # the order used by PneumoniaMNIST


class SmallCNN(nn.Module):
    """Four convolution blocks, then one linear layer."""

    def __init__(self):
        super().__init__()

        def block(i, o, pool=True):
            layers = [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
            return layers + ([nn.MaxPool2d(2)] if pool else [])

        self.features = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64),
                                      *block(64, 128, pool=False))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def open_image(data):
    """bytes -> PIL image, turned upright."""
    img = Image.open(io.BytesIO(data))
    return ImageOps.exif_transpose(img)


def check_image(img):
    """Simple sanity checks. Returns a problem as text, or None if the image looks usable."""
    small = np.asarray(img.convert("RGB").resize((64, 64)), dtype=float)
    if (small.max(axis=2) - small.min(axis=2)).mean() > 25:
        return "The picture is in colour, so it does not look like a chest X-ray."
    if small.mean(axis=2).std() < 8:
        return "The picture is almost blank, so nothing can be read from it."
    return None


def to_tensor(img):
    """Same steps as MedMNIST: centre square, resize, grayscale."""
    img = img.convert("L")
    side = min(img.size)
    img = ImageOps.fit(img, (side, side)).resize((config.IMAGE_SIZE,) * 2, Image.BICUBIC)
    x = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
    return ((x - 0.5) / 0.5)[None, None]


_loaded = {}


def load_model():
    """Load the trained weights once. Raises FileNotFoundError if not trained yet."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("CNN not trained yet - run: python train_cnn.py")
    stamp = (str(config.MODEL_PATH), config.MODEL_PATH.stat().st_mtime)
    if _loaded.get("stamp") != stamp:
        model = SmallCNN()
        model.load_state_dict(torch.load(config.MODEL_PATH, map_location="cpu", weights_only=True))
        model.eval()
        _loaded.update(stamp=stamp, model=model)
    return _loaded["model"]


def predict(img, careful=False):
    """Probability of the 'pneumonia' class.

    careful=True is the second look: average the answer over several slightly
    changed copies (shifted, brighter, darker), so one lucky pixel pattern matters less.
    """
    model, x = load_model(), to_tensor(img)
    batch = [x]
    if careful:
        for dx, dy in [(3, 0), (-3, 0), (0, 3), (0, -3)]:
            batch.append(torch.roll(x, (dy, dx), dims=(2, 3)))
        batch += [(x * 0.9).clamp(-1, 1), (x * 1.1).clamp(-1, 1),
                  (x + 0.1).clamp(-1, 1), (x - 0.1).clamp(-1, 1)]
    with torch.no_grad():
        p = torch.softmax(model(torch.cat(batch)), dim=1)[:, 1]
    return float(p.mean()), float(p.std(unbiased=False))


def grad_cam(img, label):
    """Heatmap of the areas that pushed the CNN towards `label`. Returns PNG bytes."""
    model, x = load_model(), to_tensor(img)
    maps = model.features(x)                       # last convolution maps
    score = model.head(maps.mean(dim=(2, 3)))[0, LABELS.index(label)]
    grads = torch.autograd.grad(score, maps)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)  # how important each map is
    cam = torch.relu((weights * maps).sum(dim=1))[0].detach().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam

    size = 320
    gray = img.convert("L")
    side = min(gray.size)
    base = np.asarray(ImageOps.fit(gray, (side, side)).resize((size, size)), dtype=float)
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
                      dtype=float) / 255
    # transparent -> orange -> red
    color = np.stack([np.full_like(heat, 255), 190 * (1 - heat), 40 * (1 - heat)], axis=2)
    alpha = (0.65 * heat)[..., None]
    out = (np.repeat(base[..., None], 3, axis=2) * (1 - alpha) + color * alpha).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return buf.getvalue()
