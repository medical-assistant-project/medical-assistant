"""Loads the synthetic test scenarios."""
import json

from . import config


def load_cases():
    return json.loads((config.DATA / "cases.json").read_text(encoding="utf-8"))


def case_image(case):
    """Image bytes for a case, or None. Raises FileNotFoundError if the samples were not exported yet."""
    if not case["image"]:
        return None
    path = config.IMAGES / f"{case['image']}.png"
    if not path.exists():
        raise FileNotFoundError("Sample images are missing - run: python train_cnn.py")
    return path.read_bytes()
