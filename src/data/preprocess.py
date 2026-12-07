"""Single source of truth for image preprocessing.

Used identically in training, evaluation, and demo (NFR-02).

Why crop 8% off each edge:
- TBX11K has 'L' / 'PA' text markers in the top corners of ~20-25% of TB images
  and essentially 0% of health/sick images (verified by reports/figures/corner_montage.png).
  Training on raw images would let the model learn 'marker -> TB' instead of lung features.
- Also removes date stamps / patient IDs from Montgomery/Shenzhen top edges.
- Normalises framing across datasets -> improves cross-dataset generalisation.
- 8% is small enough to preserve lung apices (the crop sits in the collimator border).
"""
from PIL import Image

CROP_FRAC = 0.08


def preprocess_image(img: Image.Image, size: int = 224) -> Image.Image:
    """Crop 8% off each edge, convert to grayscale, resize to (size, size)."""
    img = img.convert("L")
    w, h = img.size
    dx, dy = int(w * CROP_FRAC), int(h * CROP_FRAC)
    img = img.crop((dx, dy, w - dx, h - dy))
    return img.resize((size, size), Image.BILINEAR)