# data-augmentation

Image data augmentation: photometric (brightness, gamma, saturation, color temperature) and compression/codec (JPEG, H.26x, bitrate reduction, web streaming artifacts). Strength is configurable from 1 to 10.

## Install

From the project root:

```bash
pip install -e .
```

Optional: `pip install -e ".[dev]"` for pytest.

## Use

```python
from data_augmentation import AugmentationFactory, AugmentationType

factory = AugmentationFactory(
    [AugmentationType.PHOTOMETRIC, AugmentationType.COMPRESSION_AND_CODEC],
    min_strength=3,
    max_strength=7,
    seed=42,
)
# Generate N augmented images from one base image
stack = factory.augment_image(base_image, number_of_images=5)
# Or use the list of generators (one per augmentation type)
for aug in factory.generators:
    out = aug(image, strength=6)
```

## Tests

```bash
pytest tests/ -v
```

If the package is not installed, run from the project root so `src` is on `PYTHONPATH` (the test file adds it when needed).
