# Data Augmentation Types

## 1. Geometric Augmentations

These simulate variations in camera framing and alignment.

**Typical transforms**

- Horizontal flip
- Small rotation (±5–10°)
- Random crop
- Random scaling
- Translation (shift)

**Why they help**

Deepfake datasets often contain faces that are already aligned. Real-world inputs may not be perfectly centered. For SMARF this helps especially when:

- face detectors produce slightly different crops
- landmarks are imperfect

**Caution**

Avoid large rotations or perspective transforms. They distort facial structure and may destroy manipulation artifacts.

---

## 2. Photometric Augmentations

These simulate lighting and sensor differences.

**Typical transforms**

- Brightness jitter
- Contrast jitter
- Gamma adjustment
- Color temperature shift
- Saturation changes

**Why they help**

Deepfakes are often trained and evaluated under different lighting conditions. A detector must recognize manipulation artifacts independent of lighting. This is especially useful if SMARF uses:

- CNN classifiers
- frequency-domain features

---

## 3. Compression and Codec Augmentations

This is one of the most important augmentations for deepfake detection. Real videos are often recompressed.

**Typical transforms**

- JPEG compression (quality 10–100)
- H264 / H265 recompression
- Web streaming artifacts
- Bitrate reduction

**Why they help**

Many deepfake detectors fail after recompression. Compression changes:

- high frequency artifacts
- pixel noise patterns
- block artifacts

If SMARF uses LBP, FFT, or frequency features, compression augmentation is critical.

---

## 4. Blur and Noise Augmentation

These simulate camera quality variations.

**Typical transforms**

**Blur:**

- Gaussian blur
- Motion blur
- Defocus blur

**Noise:**

- Gaussian noise
- Poisson noise
- sensor noise

**Why they help**

Low-quality videos are common in real-world scenarios. These augmentations prevent the model from overfitting to clean datasets.

---

## 5. Resolution and Scaling Augmentations

Deepfake artifacts often appear differently depending on resolution.

**Typical transforms**

- Downscale → upscale
- Random resize
- super-resolution artifacts

**Example pipeline:**

```
image → resize to 64 → resize back to 256
```

**Why they help**

Many detectors rely on high-frequency cues. Scaling destroys these cues, so the model must learn more robust signals.

---

## 6. Occlusion Augmentations

These simulate real-world obstruction.

**Typical transforms**

- random rectangle mask
- sunglasses overlay
- partial face occlusion

**Why they help**

Faces are often partially blocked by: glasses, hands, hair, microphones. For SMARF this is useful if you want robustness in:

- surveillance
- social media videos

---

## 7. Temporal Augmentation (video-level)

Since SMARF processes video frames, temporal augmentation can improve robustness.

**Techniques**

- **Frame sampling:** random frame skipping, random frame order jitter
- **Temporal blur:** frame interpolation, dropped frames
- **Clip sampling:** random 1–3 second clips

**Why they help**

Deepfakes often produce temporal inconsistencies. Training with temporal noise prevents overfitting to perfect sequences.

---

## 8. Frequency Domain Augmentations

This is particularly interesting for SMARF, since you use multiple feature extractors.

**Possible approaches**

- FFT masking
- high-frequency dropout
- bandpass perturbation

**Example:**

```
image → FFT → randomly attenuate frequencies → inverse FFT
```

**Why it helps**

Deepfake detectors often rely on frequency artifacts. Augmenting in frequency space improves robustness.

---

## 9. GAN Artifact Simulation

You can simulate artifacts similar to those produced by deepfakes.

**Examples**

- checkerboard patterns
- blending boundaries
- face warping artifacts

These can be synthetically generated.

**Why they help**

The detector learns to recognize artifact families, not only specific models. This is useful because new deepfake models appear constantly.
