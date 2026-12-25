# CarVision 3 — CNN and EfficientNet Architecture

The theory and the concrete architecture behind the brand classifier: what a
convolution is, what pooling and activation do, what an EfficientNet-B0 block
looks like, and what transfer learning actually changed in this project.

This is an **explanation** role. There is no new code to write here.

---

## 1. Who owns this part

**Member 3.** You own the answer to "how does the brand model see a car?" You do
not train it (Member 1 did) and you do not evaluate it (Member 5 does).

## 2. What is in this repository

| File | What it is |
|---|---|
| `reference/model_construction_excerpt.py` | verbatim excerpt from `train_brand.py`: loading the pretrained model, replacing the head, freezing, unfreezing |
| `docs/ARCHITECTURE.md` | the full architecture document; section 4 is yours |

## 3. How to run / use this part

Nothing to run. To inspect the trained model without training anything, you need
the checkpoint from Member 1 and then:

```python
import torch, torch.nn as nn
from torchvision import models

ck = torch.load("best_effnet_b0.pth", map_location="cpu", weights_only=False)
print(ck["model_name"], ck["num_classes"], ck["image_size"])
print(ck["classes"])
print("best epoch:", ck["best_epoch"], "val car acc:", ck["val_car_accuracy"])

net = models.efficientnet_b0(weights=None)
net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(ck["classes"]))
net.load_state_dict(ck["model_state_dict"])
print("parameters:", sum(p.numel() for p in net.parameters()))
```

Expected output: `efficientnet_b0 18 224`, 18 Arabic brand names, best epoch 19,
validation car accuracy 0.7444, and 5,288,548 parameters.

## 4. Libraries

`torch`, `torchvision`. That is all this part needs.

## 5. Inputs and outputs

**Input:** a 224×224 RGB tensor, normalised with ImageNet statistics
(`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`).

**Output:** 18 logits, one per brand. Softmax turns them into probabilities.

## 6. Concepts you must be able to explain

- convolution: kernel, stride, padding, receptive field, why weight sharing matters
- pooling: what `MaxPool2d(2)` does to a feature map, and why `AdaptiveAvgPool2d(1)`
  is used at the end
- activation: why ReLU and not a linear function
- batch normalisation: what it normalises and why it matters in a deep network
- depthwise separable convolution: the core of EfficientNet — a depthwise conv
  per channel followed by a 1×1 pointwise conv, far cheaper than a full 3×3
- the MBConv block: expansion, depthwise conv, squeeze-and-excite, projection,
  residual connection
- compound scaling: EfficientNet scales depth, width and resolution together
  with a single coefficient, which is why B0 is the smallest variant
- transfer learning: what ImageNet pretraining gives you, what freezing does,
  and why the head has to be replaced

## 7. Questions you will probably be asked

**Q: Is this model trained from scratch?**
No. This is the one place in the project where pretrained weights are used.
`models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)` loads an
ImageNet-pretrained backbone, and its 1000-class head is replaced by
`nn.Linear(1280, 18)`.

**Q: Then what did you actually train?**
Two stages. For epochs 1–2 the whole backbone is frozen (`requires_grad = False`)
and kept in `eval()` mode so its BatchNorm statistics do not move; only the new
head trains at lr 1e-3. From epoch 3 the backbone is unfrozen and the whole
network fine-tunes with differential learning rates — 1e-4 for the features,
5e-4 for the classifier — under AdamW and a `ReduceLROnPlateau` scheduler.

**Q: Why freeze first?**
A randomly initialised head produces large, meaningless gradients. If the
backbone were trainable from step one, those gradients would damage the
pretrained features before the head has learned anything. Two warm-up epochs let
the head settle, then the whole network adapts.

**Q: Why keep the backbone in eval mode while it is frozen?**
Because of BatchNorm. In train mode the running statistics keep updating even
when gradients are off, so the frozen features would still drift.

**Q: Why EfficientNet-B0 and not a bigger one?**
The dataset is 3,902 images over 18 classes. B3 or B4 have far more parameters
and would overfit this dataset harder than B0 already does. B0 is the smallest
variant and the cheapest to fine-tune.

**Q: What does the model output before the head?**
1280 features from the final `AdaptiveAvgPool2d`. The `Linear(1280, 18)` head
turns them into 18 class scores.

**Q: How big is the model?**
5,288,548 parameters. The trained checkpoint is about 16 MB.

**Q: What is the input normalisation and why those numbers?**
`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]` — the ImageNet statistics.
Because the backbone was pretrained on ImageNet, it expects inputs on that scale.
Feeding it raw 0–1 pixels would degrade the pretrained features.

**Q: Is the model overfitting?**
Yes, on image-level accuracy: 99.3% on training against 62% on validation. The
reported figure is car-level accuracy (74.4% validation, 80.9% test) because
averaging many photos of the same car is the fairer measure. Member 5 owns the
analysis of that gap; you own why the architecture allows it.

## 8. What is not in this repository

- **The checkpoint** (`best_effnet_b0.pth`, ~16 MB). Ask Member 1, or download it
  from the release asset he publishes.
- **The dataset.** Member 1.
- **The training script in full.** Only the architecture excerpt is here; the
  whole 729-line trainer is Member 1's.

## 9. How to publish this repository

See `PUSH.md`.
