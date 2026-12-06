# BMDE-Loc

Inference implementation for **BMDE-Loc: Bounded Multiplicative Distribution Evolution for Anatomical Landmark Detection**.

HRNet-W18-Small-v2 produces features at strides 4, 8, 16, and 32. The decoder initializes one probability distribution per landmark on the stride-four grid. Each transition uses the current distribution to aggregate fine features and coarse visual context, then predicts a bounded log-score increment with a shared landmark–image interaction layer. The decoder normalizes the accumulated scores at each step and takes a spatial expectation once at the final state.

## Framework

![BMDE-Loc framework (Figure 2)](figures/framework.png)

## Install and run

```sh
python -m pip install .
python examples/forward.py
```

The example uses a synthetic image and randomly initialized parameters to demonstrate the forward pass. The encoder is provided by [timm](https://github.com/huggingface/pytorch-image-models).

## Inference interface

```python
import torch
from bmdeloc import BMDELoc

model = BMDELoc(num_landmarks=68, input_size=(1024, 512)).eval()
# To use trained parameters, load a matching model state_dict:
# model.load_state_dict(torch.load("model_state_dict.pt", map_location="cpu",
#                                  weights_only=True), strict=True)

images = torch.zeros(1, 3, 1024, 512)  # Preprocessed example input
with torch.inference_mode():
    prediction = model(images, return_states=True)

print(prediction.coordinates.shape)  # (1, 68, 2)
print(prediction.probability.shape)  # (1, 68, 256, 128)
```

- Inputs are preprocessed floating-point tensors of shape `(B, 3, H, W)`. The reference input uses pixel intensities scaled to `[0, 1]` and centered by subtracting `0.5`. Use the channel order and spatial transform corresponding to your weights. Height and width must be multiples of 32.
- The default decoder shares one transition over four steps and uses the log-score bound `b = 2`. Use the landmark count and input size that match the state dictionary.
- Coordinates are in **input-image pixels** in `(x, y)` order. Apply the inverse of your preprocessing transform to obtain coordinates in the source image.
- Each final landmark map sums to one across its spatial grid. To inspect intermediate probability maps, use `return_states=True` and read `prediction.state_probabilities` in order from initialization to the final state.

## Test on annotated images

Install the evaluation extra and supply your own compatible model state dictionary and test manifest.

```sh
python -m pip install ".[evaluation]"
python -m bmdeloc.evaluate --weights model_state_dict.pt --manifest test.json --landmarks 68 --height 1024 --width 512 --device cpu --per-state --predictions predictions.json
```

The manifest is a JSON array. Each record has an image path and an ordered list of landmark coordinates in original-image pixels. Paths are relative to the manifest unless absolute. The example below illustrates the schema with two landmarks. For the AASCE command above, each record must contain 68 landmarks.

```json
[
  {"image": "images/example.png", "points": [[125.0, 240.5], [149.2, 237.0]], "visible": [1, 1]}
]
```

The optional `visible` flags exclude unannotated points from scoring and default to all visible. The evaluator uses centered, aspect-preserving affine preprocessing with a viewport scale of 1.25 by default. Set `--viewport-scale`, the input size, and the number and order of landmarks to match the weights and the evaluation protocol. Predictions are mapped back to original-image pixels before computing MRE, population SD, median, P95, and SDR at 10 pixels. `--per-state` also reports these metrics at each spatial state. `--predictions` writes original-image coordinates as JSON for downstream evaluation.

## Dataset sources

| Dataset | Data access | Reference |
| --- | --- | --- |
| MTDDH | [Science Data Bank dataset](https://doi.org/10.57760/sciencedb.24372) | [Qi et al., Scientific Data (2025)](https://doi.org/10.1038/s41597-025-05146-x) |
| Aariz | [Figshare dataset](https://doi.org/10.6084/m9.figshare.27986417.v1) | [Khalid et al., Scientific Data (2025)](https://doi.org/10.1038/s41597-025-05542-3) |
| Digital Hand Atlas | [USC Digital Hand Atlas radiographs](https://ipilab.usc.edu/research/baaweb/) and [37-point annotations from Payer et al.](https://github.com/christianpayer/MedicalDataAugmentationTool-HeatmapRegression/blob/master/hand_xray/hand_xray_dataset/setup/all.csv) | [Gertych et al. (2007)](https://doi.org/10.1016/j.compmedimag.2007.02.012), [Payer et al. (2019)](https://doi.org/10.1016/j.media.2019.03.007) |
| BUU-LSPINE | [Burapha University dataset and access request](https://services.informatics.buu.ac.th/spine/) | [Klinwichit et al., Applied Sciences (2023)](https://doi.org/10.3390/app13158646) |
| AASCE | [MICCAI 2019 challenge dataset](https://aasce19.github.io/#challenge-dataset) | [Official challenge page](https://aasce19.grand-challenge.org/) |

Obtain the images and annotations from the dataset providers and use the evaluation split corresponding to the results you are reproducing. The evaluator uses the split and point order supplied in your manifest.

## Qualitative results

**Figure 4.** Pelvic, cephalometric, and hand landmark localization on MTDDH, Aariz, and Digital Hand Atlas.

![Figure 4: Pelvic, cephalometric, and hand landmark localization](figures/figure4.png)

**Figure 5.** Lumbar and whole-spine landmark localization on BUU-LSPINE and AASCE.

![Figure 5: Lumbar and whole-spine landmark localization](figures/figure5.png)
