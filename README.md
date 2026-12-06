# BMDE-Loc

Inference implementation for **BMDE-Loc: Bounded Multiplicative Distribution Evolution for Anatomical Landmark Detection**.

HRNet-W18-Small-v2 produces features at strides 4, 8, 16, and 32. The decoder initializes one probability distribution per landmark on the stride-four grid. Each transition uses the current distribution to aggregate fine features and coarse visual context, then predicts a bounded log-score increment with a shared landmark–image interaction layer. The decoder normalizes the accumulated scores at each step and takes a spatial expectation once at the final state.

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
