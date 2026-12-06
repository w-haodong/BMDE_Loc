"""Run a small CPU forward pass on a synthetic image."""

import torch

from bmdeloc import BMDELoc


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = BMDELoc(num_landmarks=8, input_size=(128, 96)).eval()
    image = torch.rand(1, 3, 128, 96) - 0.5

    with torch.inference_mode():
        prediction = model(image, return_states=True)

    print("Coordinates:", tuple(prediction.coordinates.shape))
    print("Final distribution:", tuple(prediction.probability.shape))
    print("States:", [tuple(state.shape) for state in prediction.state_probabilities])


if __name__ == "__main__":
    main()
