"""Evaluate BMDE-Loc against landmarks in an annotated image manifest."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import BMDELoc


def prepare_image(path: Path, size: tuple[int, int], viewport_scale: float):
    """Return a normalized BGR input tensor and the input-to-source affine."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    source_h, source_w = image.shape[:2]
    height, width = size

    # Center the fitted viewport. Use the same three-point affine as the model.
    viewport_w = np.float32(max(source_w, source_h * width / height)) * np.float32(viewport_scale)
    cx, cy = source_w / 2, source_h / 2
    source = np.float32([
        [cx, cy], [cx, cy - viewport_w / 2], [cx - viewport_w / 2, cy - viewport_w / 2],
    ])
    target = np.float32([
        [width / 2, height / 2], [width / 2, height / 2 - width / 2],
        [0, height / 2 - width / 2],
    ])
    forward = cv2.getAffineTransform(source, target)
    inverse = cv2.getAffineTransform(target, source).astype(np.float32)
    warped = cv2.warpAffine(image, forward, (width, height), flags=cv2.INTER_LINEAR)
    values = torch.from_numpy(warped).permute(2, 0, 1).float()
    if values.max().item() > 1:
        values.div_(255)
    return values.sub_(0.5), torch.from_numpy(inverse)


def read_annotation(record: dict, count: int):
    points = torch.as_tensor(record["points"], dtype=torch.float32)
    visible = torch.as_tensor(record.get("visible", [1] * count), dtype=torch.bool)
    if points.shape != (count, 2) or visible.shape != (count,):
        raise ValueError(f"Expected {count} ordered (x, y) annotations and visibility flags")
    if not torch.isfinite(points[visible]).all():
        raise ValueError("Visible landmarks require finite coordinates")
    return points, visible


def to_source_coordinates(points: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
    points = points.detach().cpu().float()
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    return homogeneous @ inverse.T


def summarize(errors: list[torch.Tensor]) -> dict:
    values = torch.cat(errors).double()
    if values.numel() == 0:
        raise ValueError("The manifest contains no visible landmarks")
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite landmark error")
    return {
        "visible_landmarks": values.numel(),
        "mre_px": values.mean().item(),
        "sd_px": values.std(unbiased=False).item(),
        "median_px": values.quantile(0.5).item(),
        "p95_px": values.quantile(0.95).item(),
        "sdr10_percent": ((values <= 10).double().mean() * 100).item(),
    }


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict:
    if not math.isfinite(args.viewport_scale) or args.viewport_scale <= 0:
        raise ValueError("--viewport-scale must be finite and positive")
    size = (args.height, args.width)
    device = torch.device(args.device)
    model = BMDELoc(args.landmarks, size, state_steps=args.steps, update_bound=args.bound)
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()

    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty JSON array of annotated images")

    final_errors, exported = [], []
    state_errors: list[list[torch.Tensor]] = [[] for _ in range(args.steps + 1)]
    for record in records:
        image_path = args.manifest.parent / record["image"]
        image, inverse = prepare_image(image_path, size, args.viewport_scale)
        points, visible = read_annotation(record, args.landmarks)
        result = model(image.unsqueeze(0).to(device), return_states=args.per_state)
        predicted = to_source_coordinates(result.coordinates[0], inverse)
        final_errors.append(torch.linalg.vector_norm((predicted - points)[visible], dim=-1))

        if result.state_probabilities is not None:
            grid = model.predictor.coordinate_grid.float()
            for errors, probability in zip(state_errors, result.state_probabilities):
                pixel_coordinates = probability[0].flatten(1) @ grid
                source_coordinates = to_source_coordinates(pixel_coordinates, inverse)
                errors.append(torch.linalg.vector_norm((source_coordinates - points)[visible], dim=-1))

        if args.predictions is not None:
            exported.append({"image": record["image"], "points": predicted.tolist()})

    report = {"images": len(records), "final": summarize(final_errors)}
    if args.per_state:
        report["states"] = {f"S{index}": summarize(errors) for index, errors in enumerate(state_errors)}
    if args.predictions is not None:
        args.predictions.write_text(json.dumps(exported, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON test manifest")
    parser.add_argument("--weights", type=Path, required=True, help="Matching model state_dict")
    parser.add_argument("--landmarks", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--bound", type=float, default=2.0)
    parser.add_argument("--viewport-scale", type=float, default=1.25)
    parser.add_argument("--device", default="cpu", help="For example, cpu or cuda:0")
    parser.add_argument("--per-state", action="store_true", help="Report S0 through ST")
    parser.add_argument("--predictions", type=Path, help="Optional JSON with source-pixel coordinates")
    args = parser.parse_args()
    print(json.dumps(evaluate(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
