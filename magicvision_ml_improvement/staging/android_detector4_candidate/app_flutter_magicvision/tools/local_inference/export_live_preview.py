"""Export the fast, visual-only ADE20K preview used alongside the thesis models."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.nn import functional as F
from ultralytics import YOLO


class Preview(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        priorities = {12, 138, 53, 59, 14, 58}
        self.register_buffer("others", torch.tensor([i for i in range(150) if i not in priorities]))

    def forward(self, rgb):
        prediction = self.model(rgb)
        logits = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
        probs = logits.softmax(1)
        planes = torch.stack([
            probs.index_select(1, self.others).amax(1), probs[:, 12], probs[:, 138],
            torch.maximum(probs[:, 53], probs[:, 59]),
            torch.maximum(probs[:, 14], probs[:, 58]),
        ], dim=1)
        scores = F.interpolate(planes, size=(160, 160), mode="bilinear", align_corners=False)
        confidence, labels = scores.max(1)
        return torch.stack([labels.to(torch.uint8), (confidence * 255).round().to(torch.uint8)], dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    yolo = YOLO(str(args.weights), task="semantic")
    assert [yolo.names[i] for i in [12, 138, 53, 59, 14, 58]] == [
        "person", "ashcan", "stairs", "stairway", "door", "screen door"]
    model = Preview(yolo.model.cpu().float().eval().fuse(verbose=False)).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rgb = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        expected = model(rgb).numpy()
        torch.onnx.export(model, rgb, str(args.output), opset_version=17, dynamo=False,
                          input_names=["rgb"], output_names=["mask_confidence"])
    graph = onnx.load(str(args.output))
    onnx.helper.set_model_props(graph, {"checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                                       "classes": "background,person,trash_can,stairs,door"})
    onnx.checker.check_model(graph)
    onnx.save(graph, str(args.output))
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"rgb": rgb.numpy()})[0]
    assert actual.shape == (1, 2, 160, 160) and actual.dtype == np.uint8
    assert (actual[:, 0] == expected[:, 0]).mean() > .999
    print("Export verified:", args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

