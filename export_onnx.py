# Export the BEN3 open generator (DINOv3 ViT-B/16 + DPT head) to ONNX, fixed
# input size, for a Snapdragon Hexagon (QNN / AI Hub) port attempt.
# Usage: python3 export_onnx.py [size]   (default 512; input is size x size)
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import torch
import torch.nn as nn

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 512
assert SIZE % 16 == 0, "patch size is 16"

from ben3 import BEN3  # noqa: E402


class ExportWrapper(nn.Module):
    """Image batch [1,3,H,W] in 0..1 -> (masks [1,3,H,W] sigmoid, scores [1,3]).

    The best-mask pick (argmax over scores, then select) stays in app code:
    the advanced-indexing export blows up memory and has no clean Hexagon op.
    """

    def __init__(self, core, mean, std):
        super().__init__()
        self.core = core
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        b = (x - self.mean) / self.std
        pred_masks, aux_out = self.core(b)
        return torch.sigmoid(pred_masks), aux_out


def main():
    torch.manual_seed(0)
    ben = BEN3.from_pretrained("PramaLLC/BEN3", device="cpu", compile_model=False)
    wrapper = ExportWrapper(ben.model, ben._imagenet_mean, ben._imagenet_std).eval()
    if os.environ.get("FP16") == "1":
        wrapper = wrapper.half()

    for p in wrapper.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in wrapper.parameters())
    print(f"params: {n_params/1e6:.1f}M", flush=True)

    dummy = torch.rand(1, 3, SIZE, SIZE)
    if os.environ.get("FP16") == "1":
        dummy = dummy.half()
    out_name = f"ben3_generator_{SIZE}.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            dummy,
            out_name,
            input_names=["image"],
            output_names=["masks", "scores"],
            opset_version=17,
            dynamo=False,
        )
    print(f"wrote {out_name}", flush=True)

    import onnx
    from collections import Counter

    m = onnx.load(out_name)
    onnx.checker.check_model(m)
    ops = Counter(n.op_type for n in m.graph.node)
    print("opset:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
    print("ops:", dict(sorted(ops.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
