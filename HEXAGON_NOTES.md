# BEN3 generator -> Snapdragon Hexagon NPU (8 Gen 2 / 8 Gen 3)

Goal: run the open BEN3 generator (DINOv3 ViT-B/16 encoder + DPT head, 116.1M params)
on the Hexagon NPU of a Snapdragon 8 Gen 2 (SM8550) or 8 Gen 3 (SM8650) phone,
via ONNX -> Qualcomm AI Hub / QNN. Not affiliated with Prama LLC.

Scope and caveats:
- Only the open generator half is ported. The multi-hypothesis fusion network
  (the paper's headline quality) is proprietary (API/licence), so phone quality
  will be below the paper numbers.
- DINOv3's licence is Meta's own, not MIT. Check the full text before shipping
  anything.
- Yardstick: Qualcomm ships U2Net-Segmentation on AI Hub, ready for these chips.
  Edges are coarser than BEN3.

## What is here
- `export_onnx.py` - exports the generator to ONNX, fixed square input, FP16.
  The best-mask pick (argmax + index) is NOT exported: advanced indexing broke
  the exporter and has no clean Hexagon op. App code picks argmax(scores) from
  the 3 returned masks.

## Export result (2026-12-05, this repo, CPU-only sandbox)
- `ben3_generator_512.onnx`: 512x512 input, FP16, opset 17, 216 MB,
  onnx.checker passes. PyTorch forward at 512 verified visually on a photo
  (coherent mask).
- FP32 export at 512 OOMs a 2 GB sandbox; FP16 halves it and matches the
  realistic phone dtype. 1024px (paper default) is out of reach for this
  sandbox and very likely for the NPU (4096-token attention in all 12 layers);
  512px (1024 tokens) is the realistic phone target.
- Weights load requires transformers 4.56.x (5.x renamed DINOv3 submodules
  and the checkpoint no longer matches).

## Op inventory (512 FP16 export)
MatMul 88, Softmax 11, LayerNormalization 22, Erf 11 (GELU), Conv 36,
ConvTranspose 3, Resize 5, Gemm 2, Sigmoid 1, GlobalAveragePool 1,
plus shape plumbing (Unsqueeze 185, Concat 99, Slice 97, Gather 67,
Transpose 60, Reshape 49, Cast 52), Cos/Sin 1 each (RoPE), If 2, Where 2.

Hexagon portability notes (to confirm with an AI Hub compile report):
- Attention is traced to MatMul+Softmax+MatMul primitives, which QNN can
  lower; no fused SDPA op in the graph.
- Watch items: the 2 `If` nodes (control flow), `Erf` (exact GELU; QNN may
  need the tanh approximation), `Cos`/`Sin` (RoPE), `ConvTranspose`,
  and the shape-plumbing volume (may keep subgraphs on CPU).
- LayerNormalization, MatMul, Softmax, Conv, Resize are standard HTP ops on
  8 Gen 2/3.

## Next steps
1. Compile `ben3_generator_512.onnx` on Qualcomm AI Hub for SM8650 (8 Gen 3)
   and SM8550 (8 Gen 2); read the per-op support report.
2. Profile on a real device via AI Hub; compare against U2Net-Segmentation.
3. If If/Erf/Cos/Sin block the HTP: rewrite GELU as tanh-approx, precompute
   RoPE tables, re-export.
4. Small Android demo app (camera roll image -> cutout) once the QNN blob runs.
