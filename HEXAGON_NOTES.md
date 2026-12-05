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

## AI Hub compile + on-device profile (2026-12-05)
Compiled on Qualcomm AI Hub and profiled on hosted real devices (QNN DLC,
HTP backend). LiteRT is not an option: "Lite RT does not support float16
inputs". QNN DLC compiled cleanly on both targets, and in the profiled run
every one of the 653 graph nodes executed on the NPU - zero CPU fallback,
so the If/Erf/Cos/Sin worries above did not bite (fp16 throughout).

| Device | Chip | Hexagon | Inference (512x512) | Warm load | Peak mem |
| --- | --- | --- | --- | --- | --- |
| Samsung Galaxy S24 (Android 14) | SM8650, 8 Gen 3 | HTP V75 | ~98 ms (~10 img/s) | 335 ms | ~0.9 GB |
| Samsung Galaxy S23 (Android 13) | SM8550, 8 Gen 2 | HTP V73 | ~130 ms (~7.7 img/s) | 530 ms | ~0.5 GB |

Jobs: 8gen3 compile jp8n2nlop / profile j5qn0njo5, 8gen2 compile jgk1v1jnp /
profile jgld4dnm5 (workbench.aihub.qualcomm.com, account "Ash Lab" on the
agent's email).

## Next steps
1. Small Android demo app (camera roll image -> cutout) wrapping the QNN DLC
   via the QNN SDK or ONNX Runtime QNN EP.
2. If quality at 512px disappoints, try 768px export (needs a bigger machine
   than a 2 GB sandbox for the trace).
3. Compare against Qualcomm's U2Net-Segmentation on the same device.
