# Mixed-Quantization Expert Splicing

Build mixed-quantization GGUFs with higher-precision routed experts in selected layers while keeping the rest at a smaller base quant.

## Why

MoE models (DeepSeek V4, Qwen 3.5 35B, GPT-OSS, Llama 4) activate few experts per layer. Upgrading only routed experts (e.g. IQ2_XXS to Q4_K) improves quality with small size growth while shared experts, projections, and routers stay at the base quant.

## Usage

```bash
# Splice Q4_K experts into layers 37-42 of an IQ2 base model
python3 splice_mixed_experts.py \
    --base model-iq2.gguf \
    --donor model-q4.gguf \
    --layers 37-42 \
    --out model-mixed.gguf

# Preview which tensors would be replaced (no file written)
python3 splice_mixed_experts.py \
    --base model-iq2.gguf \
    --donor model-q4.gguf \
    --layers 0-2,40-42 \
    --out model-mixed.gguf \
    --dry-run
```

## How it works

1. Parse tensor metadata and offsets from both GGUFs.
2. Copy tensors matching routed experts (`blk.N.ffn_*.weight` for expert slots) in the selected layers from the donor; copy all other tensors from the base.
3. Write the merged GGUF.

## Attribution

Based on the mixed-quant splicing tool from [antirez/ds4](https://github.com/antirez/ds4).
