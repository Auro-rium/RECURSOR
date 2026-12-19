# RECURSOR-20 v2 difficulty upgrade

Selected before experimental baseline or evolution. T4 SM 7.5 and CUDA 13.0 confirmed. Qualification manifest remains preserved as qualification_manifest.json. CUDA/102 is a smoke-only task outside the 20. Never expose heldout prompts to inference.

| Family | Development | Heldout |
|---|---|---|
| memory_layout | 185 hard, 207 hard, 115 medium | 172 hard, 22 medium |
| reductions | 134 hard, 189 hard, 90 medium | 136 hard, 99 medium |
| tiled_numerics | 168 hard, 120 hard, 14 medium | 126 hard, 106 medium |
| stencils | 121 hard, 231 hard, 20 medium | 124 hard, 114 medium |

The development split has 8 hard and 4 medium tasks. The held-out split has 4 hard and 4 medium tasks. Total: 12 hard, 8 medium.

Use existing ComputeEval pin and adapter. Explicit stream for 185,207,172,134,168,120,126,121,231,124,115,90,99. Default stream for 189,136,22,14,106,20,114 and 102. Support flexible loop whitespace, named loop variable and prefix/postfix increments, preserve loop variable and body. Keep original adapted test bytes stable for existing reference tasks (i loops). Compare old/new adapted_test_digest and source_digest to reuse qualification references only when exact; always re-evaluate changed or new tasks. Retain original reference/test files hidden from inference. No Ampere-only tasks.

The original reference job and Haiku smoke are already queued. New upgrade reference job must be reserved within Day 1's 7200-second budget, use same T4 accelerator, and wait for a free batch slot. New job ID day1-hard-validation; pending result at runs/hard-validation/output/result.json; private Kaggle ID auroriumnexus/recursor-day1-hard-validation. Do not submit more than once. Preserve old outputs and record provenance, use actual results for reporting. Coordinator will prepare and reserve new batch after adapter exists and restart collector.
