# What bounds generation speed?

For the 512-wide transformer there are 12 blocks with four dense projections
each, plus the temporal read-in and tied word readout. These matrices contain
35,659,776 weights. A cached step reads up to 49,152 bytes of FP32 keys and
values per past token. At position 256 that is 12,582,912 bytes. The CUDA
baseline uses FP32 weights at inference, i.e. an additional 142,639,104 bytes
for the matrices. These totals omit copies, caches, temporary tensors, kernel
launches and nonlinearities. For a conventional streaming implementation,
divide measured byte throughput by this traffic. For a BF16 compute reference,
divide half the measured square GEMM throughput by twice the matrix count
plus `4 × 12 × 512 × average_position` operations. Neither estimate predicts
the video implementation.

For NVENC the expensive resource is a 16 × 16 motion-estimation block. Each
block computes one 256-way signed-weight by binary-vector dot product. One
activation byte costs eight blocks and one balanced base-9 weight needs two
digits. The temporal read-in pads 16 channels to 256. The 48 block matrices,
read-in and vocabulary therefore need 546 pairs of 256 × 256 weight tiles,
or **2,236,416 motion blocks per token** before further padding. The temporal
branch has its own 64-block minimum and one AV1 frame. Grouping six tiles
uses 576 pairs (2,359,296 blocks); grouping four uses 548. The vocabulary
readout only runs for the last prompt token during generation.

The practical reference for this mapping is a pair of simultaneously running,
full-size 4096 × 4096 frames, changing both operands and checking outputs.
Divide their combined measured block rate by the required number of blocks.
This estimate leaves out dependencies, small frames and attention. It is
specific to this encoding and this board. Fewer bitplanes change the problem;
there is no reason to expect an ordinary weight-bandwidth speedup from adding a
draft model when verification itself consumes video work for every token.

Run `tools/roof.py` in the staged container on an otherwise idle GPU for the
copy, GEMM, AV1 and two-queue measurements. The reported bandwidth counts one
read and one write. The cap is checked against NVML device memory use.

## Measurements, 2026-12-24

Nine warm trials, one GPU client, driver 620.85.02. The [raw
record](../results/roof.jsonl) includes clocks and individual rates.

| Measurement | Median |
|---|---:|
| 256 MiB device copy | 436.74 GB/s |
| BF16 square GEMM, 4,096 | 78.27 TFLOP/s |
| BF16 square GEMM, 8,192 | 79.82 TFLOP/s |
| AV1 256 × 256, three pixels per output | 21,845 frames/s |
| Two full NVENC frames, changed operands | 29,943,128 blocks/s |

The resulting 35.8M references are 13.39 tokens/s with minimal padding, or
12.69 with groups of six. The FP32 streaming estimate is 2,814 tokens/s at
position 256; the BF16 prefill compute estimate is 536k tokens/s. These
conventional estimates ignore any video work and implementation overhead.
For the larger model, 12 blocks × (27 + 9 + 48 + 24) tiles plus three input
and 96 output tiles gives 1,395 tile pairs. With eight bitplanes and a
four-row, 64-channel stem, the dual-encoder reference is 5.24 tokens/s.

## Planning larger models

At width 768 each block has 7,079,424 parameters including the two layer
norms. A 64-channel video bank adds 16,384 signed coefficients on the encoder
and 49,152 read-in weights. Word embeddings double as the output matrix. A
standard fused FP32 AdamW update needs about 16 bytes per floating weight
for the master, gradient and two moments. Saved activations, CUDA libraries,
attention workspaces, the corpus shard and video buffers add to this.

| Blocks | Banks | Parameters | Dense projections | 256² tile pairs | Video reference, tokens/s | Approx. optimizer + weights + gradients, MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 1 | 91,310,848 | 50 | 1,395 | 5.24 | 1,393 |
| 24 | 1 | 176,263,936 | 98 | 2,691 | 2.72 | 2,690 |
| 24 | 2 | 176,329,472 | 99 | 2,694 | 2.71 | 2,691 |
| 36 | 3 | 261,348,096 | 148 | 3,993 | 1.83 | 3,988 |

These are estimates before grouping penalties. They assume 8-bit activation
planes, two digits per weight, and independent projections for the read-ins.
One bank costs 128 binary dot products per training token for the forward and
reverse products together; a batch of 16,384 therefore needs 2,097,152
encoder blocks, about 70 ms at the measured full-frame rate. Three banks need
about 210 ms with the same assumptions. Training also includes HEVC gates,
AV1 mixing and updates, and the much larger CUDA transformer. With synchronous
overlap, the slower path sets a lower bound on step time. A larger transformer
may hide more of the video latency, although memory pressure also increases.
