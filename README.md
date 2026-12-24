# Codec Lab

**[Try the browser demo](https://xxsteven69xx.github.io/codec-lab/)** ·
[Download code and all weights](https://github.com/xxsteven69xx/codec-lab/releases/download/v1.0.0/codec-lab.zip) ·
[Results](#digit-results) · [Language models](#language-models) · [MITNC-1.0](LICENSE)

Can a GPU’s video encoder learn to read handwriting? On a GeForce RTX 4070 Ti,
the H.264 motion estimator computed dot products and gradients. The video
decoder used HEVC for hidden activations and AV1 for filtering, momentum
and weight updates. The resulting network got **9,795 of 10,000 MNIST digits
right**, and **9,759** with added noise.

CUDA still handles packing, loss and other operations. It also wins on speed:
the three-codec network took [3.57 ms per 64 digits](results/bench-learning.jsonl)
versus 0.067 ms for the equivalent CUDA graph. The experiment started with
[@divagr1925’s H.264 MNIST demo](https://x.com/divagr1925/status/2135738825737646547).

[![A noisy four is misread as a nine. AV1 filtering restores the correct prediction in the hardware demo.](web/images/digits.png)](https://xxsteven69xx.github.io/codec-lab/)

**Try it:** draw a digit, change the noise, or select **AV1 + HEVC** and
inspect a hidden unit. The browser uses the trained weights and NumPy on
your device. It calculates the expected motion costs; the [hardware path](src/resident.cpp)
reads them from NVENC. The Train tab shows a recorded RTX run, and the
[Results tab](https://xxsteven69xx.github.io/codec-lab/#results) links to the underlying measurements.

## Start or verify

**Local CPU demo.** Use Python 3.11+, NumPy and GNU Make. A Git checkout
contains all the digit weights and the small character model. You can also
unpack [the full release](https://github.com/xxsteven69xx/codec-lab/releases/tag/v1.0.0)
and start in the extracted `codec-lab/` folder.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy
make offline
```

Open `http://127.0.0.1:7866/`. Stop the server with Ctrl+C. To rebuild
the public site, run `make pages` and serve `docs/` with an HTTP server.
The site loads Python and NumPy from jsDelivr using Pyodide. Drawings
and prompts stay in the browser.

**Tests and full weights.** The 35.8M and 91.3M checkpoints are included in
the release asset `codec-lab.zip`. From a Git clone or GitHub’s automatic
source archive, run `make weights` to install those two files. It checks
both against [the model catalog](models/stories.json). Install FFmpeg with
libdav1d for the AV1 checks. Tests requiring missing data or FFmpeg report
a skip.

```sh
make weights              # fetch the release if necessary (~250 MiB)
make test                 # local regression tests
make test-mnist           # download and verify official MNIST, then test
sha256sum -c SHA256SUMS   # check the release files, including both large models
```

**Video hardware.** The test machine, called Tower in the code, had a
12 GB GeForce RTX 4070 Ti running Linux with NVIDIA driver 620.85.02.
The controller needs Git, a C++20 compiler, OpenSSH and SCP. Full replay
also needs FFmpeg with libx265. Use your own trusted Linux GPU host.
Read [`tools/tower.py`](tools/tower.py) before staging: it requires
administrative SSH access to create an isolated working directory and
drop privileges. Set the two variables below to your own SSH alias and
an existing local CUDA development image on that host.

```sh
export LAB_HOST=my-gpu-host
export LAB_IMAGE=my-cuda-development-image:local
make demo                 # build, stage and serve locally; Ctrl+C to stop
make gpu-test             # stage and check the hardware, weights and demo
make replay               # also redo measurements, controls, direct HEVC
```

`make replay` writes fresh records to `build/replay/`. Run it with the GPU
free of competing work for timing. Use `make browser` with `playwright-core`
and an existing Chrome CDP endpoint (`CDP_ENDPOINT`, default
`http://127.0.0.1:9227`) to exercise the live page. It attaches to the
running browser. `python tools/demo.py --staged --port 7866` reuses an
already staged tree. A fresh checkout or a Tower reboot requires `make demo`.

**GPU host requirements.** Staging uses `setpriv`, `uv`, host Python 3.11
and Docker with the NVIDIA runtime. The image is supplied by the operator.
The tested image provided `nvcc`, PyTorch 2.12.1+cu126, NumPy 2.4.4,
SentencePiece 0.2.1 and GNU `timeout`.
The CUDA driver reported API 13.5; NVENC reported 13.1. The Makefile pins
the headers and source dependencies. Initial builds need network access on
the controller. No driver, clock, power, boot or service settings are changed.

[`tools/tower.py`](tools/tower.py) creates a private Tower directory under
`/tmp`, recorded locally in `build/tower-path`. The worker runs as UID 65534
in an ephemeral, network-disabled container with read-only code and a
separate writable `work/` mount. Host-only tests also drop privileges. The
demo serializes GPU requests over SSH and releases the worker after 180 idle
seconds. Tower has two NVENC engines and one NVDEC engine. Multiple encoder
sessions share those engines. Concurrent dense demos and benchmarks can
exhaust the session limit. Stop only your own workload and retry.

In the hardware demo, [Train](web/images/train.png) starts from random
weights and follows a single weight through its update. The 512-example
lesson leaves the saved checkpoints unchanged. [Text](web/images/memory.png)
offers both large models. Hybrid runs video features and a CUDA transformer.
All projections sends all 50 dense projections through NVENC. Memory resets
on each request.

## Digit results

Training used the first 55,000 MNIST training examples and reserved the
last 5,000 for validation. All rows below use the official 10,000-image
test split. The noisy test uses a fixed seed, Gaussian noise (σ = 54 on
0–255 pixels) and random black/white replacement at a rate of 7%.

| Classifier and input | Clean | Noisy | Evidence |
|---|---:|---:|---|
| Original, no filter | **98.66%** | 81.72% | [test](results/mnist-test.jsonl) |
| Original, AV1 blur | 97.17% | 96.73% | [test](results/mnist-test.jsonl) |
| Noise-tuned, learned AV1 | 98.22% | **97.82%** | [test](results/learned-test.jsonl) |
| Video-trained, learned AV1 | 97.74% | 97.21% | [test](results/video-test.jsonl) |
| Video-trained, learned AV1 and HEVC | **97.95%** | **97.59%** | [test](results/tricodec-test.jsonl) |

The last two networks started from random weights. The three-codec run
selected epoch 35 of 36. Its [training log](results/tricodec-train.jsonl)
records 5,508,669,440 NVENC products across forward, reverse and gradient
work and 1,534,390,272 AV1 master-weight updates. CUDA handles layout,
packing, augmentation, loss, rounding, masks, clipping and checks. The
original model used software for its backward pass. The six filter taps
and a threshold were fit against the noise-tuned network, then reused.

**Reproduce training.** After `make stage`, run these on the controller.
They write new files in the Tower scratch area. Use a distinct output name
to preserve any existing experiment.

```sh
python tools/tower.py cuda python3 train_video_digits.py --epochs 20 --lr 1.2 --out work/replay-video.npz
python tools/tower.py cuda python3 train_video_digits.py --hevc --augment --epochs 36 --lr 1.6 --out work/replay-tricodec.npz
python tools/tower.py cuda python3 learned.py --fit --epochs 8 --out work/replay-filter.json
python tools/tower.py cuda python3 gpu_digits.py --test --model tricodec.npz --threshold 107 --filters learned none
```

The last line verifies the shipped checkpoint. `tools/lesson.py` and
`tests/gpu_checks.py` replay short updates, including the internal optimizer
state, against matched software calculations. Training trajectories can
vary across software versions.

### What the video engines compute

1. **H.264 NVENC:** a shared spatial texture keeps the motion search aligned.
   A 16 × 16 block encodes a 256-element binary by signed-integer product.
   With weights in −4…4, recover `dot = (1024 − mbCost/8 + sum(w))/2`.
   Three blocks cover the 768 retained pixels. Multiple bit planes handle
   nonbinary inputs. The transform-cost mapping is empirical and sensitive
   to alignment, weight range and driver. [Random tests](results/toy.jsonl)
   passed 196,608 products for ranges 1 through 6. At range 7, 3,760 errors
   occurred and all were flagged. The code checks the motion records.
2. **HEVC NVDEC:** a weighted prediction slice implements the four-bit
   activation `clip(floor((3z+16)/32), 0, 15)`. The separate fixed-shape
   [direct queue test](tools/hevc_direct.py) used tinygrad’s NVK interface,
   NVC9B0 and `ENCDEC:0`. [Four decoded NV12 frames](results/hevc-direct.jsonl)
   agreed with FFmpeg on all 393,216 bytes. Five [arithmetic programs](results/hevc-arithmetic.jsonl)
   passed. The interactive path uses the video decode API and resident
   buffers.
3. **AV1 NVDEC:** a [tile writer](tools/av1_tile.py) programs four Wiener
   restoration units in a fixed 256² inter picture. [Dynamic changes](results/tile-check.jsonl)
   matched all 4,194,304 8/10-bit pixels. Horizontal filters implement
   `[1,2,1]/4` and `[1,14,1]/16` with AV1 rounding. Packing signed values
   around 128 permits temporal mixing, momentum and weight updates.
   [GPU controls](results/gpu-checks.jsonl) cover 33,554,432 input triples
   across two operators. AV1 uses the supported decoder interface with
   controlled tile bytes; direct queue submission was demonstrated for HEVC.

For the bitstream experiments, `make tile-test` checks changing taps,
`make templates` regenerates the fixtures in `build/generated/` using
the pinned libaom encoder patch, and `make trace` traces the synthetic
tile symbols. The last two require CMake and Ninja. Only use the controlled,
fixed-size fixtures with the low-level test programs.

### Timing on this board

[Synchronized warm medians](results/benchmark.jsonl), nine trials.
The unfiltered original classifier used batches of 64, resident input and
weights; the frame operation used one 256² frame. Transfer-inclusive
measurements are separate in the same file.

| Operation | NumPy | CUDA | CUDA graph | Video path |
|---|---:|---:|---:|---:|
| 64 digits | 0.123 ms | 0.129 ms FP32 | **0.024 ms** INT8 | 3.462 ms NVENC + CUDA |
| Blur one frame | 415.6 µs | 72.2 µs convolution | **13.6 µs** | 43.5 µs NVDEC |

The [three-codec replay](results/bench-learning.jsonl) included filtering
and the hidden activation: 3.571 ms per 64 digits with two encoder queues,
0.931 ms for NumPy, 0.569 ms for CUDA INT8 and 0.067 ms for a CUDA graph.
The matched training step took 45.98 ms with video and 1.87 ms on CUDA for
256 examples. Both ended at the same weights and optimizer state after
148 updates. In a [separate concurrency test](results/overlap.jsonl),
independent jobs on two encoders, the decoder and CUDA took 6.93 ms
together versus 15.48 ms serially (2.23×). This measures overlap of
independent tasks; a single network has dependencies between layers.

The decoder can offload filtering. Whole-model speed depends on motion
blocks, packing, synchronization and dependencies. On the [91.3M training
benchmark](results/bench-folio.jsonl), one encoder achieved 41.6k tokens/s,
two achieved 49.8k and overlapping the work with CUDA achieved 57.3k.
The CUDA reference achieved 67.5k at the same batch size. The [controlled
35.8M projection experiments](experiments/PLAN.md) improved warm decoding
from 4.91 to 9.19 tokens/s. These measurements exclude the web server and SSH.

## Language models

The 549K model predicts characters; its 21 dense projections run on NVENC.
The two larger checkpoints share an 8,192-piece vocabulary and use a learned
temporal branch. Training used NVENC for its products and gradients and
NVDEC for history, momentum and updates. The transformer body used CUDA
and AdamW. Folio adds rotary attention, SwiGLU and an HEVC nonlinearity.
The optional 2,048-entry retrieval memory learns to mix the transformer
distribution with tokens that followed similar earlier states. Its fit ran
on CUDA and the video projections were verified in hardware.

| Checkpoint | Training tokens | Context | Validation, off → on | Test, off → on | Test top-1, off → on |
|---|---:|---:|---:|---:|---:|
| [Novel · 35.8M](results/novel-heldout.jsonl) | 389,120,000 | 256 | 26.26 → 23.40 | **25.10 → 22.07** | 36.12% → 37.69% |
| [Folio · 91.3M](results/folio-heldout.jsonl) | 196,608,000 | 512 | 25.87 → 23.50 | **24.84 → 22.17** | 36.01% → 37.38% |

Off/on refers to retrieval. Perplexity is `exp(total next-token loss /
targets)`; lower is better. Validation used 258,075 targets in three books.
Testing used *Carmilla*, *The Hampstead Mystery*, *Persuasion*,
*The Secret Garden* and *Ethan Frome*. The model reads the true preceding
tokens and each target is scored once. The transformer resets at fixed
windows; retrieval resets at book boundaries and across excluded spans.
The [original overlap audit](results/prose-overlap.jsonl) found exact
training matches in *Persuasion*. We dropped 15 affected windows (3,840
targets), leaving 455,833. The [larger corpus audit](results/shelf-overlap.jsonl)
found no shared sequence of 32 consecutive tokens, leaving all 459,673
targets. Shorter or paraphrased overlap remains possible. The populations,
training sets and context sizes differ. Use within-row comparisons.

These are **hybrid** scores. The quantized all-projection implementation
was checked against CUDA for shorter generations on
[Novel](results/conditional-2048-dense.jsonl) and
[Folio](results/folio-conditional-dense.jsonl). CUDA still computes attention,
normalization, control flow and sampling. [Eight all-projection updates](results/full-eight.jsonl)
reproduced the CUDA control but hurt validation. Those overlays remain
separate. The [176M](results/growth-preview-24.jsonl) and
[261M](results/growth-preview-36.jsonl) expansions verified prediction
preservation at initialization only. They are not trained releases.

**Default and limits.** Novel with conditional memory had the better
validation perplexity among the two demo configurations. A different memory
reached 23.23 on validation but missed the preselected free-writing criterion.
The [default sampler comparison](results/conditional-2048-sampling-video.jsonl)
reduced duplicate four-token sequences from 349 to 71 over 24 matched
continuations per setting. This affects sampling only. Both models can
repeat, contradict themselves and confuse people. They complete prose;
they have no instruction tuning. The optional rolling cache in
`tools/stream_eval.py` is experimental and disabled in the demo.
[Rolling-cache tests](results/rolling-checks.jsonl) checked future-token
isolation, chunk boundaries, window eviction and 12 generated tokens.

### Reproducing the language experiments

Inference and `make replay` work without the training corpus. Rebuilding
the training datasets and repeating the full book evaluations require the
original pre-1950 archives and manifest, which are **not distributed**.
With those inputs available at `/data/pre1950/` on the host, use `make stage`,
then `make books`, then `make heldout`. The scripts verify token stream
and split hashes and check five-book coverage. Corpus text and binary
token streams stay on the GPU host. See [data preparation](tools/prose.py)
and [split checks](tools/prepare_books.py).

```sh
python tools/tower.py cuda python3 prose_eval.py check --model folio.npz --memory folio-conditional.npz --length 32
python tools/tower.py cuda python3 prose_eval.py check --model folio.npz --memory folio-conditional.npz --mode video --native --tight --groups 4 --length 6
python tools/train_story.py --name novel-replay --steps 48000 --batch 32
python tools/books_run.py --name folio-replay --batch 32 --micro 8 --steps 175442 --stop-step 12000 --interval 500 --save-every 2000 --sample-every 4000 --warmup 1400 --lr .00055 --stage-preview
python tools/chapter_run.py --model folio --label memory-replay --conditional --length 2048 --capacity 2048 --score-length 1024 --batch 1 --steps 2400 --interval 160 --lr 1.2 --train
```

Only the first two commands above use the shipped models alone. The last
three require the prepared corpus. Folio stopped at step 12,000 of a planned
175,442 steps. The release contains inference weights and paired retrieval
memories; optimizer state is excluded. Fit a new memory for a new base.

## Verification and license

The archive records, checkpoints, source, fixtures and third-party
notices are covered by `SHA256SUMS`: run `sha256sum -c SHA256SUMS`.
`make package` runs the tests, rebuilds `codec-lab.zip` and verifies
each archived file. Use `sha256sum -c codec-lab.zip.sha256` beside the ZIP.
See [experiment decisions](experiments/PLAN.md), [throughput
bounds](experiments/THEORY.md) and [third-party notices](THIRD_PARTY.md).

Original code, weights and research are available under the
**[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**, a source-available
license with an exclusion for Anthropic and related parties. Third-party
components retain their original terms.
