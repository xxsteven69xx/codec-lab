# Video language experiments

All timestamps are UTC. Raw results outlive the intermediate build directory.

### 2026-12-24 15:53 · Protocol

* Work on the RTX 4070 Ti already in Tower. Leave its driver, power policy and
  other jobs alone. The only client in the throughput harness is a single
  sequence. Cap that process at 10,240 MiB including driver allocations.
* Maximize the quality of new English fiction continuations and minimize
  per-token wait with both video engines in the computation. Retain the
  original 256-token model and the ability to replay every dense operation.
  Measure the latency of the first token separately from steady decoding.
* Selection data: the three original validation books only. The original quick
  training metric covers 16,384 tokens of one book. Use all three and report
  the number of scored tokens for any comparisons outside that training log.
  Keep five books for the final report. Check overlap on Tower before use.
* Start from a serial, eight-bit activation, balanced base-9 weight projection.
  Test two queues, frame geometry and reuse separately. Compare every lossless
  variant to the quantized CUDA implementation. Report narrower activations
  separately; allow up to 0.02 nats/token extra validation loss for a speed
  preset. Never call a lower-precision result a lossless speedup.
* Pin a single checkpoint, use the same inputs and generated token count, warm
  the model and time at least six trials per configuration. Compare against
  controls on both sides, including a paired bootstrap over prompts. Require a
  speed gain over both controls, with an interval excluding parity, and check
  for regressions over 3% on the other primary metric. Verify held-out quality
  after selection. Discard timings from overlapping GPU jobs.
* A context test includes every key/value slot, a causal-feature check and
  greedy token comparison. Test recall separately: a small fiction completion
  model can preserve its cache exactly and still fail to answer a question.
  It has no instruction tuning, tool protocol or multi-user KV pool.

### Prior work

* 15:20 · 35.8M checkpoint at step 12,000. Quick validation 3.3224 nats,
  3.6504 with its video features removed. Training continued. Sample paragraphs
  are locally plausible but frequently repeat or shift subject.
* 15:40 · Two streams with groups of six passed the first 12-token replay.
  Sampling, prompt processing and concurrent training are mixed into its rate.
  Exclude this number from comparisons.
* 15:52 · Started an independent corpus pass with the two supplied archives,
  English/public-domain metadata, story and reprint filters, and an exact
  check against held-out passages. Retained the original evaluation split.

### 2026-12-24 16:13 · Training and precision

* The original 48,000-step run selected step 47,500 on its quick panel.
  Three-book validation: 3.26798 nats/token (26.26 perplexity) over 258,075
  targets. Removing all video features gave 3.74062, and removing their
  history gave 3.28899. This is an intervention on a jointly trained model.
  The [precision sweep](../results/novel-precision.jsonl) found losses of
  3.27693, 3.29259, 3.38972, 4.10733 and 8.00244 at 8 through 4 bits.
  Retain eight for the reference; plain six-bit and lower are too lossy.
* A four-step [controlled replay](../results/folio-checks.jsonl) of the
  smaller two-block test configuration matched the complete CUDA state in
  serial, parallel and pipelined modes using deterministic math attention.
* [Full-shape training](../results/bench-folio.jsonl): warm trials of five
  steps, seven trials each, 16 sequences × 512, two microbatches. First
  bracket: 41,609 → 49,753 → 42,096 tokens/s, keep both queues. Second:
  49,756 → 57,250 → 49,757, keep stream overlap. The paired bootstrap lower
  ratios were 1.179 or higher and 1.149 respectively. CUDA reference: 67,495.
  Flash-attention training runs differed slightly in losses and final states.
  This benchmark evaluates speed; the deterministic test establishes equality.
* The expanded [corpus](../results/shelf-data.jsonl) has 1,437,303,332 tokens
  in 13,646 books. The scan discarded 58 candidate books sharing a sampled
  32-token span with the held-out books. The earlier training set contained
  12 books with a match at this stride.

### 2026-12-24 16:13 · two-queues

`parallel`: False → True. Decode (tokens/s) 4.914 / 5.295 / 4.909; first token (ms) 1056.04 / 596.64 / 1056.11. 7 trials per condition. Beat both controls within the paired test. Decision: **keep**. [Measurements](raw/two-queues.jsonl).

### 2026-12-24 16:16 · group-six

`groups`: 1 → 6. Decode (tokens/s) 5.357 / 8.189 / 5.267; first token (ms) 594.91 / 587.89 / 599.25. 7 trials per condition. Beat both controls within the paired test. Decision: **keep**. [Measurements](raw/group-six.jsonl).

### 2026-12-24 16:17 · group-four

`groups`: 6 → 4. Decode (tokens/s) 8.151 / 9.159 / 8.195; first token (ms) 589.00 / 586.82 / 586.94. 7 trials per condition. Beat both controls within the paired test. Decision: **keep**. [Measurements](raw/group-four.jsonl).

### 2026-12-24 16:18 · native-pair

`native`: False → True. Decode (tokens/s) 9.130 / 9.192 / 9.185; first token (ms) 588.71 / 587.11 / 586.45. 7 trials per condition. Beat both controls within the paired test. Decision: **keep**. [Measurements](raw/native-pair.jsonl).

### 2026-12-24 16:18 · exact-prefill

`tight`: False → True. Decode (tokens/s) 9.142 / 9.196 / 9.163; first token (ms) 2285.13 / 926.67 / 2284.53. 7 trials per condition. Beat both controls within the paired test. Decision: **keep**. [Measurements](raw/exact-prefill.jsonl).

### 2026-12-24 16:19 · Training configuration

* Exhaustive stride-one scan: the earlier model's training stream shared
  [936 tokens](../results/prose-overlap.jsonl) in 17 regions of *Persuasion*
  with the evaluation material. No other held-out book had a 32-token match.
  Exclude 15 entire windows (3,840 targets) in the stricter comparison.
  The [new stream](../results/shelf-overlap.jsonl) has **zero** exact
  32-token matches against any of the eight books. Shorter fragments,
  paraphrases and tokenizer vocabulary overlap remain possible.
* [Microbatch sweep](../results/folio-micro.jsonl), 32 sequences per step,
  seven trials of four steps each: 8 → 4 → 8 → 16 → 8 sequences per
  microbatch gave 62,628 → 60,104 → 62,564 → 56,959 → 62,576 tokens/s.
  Keep eight. The smaller microbatch cuts activation memory but loses 4%;
  the larger loses 9%. Four microbatches share one weight snapshot.
* Two shuffled passes will cover 2,874,441,728 training tokens. The long
  training run allows interactive demo use. Its throughput is telemetry.
  Isolated benchmarks refuse other GPU clients.

### 2026-12-24 16:27 · Progressive expansion

* Start with the existing two-pass learning-rate schedule. After approximately
  one pass, keep the 12-block model and try growing to 24 and 36 blocks in
  separate runs. Use the next global batch each time. Report accumulated
  exposures across stages, and how many the added layers saw. Only change
  microbatch layout after a memory and throughput test.
* Insert blocks with zero attention-output and feed-forward-down weights.
  Copy the preceding block's input transforms. Keep existing Adam moments,
  step numbers, AV1 masters and velocities. Re-warm at a lower peak rate.
  Validate the initial predictions on GPU in FP32, BF16 and quantized mode
  before any new update. A logit mismatch invalidates the expansion.
* Test separate signed projections of the second and third 256-wide regions of
  the embedding. Each bank shares the encoder sessions and has its own HEVC
  gates, longer causal AV1 lags, and a read-in starting at zero. Check block
  products, activation clipping, causal history and the reverse-time operator
  against independent software. Record loss with each bank removed.
* Compare the exported models on the same held-out validation targets, both
  with 256-token resets and at native context length. Keep the original
  continuation prompts and forced-choice pairs. An improvement after more
  training alone cannot isolate the effect of depth or the new video banks.
  Inspect matched short runs from the same parent and input stream separately.

### 2026-12-24 16:38 · Depth checks and a longer memory

* Saved the 2,000-step state before resuming. Its 49,152-target validation
  panel gave 3.67560 nats/token with all features, 3.72171 without the branch,
  3.69284 without AV1 history and 3.82652 with signed channels replacing HEVC.
* Independent expansion from that same state to [24](../results/growth-preview-24.jsonl)
  and [36](../results/growth-preview-36.jsonl) blocks preserved all 12,582,912
  logits per precision over one window from each validation book. The full
  NVENC path checked 49,152 logits at each size, with 99 and 148 projections
  respectively. These are equality tests at initialization. No extra training
  is implied by their parameter counts.
* A separate [2 → 4 → 6 block experiment](../results/growth-checks.jsonl)
  checked 7,226,816 causal feature, gate, derivative, optimizer and history
  values. Four updates at each depth with deterministic attention produced
  identical parameters, moments and video states on three successive checks.
* Next experiment: retain past words and hidden-state features after ordinary
  model context resets. Fit a copy distribution and a learned mixing gate on
  training passages only. A memory entry is legal only after observing its
  next token. Test a deliberately changed future, prefix replay, model-state
  binding, and the video arithmetic separately. Use unmodified model
  probabilities as the control. For a default setting require at least
  0.005 nats/token lower overall validation loss and no book worse by more than
  0.005. Check name, attribute and binding choices as well as repetition in
  continuations. Keep any worse setting as an explicitly labeled experiment.
* For projection precision, try a fixed orthogonal change of basis before
  rounding, on both operands. Compare on validation data with the original
  0.02 nats/token tolerance. Include basis conversion in timed generation.

### 2026-12-24 16:54 · Learned retrieval

* [One exact all-projection update](../results/full-step.jsonl) of the
  finished 35.8M model changed 553,870 weights across all 50 dense matrices.
  The CUDA product control wrote the same overlay. The 32 training targets
  improved from 3.52786 to 1.57183 nats/token, while [full validation](../results/full-step-validation.jsonl)
  worsened from 3.27693 to 3.30819 in quantized mode. Retain the overlay as a
  reproducible arithmetic experiment. Do not use it for normal generation.
  Timing overlapped pretraining. Exclude it from isolated speed comparisons.
* Train a separate next-token memory on the frozen 35.8M model. The query
  is the current state. Each eligible key comes from an earlier state and
  points to the word or fragment that actually followed it. Keys from the
  current or future positions are masked. Eight learned scalars calibrate
  similarity, distance and the probability of drawing from memory.
* CUDA emulation during fitting: 160 steps learning only those eight scalars
  [lowered validation NLL by 0.01170](../results/chapter-pilot-scalar-validation.jsonl).
  Also training the 32,768 signed projection coefficients on the same windows
  [lowered it by 0.03598](../results/chapter-pilot-full-validation.jsonl).
  Training each variant used a fixed seed and 327,680 target exposures.
* A [3,200-step run](../results/chapter-1024.jsonl), selected at step 960
  on its small panel, reached 3.20227 nats/token (perplexity 24.59) in the
  [full CUDA validation](../results/chapter-1024-validation.jsonl). Base
  perplexity was 26.26. The transformer still resets every 256 tokens; memory
  can carry observations across resets for 1,024 positions. At 896 intervening
  tokens names and bindings rose from 6/12 to 8/12, with attributes unchanged
  at 6/12. Short scores were unchanged. The small probe set and repeated
  filler limit these estimates. Contradictions persist in the saved prose.

### 2026-12-24 16:58 · Conditional retrieval

* [2,048-token memory](../results/chapter-2048-hardware.jsonl): 3.17722
  nats/token over 258,075 validation targets, down 0.09076, perplexity 23.98.
  The CUDA and video runs agree on every book. A changed future left all
  tested prefix losses unchanged. [Replay](../results/chapter-2048-checks.jsonl)
  also checked five optimizer steps at both hidden widths, and 96 generated
  tokens. The separate [all-projection check](../results/chapter-2048-dense.jsonl)
  covered six generated tokens. In the main validation run the transformer
  used CUDA. The base video branch and memory both used NVENC and NVDEC.
* Compare a learned bias on each observed word using its probability under
  the transformer at the current position and its frequency in a training
  shard. This may distinguish plausible names or objects from repeated
  function words. The gate also sees the change in total attention mass.
  Query labels must be excluded until observed. Use the same training
  windows, number of updates and validation set for the first comparison.
* For larger memories, try subsampling queries during training. Keep all
  eligible keys and use every validation target during final scoring.
  Compare 2,048 and 4,096 before increasing the maximum distance. Inspect
  the same prompts and probes. Check prefix, chunk, and streaming agreement
  again on the selected configuration.

### 2026-12-24 17:10 · Recall and sampling

* [Word-conditional retrieval at 2,048](../results/conditional-2048-hardware.jsonl)
  reached 3.15285 nats/token, perplexity 23.40. The model used its current
  probability for each observed word and that word's frequency in the training
  stream. [Changing the future, reducing the query set and streaming](../results/conditional-2048-checks.jsonl)
  all passed. [At 896 intervening tokens](../results/conditional-2048-probes.jsonl)
  it chose 10/12 names, 8/12 attributes and 7/12 bindings. The earlier version
  had 8/12 bindings. The gain is uneven. On the eight generation prompts,
  duplicate word trigrams (lowercase, whitespace boundaries) increased from
  8 without memory to 14. Retain the option to turn retrieval off.
* The [7,500-step base checkpoint](../results/folio-7500-val-512.jsonl) of
  the 91.3M model got 3.33923 nats/token with 512-token resets. With resets
  [every 256](../results/folio-7500-val-256.jsonl) it got 3.40333. At this
  point it has seen 122,880,000 training tokens. Continue training.
* Follow up the repeated filler probes with two excerpts per validation book
  and length. Keep the 18 handwritten templates fixed. Both directions and
  all settings get identical distractors. Report both raw correct choices and
  pairs where changing the premise reverses the preferred answer correctly.
* Compare a soft penalty when a sampled token would repeat a three- or
  four-token sequence in the last 256 tokens. Use the same eight prompts,
  three seeds each and 192-token generations. Track repeated four-token and
  six-token fragments, repeated word trigrams, and the base transformer's
  average loss on the generated tokens. Prefer a reduction of at least 30%
  in four-token repetitions and lower word-trigram repetition. Reject a
  setting adding more than 0.15 nats/token in base-model loss. Inspect
  examples for clarity. Keep native greedy decoding and all likelihood
  measurements free of sampling penalties.

### 2026-12-24 17:14 · Telling two characters apart

* The [passage test](../results/novel-passages.jsonl) shows a weakness at 896
  intervening tokens. Conditional memory at capacity 2,048 improved the
  35.8M model from 108/216 to 150/216, with 59/72 names and 55/72 attributes.
  It still got **36/72** on two competing details. At 3,584 intervening
  tokens, the 4,096-entry version scored 140/216 and the 2,048-entry one
  was at chance. The 8,192-entry version scored 136/216 at a gap of 7,168,
  but its overall validation loss was worse than the smaller candidates.
* The original binding prompts ask for the first of two subjects. Add
  questions about both subjects in each sentence, and reverse the answers
  independently of the subject order. Use new templates, including examples
  where the relevant name follows the answer in the premise. Measure these
  separately. No probe templates or validation passages enter training.
* Try three extra attention coefficients for matching nearby words: before
  an observed token, after that token, and directly before it. Limit right
  context to the words the reader has actually seen. Downweight common
  words using the same training frequencies. Require unchanged past gates
  and losses under future edits, including at chunk boundaries. Compare
  with the conditional model at the same size, windows, steps and seed.

### 2026-12-24 17:19 · Results of the first context and sampling comparisons

* [Neighborhood matches](../results/neighborhood-2048-validation.jsonl)
  lowered validation loss by another 0.00753 nats/token. At a gap of 896,
  [original prompts](../results/neighborhood-recall.jsonl) improved from
  150 to 163 of 216. On the [new both-subject prompts](../results/neighborhood-roles.jsonl)
  accuracy fell from 144 to 137 of 288. The cases with the matching name or
  place following the answer fell from 70 to 50 of 144. The learned weight
  for that side was −1.74. A nearby entry can count the query words themselves
  as a perfect match. Test excluding those six positions on the same windows.
  Keep this first version out of the demo.
* [Sampling](../results/conditional-2048-sampling.jsonl): a strength of 1.5
  reduced duplicate token four-grams from 349 to 71 over 24 continuations.
  Duplicate word trigrams fell from 215 to 51. Base loss on generated text
  rose 0.0954 nats/token. This is a decoding heuristic; it doesn't change
  the weights or validation likelihoods. It helped 23/24 runs on token
  four-grams. Phrases and contradictory events can still recur. A
  [hardware replay](../results/conditional-2048-sampling-video.jsonl) matched
  all 9,216 sampled IDs across the two settings. Enable it for the 35.8M
  demo and keep the control accessible. Temperature zero bypasses it.

### 2026-12-24 17:24 · Compute graph and disjoint matching

* [Training replay](../results/graph-checks.jsonl) with one, two and three
  banks: after three live updates, replay a captured transformer forward and
  backward microbatch on CUDA. Leave data, the video operators and optimizers
  outside the graph. All eight updates per variant agreed on the input batch,
  loss, gradient norm, gradients, parameters, Adam state, video masters and
  velocities, and CUDA random-number state. This used math attention and
  small models. Check the memory and throughput of full-size models with
  ordinary attention in isolation before selecting this optimization.
* Excluding the query words from their own surroundings changed the learned
  right-context weight from −1.74 to −0.23. [Validation](../results/disjoint-2048-validation.jsonl)
  gave 3.14542 nats/token. At a gap of 896, on the [both-subject tests](../results/disjoint-roles.jsonl)
  it improved to 156/288 with 45/144 pairs correct in both directions.
  The two orders scored 90/144 and 66/144. On the [original prompts](../results/disjoint-recall.jsonl)
  it got 162/216. These are diagnostic scores on reused prompts with
  different distractors, not independent estimates of reading ability.

### 2026-12-24 · Released checkpoints

* Stopped the long training run after saving Folio at step
  12,000 (196,608,000 exposures). The second segment ends with a sample
  in [the log](../results/folio-train.jsonl) because the trainer was
  terminated after its checkpoint. All 75 exported model tensors matched
  the saved FP32 state rounded to FP16. Requantizing the AV1 masters
  reproduced every signed video weight. The release includes the inference
  checkpoint. Training optimizer state stays out of the distribution.
* On Novel, [disjoint memory](../results/disjoint-2048-sampling-video.jsonl)
  reduced duplicate four-token sequences from 686 to 72 with the phrase
  control, but the base loss on those samples increased by 0.1844, above
  the allowed 0.15. Keep the [conditional memory](../results/conditional-2048-sampling-video.jsonl)
  for generation (349 to 71, +0.0954). Fit the same conditional architecture
  to the last saved Folio state and check it on [hardware](../results/folio-conditional-hardware.jsonl).
  The full validation perplexities were 23.40 and 23.50, respectively.
* Five-book final evaluation: [Novel](../results/novel-heldout.jsonl)
  25.10 → 22.07 with 7,192 extra correct predictions on 455,833 targets;
  [Folio](../results/folio-heldout.jsonl) 24.84 → 22.17 with 6,286 extra
  correct predictions on 459,673 targets. Both improved on every book.
  Each score used sequential retrieval with strict exclusions. The
  [Novel](../results/novel-test.jsonl) and [Folio](../results/folio-test.jsonl)
  ablations independently reproduce base scores. The main page keeps
  Novel as default. The optional rolling cache remains outside these runs.
