# Reproducible experiments

[Home](../README.md) · [Distributed execution](architecture.md) · [Kernels](kernels.md) · [Recovery](recovery.md) · [Operations](operations.md)

Start in the repository root after [installation](../README.md#quick-start). Paths in configuration files are relative to the worker's working directory. Workers need the same input contents and a common view of the run directory. Give every independent experiment a unique `run.output`.

## Select the experiment

| Example | Workers | Purpose |
| --- | ---: | --- |
| [debug.toml](../configs/debug.toml) | 1 | Short synthetic run with no download |
| [text.toml](../configs/text.toml) | 1 | Byte language model with a separate validation file |
| [gpu.toml](../configs/gpu.toml) | 1 | CUDA FP16 autocast with Triton operators |
| [native.toml](../configs/native.toml) | 1 | FP32 10M decoder using the compiled CUDA extension for residuals, RMSNorm and SwiGLU |
| [gloo.toml](../configs/gloo.toml) | 2 | CPU data parallelism, seven samples and bucket overlap |
| [hybrid-cpu.toml](../configs/hybrid-cpu.toml) | 8 | Gloo, 2 × 2 × 2 parallelism, sequence sharding, stage-2 gradient buckets and uneven sample counts |
| [interleaved.toml](../configs/interleaved.toml) | 2 | Virtual pipeline chunks |
| [hybrid.toml](../configs/hybrid.toml) | 8 | DP 2 × TP 2 × PP 2 with sequence sharding |
| [elastic.toml](../configs/elastic.toml) | Variable | Fixed global batch and reshardable optimizer |

`Config.load` accepts TOML and JSON. Duplicate command-line settings are applied left to right. Unknown sections, keys, incompatible types, unsupported modes and inconsistent shapes raise errors. The parser accepts JSON numbers, booleans and quoted strings, or uses plain text when a value is not JSON. Pass a JSON-quoted string to preserve a numeric-looking path. `config.json` in a run records expanded values including the actual elastic degree.

```bash
titantrain plan -c configs/text.toml --set model.norm=layer --set model.activation=gelu
titantrain train -c configs/debug.toml --set train.device=cpu --set train.steps=3 \
  --set train.decay=constant --set run.output=runs/tutorial --set run.checkpoint_every=1
titantrain export runs/tutorial/checkpoints runs/tutorial/weights.pt
```

## Shape and capacity

[ModelConfig](../src/titantrain/config.py) counts the unique scalars of the base decoder, including biases, scales, trainable positions and a second vocabulary matrix if untied. Adapter weights are additional. `titantrain presets` prints these defaults. Counts for small models are also cross-checked by constructing modules in the tests.

| Preset | Parameters | Vocabulary | Context | Width | Layers | Q / KV heads | MLP width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1m | 1,066,112 | 2,048 | 128 | 128 | 4 | 4 / 4 | 352 |
| 10m | 9,988,800 | 4,096 | 512 | 320 | 7 | 5 / 5 | 864 |
| 50m | 49,262,400 | 16,384 | 1,024 | 576 | 10 | 12 / 12 | 1,536 |
| 125m | 124,278,528 | 32,768 | 2,048 | 768 | 14 | 12 / 12 | 2,048 |
| 350m | 349,817,856 | 32,768 | 2,048 | 1,024 | 25 | 16 / 16 | 2,752 |
| 1b | 1,041,586,176 | 32,768 | 2,048 | 2,048 | 21 | 16 / 8 | 5,504 |
| 3b | 2,919,410,688 | 32,768 | 4,096 | 3,072 | 28 | 24 / 8 | 8,192 |
| 7b | 6,610,489,344 | 32,768 | 4,096 | 4,096 | 32 | 32 / 32 | 11,008 |

The large presets are unvalidated capacity targets. Plan before allocating. With `--vram-gib`, the planner estimates the largest microbatch for the configured layout under 80% of the given budget. `--world` and `--local-gpus` apply to the recommendation search. Review the proposed degrees, copy them into your configuration and run `plan` again. No model tensors are allocated by planning. The trainer can apply the same estimate with `--auto-microbatch-gib` while preserving the global batch.

```bash
titantrain plan --set model.preset=1b --set train.global_batch=32 \
  --set train.precision=bf16 --world 8 --local-gpus 4 --vram-gib 24
```

The estimate includes masters, gradients, moment storage, activations, communication and workspace. During training `plan.json` records both the biggest stage and the estimates for each individual stage. CUDA events compare that worker's stage with the PyTorch allocator's peak in bytes. Positive `memory_error_bytes` means an overestimate. `memory_error_fraction` divides that signed error by the measured peak. The estimator approximates live buffers and does not model driver contexts, other processes, kernel caches, all transient casts, exact adapter overhead or fragmentation. Use actual peak allocated, reserved and free memory to refine a deployment.

### Model fields

A `model.preset` supplies initial values. Explicit keys override them. Without a preset the dimensions match 1m. Set `vocab_size`, `context`, `dim`, `layers`, `heads`, `kv_heads` and `hidden` to define your own decoder. `dim` must be divisible by `heads`, and `heads` by `kv_heads`.

| Key | Default | Contract |
| --- | --- | --- |
| `position`, `rope_theta` | `rope`, 10000 | `rope` needs even head width. `learned` adds position embeddings. `none` disables positions |
| `window` | 0 | Zero gives full causal attention, otherwise each query sees at most this many tokens including itself |
| `norm`, `eps` | `rms`, 1e-5 | `layer` or `rms` with positive stabilizer |
| `activation` | `swiglu` | Gated SiLU or `gelu` |
| `dropout` | 0 | Probability in [0, 1), disabled for evaluation |
| `tie_embeddings`, `bias` | true, false | Share input and output vocabulary weights. Enable projection biases independently |

## Data preparation

An empty `data.path` selects deterministic synthetic samples. Real evaluation requires explicit `data.validation`. The loader reads UTF-8 text with a document per line, JSON strings or objects, JSON arrays, JSONL, Parquet and Arrow IPC files or streams. A directory enumerates supported text and columnar files in sorted order, one level deep. Supply binary token streams as individual `.bin` paths. Use `pip install -e '.[data]'` for optional codecs and dataset clients.

### Pack once and memory-map

```bash
titantrain bpe examples/corpus/train.txt runs/codec/merges.json --size 320
titantrain tokenize examples/corpus/train.txt runs/codec/train.bin --tokenizer bpe:runs/codec/merges.json
titantrain tokenize examples/corpus/valid.txt runs/codec/valid.bin --tokenizer bpe:runs/codec/merges.json
titantrain train -c configs/text.toml --set model.vocab_size=320 \
  --set data.path=runs/codec/train.bin --set data.validation=runs/codec/valid.bin \
  --set data.tokenizer=bpe:runs/codec/merges.json --set data.workers=2 \
  --set run.output=runs/bpe --set train.steps=10
titantrain export runs/bpe/checkpoints runs/bpe/weights.pt
titantrain generate runs/bpe/weights.pt "At dawn" --tokens 20 --tokenizer bpe:runs/codec/merges.json
```

The educational [byte-pair trainer](../src/titantrain/data/tokenizer.py) repeatedly merges the most frequent adjacent pair within documents. Ties use the lexical order of token IDs. It stops early when no pair meets the minimum frequency. Training materializes the corpus and rescans it after each merge. Use a dedicated tokenizer trainer for very large corpora.

* `byte` reserves 0 for padding, 1 for end of document and 2–257 for bytes. `bpe:path` adds learned pairs. `sp:path` reads a SentencePiece model with an EOS ID. `hf:path` reads a local tokenizer JSON with a recognized EOS or SEP token.
* `text_key` defaults to `text`. Text is normalized to NFC and LF. Empty documents are skipped. `deduplicate=true` or `--deduplicate` tracks exact normalized document hashes in memory for text input. It is separate from assigning distinct sample indices to DP workers.
* `tokenize` writes consecutive little-endian unsigned 32-bit IDs with an EOS after every document. Binary input must already be encoded in the intended vocabulary. Keep the tokenizer alongside the binary and exported weights. IDs are range checked as pages are read.
* Documents share a continuous causal stream. Each packed sample of length S trains at most S next-token transitions. The boundary token becomes the next input, preventing a lost or repeated transition. EOS separates documents, and attention can span that boundary. `pad_id` defaults to 0. Labels in padded positions are −100.
* `shuffle=true` uses a deterministic per-epoch affine permutation. A short last batch ends the epoch. Missing DP rows are ignored. Indexed text is materialized in RAM. For large sources, pretokenize or stream. `workers=0` means synchronous loading. Higher settings use PyTorch worker processes, `prefetch=2` batches per worker and pinned memory for CUDA.
* `streaming=true` requires `shuffle=false` and `workers=0`. Each worker replays the same ordered iterator and retains only its portion of a batch. This keeps the token buffer bounded but multiplies input I/O. Cursor recovery replays preceding records. For very long streams prefer a local memory-mapped dataset. `deduplicate` additionally retains the document hash set.
* Validation stops at the end of the first pass or after `train.eval_batches`, whichever comes first. This applies to indexed and streaming sources, including exact batch boundaries. Training begins another epoch after a short final batch. When CUDA or distributed workers are active, indexed data workers use the spawn start method. Guard programmatic entry points with `if __name__ == "__main__"`.
* `synthetic_samples=4096` controls the synthetic epoch length. `fingerprint=sampled` checks file names, lengths and the first and last 64 KiB, covering files up to 128 KiB completely. `full` scans every byte and `none` disables local corpus content checking. Local tokenizers read during preprocessing are hashed in full by the training input check when reading unencoded corpora.

### Optional dataset adapters

The `data.path` format `hf:alias@revision:split` streams through the datasets client. The split defaults to `train`. Pin an immutable revision to make replays meaningful. TitanTrain records the reference rather than hashing a remote stream. Available aliases are `tinystories`, `wikitext` (raw WikiText-2), `fineweb-edu` (sample-10BT) and `openwebtext`. See the [source mapping](../src/titantrain/data/corpus.py) for exact identifiers. Verify terms and access for your intended use before enabling a source. The repository contains only the small, original example corpus. There is no automatic third-party dataset download on installation or startup.

## Optimization controls

| Training keys | Default | Behavior |
| --- | --- | --- |
| `steps`, `seed` | 10, 42 | Attempted updates and base random seed |
| `micro_batch`, `accumulation` | 2, 1 | Local row limit per microbatch and microbatches per update when no explicit global batch is set |
| `global_batch` | 0 | Positive values override accumulation and preserve a global sample count across DP changes |
| `optimizer`, `lr`, `weight_decay` | `adamw`, 0.0003, 0.1 | Also supports `adam` and plain `sgd` at stage 0. Adam uses β=(0.9,0.999) and ε=1e-8 |
| `warmup`, `decay`, `min_lr` | 0, `cosine`, 0 | Linear warmup, then `constant`, `linear` or `cosine` by successful optimizer updates |
| `clip` | 1 | Global norm bound, zero disables clipping |
| `device`, `kernel` | `auto`, `torch` | Select `cpu` or `cuda` explicitly, or let availability decide. `triton` requires CUDA. `native` requires FP32 and the [CUDA extension](kernels.md#build-the-c20-and-cuda-extension) |
| `precision` | `fp32` | `fp16` on CUDA, `bf16` on CPU or native BF16 CUDA, or [experimental `fp8` projections](kernels.md#experimental-fp8-projections) on SM90+ with Triton. FP32 master parameters |
| `loss_scale`, `dynamic_scale` | 0, true | Zero chooses 65,536 for FP16 or 1 otherwise. Dynamic adjustment is FP16-only. Set false for static scaling |
| `recompute` | 0 | Positive N checkpoints every Nth block within a stage. Stage 3 rematerializes its units separately |
| `offload_activations` | false | Use PyTorch saved-tensor hooks for pinned host storage on CUDA |
| `evaluate_every`, `eval_batches` | 0, 2 | Positive interval evaluates from the beginning of the validation split, up to this number of batches |
| `patience` | 0 | Stop after this many consecutive validation checks without improvement. Zero disables early stopping |
| `deterministic` | false | Request deterministic operators. Unsupported operations may raise. Exact floating-point identity across hardware or group layouts is not guaranteed |
| `cuda_graph` | false | [Replay full training microbatches](kernels.md#training-graphs) on one fixed CUDA worker. Short microbatches and validation run eagerly |

[Architecture](architecture.md) describes the parallel fields, scheduling and loss normalization. [Recovery](recovery.md) describes the run and restart options. [Operations](operations.md) covers metric and trace destinations.

## Continued training and adapters

Run the [text example](../README.md#quick-start) first. Each invocation below initializes from `runs/text/weights.pt`, starts a new optimizer and exports a portable result in its own folder.

```bash
python examples/finetune.py continue
python examples/finetune.py full
python examples/finetune.py sft
python examples/finetune.py lora
python examples/finetune.py qlora
```

`train.mode=pretrain` initializes from scratch by default. `continue` and `full` update all weights using the causal objective. The two names distinguish experiment intent. `sft` reads nonempty `prompt` and `response` strings from records, masks the prompt targets and learns the response plus EOS when space permits. A long response is right-truncated and a long prompt keeps its suffix. See the [instruction example](../examples/corpus/sft.jsonl).

`lora` freezes the base and adds a low-rank update `(alpha / rank) × B @ A` to column-parallel input projections in attention and the MLP. Defaults are `lora_rank=8` and `lora_alpha=16`. This mode uses the causal text objective. The [exporter](../src/titantrain/export.py) merges adapter updates for generation. A full training checkpoint preserves optimizer and adapter structure. Use `--resume` for continuity and `train.weights` for a new experiment from a compatible portable model.

### Quantized adapters

`train.mode=qlora` combines the same adapters with a frozen four-bit base, following the quantized-adapter approach of [Dettmers et al.](https://arxiv.org/abs/2305.14314). TitanTrain implements [packing and autograd](../src/titantrain/quantization.py) with PyTorch tensor operations. The implementation uses fixed normal quantiles including zero, 64-element blocks, two indices per byte, and centered signed-byte scale residuals in groups of 256. It retains the original floating embeddings, vocabulary projection, normalization and biases. All decoder block matrices are packed after loading the base on CPU.

Forward and input-gradient computation each reconstruct the local matrix transiently. Only compressed codes and scale data are saved for the frozen projection's backward. The optimizer updates the adapters alone. This design adds conversion work and temporary storage. Test the actual peak on your target GPU. Initial host construction and export still require space for dense weights.

The checkpoint stores packed projections local to each tensor partition. They are replicated across data workers, including at stage 3. Adapter slots and other parameters follow the selected optimizer layout. Quantization boundaries follow the local matrix so changing TP can change the quantization error. Export dequantizes each local matrix, reassembles TP and PP partitions and merges the adapters into FP32 weights. This captures the **quantized** base with the learned update. It cannot recover information lost in quantization.

### Python interface

```python
from titantrain.config import Config
from titantrain.trainer import train

def on_step(event):
    if event.get("validation_loss") is not None:
        print(event["step"], event["validation_loss"], event["perplexity"])

config = Config.load("configs/text.toml", ("run.output=runs/python", "train.steps=10"))
progress = train(config, callbacks=(on_step,))
print(progress.tokens, progress.cursor)
```

A callback receives a copy of the local event on every rank after the metric write. Avoid blocking or issuing unmatched collectives in a callback. For full control use `Trainer.step(BatchSource(...).next())` and `Trainer.evaluate()` inside a `Mesh.start` context. Close the trainer to free reducer hooks and offload mappings. `Transformer.save` and `Transformer.load` handle unpartitioned portable weights. Generation uses a sliding context and recomputes the forward pass for each token. It is a correctness and qualitative evaluation tool.
