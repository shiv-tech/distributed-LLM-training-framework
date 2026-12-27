# Recorded training runs

These files are selected outputs of six local training jobs. They can be read directly by the console or exported as a [standalone report](../../docs/operations.md#offline-reports). Build the web console first. From the repository root run the following command.

```bash
titantrain report --root examples/recordings --run text-cpu --run hybrid-cpu --run reference-cpu \
  --run gpu-profile --run native-gpu --run gloo --ui web/dist --out training.html
```

| Run | Workers | Updates | Valid targets | What to inspect |
| --- | ---: | ---: | ---: | --- |
| [text-cpu](text-cpu) | 1 | 250 | 97,893 | Loss and validation loss on the [small original corpus](../corpus) |
| [hybrid-cpu](hybrid-cpu) | 8 | 6 | 2,752 | Pipeline receive wait, gradient buckets, rank placement and payload bytes |
| [reference-cpu](reference-cpu) | 1 | 6 | 2,752 | Baseline for the [weight and optimizer comparison](../../docs/results/hybrid-parity.json) |
| [gpu-profile](gpu-profile) | 1 | 4 | 1,024 | FP16 CUDA training with a three-step device trace summary |
| [native-gpu](native-gpu) | 1 | 4 | 4,096 | FP32 CUDA C++ training and peak memory for a 9,988,800-parameter model |
| [gloo](gloo) | 2 | 4 | 896 | Uneven global batches distributed over two CPU workers |

Each run includes the model settings, memory plan, completion state, selected rank-zero runtime metadata and numerical events for each rank. `metrics.jsonl` is rank zero. Global token and loss fields appear on every rank. Count them once per step. Training paths are relative and output directories have been rewritten for new local runs. Some older recordings predate specific monitoring fields. Hardware measurements come from one shared desktop.

Raw traces, training checkpoints, machine names, network addresses, GPU identifiers and job credentials are excluded. The GPU profile contains only aggregate measurements. See the [validation record](../../docs/validation.md) for the actual environments and limitations. Keep new runs in a separate directory.
