# Contributing to TitanTrain

Start with a CPU checkout. [Experiments](docs/experiments.md) covers the examples. [Architecture](docs/architecture.md) explains the communication rules. [Validation](docs/validation.md) maps each subsystem to its tests.

## Development environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,server,storage]' 'moto[s3]' pyarrow sentencepiece tokenizers pyyaml
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ruff format --check src tests scripts examples web/tests/server.py
ruff check src tests scripts examples web/tests/server.py
mypy src/titantrain
pytest -q -m 'not cuda'
python -m build
python scripts/verify_package.py
```

For workflow changes run `actionlint` from the repository root. The `cuda` label in [.github/actionlint.yaml](.github/actionlint.yaml) refers to a self-hosted GPU runner. Pin action revisions and check that the selected release supports the inputs used by the workflow.

For the console, use Node.js 22, run `npm --prefix web ci`, then `npm --prefix web run check` and `npm --prefix web run build`. Install Chromium with `cd web && npx playwright install chromium` and run `npm test` from that directory. The browser tests train small models into a temporary directory. They require a CPU PyTorch installation and the server extra.

## Reviewing a change

* Explain the problem, affected shapes or topology, and expected behavior. Include a small reproduction. Keep optional integrations lazy so the CPU core imports without them.
* Add a failing test first for a correctness fix. For distributed changes compare an actual update with the same global batch on one device. Cover padding, uneven partitions, accumulation and tied weights where applicable.
* Keep collectives in identical order per group. State which rank owns each tensor, where it lives, what the operation synchronizes and when temporary storage can be reused. Document the corresponding adjoint for new autograd mappings.
* For GPU work implement a readable reference and verify outputs and input gradients before measuring. Include device, driver, dtype, shapes, warmup, repetitions and synchronization policy. Report unsupported hardware and skips. Do not infer speed from simulated schedules or compilation.
* A checkpoint change must preserve existing data or explicitly version the format. Include a failure injection and a recovery test. Avoid storing secrets, local machine identities, corpus text, model files, raw traces or unreviewed benchmark reports in patches.
* Update the relevant guides and test inventory. The [security policy](SECURITY.md) explains private issue reporting.

The project uses the [MIT license](LICENSE). Submit original work or code and data with documented compatible permissions. No contributor needs a GPU for the CPU tests. Hardware-specific claims require hardware-specific evidence.
