# Security and operational boundaries

TitanTrain is an early release for trusted training environments. It has no production security certification. For a suspected vulnerability, contact the repository maintainers privately, using GitHub private vulnerability reporting when available. Include the affected revision, deployment mode, impact and a minimal reproduction with sensitive information removed. Keep access tokens, private training data and operational logs out of public issues.

## Trust boundaries

* Run each training allocation within a private worker network. Restrict access to rendezvous, collective ports and monitoring exporters. TitanTrain does not provide peer authentication or transport encryption for the training mesh.
* The default console binds to loopback. If no read token is set, anyone who can reach it can read run summaries. Configure separate reader and operator tokens for shared deployments. Terminate TLS at a trusted gateway. Run a single controller per run root, under an unprivileged account.
* Build [offline reports](docs/operations.md#offline-reports) only with trusted console assets and recordings. Each HTML file embeds executable JavaScript. Anyone with the file can read the selected metrics, run names, GPU models and source identifiers. Review the contents before sharing.
* Treat the launcher’s profile directory as executable configuration. Operators can start processes using its contents. Give write access only to trusted owners. Keep the run root and input paths under access control. A local multi-user filesystem is not a tenant sandbox.
* Use credentials provided at runtime by a workload identity, secret manager or the provider SDK. Configuration, paths, tracker parameters, job logs, traces, profiler data and environment files may be retained or sent to enabled integrations. Do not embed tokens in a config, endpoint or command line.
* Load only trusted weights, tokenizers and checkpoints. `verify` detects missing or changed bytes relative to the manifest. An attacker with write access to the manifest can also replace its checksums. Restrict storage writers, use dedicated prefixes and keep independent backups. Treat CUDA memory snapshots as sensitive, trusted pickle files.
* Native extensions and Triton kernels run in the worker process. Compile reviewed sources against a supported toolchain. Restrict self-hosted GPU runners to trusted revisions. Keep CI permissions minimal and avoid running unreviewed fork code on privileged hardware.

For a suspected compromise, isolate the affected job, revoke its credentials, preserve relevant logs for authorized maintainers and recover from a trusted revision and snapshot. The [operations guide](docs/operations.md) and [recovery guide](docs/recovery.md) describe the available controls.
