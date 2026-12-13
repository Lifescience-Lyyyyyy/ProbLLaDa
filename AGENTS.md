# ProbLLaDA

- Develop on Windows via the default WSL2 distribution. Use terminal, Git and SSH for AutoDL.
- Keep AutoDL environments, weights, caches, datasets and runs on the persistent data disk. Check its mount and capacity before downloads.
- In no-GPU mode, run lightweight CPU checks only. Use one download worker and never instantiate the 8B checkpoint on CPU.
- Pin and audit upstream revisions. Preserve licenses and never modify pretrained weights.
- Keep credentials, weights, dataset files and full experiment results out of Git. Enter credentials only in the relevant terminal or official login flow.
- Record actual CPU and GPU checks independently. Preserve negative results and leave unexecuted experiments pending.
- GPU experiments require a user-controlled switch to A100 mode. Keep runs pinned to their code revision and push without rewriting remote history.
