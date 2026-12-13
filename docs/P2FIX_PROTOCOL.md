# P2-Fix and P3 experiment protocol

The baseline run remains at its original revision. `audit_legacy.py` reads its explicit state and sample manifests and writes a separate numeric audit. The new runner writes one JSON record and one Parquet shard per completed state, retains candidate decision traces and selected hidden summary tensors on the data disk, and rebuilds derived exports from the completed sample files.

## Commands

```bash
export PROBLLADA_EXPECT_GPU='RTX PRO 6000 Blackwell'
bash scripts/run_p2fix.sh --profile smoke
bash scripts/run_p2fix.sh --profile core --max-hours 2
source scripts/env.sh
python scripts/summarize_p2fix.py /path/to/run/results/p2fix --bootstrap 500
bash scripts/run_p2fix.sh --profile extended --stage confirmation --max-hours 6 --selection /path/to/selection.json
bash scripts/run_p3.sh --profile smoke --selection /path/to/selection.json
bash scripts/collect_p2fix_results.sh /path/to/run
python scripts/plot_p2fix.py /path/to/p2/results/p2fix --p3 /path/to/p3/results/p2fix
```

`--max-hours` caps cumulative elapsed experiment time across recorded P2-Fix and P3 runs on the same data disk. The runner checks remaining budget before each state or question. Resume requires the original clean Git commit, expected profile and GPU model. Collection includes diagnostic tables, token-level rows and actual sample JSON. Hidden tensor sidecars stay on the instance. Measured reports and result archives are kept outside Git publication.

## Sampling and evaluation

All GSM8K results use the pinned train split. The first 16 pinned question IDs form the legacy set. The remaining pinned IDs are divided in order into 40 exploration and 44 confirmation questions. WikiText uses the pinned validation split. A single-equals article heading identifies the statistical unit, and repeated normalized titles share a unit. Legacy article units are excluded from both new partitions. Eligible new articles contribute one row each. The independent article supply yields 40 exploration and 19 confirmation units. Solution recovery masks only editable answer tokens. Masked reference IDs are used to form labels and are excluded from probe construction.

Full Monte Carlo shares actual candidate forwards across nested sample-count readings. Batch size depends on total device memory. Probability mixtures use the full vocabulary online at masked positions. Candidate traces retain only selected token IDs and scalar margins or probabilities. Probe-induced mutual information measures sensitivity to the sampled context. Strict context probes keep current masks fixed. Grouped probes apply each score only to its protected group. Random global context perturbation is the default strict context probe. Local and confidence-weighted variants are evaluated as separate families.

AUROC and average precision pool score ties. Report both pooled and per-state macro estimates. Risk–coverage retains the lowest estimated risks and uses the expected error within a tie. Confidence calibration is evaluated for the model error-probability baseline and explicitly trained logistic models. Bootstrap intervals resample original questions or articles, keeping ratios, positions and seeds together. Paired differences use identical scored token sets. Exploration is used for method selection and fitting. Confirmation rows are kept out of that selection and fitting.

## Covariance and generation

The side path reuses native deterministic block inputs, never replaces generation logits and checks deterministic equivalence. Composite attention keeps the covariance among a row’s softmax outputs under independent score perturbations. The SwiGLU correction retains the shared input contribution to its two branches. Logit/value and cross-token covariances remain outside the diagonal approximation. Layer-local empirical residual correction uses the same Monte Carlo draws as its diagnostic reference. Tangent experiments record the native math-SDPA JVP or explicitly labeled central finite differences. [PyTorch forward-mode API](https://docs.pytorch.org/docs/2.8/generated/torch.func.jvp.html)

Generation verifies the zero-fusion trajectory against the pinned official generator. Interventions protect the prompt, mask each probed target in its own group, rerun the changed context and preserve each step’s net unmask budget. The pilot starts with one middle-step intervention and a 10% remask ratio. Official confidence, same-budget random, entropy and margin baselines are retained. A normal-denoising forward budget control reports measured calls and candidate rows separately. An arithmetic verifier labels only explicit numeric equalities it can evaluate. Other reasoning steps are recorded as unknown. [Pinned official generator](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py)
