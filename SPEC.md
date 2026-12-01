# Research Specification — Latent Reasoning Recoverability

**Experiment ID:** LRR-001
**Version:** 1.0
**Type:** Mechanistic interpretability, linear probing, inference-time experimentation
**Primary objective:** Establish empirical evidence for pursuing or rejecting activation-based reasoning recoverability prediction.

## Development calibration

Use the pinned Qwen3-4B model on the same 24 level-4 and level-5 MATH-500 training problems in both arms. Draw four independently seeded originals per problem at each thinking cap, 1,024 and 2,048 tokens. In each arm reserve 64 tokens for the boxed final answer and force the answer phase when thinking reaches its cap. Prefill the opening box after thinking closes and record its tokens separately from sampled output.

Qualify capped generation and exact-prefix continuations with a separate Modal smoke run. Rank the two arms by distinct all-failed problems supplying a valid incorrect answer and an eligible checkpoint per generated token. On the higher-yield arm, check eight independent continuations per prefix at checkpoint 256 for up to six deterministically sampled distinct problems. Each continuation shares the original arm's total thinking budget and separate answer cap. Report generation costs and the observed recovery categories before considering a larger pilot. The comparison measures recovery under the capped policy in the selected training cohort. The held-out approval requirements below still apply.

---

# 1. Research motivation

In reinforcement learning with verifiable rewards (RLVR), a student model may generate multiple unsuccessful trajectories for a given problem.

When all four trajectories receive zero rewards, their group-relative advantages are zero, eliminating the reward-driven learning signal from GRPO.

However, these unsuccessful trajectories may represent fundamentally different internal states:

- Recoverable reasoning errors.
- Systematic reasoning errors.
- Insufficient exploration.
- Missing knowledge or capabilities.
- Premature commitment to incorrect solutions.

The objective is to investigate whether these differences are reflected in the student's intermediate activations.

## 1.1 Primary research question

Can residual stream activations extracted from incomplete reasoning trajectories predict the probability of reaching a correct answer through additional independent continuations?

## 1.2 Secondary research questions

1. Can residual stream activations predict prefix consistency?
2. Which transformer layers contain the strongest predictive information?
3. At what reasoning depth does recoverability become predictable?
4. Do activations provide incremental predictive information beyond entropy and self-certainty?
5. Can activations distinguish trajectories with different recoverability probabilities for the same problem?
6. Can the probe reduce the inference cost of estimating recoverability through repeated sampling?

## 1.3 Hypotheses

**H1 — Linear decodability**

Recoverability is linearly decodable from intermediate residual stream activations.

**H2 — Incremental information**

Residual stream activations outperform, or provide additional predictive information beyond, token entropy, self-certainty and problem-level difficulty features.

**H3 — Trajectory specificity**

Activations encode trajectory-specific recoverability information rather than merely representing the difficulty of the underlying question.

**H4 — Temporal emergence**

The predictive signal changes across reasoning depths and transformer layers.

## 1.4 Scope restrictions

The experiment must not perform:

- GRPO training.
- On-policy distillation.
- Teacher model inference.
- Model weight updates.
- Activation steering.
- Modification of generated reasoning trajectories.

Only linear probes are trained.

Activation steering and training intervention selection are subsequent experiments, contingent on positive results.

---

# 2. Experimental architecture

The experiment consists of seven independently executable stages.

1. Dataset preparation and deterministic splitting.
2. Independent student rollout generation.
3. Identification of all-failed rollout groups.
4. Prefix construction and activation extraction.
5. Independent continuation generation and verification.
6. Linear probe training and statistical evaluation.
7. Report generation and research decision.

All stages must support resumability, artifact validation, deterministic identifiers and independent execution.

The coding agent must implement this specification before launching expensive GPU workloads.

---

# 3. Infrastructure and technology stack

## 3.1 Local orchestration server

Available resources:

- 16 GB system RAM.
- Authenticated Modal CLI.
- Authenticated Hugging Face CLI.
- Internet access.
- Python development environment.

Local responsibilities:

- Configuration management.
- Modal job orchestration.
- Dataset metadata preparation.
- Experiment state management.
- Probe training where memory permits.
- Statistical analysis.
- Report generation.

The local server must not load the student model weights.

Target peak local RAM consumption: below 12 GB.

## 3.2 Modal GPU infrastructure

Default configuration:

| Parameter | Value |
|---|---|
| GPU | A100-80GB |
| GPUs per worker | 1 |
| CPU allocation | 4–8 cores |
| Container RAM | 32 GB |
| Initial concurrency | 1 GPU worker |
| Maximum concurrency | 4 GPU workers, configurable |
| Precision | BF16 |
| Inference mode | Enabled |
| Gradient computation | Disabled |

Alternative GPU types, such as L40S, may be evaluated after the initial correctness and memory smoke tests.

GPU workers should be persistent across multiple inference requests to avoid repeatedly loading the model.

Each worker must report:

- GPU model.
- Peak allocated and reserved CUDA memory.
- Model loading time.
- Generated tokens.
- Prefill tokens.
- Generation throughput.
- Wall-clock duration.
- Retry count.
- Estimated compute expenditure.

## 3.3 Python dependencies

Use Python 3.11 and uv for dependency management.

Required packages:

| Package | Responsibility |
|---|---|
| modal | Remote GPU execution |
| torch | Model execution |
| transformers | Model loading and generation |
| accelerate | Device placement if required |
| nnsight | Activation tracing |
| huggingface-hub | Model and dataset downloads |
| datasets | Dataset loading |
| math-verify | Mathematical answer verification |
| numpy | Activation storage and numerical operations |
| scipy | Statistical analysis |
| scikit-learn | Linear probes and metrics |
| pandas | Tabular analysis |
| pyarrow | Parquet storage |
| pydantic | Configuration and schema validation |
| pyyaml | Experiment configuration |
| pytest | Automated tests |
| matplotlib | Figures |
| seaborn | Statistical visualizations |
| joblib | Probe serialization |
| psutil | Resource monitoring |
| typer | Command-line interface |
| jinja2 | HTML report generation |

Resolve mutually compatible versions during infrastructure setup.

Commit the resulting `uv.lock` file. Pin the dependency versions used by Modal containers.

Do not assume that the latest versions of NNsight, PyTorch and Transformers are mutually compatible.

## 3.4 Persistent storage

Create two Modal Volumes:

- `lrr-model-cache`: Hugging Face model and tokenizer cache.
- `lrr-experiment-data`: Experiment configurations, rollout data, activations, labels, trained probes and reports.

Mount volumes at `/cache` and `/artifacts`.

Configure `HF_HOME` to use the persistent model cache.

Hugging Face credentials, if required, must be passed through Modal Secrets. Local CLI authentication should not be assumed to propagate into remote containers.

Never log authentication tokens.

Each worker must write to a unique shard path. Commit completed shards and reload volumes before dependent stages consume them.

---

# 4. Student model configuration

## 4.1 Primary model

Model: `Qwen/Qwen3-4B`

Expected architecture:

- 36 transformer layers.
- Residual stream dimension: 2560.
- Native reasoning mode.
- BF16 inference.

Read architecture parameters from the downloaded model configuration rather than hardcoding them.

Pin the exact Hugging Face model revision.

## 4.2 Generation configuration

| Parameter | Value |
|---|---:|
| Thinking mode | True |
| Sampling | Enabled |
| Temperature | 0.6 |
| Top-p | 0.95 |
| Top-k | 20 |
| Min-p | 0 |
| Maximum generated tokens | 4096 |
| Initial rollouts per problem | 4 |
| Continuations per prefix | 8 |
| Global experiment seed | 42 |

Use the native Qwen chat template.

Prompt:

"Solve the following mathematical problem. Reason step by step and provide your final answer in LaTeX boxed notation.

Problem: [problem_text]"

Do not include reference solutions, expected answers, difficulty labels or hints in the generation prompt.

The generation configuration must remain identical across original rollouts and regenerated continuations, except for the available remaining token budget and independently assigned seeds.

## 4.3 Token budget

The initial maximum generated-token budget is 4096.

For a prefix containing `t` generated tokens, a continuation receives a maximum of `4096 - t` additional tokens.

This keeps the overall generation budget comparable between original and regenerated trajectories.

If pilot truncation rates are excessive, evaluate an increased budget of 8192 tokens before locking the main experiment configuration.

Do not silently increase the generation budget after examining held-out results.

## 4.4 Fallback model

If Qwen3-4B produces insufficient all-failed groups, evaluate `Qwen/Qwen3-1.7B` as a separate experiment.

Select any fallback model using development data only.

Do not combine activations or primary results from different model architectures.

---

# 5. Dataset preparation

## 5.1 Dataset

Hugging Face dataset: `HuggingFaceH4/MATH-500`

Expected dataset size: 500 mathematical problems.

Load the official test split and pin its revision.

Required fields:

- Problem text.
- Reference answer.
- Reference solution, when available.
- Subject.
- Difficulty level.
- Original dataset identifier, when available.

Assign each problem a stable identifier derived from the dataset revision and normalized problem text.

Reference solutions are retained for auditing only.

## 5.2 Experimental splits

Create deterministic problem-level splits before generating rollouts.

| Split | Problems | Purpose |
|---|---:|---|
| Training | 300 | Probe fitting |
| Validation | 100 | Hyperparameter and layer selection |
| Held-out test | 100 | Final evaluation |

Stratify by subject and difficulty where feasible.

Use the first 100 selected training problems for the initial pilot.

Smoke-test problems must be drawn exclusively from the training split.

All trajectories, prefixes and continuations originating from the same problem must remain in the same split.

The held-out test split must not influence model selection, feature selection, thresholds, checkpoint selection or hyperparameter tuning.

## 5.3 Dataset integrity checks

Validate:

- Exactly 500 unique problems.
- Nonempty problem texts and reference answers.
- No duplicated problem identifiers.
- No overlap between splits.
- Successful loading of dataset metadata.
- Persistent dataset revision and content hashes.

Save:

- `dataset_manifest.json`
- `problems.parquet`
- `splits.json`

---

# 6. Original rollout generation

Generate four independent trajectories for every selected problem.

The four trajectories must be sampled independently from the same original prompt.

Do not share generated reasoning prefixes between the original four rollouts.

This preserves the independent exploration property motivating the GRPO research question.

## 6.1 Rollout verification

Use Math-Verify for semantic mathematical answer verification.

Extract the final answer from the final response, not from intermediate reasoning whenever the model provides explicit reasoning and final-answer boundaries.

Every rollout must receive one of the following statuses:

| Status | Definition |
|---|---|
| CORRECT | Verified mathematically equivalent to gold |
| INCORRECT | Valid extracted answer, not equivalent to gold |
| NO_ANSWER | Completed output without extractable answer |
| TRUNCATED | Token budget reached before normal completion |
| VERIFIER_ERROR | Verification failed internally |
| INFRA_ERROR | Generation failed due to infrastructure |

CORRECT receives reward 1.

INCORRECT, NO_ANSWER and TRUNCATED receive reward 0 under the outcome verifier, but retain their separate statuses.

VERIFIER_ERROR and INFRA_ERROR are missing observations, not incorrect answers. Retry or exclude them according to the failure policy.

## 6.2 Cohort construction

**Primary cohort:**

Problems for which all four original rollouts receive zero rewards, with no unresolved infrastructure or verifier errors.

For the primary reasoning analysis, select valid, completed incorrect trajectories within these groups.

**Secondary cohort:**

All valid incorrect trajectories, including those from groups where another trajectory succeeded.

The secondary cohort tests whether findings generalize beyond the zero-advantage regime.

Report truncation and missing-answer cases separately.

Do not discard these cases without reporting their frequency.

## 6.3 Rollout record schema

Store each original rollout with:

- `run_id`
- `problem_id`
- `split`
- `rollout_id`
- `seed`
- `prompt_token_ids`
- `generated_token_ids`
- `generated_text`
- `generated_token_count`
- `extracted_answer`
- `verification_status`
- `reward`
- `finish_reason`
- `generation_duration`
- `model_revision`
- `generation_config_hash`

Token IDs are the authoritative representation of trajectories.

Save to `rollouts/shard_*.parquet`.

---

# 7. Prefix construction

## 7.1 Primary prefix checkpoints

Construct prefixes at the following generated-token positions:

- 128 tokens.
- 256 tokens.
- 512 tokens.

Only include checkpoints that occur before the original trajectory terminates and before the explicit final-answer section begins.

The first generated token is position 1.

If a trajectory is shorter than a checkpoint, mark that checkpoint unavailable.

Never pad a short trajectory to fabricate a checkpoint.

Fixed token positions are the primary evaluation condition because they do not require knowledge of the eventual trajectory length.

## 7.2 Secondary prefix checkpoints

Additionally investigate relative checkpoints at:

- 25% of the completed trajectory.
- 50% of the completed trajectory.
- 75% of the completed trajectory.

These checkpoints are retrospective and are intended to connect the experiment with the Prefix Consistency paper.

Relative checkpoints must be analyzed separately from fixed checkpoints because their location depends on future trajectory length.

The 75% checkpoint must not be described as an online prediction mechanism.

Relative checkpoints should be enabled only after the primary fixed-checkpoint pipeline has passed validation.

## 7.3 Exact prefix reconstruction

Construct each input as:

`original_prompt_token_ids + generated_token_ids[:checkpoint]`

Do not:

- Decode and re-tokenize the prefix.
- Reapply the chat template.
- Add a new assistant message.
- Append new reasoning instructions.
- Insert additional EOS or reasoning delimiters.

Regeneration must continue directly from the existing token sequence.

## 7.4 Prefix schema

Each prefix record must contain:

- `prefix_id`
- `problem_id`
- `rollout_id`
- `checkpoint_type`
- `checkpoint_value`
- `generated_prefix_length`
- `input_token_length`
- `prefix_token_hash`
- `remaining_generation_budget`
- `activation_shard`
- `activation_row_index`
- `eligibility_status`

---

# 8. Activation extraction

## 8.1 Activation location

Extract the post-block residual stream from each transformer layer.

Specifically, capture the output of the complete decoder block after attention and MLP residual updates, before the final model normalization.

For Qwen3, inspect the native decoder layer structure to locate the appropriate module.

Do not confuse:

- Attention outputs.
- MLP outputs.
- Normalized residual states.
- KV-cache representations.
- Final language model logits.

Capture the residual vector corresponding to the last token of each prefix.

Expected shape for each prefix:

`[36, 2560]`

## 8.2 Extraction method

Use a separate teacher-forced forward pass over the exact prompt and prefix token IDs.

Use NNsight tracing to capture layer outputs.

For efficiency, multiple checkpoints from the same original trajectory may be extracted in one causal forward pass over the longest eligible prefix.

Before enabling this optimization, verify that the activation at an earlier checkpoint matches the activation obtained when forwarding only that shorter prefix.

Use inference mode and disable gradients.

Do not retain activations for every token of every trajectory.

Only save vectors at requested checkpoint positions.

## 8.3 Position indexing

If:

- `P` is the number of prompt tokens.
- `t` is the number of generated prefix tokens.

Then the zero-indexed absolute token position is:

`P + t - 1`

The implementation must correctly account for padding and attention masks when batching inputs.

Start with batch size 1 for extraction correctness tests.

## 8.4 Hook verification

Independently implement a reference extraction path using native PyTorch forward hooks.

For at least three sample prefixes:

1. Extract residual vectors using NNsight.
2. Extract the same vectors using native forward hooks.
3. Compare shape, dtype and numerical agreement.
4. Confirm that activation extraction does not change model output logits.

NNsight is the production extraction implementation. Native hooks are used as a validation reference.

Use tolerance-based comparisons appropriate for BF16, including cosine similarity and relative numerical error.

## 8.5 Activation storage

Store activation vectors as FP16 on disk and convert one layer at a time to FP32 during probe training.

Use sharded NumPy `.npy` files with memory-mapped reads.

Each activation shard must contain:

`[number_of_prefixes, number_of_layers, hidden_dimension]`

Maintain a separate Parquet index mapping prefix identifiers to shard locations.

Avoid concatenating all activations into memory on the local server.

Expected raw storage per Qwen3-4B prefix:

Approximately 180 KiB.

---

# 9. Ground-truth construction through regeneration

## 9.1 Independent continuation generation

For every eligible prefix, generate eight independent continuations from the exact prefix token sequence.

Assign each continuation a deterministic, unique seed derived from:

- Global seed.
- Problem ID.
- Original rollout ID.
- Prefix ID.
- Continuation index.

Use independent RNG streams or a verified equivalent sampling implementation.

Do not reset all continuations to the same RNG seed.

Do not include the original trajectory's suffix as one of the eight independent continuations.

Verify each complete reconstructed trajectory.

## 9.2 Label A — Reasoning recoverability

Define recoverability as the probability that a sampled continuation reaches a verifier-approved answer.

For a prefix with eight independent continuations:

`recoverability = successful_continuations / 8`

For example, if three continuations solve the problem:

`recoverability = 3/8 = 0.375`

Retain the underlying eight binary outcomes.

The empirical recovery rate is an estimate of a latent probability, not an exact ground-truth probability.

Zero successes in eight attempts does not prove that recovery is impossible.

## 9.3 Label B — Prefix consistency

Define prefix consistency as the probability that a regenerated continuation reproduces the mathematical answer of the original trajectory.

`prefix_consistency = equivalent_to_original_answer / 8`

Use mathematical equivalence rather than raw string equality.

Only compute this label when the original trajectory contains a valid extracted answer.

No-answer continuations count as non-reproductions.

Record unresolved comparison errors separately.

This definition measures answer stability, not reasoning similarity.

## 9.4 Joint outcome categories

For each continuation, record one of:

- Correct answer.
- Same incorrect answer as original.
- Different incorrect answer.
- No valid answer.

This allows systematic failures to be distinguished from diverse but unsuccessful exploration.

For a valid incorrect original trajectory, correctness and reproduction of the original answer must be mutually exclusive.

## 9.5 Label reliability check

Select at least 30 development prefixes for an additional reliability study.

Increase the number of independent continuations from 8 to 32.

Compare:

- Estimated recoverability at K=8 versus K=32.
- Estimated consistency at K=8 versus K=32.
- Rank correlation.
- Confidence intervals.
- Frequency of apparent zero-recoverability prefixes that recover with additional sampling.

This quantifies the noise introduced by limited continuation sampling.

---

# 10. Baseline feature extraction

All predictive features must be derived from information available at the selected prefix.

## 10.1 Entropy features

Compute Shannon entropy from the raw next-token probability distribution before sampling transformations.

At each prefix position, extract:

- Last-token predictive entropy.
- Mean entropy over the prefix.
- Standard deviation of entropy.
- Mean entropy over the last 32 tokens.
- Mean entropy over the last 64 tokens.
- Entropy trend.

Compute statistics from full-vocabulary logits using numerically stable FP32 operations.

Do not retain full logits on disk.

## 10.2 Self-certainty features

Implement Intuitor's self-certainty using the KL divergence from the uniform vocabulary distribution to the model distribution:

`D_KL(U || p_model)`

Compute:

- Mean prefix self-certainty.
- Last-position self-certainty.
- Self-certainty over the last 32 tokens.

Do not confuse this quantity with `D_KL(p_model || U)`, which is directly related to entropy.

## 10.3 Likelihood features

Compute:

- Mean sampled-token log probability.
- Minimum sampled-token log probability.
- Mean negative log-likelihood.
- Last-position maximum token probability.
- Probability margin between the two highest-probability tokens.

## 10.4 Structural features

Include:

- Generated prefix length.
- Prompt token length.
- Repeated token or n-gram frequency.
- Reasoning delimiter status.

Dataset subject and difficulty may be included in a separately identified metadata-assisted baseline, but not in the primary online baseline.

## 10.5 Question-only activation baseline

Extract residual stream activations from the final prompt token before the model generates its reasoning.

Train a linear probe on these representations.

This controls for the possibility that the recoverability probe merely identifies easy or difficult problems.

## 10.6 Forbidden features

The prediction pipeline must not access:

- Reference answer.
- Reference solution.
- Original trajectory suffix.
- Future trajectory tokens.
- Regenerated continuation outcomes.
- Final original rollout length in the fixed-checkpoint condition.
- Other information unavailable at prediction time.

Original failure status may determine cohort membership, but must not be treated as a predictive feature.

---

# 11. Linear probe implementation

## 11.1 Selected model

Use L2-regularized logistic regression.

For layer `l` and activation vector `h`:

`p_recovery = sigmoid(w_l · h + b_l)`

This model predicts the probability that a single additional continuation will reach a correct answer.

Train a separate probe for prefix consistency.

Do not use neural network classifiers or nonlinear feature transformations in the primary experiment.

## 11.2 Training against sampled probabilities

Each prefix has:

- `s`: number of successful continuations.
- `f`: number of unsuccessful continuations.
- `K = s + f`.

Fit the probe using binomial negative log-likelihood.

For a predicted probability `p`:

`loss = -s log(p) - f log(1-p)`

Implement this with scikit-learn logistic regression by representing each prefix as at most two weighted observations:

- Positive observation with sample weight `s`.
- Negative observation with sample weight `f`.

Omit observations with zero weight.

This avoids duplicating high-dimensional activation vectors eight times.

Use the same approach for prefix consistency.

Do not convert recoverability into an arbitrary binary label such as recoverability greater than 0.5.

## 11.3 Hyperparameters

| Parameter | Value |
|---|---|
| Solver | lbfgs |
| Regularization | L2 |
| Maximum iterations | 2000 |
| Random seed | 42 |
| Class weighting | None |
| Feature scaling | StandardScaler |
| Regularization search | C = 0.0001, 0.001, 0.01, 0.1, 1, 10 |

Fit feature normalization using training data only.

Select regularization strength using validation log loss.

Do not balance classes artificially in the primary probability estimation task because it can distort probability calibration.

## 11.4 Layer-wise probing

Train a separate probe for every transformer layer and fixed checkpoint.

For Qwen3-4B:

- 36 layers.
- 3 primary checkpoints.
- 108 layer/checkpoint combinations.
- 2 prediction targets.

Relative-checkpoint probes are a separate secondary analysis.

Select the best primary layer/checkpoint combination using validation data, then evaluate that frozen selection on the held-out test split.

All-layer test heatmaps may be reported as exploratory analysis, but must not be used to select the reported primary result.

## 11.5 Probe variants

| ID | Inputs |
|---|---|
| B0 | Training-set base-rate probability |
| B1 | Structural features |
| B2 | Entropy features |
| B3 | Self-certainty features |
| B4 | Likelihood features |
| B5 | Question-only activation |
| B6 | All cheap behavioral features |
| B7 | Cheap features + question-only activation |
| P1 | Prefix residual activation |
| P2 | Prefix residual activation + cheap features |
| P3 | Prefix residual activation + cheap features + question-only activation |

The principal comparison is P3 versus B7.

This tests whether the prefix activation contains additional information after controlling for observable confidence and problem-level representations.

Also report P1 independently to establish standalone linear decodability.

## 11.6 Probe artifacts

For every fitted probe, save:

- Layer.
- Checkpoint.
- Feature names.
- Model coefficients.
- Intercept.
- Feature scaling parameters.
- Regularization strength.
- Training sample count.
- Validation metrics.
- Convergence status.
- Configuration hash.

Save serialized probes and portable coefficient arrays.

For possible future steering experiments, retain the coefficients transformed back into the original activation coordinate system.

These coefficients are candidate intervention directions, not established causal steering vectors.

---

# 12. Statistical evaluation

## 12.1 Primary metric

Use held-out continuation-level negative log-likelihood.

It directly evaluates whether predicted recovery probabilities correspond to observed continuation outcomes.

The primary effect size is the improvement in test log loss of P3 over B7.

## 12.2 Secondary metrics

Report:

- AUROC.
- Area under the precision-recall curve.
- Brier score.
- Calibration error.
- Spearman correlation with empirical recovery rate.
- Within-problem pairwise ranking accuracy.

AUROC and other classification metrics should be calculated against individual continuation outcomes using the corresponding prefix probability.

Account for the fact that multiple continuations share the same prefix.

Report both continuation-weighted and problem-weighted summaries.

## 12.3 Confidence intervals

Use problem-level clustered bootstrap resampling.

Perform 2000 bootstrap iterations.

Resample complete problems, retaining their associated trajectories, prefixes and continuations.

Report 95% confidence intervals for each primary metric and paired differences between probe and baseline.

Do not treat eight continuations from the same prefix as eight independent activation observations.

## 12.4 Within-problem discrimination

This is a critical scientific control.

For a single problem and checkpoint, compare two failed trajectories with different empirical recoverability rates.

Determine whether the probe assigns a higher probability to the more recoverable trajectory.

For example:

Trajectory A: 6/8 successful continuations.
Trajectory B: 0/8 successful continuations.

A useful trajectory-specific probe should rank A above B.

Calculate pairwise ranking accuracy across eligible same-problem comparisons.

Exclude tied empirical recovery rates from this ranking metric.

Bootstrap by problem.

This determines whether the probe captures reasoning-state information beyond problem difficulty.

## 12.5 Negative controls

Run at least 20 training-label permutation tests at the selected layer/checkpoint.

Permute outcome records at the prefix level within appropriate checkpoint strata.

Also test random directions or random features with comparable dimensionality.

Fit all negative controls without accessing test labels.

Their purpose is to identify leakage, overfitting or spurious high-dimensional correlations.

## 12.6 Prefix consistency versus recoverability

Analyze the joint distribution of both empirical labels.

Report:

- Correlation between consistency and recoverability.
- Frequency of high consistency and low recovery.
- Frequency of low consistency and low recovery.
- Frequency of low consistency and high recovery.
- Whether the consistency probe also predicts recovery.
- Whether the recovery probe contains predictive information beyond the predicted consistency score.

The experiment must not assume that inconsistent reasoning is recoverable.

---

# 13. Exploratory inference-efficiency evaluation

After fitting the recoverability probe, simulate a fixed-budget continuation allocation policy using held-out data.

Compare:

1. Random prefix selection.
2. Entropy-based prefix selection.
3. Self-certainty-based prefix selection.
4. Combined behavioral baseline.
5. Activation-based recoverability prediction.
6. Behavioral + activation-based prediction.

Assign additional continuations to the prefixes with the highest predicted recoverability.

Use an identical generated-token budget across policies.

Report:

- Successful continuations per 1000 generated tokens.
- Correctly recovered problems.
- Additional inference tokens consumed.
- Improvement over random allocation.
- Activation-extraction and probe overhead.
- Performance relative to additional independent rollouts from the original prompt.

If the offline replay cannot fairly account for different continuation lengths, report that limitation and perform a prospective replay on a small development subset.

This evaluation is not a GRPO training experiment. It tests inference allocation utility only.

---

# 14. Repository structure

Implement the following project structure:

**Root files**

- `README.md`
- `SPEC.md`
- `pyproject.toml`
- `uv.lock`
- `modal_app.py`
- `.env.example`
- `.gitignore`
- `Makefile`

**Configuration**

- `configs/smoke.yaml`
- `configs/pilot.yaml`
- `configs/full.yaml`

**Source package: `src/lrr/`**

- `config.py` — Configuration validation.
- `dataset.py` — Dataset loading and splitting.
- `model.py` — Model and tokenizer loading.
- `generation.py` — Independent token generation.
- `verifier.py` — Answer extraction and verification.
- `cohorts.py` — Failure-group selection.
- `prefixes.py` — Exact prefix reconstruction.
- `activations.py` — NNsight tracing.
- `reference_hooks.py` — Independent hook validation.
- `features.py` — Entropy, self-certainty and likelihood.
- `continuations.py` — Prefix regeneration.
- `labels.py` — Recoverability and consistency labels.
- `storage.py` — Sharded artifact storage.
- `probes.py` — Probe training.
- `metrics.py` — Statistical evaluation.
- `bootstrap.py` — Clustered confidence intervals.
- `allocation.py` — Inference allocation simulation.
- `reporting.py` — Report generation.
- `gates.py` — Automated stage verification.
- `telemetry.py` — Cost and resource tracking.
- `cli.py` — Command-line interface.

**Testing**

- `tests/test_dataset.py`
- `tests/test_verifier.py`
- `tests/test_prefixes.py`
- `tests/test_activations.py`
- `tests/test_sampling.py`
- `tests/test_labels.py`
- `tests/test_probe.py`
- `tests/test_leakage.py`
- `tests/test_storage.py`
- `tests/test_pipeline.py`

**Artifacts**

Each run must use a separate artifact namespace keyed by `run_id`.

---

# 15. Command-line interface

Expose a unified CLI named `lrr`.

Required commands:

- `lrr doctor` — Verify local infrastructure.
- `lrr prepare` — Prepare dataset and splits.
- `lrr smoke` — Run all smoke tests.
- `lrr generate` — Generate original trajectories.
- `lrr select-cohort` — Select failure groups.
- `lrr extract` — Extract activations and baseline features.
- `lrr regenerate` — Generate independent continuations.
- `lrr label` — Construct outcome labels.
- `lrr train-probes` — Train linear probes.
- `lrr evaluate` — Evaluate frozen probes.
- `lrr report` — Generate final reports.
- `lrr status` — Inspect run progress.
- `lrr validate` — Validate artifacts and gate status.
- `lrr resume` — Resume incomplete stages.

All commands must accept:

- `--config`
- `--run-id`

Expensive GPU commands must additionally support:

- `--dry-run`
- `--max-gpu-hours`
- `--max-generated-tokens`
- `--max-concurrency`
- `--resume`

Implement Modal remote functions for:

- Model initialization.
- Original rollout generation.
- Activation extraction.
- Prefix regeneration.
- GPU smoke tests.

Use native Modal execution patterns and document the exact `modal run` invocation for each remote entrypoint.

The full experiment must not execute automatically as part of an installation or unit-test command.

---

# 16. Verifiable implementation gates

Each gate must produce a machine-readable validation report containing:

- Gate identifier.
- PASS, FAIL, BLOCKED or INCONCLUSIVE.
- Timestamp.
- Tests executed.
- Expected values.
- Observed values.
- Artifact paths.
- Failure reasons.
- Resource usage where relevant.

A failed prerequisite gate must block subsequent expensive stages.

## G0 — Infrastructure validation

**Objective:** Establish reproducible local and remote execution environments.

Tests:

- Python environment initializes.
- Locked dependencies install.
- Modal CLI authentication works.
- Hugging Face dataset access works.
- GPU container initializes.
- CUDA is available.
- Persistent volume read/write succeeds.
- Model cache survives container restart.
- Secrets are not present in logs.

Acceptance:

- All infrastructure tests pass.
- Package versions and GPU metadata are recorded.

Artifact: `gates/G0_infrastructure.json`

## G1 — Dataset and verifier validation

**Objective:** Establish trustworthy dataset ingestion and rewards.

Tests:

- Dataset contains 500 unique problems.
- Train/validation/test splits do not overlap.
- Math-Verify recognizes equivalent fractions, decimals and mathematical expressions.
- Incorrect answers fail verification.
- Empty outputs receive NO_ANSWER.
- Verification errors are not mapped to incorrect answers.
- Final-answer extraction does not accidentally select intermediate reasoning answers.

Run at least 30 manually auditable verification fixtures.

Acceptance:

- All deterministic fixtures pass.
- Any ambiguous mathematical grading cases are documented.

Artifact: `gates/G1_verifier.json`

## G2 — Independent rollout validation

**Objective:** Verify correct stochastic generation and outcome logging.

Smoke workload:

- 5 training problems.
- 4 independent rollouts per problem.
- Reduced token budget for infrastructure testing.

Tests:

- Correct number of rollout records.
- Unique deterministic rollout identifiers.
- Distinct continuation seeds.
- Identical prompt tokens within each rollout group.
- Same-seed reproducibility under the same execution configuration.
- Sampling produces variation for a suitable nondegenerate test prompt.
- No reference answers in prompts.
- Correct finish-reason handling.

Acceptance:

- 20 original rollout records produced.
- No unresolved infrastructure errors.
- All generation invariants pass.

Artifact: `gates/G2_rollouts.json`

## G3 — Prefix and activation integrity

**Objective:** Verify that recorded activations correspond to the intended reasoning states.

Tests:

- Prefix token IDs exactly match original token slices.
- Position indexing is correct.
- Activation shape matches model configuration.
- All saved activation values are finite.
- NNsight outputs agree with native PyTorch hook outputs.
- Earlier-prefix activations agree with corresponding positions in a longer causal forward pass.
- Hooks do not alter inference logits.
- Saved and reloaded activations match within storage precision.
- No future tokens enter the activation extraction input.

Proposed numerical acceptance:

- Cosine similarity of corresponding residual vectors at least 0.999.
- Relative numerical error within a documented BF16 tolerance.

Acceptance:

- All indexing, causality and storage checks pass.
- No uninvestigated activation mismatch.

Artifact: `gates/G3_activations.json`

## G4 — Continuation and label integrity

**Objective:** Verify recovery and consistency labels.

Tests:

- Each prefix receives exactly K independent continuations unless explicitly marked incomplete.
- Regeneration uses the original prefix tokens unchanged.
- No chat-template duplication occurs.
- Regenerated continuations respect the remaining token budget.
- The original suffix is excluded from independent samples.
- Recovery labels equal verified success counts divided by valid continuation count.
- Consistency labels equal answer-equivalence counts divided by valid continuation count.
- Correctness and wrong-answer reproduction are mutually exclusive.

Synthetic fixture:

Original answer is 17; reference answer is 42.

Eight continuations contain:

- Three correct answers of 42.
- Four reproductions of 17.
- One different wrong answer.

Expected:

- Recoverability: 0.375.
- Prefix consistency: 0.5.

Acceptance:

- All synthetic and real-data integrity tests pass.

Artifact: `gates/G4_labels.json`

## G5 — Pilot feasibility and resource validation

**Objective:** Determine whether the proposed model and dataset provide sufficient informative failures.

Pilot workload:

- 100 training problems.
- 4 original rollouts per problem.
- Three fixed checkpoints.
- Eight continuations per eligible prefix.

For the initial end-to-end smoke run, use a smaller continuation count of two. Do not include those smoke results in the primary analysis.

Measure:

- Overall student accuracy.
- Number of all-failed groups.
- Number of eligible failed prefixes.
- Recovery outcome distribution.
- Truncation rate.
- Verification error rate.
- GPU memory.
- GPU throughput.
- Estimated full experiment cost.
- Local RAM consumption.

Proposed feasibility criteria:

- At least 10 distinct all-failed problems in the 100-problem pilot.
- Nondegenerate recovery labels.
- Truncation rate below 10%, or a documented mitigation.
- No unresolved infrastructure or grading errors.
- Local peak RAM below 12 GB.

If insufficient failures are observed, evaluate the fallback student using development problems.

If recovery outcomes are nearly always zero, investigate whether the tasks are beyond the model's capabilities or whether sampling and token limits are inappropriate.

A failed feasibility gate is not evidence against linear decodability.

Artifact: `gates/G5_pilot.json`

## G6 — Probe and leakage validation

**Objective:** Verify the statistical learning implementation.

Tests:

- Train and test problem IDs are disjoint.
- No prefix from a held-out problem appears in training.
- Feature scaling uses training observations only.
- Hyperparameter selection uses validation data only.
- Weighted logistic training matches explicitly expanded binary observations.
- Synthetic linearly separable data produces high predictive performance.
- Synthetic random-label data produces chance-level held-out discrimination.
- Probe outputs are finite probabilities.
- All selected probes converge.

Acceptance:

- All leakage and mathematical correctness tests pass.
- A frozen analysis manifest is generated before held-out evaluation.

Artifact: `gates/G6_probes.json`

## G7 — Scientific evidence gate

**Objective:** Evaluate the mechanistic interpretability research hypothesis.

Minimum proposed evidence requirements:

- At least 20 distinct held-out all-failed problems.
- Both successful and unsuccessful continuation outcomes represented across multiple held-out problems.
- Enough same-problem trajectory comparisons to assess trajectory-specific discrimination.
- Valid problem-clustered confidence intervals.

If these requirements are not met, label the result INCONCLUSIVE due to inadequate statistical support.

Evaluate the preselected primary probe and baseline.

The research decision must follow Section 19.

Artifact: `gates/G7_evidence.json`

## G8 — Reproducibility and reporting

**Objective:** Ensure another researcher can inspect and reproduce the findings.

Tests:

- All preceding gate reports are present.
- Dataset and model revisions are recorded.
- Locked dependencies are present.
- Run manifests and configuration hashes are present.
- No missing required report tables.
- No missing primary plots.
- Metrics recompute from saved predictions and labels.
- Resource and cost information is available.
- The final report explicitly identifies exploratory versus primary results.

Acceptance:

- A complete report can be regenerated without rerunning GPU inference.

Artifact: `gates/G8_reproducibility.json`

---

# 17. Experiment execution profiles

## 17.1 Smoke profile

Purpose: Infrastructure and implementation correctness.

| Parameter | Value |
|---|---|
| Problems | 5–10 training problems |
| Original rollouts | 4 |
| Prefix checkpoints | 32, 64, 128 |
| Continuations | 2 |
| Token budget | Reduced |
| GPU concurrency | 1 |

Smoke results must not be interpreted as scientific evidence.

## 17.2 Pilot profile

Purpose: Validate feasibility and estimate signal.

| Parameter | Value |
|---|---|
| Problems | 100 training problems |
| Original rollouts | 4 |
| Prefix checkpoints | 128, 256, 512 |
| Continuations | 8 |
| Token budget | 4096 |
| Layers | All |
| GPU concurrency | 1–2 |

Use grouped cross-validation within the pilot training problems for preliminary probe performance estimates.

Pilot results may inform the final configuration but are not held-out evidence.

## 17.3 Full profile

Purpose: Final scientific evaluation.

| Parameter | Value |
|---|---|
| Problems | 500 |
| Original rollouts | 4 |
| Prefix checkpoints | 128, 256, 512 |
| Continuations | 8 |
| Layers | All |
| Model revision | Frozen after pilot |
| GPU concurrency | Up to 4 |
| Bootstrap iterations | 2000 |

Reuse pilot artifacts only when model revision, token budget, sampling configuration and artifact schemas exactly match the frozen configuration.

Enable relative-checkpoint experiments as a separate optional workload.

---

# 18. Required reports and visualizations

Generate both `report.md` and `report.html`.

Additionally export the underlying plot data as CSV or Parquet.

## Report A — Experimental setup

Include:

- Research hypotheses.
- Model architecture.
- Model and dataset revisions.
- Dependency versions.
- Prompt template.
- Sampling parameters.
- Hardware configuration.
- Dataset splits.
- Actual workload.
- Deviations from the original specification.

## Report B — Dataset and rollout analysis

Include:

- Accuracy by subject and difficulty.
- Distribution of 0/4, 1/4, 2/4, 3/4 and 4/4 successful groups.
- Number of original rollouts.
- Failure-type distribution.
- Generated trajectory-length histogram.
- Eligible prefix counts by checkpoint.
- Cohort exclusions and reasons.

## Report C — Prefix outcome analysis

Required figures:

1. Recoverability distribution at each checkpoint.
2. Prefix consistency distribution at each checkpoint.
3. Joint recoverability-consistency scatterplot or density plot.
4. Continuation outcome composition by checkpoint.
5. K=8 versus K=32 recovery reliability comparison.
6. Within-problem recoverability variance.

## Report D — Linear probing results

Required figures:

1. Layer-by-checkpoint AUROC heatmap for recoverability.
2. Layer-by-checkpoint log-loss heatmap for recoverability.
3. Corresponding heatmaps for prefix consistency.
4. Layer-wise performance curves.
5. Probe versus baseline comparison with confidence intervals.
6. Precision-recall curves.
7. ROC curves.
8. Calibration reliability diagrams.
9. Within-problem pairwise ranking comparison.
10. Regularization and probe convergence diagnostics.

The primary result table must contain:

| Model | Test log loss | AUROC | AUPRC | Brier | Within-problem ranking |
|---|---|---|---|---|---|

Populate the table for all baseline and probe variants.

Report paired confidence intervals for improvements over the strongest relevant baseline.

## Report E — Qualitative trajectory analysis

Select representative examples using predefined categories rather than cherry-picking successes.

Include:

- High recoverability and low consistency.
- Low recoverability and high consistency.
- Low recoverability and low consistency.
- Cases where the probe confidently predicts recovery but fails.
- Cases where the probe underestimates recovery.
- Cases where entropy and the probe disagree.

For each example, show:

- Problem.
- Original trajectory.
- Prefix checkpoint.
- Empirical continuation outcomes.
- Predicted recoverability.
- Predicted consistency.
- Relevant confidence metrics.

## Report F — Compute and efficiency

Include:

- Original generation tokens.
- Continuation generation tokens.
- Activation extraction prefill tokens.
- GPU hours.
- GPU memory usage.
- Wall-clock duration.
- Storage consumption.
- Local RAM consumption.
- Estimated and actual costs where available.
- Successes per additional inference token.
- Activation probe inference overhead.

Clearly distinguish estimated charges from billed expenditure.

## Report G — Research conclusion

The final report must answer:

1. Is recoverability linearly decodable?
2. Does the signal exceed cheap confidence baselines?
3. Does it remain useful after controlling for problem difficulty?
4. Which layers and reasoning depths contain the strongest signal?
5. Does the signal improve inference allocation?
6. Is the evidence sufficient to justify a causal steering experiment?
7. What are the main limitations and alternative explanations?

Do not automatically declare a positive result based on a high AUROC alone.

---

# 19. Research decision criteria

The following are proposed engineering and research decision thresholds, not universal scientific standards.

## GO — Pursue the mechanistic interpretability direction

Require:

- Held-out recoverability AUROC of at least 0.75 for the selected activation-containing probe.
- At least 5% relative held-out log-loss improvement over B7.
- Problem-clustered confidence interval supporting positive incremental improvement.
- Within-problem ranking performance meaningfully above chance and the matched baseline.
- No evidence of leakage or failed negative controls.
- Adequate sample size.

A positive outcome justifies designing a controlled activation-steering experiment.

## CONDITIONAL GO — Collect more evidence

Examples:

- Activations provide incremental improvement but confidence intervals are wide.
- Predictive signal is strong only at later checkpoints.
- Strong overall prediction but weak within-problem discrimination.
- Limited positive continuation outcomes.
- Results are sensitive to layer choice.

Increase independent problem coverage or continuation sampling, or refine controls before pursuing causal claims.

## PIVOT — Investigate prefix consistency

Use this decision when:

- Prefix consistency is predictably encoded.
- Recoverability is not predictably encoded beyond baselines.

Potential direction:

Predict prefix consistency directly from activations to reduce repeated continuation sampling in inference-time reliability estimation.

Do not claim that this supports intervention selection between GRPO and OPD.

## NO-GO — Reject the current linear-probe hypothesis

Use this decision when adequately powered experiments show:

- No meaningful incremental information beyond cheap features.
- No trajectory-specific discrimination.
- Predictive performance comparable to negative controls.
- Tight uncertainty intervals excluding a practically useful improvement.

This rejects the current model, dataset and linear-probe formulation. It does not establish that recoverability is absent from all model representations.

## INCONCLUSIVE — Insufficient evidence

Use this decision when:

- Too few all-failed problems.
- Recovery probabilities are degenerate.
- Excessive grading noise.
- Insufficient positive continuation outcomes.
- Wide confidence intervals.
- Failed infrastructure or data-integrity gates.

Do not interpret an inconclusive experiment as a scientific rejection.

---

# 20. Failure handling and resumability

Every completed artifact must have:

- Deterministic identifier.
- Configuration hash.
- Schema version.
- Completion status.
- Content checksum.

The pipeline must:

- Skip previously completed compatible work.
- Retry transient GPU or network failures.
- Never silently overwrite incompatible artifacts.
- Detect incomplete shards.
- Avoid duplicate records after retries.
- Preserve failed-job logs.
- Support independent stage restarts.
- Enforce configurable generation-token and GPU-hour limits.

Infrastructure errors must never become negative research labels.

---

# 21. Definition of done

The coding agent's implementation is complete when:

- Repository and locked dependencies exist.
- All CPU unit tests pass.
- Modal GPU smoke tests pass.
- Dataset and verifier validation pass.
- Activation extraction is numerically validated.
- Continuation generation is independently sampled.
- Artifact storage supports resumability.
- Pilot execution produces valid empirical labels.
- Linear probes train without leakage.
- Full experimental workload can be launched using documented commands.
- Reports can be generated entirely from stored artifacts.
- Every gate produces a verifiable JSON report.
- The final report produces a justified GO, CONDITIONAL GO, PIVOT, NO-GO or INCONCLUSIVE decision.

## Instructions to the implementation agent

Implement the experiment incrementally.

Complete and verify G0–G4 before launching the 100-problem pilot.

Do not launch the full experiment until the pilot feasibility report has been reviewed and the full-run compute budget has been approved.

Do not substitute simulated outcomes for actual experimental results.

Do not modify the research hypotheses or primary decision criteria after inspecting held-out test results.

Document all deviations from this specification, including their motivation and expected effect on scientific validity.

The priority is reproducible scientific evidence, not maximizing benchmark performance.
