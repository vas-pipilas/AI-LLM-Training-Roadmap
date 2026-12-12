# ML Engineering Strategy & System Design
Andrew Ng — Deep Learning Specialization, Course 3: Structuring Machine Learning Projects. Study synthesis, not a verbatim transcript. Examples below are illustrative unless identified as course examples. LLM/telecom applications are engineering extensions.

## 1. Orthogonalization: diagnose before tuning
Separate four objectives: fit training data, generalize to development data, generalize to test data, and deliver real-world utility. A larger network or better optimizer primarily addresses training fit; more data or regularization primarily addresses variance; a larger independent dev set can reduce selection overfitting; representative evaluation and appropriate metrics address production mismatch. These controls are not perfectly independent: early stopping affects both training fit and generalization.
ELI5: don't turn every knob at once. Measure, hypothesize, change one relevant control, compare against the baseline.

## 2. Choose the target before optimizing
Use a single optimizing metric when practical and separate satisficing constraints (e.g. maximize F1 subject to latency <= 100 ms and memory <= 2 GB). Constraints are illustrative, not universal. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R). Course example: precision/recall 95%/90% gives F1 92.43%; 98%/85% gives 91.04%. Choose A if F1 is the intended objective. Accuracy can conceal rare failures. Use weighted error = sum(w_i * 1[pred_i != y_i])/sum(w_i) when errors have unequal costs. For critical failures use separate hard gates rather than averaging them away. If a metric ranks clearly undesirable systems above useful ones, revise the metric and/or evaluation distribution, version the change and rebaseline.

## 3. Dataset design
Training fits parameters; dev selects architecture, hyperparameters and thresholds; test estimates final performance. Dev and test should represent the same intended target distribution. Training may contain useful extra sources. Size by statistical confidence and ability to distinguish candidates, not fixed percentages: 98/1/1 can work for a million examples but not necessarily for 100. Split by customer/session/time when independence requires it; random row splitting is not always valid. Fit preprocessing only on training. Freeze the test set; repeated test-driven decisions turn it into another dev set. For independent Bernoulli errors, approximate standard error is sqrt(p*(1-p)/n); rare events and correlated examples require more careful intervals.

## 4. Bayes error and avoidable bias
Bayes optimal error is the lowest expected error achievable with the available inputs and target distribution under the chosen loss. Human expert error is often a useful upper bound/proxy, not the exact optimum. Humans may be surpassed; training error below human error alone does not establish overfitting.
Course example: training 8%, dev 10%. Human proxy 1% implies estimated avoidable bias 7 percentage points and variance gap 2 pp. Human proxy 7.5% implies estimated bias 0.5 pp and variance gap 2 pp. Same model scores, different priority.
High bias: larger capacity, better optimization, train longer, architecture/hyperparameter changes. High variance: more suitable data, regularization, architecture changes. These are hypotheses, not guarantees. Once human performance is surpassed, use stronger expert consensus, adjudication, uncertainty analysis and direct evaluation rather than treating a negative proxy gap as meaningful negative bias.

## 5. Separate variance from data mismatch
Use a held-out training-dev set sampled from the training distribution, never used to fit parameters. Evaluate with identical metrics and inference settings.
Illustrative error ladder:
| Set | Error | Gap |
|---|---:|---|
| Human proxy on source | 1% | — |
| Train | 2% | 1 pp estimated avoidable bias |
| Training-dev | 3% | 1 pp variance |
| Target dev | 9% | 6 pp mismatch |
| Target test | 10% | 1 pp possible dev selection overfit / sampling noise |
Prioritize target data, not blindly enlarging the network. A negative mismatch gap may mean target examples are easier. Compare human baselines per domain when inherent difficulty differs; gaps are diagnostic estimates, not exact causal decompositions. Test-dev differences can also reflect sampling noise or drift.

## 6. Manual error analysis
Sample dev errors, inspect examples, assign one or more failure categories and count them. If dev error is 10% and 61% of errors are blurry images, fixing every such error without regressions could reduce total error by at most 6.1 pp (to 3.9%). Overlapping categories cannot be summed blindly. Prioritize impact, feasibility, cost and severity; retain representative samples and uncertainty. Investigate incorrect labels when their contribution is material; apply consistent correction policy to dev/test, independently of model preference, and version datasets. Do not automatically delete difficult examples or inspect test errors to tune the model.

## 7. Build first, iterate scientifically
Define metric and target dev/test, build a quick baseline, inspect errors, select the largest actionable bottleneck, run controlled experiments, measure and record, then repeat. Maintain a frozen comparison baseline. Data mismatch: inspect source/target examples, collect target-like data, use realistic augmentation. Synthetic data can help but a small set of repeated backgrounds/noises may create shortcuts; measure diversity and real-target performance. More synthetic examples do not guarantee more useful information.

## 8. Transfer learning
Reuse representations from a pretrained source task when inputs/features are related and source data is abundant relative to target data. Replace task head; initially freeze backbone when target data is small, train head, optionally unfreeze and fine-tune with a smaller LR. Validate against training from scratch; negative transfer is possible. Distinguish frozen parameters from inference mode (BatchNorm/dropout behavior). LLM extension: pretrained language models, full fine-tuning or parameter-efficient adapters; RAG supplies external context without changing model weights. Choose based on measured failure mode, not fashion.

## 9. Multi-task learning
One shared representation with multiple task outputs can exploit related tasks and shared features. For independent binary labels use sigmoid per output and binary cross-entropy, not a mutually exclusive softmax. Mask missing labels rather than treating them as negatives. Example objective: sum(mask * per-label loss)/sum(mask), with nonzero denominator. Balance task weights and monitor each task; unrelated tasks or insufficient capacity may cause negative transfer. LLM extension: instruction mixtures and multiple objectives; evaluate each capability separately.

## 10. End-to-end versus modular learning
End-to-end maps raw input to final output directly, potentially removing hand-designed intermediate stages but often needing substantial paired data. Modular pipelines can exploit domain knowledge, smaller component datasets and inspectable failure boundaries, at the cost of interface errors and local objectives. Compare on final utility, data availability, maintainability and failure containment. Speech example: audio to transcript directly versus engineered stages. LLM example: retrieval → generation → tool validation versus a single learned policy. Modular design is not inherently superior; use evidence.

## 11. Applied telecom / LLM case (extension)
Synthetic SIP incident classifier: group by incident and time, keep customer data out. Define rare incident recall and precision, false alerts per day, latency and safety gates. If train 2%, source-heldout 3%, target-dev 9%, investigate network/provider shift before changing architecture. For an LLM incident assistant, classify retrieval misses, unsupported claims, reasoning mistakes, invalid tool arguments and execution failures. Measure retrieval recall, grounded answer quality, task success, cost/latency and safety separately; freeze evaluation cases and test new topology/time windows. No production access implied.

## 12. Quick decision checklist
- Is the metric aligned with real utility and constraints?
- Are splits representative, independent and leakage-free?
- Which gap dominates, and how uncertain is it?
- What fraction of errors could the proposed intervention address?
- Is transfer, additional data, optimization or modular redesign justified?
- Did the intervention improve held-out results without regressions?

## 13. Personalized learning bridge
Apply orthogonalization to learning itself: separate syntax recall, tensor layout, formula translation, conceptual understanding and experimental judgment. See [cumulative diagnostic](CUMULATIVE_LEARNING_DIAGNOSTIC.md) and [coding recipes](PYTHON_ML_CODING_CHEAT_SHEET.md). Practice on unfamiliar examples after the full DLS certificate, not as a new compulsory gate.

## Source and caveats
Supplied Course 3 notes: Orthogonalization; Single number evaluation metric; Training/development/test distributions; Size of development and test sets; When to change development/test sets and metrics; Why human-level performance; Avoidable bias; Understanding human-level performance; Surpassing human-level performance; Improving model performance; and Week 2 error-analysis/data-mismatch/transfer/multi-task/end-to-end material discussed in tutoring. The source's human-level/overfitting wording is corrected explicitly above. Modern LLM examples, statistical cautions and telecom cases are supplementary engineering interpretation.
