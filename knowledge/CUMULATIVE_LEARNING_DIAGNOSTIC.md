# Cumulative learning diagnostic — Andrew Ng / DeepLearning.AI journey

**Updated:** 2026-12-20  
**Purpose:** Preserve the *entire observed learning trajectory*, from the Machine Learning Specialization through the ongoing Deep Learning Specialization, for an evidence-based post-professional-certificate review. This is a living diagnostic, **not** a certificate, scorecard, fixed label, or substitute for the original lab notebooks.

**Status:** Machine Learning Specialization Courses 1–3 studied/completed as reported; Deep Learning Specialization Course 1 completed as reported, Course 2 Week 1 and Week 2 graded exercises completed with observed public tests where stated; Course 2 Week 3 TensorFlow work documented; Course 3 theoretical material studied and supplied for consolidation. Course 4 Week 1 NumPy and Keras CNN labs worked through, with student code and reported/observed prior NumPy test feedback; the Keras export contains both model definitions but not executed test results. Do **not** infer DLS Courses 2–4 or the five-course professional certificate are finished. Public notebook tests are not hidden-grader certification.

## Evidence and how to interpret it

Evidence comes from student-authored code and screenshots discussed in tutoring, historical learning conversations, and repository records: [Learning Log](../LEARNING_LOG.md), [DLS progress tracker](DEEP_LEARNING_SPECIALIZATION_PROGRESS.md), [ML Specialization booklet](MACHINE_LEARNING_SPECIALIZATION_COMPLETE_BOOKLET.md), [Adaptive training contract](ADAPTIVE_ML_LLM_TRAINING_CONTRACT.md), [Golden coding rule](GUIDED_CODING_GOLDEN_RULE.md), and [canonical coding cookbook](PYTHON_ML_CODING_CHEAT_SHEET.md). A lab completed with hints demonstrates real progress but does not establish unassisted transfer. Some older weeks have detailed records; other weeks do not. Mark missing evidence as **not yet assessed**, not as failure.

## Cross-course progression and observed friction

| Stage | What was actually worked on | What needed clarification | Demonstrated progress / next probe |
| --- | --- | --- | --- |
| Python Bootcamp, Sep 2026 | General Python completed; local Conda/Jupyter/VS Code ML environment configured | Interpreter vs kernel/environment; numerical Python still new | Do not restart generic Python course; develop fluency in ML tasks |
| ML C1 — regression/classification | Cost, gradient descent, logistic regression, scaling, vectorization | Single-example error vs dataset cost; per-feature gradients; sum then divide; slope sign; input feature dimensions; consistent fitted scaler | Explain one example end-to-end, calculate gradient and predict shapes |
| ML C2 W1 — neural networks | 20×20 image → 400 features; Keras Dense; activation/loss; forward propagation | Examples vs pixels vs neurons; shape of W; compile vs fit vs get_weights; sigmoid output vs threshold | Can explain 400→25→15→1; check shape transfer across NumPy/Keras conventions |
| ML C2 — backprop/evaluation | Computation graph, derivatives, train/CV/test, sklearn preprocessing | Chain rule/local derivative; fit vs transform and data leakage; polynomial/scaler/model pipeline | Independently trace derivative and use train-fitted transform on new data |
| ML C2 — decision trees | Entropy, information gain, node indices, recursive splits | Original row IDs vs values; p_1 class fraction vs routing weights; candidate gain vs running max; uneven-child weighting | Student corrected best-gain tracking; check new tree split without guidance |
| ML C3 — K-means | Closest centroid, recompute centroids, RGB image compression | X[i] vs X.shape[0]; argmin index vs minimum distance; boolean masks idx==i; averaging over axis 0; index IDs vs palette values | Both graded exercises reported passing; novel shape/axis problem remains useful |
| ML C3 — anomaly detection | Gaussian mean/variance, epsilon threshold, precision/recall/F1 | *Why* TP/FP/FN are computed before choosing threshold; density vs probability; mask/axis semantics | Lab outputs documented; ask student to choose threshold based on costs |
| ML C3 — collaborative/content recommendation | cofi_cost_func with R mask, regularization; two-tower networks, 32-dimensional outputs, squared distance | Correct mask scope, nested loops, per-movie/user indexing, relation of learned vectors to ranking | Student authored and passed public tests; transfer to a tiny novel recommender |
| ML C3 — PCA | PCA lab and request for deeper explanation | Geometric projection, dimensionality/shape and implementation intuition requested | Detailed ELI5 reference requested; independent transfer not yet assessed |
| ML C3 — DQN / Lunar Lander | Q/target networks, epsilon-greedy, Bellman targets, MSE; completed training | Source of state/reward/action; tuple shape vs nested tuple; terminal mask should suppress *future* reward only; gradient/target provenance | Public tests and training output recorded; independent environment-to-loss trace recommended |
| DLS C1 — vectorization quiz (Nov 8) | Broadcasting, feature/example orientation, elementwise vs matrix multiply, reshape, neuron operation order | Five incorrect selections: (3,4)+(4,1), (64,8) vs (8,64), * vs @, z before activation, reshape element-count invariant | Predict shapes and values before executing; no corrective independent reattempt documented |
| DLS C1 — shallow/deep networks | layer_sizes, linear_forward, linear_activation_forward, forward, compute_cost, parameter dictionaries/caches | Transpose, layer_dims, AL vs caches, dictionary vs tuple, formula completeness including /m, chain rule | Student-authored forward equations and public passes for layer_sizes and cost; further code outcomes vary by exercise |
| DLS C2 W1 — initialization | Zero, large random and He initialization; architecture dimensions | Why initialization distribution/scale matters, not simply 'random is random' | Student implemented and tested; compare learning curves with same data |
| DLS C2 W1 — regularization | L2 cost/backprop; inverted dropout forward/backward | lambda/m placement; D mask and keep_prob; preserve mask in backward; dropout train vs inference | Public tests passed; check independently where scaling belongs |
| DLS C2 W1 — gradient checking | Scalar central difference and n-dimensional parameter perturbation, dictionary↔vector conversion | np.copy vs aliasing; transpose and layer indexing; denominator norms; deliberate erroneous dW2 *2 and db1 issues | Student found dW2 *2; checker detected intentional bug (~0.285); distinguish diagnostic check from optimizer |
| DLS C2 W2 — optimization (Dec 7) | GD, random_mini_batches, velocity, Momentum, Adam, inverse-time/staircase LR decay | Dynamic mini-batch bounds/remainder; np.zeros_like; initial syntax alpha(...) and np.sqr; np.floor unfamiliar; epoch vs step; why moments/decay work | Eight exercises implemented; visible public tests passed, including Adam and schedule. Formula-to-code fluency noticeably improved with hints |
| DLS C2 — hyperparameter tuning/BatchNorm quiz (Dec 7) | Test-time running mean/variance, log-uniform LR, preactivation z, gamma/beta, random vs grid, panda vs caviar | Selected grid over random; selected panda as universally better; selected a global gamma/beta; missed gamma/beta being learned and controlling scale/shift; hyperparameter retuning initially selected 'only on new hardware' but student says original instinct was FALSE | Correctly selected log-uniform sampling, z preactivation, inference running stats, and alpha+Momentum beta priority; retest engineering choices in fresh scenarios |

## Recurring themes — rank by evidence, not by personality

### Priority A — tensor literacy and NumPy mental model (repeated across courses)
**Observed:** shape vs value vs index; rows vs columns; `axis=0` vs `axis=1`; reshape element counts; broadcasting; transpose; elementwise `*` vs matrix `@`; boolean indexing; dynamic slices and remainder; TensorFlow/Keras vs Andrew Ng layout. **What helped:** writing shape next to each tensor, one small numeric example, identifying what each loop variable *means*, predicting result before execution. **Post-certificate probe:** given an unseen 3D tensor and batch labels, predict every operation's shape, then implement slicing, masking, aggregation and a simple matrix forward pass without step-by-step hints.

### Priority A — trace the complete learning system and its provenance
**Observed:** repeated questions about where X/y/rewards/targets originate, what is a prediction versus loss versus gradient versus optimizer state, DQN terminal targets, and train-vs-inference statistics. **What helped:** trace data origin → model output → target/loss → gradient → update, with actual values. **Post-certificate probe:** explain and instrument a tiny PyTorch training loop, then separately explain evaluation and inference; trace RL targets if relevant.

### Priority A — engineering choices and experimental design
**Observed:** initial grid/random and panda/caviar misconceptions, occasional confusion about what hyperparameters are learned versus tuned; high production-oriented curiosity about evidence, leakage, reproducibility and cost. **What helped:** counterexamples with fixed experiment budgets, different GPU budgets and log-scale sampling. **Post-certificate probe:** design a small constrained hyperparameter search (log LR, sensible defaults, random search, validation metric), defend budget allocation and interpret curves.

### Priority B — calculus, mathematical precision and translating equations into code
**Observed:** chain-rule discomfort, missing /m, correct numerator but incorrect mask scope, transpose, beta exponent, function-name/syntax mistakes; progress through Adam's 10 lines was substantial. **What helped:** decompose formula term-by-term, keep old/new parameter states distinct, single-step arithmetic, inspect shapes and operator precedence. **Post-certificate probe:** hand-calculate one two-layer forward/backward update, verify via autograd, and explain finite differences.

### Priority B — normalization, regularization and optimizer mechanics
**Observed:** BatchNorm gamma/beta learned and per-layer; inference running statistics; L2 vs dropout; Adam's first/second moments and bias correction; confusion between learning-rate decay and weight decay is a risk worth checking, not an observed repeated error. **Post-certificate probe:** contrast BatchNorm with LayerNorm/RMSNorm in transformers; implement tiny normalization and demonstrate train/eval behavior, dropout and AdamW.

### Priority B — independent transfer versus guided success
**Observed:** multiple successful self-authored labs after incremental hints, with progressively faster math-to-code translation; tests demonstrate correctness on the lab, not necessarily on a new problem. **Post-certificate probe:** independently implement a *new* small dataset/training problem with access to documentation but no solution hints; debug one planted shape or loss error.

### Preserve as strengths
- Python foundation completed; graded functions implemented by student rather than copied.
- Strong systems-level causal questioning and operational reliability mindset.
- Growing comfort with equations, dictionary keys, NumPy APIs, and Momentum/Adam.
- Genuine interest in embeddings, representation learning, PCA, RL, attention/LLMs and practical telecom ML.
- Good willingness to correct assumptions; one-off mistakes must not become permanent labels.

## Post-professional-certificate review protocol (do NOT run prematurely)

At completion of the full Deep Learning Specialization, review **all five courses** plus the earlier ML Specialization. Extend this file with new course/week observations, especially remaining DLS Courses 3–5 (Course 3 notes now documented). Conduct one short, student-approved capstone assessment rather than another generic course:

1. **Tensor exercise:** unseen shapes, broadcasting, slicing, reduction, batch layout; explain expected output before running.
2. **Model exercise:** small PyTorch classifier; dataset/labels, forward, loss, backward, AdamW, scheduler, train/eval, save/load, held-out metric; explain each state transition.
3. **Experiment exercise:** choose random/log-uniform hyperparameter search under explicit time/GPU budget; avoid validation/test leakage; justify decisions and interpret loss curves.
4. **LLM bridge:** embeddings and attention tensor shapes; LayerNorm/RMSNorm vs BatchNorm; tokenization, sequence loss, optimizer state and inference distinction.
5. **Engineering review:** reproducibility, error analysis, latency/cost, model monitoring and a synthetic/privacy-safe telecom case.

Assess **independent**, **with reference documentation**, and **with a hint** separately. Record evidence, not invented percentages or a global 'skill score'. Based on results, decide whether to proceed directly to planned PyTorch Professional Certificate, insert *brief* targeted NumPy/calculus/experimental-design bridges, or revise order with the student's approval. Never force a second Python bootcamp or silently alter the roadmap.

## Living-update contract

At meaningful future milestones append: **date, course/week, student's code or answer, observed tests, misconception or breakthrough, independent-vs-guided distinction, suggested bridge, whether the next course remains suitable**. Cross-link rather than duplicate detailed lesson explanations; retain the [canonical cookbook](PYTHON_ML_CODING_CHEAT_SHEET.md) for syntax and [Learning Log](../LEARNING_LOG.md) for chronological milestones. Keep the student's pace and the [Golden Rule](GUIDED_CODING_GOLDEN_RULE.md). No user data, passwords or customer information belongs in this diagnostic.

## Standing automatic-update guardrail (2026-12-07)

The student explicitly requests **proactive maintenance without repeated reminders**. During active tutoring, the assistant must identify material recurring gaps, breakthroughs, independently demonstrated corrections, and significant checkpoints, then update this canonical GitHub file when warranted. No commit-per-typo or arbitrary cadence; assess on evidence. Record both **progress** and **remaining uncertainty**, including the exact observation, course/week, independent vs guided status, observed tests, and an appropriate future micro-exercise. Reconcile older entries when new evidence shows improvement. Link substantial milestones from the Learning Log or course tracker as needed; do not create competing diagnostics.

This guardrail is also installed in [AGENTS.md](../AGENTS.md) and [the adaptive training contract](ADAPTIVE_ML_LLM_TRAINING_CONTRACT.md). It operates in active authorized conversations with GitHub access, **not** as continuous unattended background monitoring. If a needed write fails or access is absent, report that rather than claiming success.


## 2026-12-07 — DLS Course 2 Week 3: TensorFlow framework transition

**Evidence:** student-uploaded `C2W3_Assignment.py`, six graded implementations, and public-test screenshots for parameter initialization, forward propagation and total loss. The source also contains test invocations for the other exercises; do not infer hidden-grader results or final certificate completion. [Detailed ELI5 and coding examples](DLS_C2_W3_TENSORFLOW_ELI5.md).

**Progress:** wrote a valid TensorFlow linear computation, sigmoid with dtype cast, one-hot/reshape, Glorot-initialized trainable parameter dictionary, five-step linear/ReLU forward propagation and `categorical_crossentropy(..., from_logits=True)` with transposition and `tf.reduce_sum`. Public tests for initialization, forward propagation and loss were visibly successful. This extends earlier manual NumPy backprop knowledge into framework APIs.

**Observed friction:** first passed literal string `"z"` instead of variable `z` to `tf.cast` and sigmoid; initially missed nested closing parentheses when wrapping an initializer in `tf.Variable`; one-hot semantics and multi-level TensorFlow API names were new. Reinforces the existing **syntax-to-semantics, nested-call structure and shape/axis** practice themes. No evidence that this indicates conceptual inability; corrected implementations followed.

**What to assess later:** (1) predict TensorFlow matrix/label shapes for an unseen batch, (2) explain raw logits vs softmax probabilities and `from_logits=True`, (3) show why summing per-example losses then dividing by example count handles uneven batches, (4) write a tiny ungraded `GradientTape`+optimizer step from memory, (5) distinguish immutable tensor from trainable variable and separate gradients from optimizer updates. Track independent vs reference-assisted results separately.

**Course decision:** continue DLS as planned; no new course gate. Revisit these topics during the post-certificate diagnostic and before the PyTorch transition.


## 2026-12-12 — DLS Course 3: engineering strategy checkpoint

Student supplied theoretical course notes and requested permanent integration and reconciliation with prior errors. [Dedicated reference](ML_ENGINEERING_STRATEGY_AND_SYSTEM_DESIGN.md). No new quiz score, independent solution, or certificate completion is asserted from this request alone.

Reconcile existing evidence: tensor layout remains a recurring implementation gap (ML K-means, DQN, DLS broadcasting/reshape and mini-batches); formula completeness remains a practice target (/m, terminal mask, Adam correction), with successful later implementations demonstrating progress. TensorFlow string-versus-variable and nested calls are syntax issues, not proof of algorithmic misunderstanding. Experimental design now has a stronger conceptual framework: revisit earlier random-vs-grid, budget-dependent panda/caviar and learned-vs-tuned BatchNorm parameters using controlled experiments. Course 3 study is not yet evidence that these earlier errors are independently resolved.

Post-full-DLS review: add an unseen diagnostic ladder (human proxy, train, training-dev, dev, test), choose an intervention, calculate F1/weighted error, prioritize overlapping failure categories and design leakage-free target splits. Then connect to a synthetic telecom/LLM evaluation case. Keep the existing tensor, calculus, dataflow and independent coding probes; combine into one small project rather than multiple courses. Distinguish reference-assisted from hint-assisted work. No new compulsory gate, no Python restart, no roadmap sequence change.

## 2026-12-16 to 2026-12-20 — Course 4 Week 1 CNNs: manual to framework

**Evidence:** tutoring attempts for the NumPy convolution/pooling lab (including optional backward exercises), student reported passing the final test and supplied notebook screenshots; C4W1_Assignment_2.py now supplied with two populated architecture functions and expected comparator outputs. The Keras implementations were reviewed by source inspection and shape/parameter arithmetic; no captured executed Keras comparator, final run metric or hidden grader score supplied here. [CNN ELI5 guide](DLS_C4_W1_KERAS_CNN_ELI5.md) and [cookbook](PYTHON_ML_CODING_CHEAT_SHEET.md#dls-c4-w1--cnn-and-functional-keras-recipes).

**Longitudinal reconciliation:** Priority A tensor literacy remains an important target: confused row/column slicing, integer start/end coordinates versus values, selected an unpadded example instead of padded data, initially used all windows instead of local slice, added extra indexing to a 3D gradient, and initially multiplied f*f instead of forming (f,f). Corrected with shape/coordinate hints. Pooling forward subsequently reused loop ranges, window coordinates and channel-local slicing correctly. Independently authored exact mask comparison and equal-distribution arithmetic after conceptual hints; used correct upstream dA after distinguishing it from dA_prev. Evidence indicates improvement, not yet unaided transfer.

**New framework evidence:** Happy model correct layer configuration in final export; asked whether axis=3 refers to learned filters and why BatchNorm works (connect to earlier Course 2 normalization misconceptions). Initially attempted lowercase max_pool_2d constructor. Functional Signs began with duplicate equals and example rather than requested hyperparameters; corrected first layer and applied correct downstream Conv2D, ReLU, pooling, Flatten and six-unit softmax wiring. Distinguish syntax typo, configuration reading and semantic shape questions; the later chain suggests emerging fluency, not mastery of branched graphs. No quantitative skill score.

**Follow-up after full DLS, not mid-lab:** extend existing tensor probe with NHWC/NCHW, extract one filter and one window, predict dimensions for SAME/valid at different strides, and trace gradient accumulation from overlapping windows. Extend existing PyTorch model probe with a tiny independent CNN, constructor vs callable layer, BatchNorm train/eval, residual addition and correct loss/label format. Include a check on the supplied SIGNS lab's use of test_dataset as validation (selection leakage risk), connecting to Course 3. Use docs freely; separately record hints. Student asks not to interrupt the course at every difficulty. No compulsory detour and no change to DLS → PyTorch → LLM roadmap.

## 2026-12-30 — Residual network learning checkpoint
Initially confused skip connections with conditional inference execution. Email correction analogy improved forward understanding; backward gradient feedback path clarified training. Identity block: corrected middle kernel and Add namespace. Projection block: corrected shortcut tensor provenance and BN versus ReLU. Main path parameters and final stage assembly strong under explicit specification. Preserve branch tracing, operation ordering, tensor shapes and independent architecture construction for post-DLS practice; do not interrupt current course flow. [Detailed guide](DLS_C4_W2_RESNET_ELI5.md). Evidence: supplied code and tutoring review; no independent TensorFlow run.
