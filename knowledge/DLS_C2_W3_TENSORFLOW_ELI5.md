# DLS Course 2 Week 3 — TensorFlow from first principles (ELI5 + engineering reference)

**Source:** student's `C2W3_Assignment.py`, *Introduction to TensorFlow*, six graded exercises and supplied training loop. Public-test screenshots confirm parameter initialization, forward propagation and total loss; the exported source includes the remaining student implementations and test calls, but not all execution outputs. Do not equate public tests with hidden grader or full certificate completion.

## Big picture: from NumPy to an ML framework

Imagine a student identifying hand signs 0–5. The images are inputs; weights and biases are adjustable knobs; a forward pass computes six class scores; cross-entropy measures how wrong the scores are; automatic differentiation calculates how each knob contributed to the error; Adam adjusts the knobs; repeat for batches and epochs.

The lab model is **12288 → 25 (ReLU) → 12 (ReLU) → 6 (logits)**. 12288 = 64 × 64 × 3 pixel-channel features. For m examples, its course convention is **features/classes first, examples second**: X=(12288,m), W1=(25,12288), b1=(25,1), Z1=(25,m), W2=(12,25), Z2=(12,m), W3=(6,12), Z3=(6,m). TensorFlow's categorical cross-entropy expects (m,6), hence transpose.

## 1. Tensor, constant, variable and dtype

A `tf.Tensor` is an n-dimensional typed array. `tf.constant(...)` is immutable as a tensor value; `tf.Variable(...)` stores mutable state and is normally used for trainable weights. Inputs need not be `tf.constant` universally; it is the choice in this particular lab. `tf.cast(x, tf.float32)` converts dtype; **`x` means the variable, `"x"` means a literal string**.

```python
import tensorflow as tf
measurements = tf.constant([1, 2, 3])
float_measurements = tf.cast(measurements, tf.float32)
scale = tf.Variable(2.0)
scale.assign(2.5)  # modifies variable state
```

Nested call syntax: `outer(inner(value), option=True)` evaluates the inner function first, then passes its result to the outer function. `tf.keras.activations.sigmoid(z)` is a namespace chain (module → submodule → function), not a quoted string.

## 2. Linear algebra and activation

`tf.linalg.matmul(W,X)` computes matrix multiplication, not elementwise multiplication; `tf.math.add(...,b)` adds a bias, broadcasting (units,1) over m examples. `tf.keras.activations.relu(z)` replaces negative values with zero. Sigmoid maps real numbers to (0,1); this multiclass lab uses ReLU hidden layers and leaves the output **unactivated logits** for cross-entropy.

```python
weights = tf.constant([[1., 2.], [3., 4.]])
features = tf.constant([[2.], [1.]])
bias = tf.constant([[0.5], [-0.5]])
scores = tf.math.add(tf.linalg.matmul(weights, features), bias)  # (2,1)
activated = tf.keras.activations.relu(scores)
```

## 3. One-hot encoding

For 4 classes, class 2 becomes `[0,0,1,0]`. It is not a probability prediction; it is the true class encoded for a multiclass loss. `tf.one_hot(class_id, depth=4)` creates the indicator; `tf.reshape(..., [4,])` enforces a 1-D shape. `axis` determines where the new class dimension is inserted; for batches verify resulting shape before comparing to model predictions.

```python
target = tf.one_hot(2, depth=4)
flat = tf.reshape(target, [4,])  # shape (4,)
```

## 4. Glorot initialization

Weights should start random but not with arbitrary huge magnitudes. GlorotNormal scales weight spread approximately with `sqrt(2/(fan_in+fan_out))`; `fan_in` and `fan_out` are input/output units. Its purpose is healthier signal and gradient magnitudes, not guaranteed optimality. Lab uses a seeded Glorot initializer for both W and b to meet its exercise specification; **typical production biases are often initialized to zero**. ReLU-heavy networks also commonly use He initialization.

```python
initializer = tf.keras.initializers.GlorotNormal(seed=7)
layer_weights = tf.Variable(initializer(shape=(8, 5)))
layer_bias = tf.Variable(tf.zeros((8, 1)))
```

## 5. Logits, softmax and cross-entropy

Logits are raw scores, **not probabilities**. Softmax converts them to probabilities that sum to 1. `tf.keras.losses.categorical_crossentropy(true_one_hot, raw_logits, from_logits=True)` performs the necessary stable logit-based computation internally. Do **not** apply softmax first and still set `from_logits=True`. The loss API expects **(examples, classes)**. `tf.transpose` reverses the course's (classes, examples) layout.

```python
raw_scores = tf.constant([[2., 0., -1.], [0., 1., 3.]])  # (2 examples, 3 classes)
true_classes = tf.one_hot([0, 2], depth=3)
per_example = tf.keras.losses.categorical_crossentropy(
    true_classes, raw_scores, from_logits=True
)
total = tf.reduce_sum(per_example)  # scalar; sum, not mean
mean = tf.reduce_mean(per_example)  # scalar; mean
```

**Unequal mini-batches trap:** if batches contain 4 and 1 examples, averaging their *batch means* equally gives the wrong epoch mean. Sum individual example losses over all batches, then divide by the number of examples. Lab's training loop uses this pattern. Its public test 1 produces 0.810287 and test 2 produces 3.295837.

**Optimizer-scale caveat:** the lab differentiates a **sum** of mini-batch losses, so gradients scale with batch size. A mean loss usually makes learning-rate behavior less sensitive to batch size; don't blindly copy this setup into a new project.

## 6. GradientTape: automatic differentiation, not automatic learning

`with tf.GradientTape() as tape:` records differentiable operations on watched trainable variables. `tape.gradient(loss, variables)` computes gradients. It does **not** update weights. An optimizer such as Adam performs the update. GradientTape is the framework replacement for manually writing `dW`/`db` backprop, not a replacement for choosing a valid forward pass and loss.

```python
coefficient = tf.Variable(2.0)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
with tf.GradientTape() as tape:
    prediction = coefficient * 3.0
    loss = tf.square(prediction - 4.0)
gradient = tape.gradient(loss, [coefficient])
optimizer.apply_gradients(zip(gradient, [coefficient]))
```

The `zip(gradients, variables)` pairs each derivative with its matching parameter. No gradients (None) can indicate disconnected computations or non-watched tensors. Avoid creating new trainable Variables inside the forward pass.

## 7. Data pipelines and complete training loop

`tf.data.Dataset.from_tensor_slices` produces individual examples. `.map(normalize)` transforms each element; `tf.cast(image, tf.float32)/255.0` scales pixel intensities; `tf.reshape(image, [-1])` flattens 64×64×3 to 12288; `-1` means infer that dimension. `Dataset.zip((images,labels))` pairs inputs and labels; `.batch(32)` groups examples; `.prefetch(8)` overlaps preparation with consumption (8 dataset elements/batches, not necessarily eight images). `dataset.cardinality()` reports the number of elements where known.

Lab flow: initialize parameters → build zipped/batched dataset → for each epoch, for each mini-batch: forward → total loss inside GradientTape → gradient → Adam apply_gradients → accumulate sum → divide by dataset example count → track train/test accuracy. Training and evaluation metrics should be reset at appropriate boundaries; evaluation does not apply gradients. The supplied notebook's `reset_states()` reflects its older TensorFlow version; newer APIs commonly use `reset_state()`.

```python
data = tf.data.Dataset.from_tensor_slices(
    (tf.constant([[1.], [2.], [3.]]), tf.constant([0, 1, 0]))
)
batches = data.batch(2).prefetch(2)
for inputs, labels in batches:
    print(inputs.shape, labels.shape)
```

## 8. Required syntax / hyperparameter pocket reference

| API / setting | Meaning | Pitfall |
|---|---|---|
| `tf.Variable`, `tf.constant` | mutable trainable state vs immutable tensor | not all tensors are trainable |
| `tf.cast(x, tf.float32)` | change numeric dtype | don't quote `x` |
| `tf.reshape(x, [-1])` | flatten | changes shape, not data order |
| `tf.transpose(x)` | swap 2D axes | distinguish (classes,m) vs (m,classes) |
| `tf.one_hot(label, depth=C)` | one class → indicator | label must be valid integer class |
| `tf.linalg.matmul(W,X)` | matrix product | inner dimensions must match |
| `tf.keras.activations.relu` | hidden nonlinearity | logits output stays linear here |
| `GlorotNormal(seed=...)` | scaled random initialization | seeded ≠ always best |
| `categorical_crossentropy(..., from_logits=True)` | multiclass classification loss | input must be raw logits |
| `tf.reduce_sum` / `tf.reduce_mean` | sum vs average | gradient scaling differs |
| `tf.GradientTape` / `tape.gradient` | automatic derivatives | no update until optimizer |
| `Adam(learning_rate=...)` | adaptive optimizer | learning rate still needs tuning |
| `apply_gradients(zip(...))` | update matching variables | preserve pairing |
| `batch(n)`, `prefetch(n)` | pipeline throughput | batch size vs prefetch count |
| `num_epochs` | full dataset passes | not optimizer steps |

Lab-specific defaults: `learning_rate=0.0001`, `num_epochs=1500` in the function definition (example call overrides to 100), `minibatch_size=32`, `prefetch(8)`, 6 classes. These are **not universal LLM hyperparameters**.

## 9. LLM engineering bridge (beyond this notebook)

The same pipeline underlies Transformer training: tensors → linear projections → nonlinear/attention operations → logits → cross-entropy → autograd → optimizer. LLMs generally predict tokens rather than one of six hand signs; logits are shaped over a vocabulary and sequence positions, with masks for padding/ignored tokens. Modern LLM practice often uses PyTorch, AdamW, mixed precision, gradient accumulation, learning-rate warmup, clipping and distributed training. Transformer normalization is typically LayerNorm or RMSNorm rather than BatchNorm. Learn these **after** the current DLS foundations; they are not claims about what this lab implements.

## 10. Student-specific learning checkpoints

**Demonstrated:** student wrote linear layer, cast/sigmoid, one-hot/reshape, Glorot parameters, five-stage forward pass and transposed logit cross-entropy. Public screenshots confirm initialized shapes, forward output and total-loss tests.

**Friction observed:** quoted `"z"` instead of variable `z`; missed closing parentheses in nested `tf.Variable(initializer(...))`; initially unfamiliar with one-hot concept and nested API syntax; requested explanations of the sum-vs-mean and `from_logits=True` connection. These are targeted syntax/shape transfer opportunities, **not** evidence of inability to implement ML.

**Later self-checks (ungraded):** predict shape of each layer for batch size 7; translate a nested TensorFlow call into two intermediate assignments; explain what changes if `from_logits=False`; compare mean-of-batch-means against global mean with uneven batch sizes; implement a two-variable GradientTape update without looking.

**Study guardrail:** during new graded labs, give incremental hints only; don't hand over graded answers. Preserve student-authored attempts and public-test evidence separately from general runnable examples.
