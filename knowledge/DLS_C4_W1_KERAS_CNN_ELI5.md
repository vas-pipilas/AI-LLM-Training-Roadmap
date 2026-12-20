# DLS Course 4 Week 1 — CNNs in Keras: brain-cell resurrection, part 2

**Lab:** Convolutional Neural Networks Application, C4W1_Assignment_2.py, reviewed 2026-12-20. Based on the learner's completed model implementations, the supplied Python export, and the previous NumPy convolution/pooling lab. The export contains expected comparator outputs and executable training calls, not captured training logs. Architecture and shape arithmetic are checked here; actual accuracy, successful grader execution and certificate status are not asserted. This is an original study reference, not a republication of the course notebook.

**Companions:** [Earlier dense-network lesson](COURSE_2_WEEK_1_NEURAL_NETWORKS.md), [TensorFlow/Keras foundations](TENSORFLOW_KERAS_FOR_ML.md), [canonical Python cookbook](PYTHON_ML_CODING_CHEAT_SHEET.md#dls-c4-w1--cnn-and-functional-keras-recipes), [cumulative diagnostic](CUMULATIVE_LEARNING_DIAGNOSTIC.md).

## 1. The big revelation: same neuron, different connectivity

Remember the old network for 20×20 digits? Each image was turned into 400 numbers, then the Dense layers 400 → 25 → 15 → 1 processed them. A neuron took the weighted sum of every input, added a bias, applied its activation.

A CNN is still a neural network! Its convolutional neuron performs essentially the same weighted sum, but receives a small local patch instead of every pixel. Think of the radar/sonar analogy: slide a detector across an image, report how strongly each patch matches the detector. Unlike a real radar, it is simply a learned numerical transformation; there is no emitted signal. The detector's weights are reused everywhere, so it can recognize a feature in a different position. This is **weight sharing**, not a new independent filter at each location.

| Question | Earlier Dense NN | CNN |
|---|---|---|
| Input per example | Flattened vector of n numbers | Height, width, channels |
| One output calculation | All input features × its weights, plus bias | Local patch × filter weights, plus bias |
| Weights | Separate weights for each input/output pair | Same filter reused at each spatial position |
| Geometry | Not explicitly encoded by the dense connections; order still matters | Local neighborhoods and shared detectors built into the architecture |
| Output | Vector of units | Grid of feature maps, then optional vector |
| Learning | Gradient descent/Adam | Same optimizer and chain rule |
| Keras layer | Dense | Conv2D (often followed by ReLU and pooling) |

Do not confuse **Sequential versus Functional** (how layers are wired) with **Dense versus Conv2D** (what computation a layer performs). Either API can build a dense network, a CNN or a mixture. Both lab CNNs are straight chains, so either could use Sequential. Functional enables more complex connections, not a different kind of training.

### A neuron versus a filter: tiny numerical example

Dense with inputs [2, 3], weights [4, -1], bias 1: z = 2×4 + 3×(-1) + 1 = 6. ReLU leaves 6.

CNN with a 2×2 patch and filter:

~~~text
patch          filter          products
1  2           1  0            1   0
3  4           0 -1            0  -4
~~~

Sum = -3; bias 1 gives -2; ReLU gives 0. Move the SAME filter one step and repeat. If the patch has three channels, the filter has three channels and the sum includes them all. Each filter produces one output channel. The output value at one image/row/column/filter is a neuron activation. 32 filters do NOT mean only 32 scalar activations: a 64×64×32 map has 131,072 activations per image, while the 32 filters have far fewer trainable weights.

In standard Keras convolution the filter is not spatially flipped (technically cross-correlation). The learned detector intuition remains the same.

## 2. Remember the previous NumPy boss

Previously we manually wrote zero padding, one convolution step, four nested loops for forward convolution and pooling, convolution gradients, max masks, distributed gradients and pooling backward. Now Keras does those operations using optimized tensor kernels and automatic differentiation.

~~~python
# One local convolution point from the previous lab:
patch = a_prev_pad[vert_start:vert_end, horiz_start:horiz_end, :]
weights = W[:, :, :, c]
bias = b[0, 0, 0, c]
z = np.sum(patch * weights) + bias
~~~

For an output position h,w:
- vert_start = h * stride; vert_end = vert_start + f.
- horiz_start = w * stride; horiz_end = horiz_start + f.
- Slicing is [start:end] with the end excluded; first spatial axis is row/height, second is column/width.
- Convolution reads all input channels and chooses ONE output filter; pooling reads ONE input channel and reduces the local window.
- Backprop: overlapping windows can contribute multiple gradients to the same input pixel, and reused weights get contributions from every position and example. That is why the NumPy code used += instead of =.
- Max pooling routes gradient to the selected maximum; average pooling distributes it evenly. Ties need a defined convention; the introductory NumPy exercise assumed no ties.
- A zero-padding gradient crop must handle pad=0 separately: a slice [0:-0] is empty.

Keras does not eliminate these calculations. It packages and differentiates them, so engineers can focus on input contracts, architecture, objective, evaluation, performance and debugging. You do not need to rewrite convolution backward from scratch every time, but you need to understand enough to diagnose a broken model.

## 3. Shape language: NHWC

Keras default channels-last images have shape (batch, height, width, channels). One 64×64 RGB image has 12,288 pixel values. Input(shape=(64,64,3)) describes ONE example; the framework adds the batch axis, displayed as None because the model can handle varying batch sizes.

| Axis | Meaning | Example |
|---|---|---|
| 0 | batch/image index | 1080 |
| 1 | height / row | 64 |
| 2 | width / column | 64 |
| 3 or -1 | channels/features | 3 RGB initially, later 8, 16 or 32 learned maps |

Old Andrew Ng NumPy dense notation sometimes used (features,m); Keras normally places examples first. Do not copy a transpose from one convention to another without checking. The new CNN keeps spatial dimensions until Flatten.

For square valid convolution/pooling without dilation: output = floor((input + 2p - f)/s)+1 for symmetric explicit padding p, filter/window f, stride s. For SAME, output = ceil(input/s). A 4×4 convolution at stride 1 can need asymmetric padding (3 total pixels along a dimension); Keras handles it. SAME does not always mean unchanged dimensions: at stride 8 a 64-wide input becomes 8. Max pooling uses its own boundary handling; do not assume SAME means literal zero-valued pooling padding, especially for negative activations.

Filter weights shape (kernel_h,kernel_w,input_channels,output_filters). Count = kernel_h×kernel_w×input_channels×output_filters + output_filters (when bias enabled). Dense params = input_features×units + units. Pooling, explicit padding, ReLU and Flatten have no learned weights.

## 4. Model 1 — Happy CNN, Sequential API

Task: classify an image as smiling or not, a binary prediction. Inputs are RGB images. The export divides pixel values by 255, mapping standard 8-bit values to [0,1], and transposes labels from (1,m) to (m,1).

The list of layers in Sequential is like an ordered route of network processing stages. Each automatically hands its output to the next. The following shape ledger excludes the batch dimension.

| Stage | Output shape | Parameters | Why |
|---|---|---:|---|
| Input | 64×64×3 | 0 | RGB image |
| ZeroPadding2D(3) | 70×70×3 | 0 | 3 pixels each side |
| Conv2D(32,7×7,stride 1,valid) | 64×64×32 | 4,736 | learned local detectors |
| BatchNormalization(axis=3) | 64×64×32 | 128 | normalize each learned channel |
| ReLU | 64×64×32 | 0 | keep positive responses |
| MaxPool2D(default 2×2, stride 2) | 32×32×32 | 0 | local downsampling |
| Flatten | 32,768 | 0 | concatenate feature values |
| Dense(1,sigmoid) | 1 | 32,769 | binary prediction |

### 4.1 Padding and Conv2D

Padding grows 64 to 70; valid 7×7 filter at stride 1 gives 70-7+1=64. Each of the 32 filters has 7×7×3 = 147 weights plus one bias. 32×148 = 4,736. No human specifies the actual detector patterns. Keras initializes them and learns them from labels. Filters can develop edge, texture or more complex representations; there is no guarantee of a particular semantic meaning for every filter.

Explicit padding then valid convolution and automatic SAME convolution can produce the same dimensions here; do not silently substitute layers in a grader that expects a specific architecture.

### 4.2 BatchNorm axis=3 — the question you asked

Yes, axis 3 is the channel dimension, with 32 learned filter outputs. It does NOT mean choose filter number 3. It means preserve one set of normalization statistics and scale/offset values for every channel. For training data shaped (batch,64,64,32), mean and variance for each channel are estimated over batch, height and width. Different channels can have different scales.

Imagine channel 0 responses [2,4,6], channel 1 responses [20,40,60]. Normalization brings their scales into a more comparable range. It computes z_hat = (z - mean) / sqrt(variance + epsilon), then gamma * z_hat + beta. Gamma and beta are learned, so the model can restore a useful scale and offset; epsilon avoids division by zero. BatchNorm can aid optimization, but does not guarantee faster learning or prevent overfitting.

For 32 channels:
- 32 gamma + 32 beta = 64 trainable parameters.
- 32 moving means + 32 moving variances = 64 non-trainable state values.
- Total shown for BatchNorm = 128.
- During training, batch statistics are used and moving statistics updated. During ordinary evaluation/prediction, moving statistics are used instead. They are not updated by gradient descent like gamma and beta.

Do not confuse this with the initial pixel /255 transform, a dataset feature Normalization layer, or Transformer LayerNorm. LayerNorm commonly normalizes across hidden features of each token; BatchNorm pools statistics across examples (and spatial positions in this CNN). The axes determine everything.

### 4.3 ReLU, pooling and Flatten

ReLU is elementwise max(0,z), not a new filter. ReLU(-2)=0 and ReLU(6)=6. It changes values, not the shape. Without nonlinearities, stacked linear transforms would remain linear (apart from nonlinear operations such as max pooling).

A 2×2 pooling window [1,5; 2,3] returns 5. Each channel is pooled independently; 32 channels remain 32. Height/width halve, reducing activation count fourfold. A small shift can sometimes preserve a maximum, but pooling gives limited local robustness, not guaranteed invariance.

Flatten rearranges 32×32×32 into 32,768 features, without learning or reducing information. Dense then combines ALL of those numbers into one logit and sigmoid converts it into a score between zero and one. For a common threshold of 0.5, score 0.84 predicts smile (assuming class 1 means smile). A probability-like output is not necessarily calibrated.

Total model layer parameters = 4,736 + 128 + 32,769 = **37,633** (37,569 trainable and 64 non-trainable). This count excludes optimizer slots; newer Keras summary displays may account for optimizer state after compilation/training. Notice most trainable parameters are in the huge Dense head, not convolution. Modern classifiers often use global average pooling to reduce the head size, but do not change the required lab model.

## 5. Model 2 — six-class signs, Functional API

The SIGNS dataset contains sign images labeled 0–5, with 1,080 train and 120 supplied test images. Shapes in the lab: X_train (1080,64,64,3), Y_train (1080,6); X_test (120,64,64,3), Y_test (120,6). The labels are one-hot encoded (e.g. class 4 becomes [0,0,0,0,1,0]). This is multiclass, not six independent binary questions.

### 5.1 The scary double parentheses are only Python

~~~python
import tensorflow as tf
from tensorflow.keras import layers as tfl

inp = tf.keras.Input(shape=(10,))
layer = tfl.Dense(units=4, activation="relu")  # instantiate a layer object
features = layer(inp)                         # connect it to a symbolic tensor
out = tfl.Dense(units=2)(features)             # same two steps on one line
model = tf.keras.Model(inputs=inp, outputs=out)
~~~

The first parentheses configure the layer; the second apply that object to a tensor. The symbolic KerasTensor describes data that will flow later. It is not a loaded image or a set of predictions. Building the graph connects operations and allows shapes/weights to be established; fitting sends actual examples through them.

In the lab Z1 = Conv2D(...)(input_img); A1 = ReLU()(Z1); P1 = MaxPool2D(...)(A1); similarly Z2,A2,P2; then F = Flatten()(P2); outputs = Dense(...)(F). Each variable holds the output tensor of a stage, not its weights. ReLU() has empty constructor parentheses because defaults are enough; (Z1) still must be there to connect it.

Sequential passes the tensor automatically. Functional wiring does so explicitly. Both produce a Keras Model with trainable variables, summary, compile, fit, evaluate and predict.

### 5.2 Shape and parameter detective

| Stage | Output shape per image | Parameters | Computation |
|---|---|---:|---|
| Input | 64×64×3 | 0 | image |
| Conv2D(8,4×4,s=1,SAME) | 64×64×8 | 392 | (4×4×3 + 1)×8 |
| ReLU | 64×64×8 | 0 | activation |
| MaxPool2D(8×8,s=8,SAME) | 8×8×8 | 0 | ceil(64/8) |
| Conv2D(16,2×2,s=1,SAME) | 8×8×16 | 528 | (2×2×8 + 1)×16 |
| ReLU | 8×8×16 | 0 | activation |
| MaxPool2D(4×4,s=4,SAME) | 2×2×16 | 0 | ceil(8/4) |
| Flatten | 64 | 0 | 2×2×16 |
| Dense(6,softmax) | 6 | 390 | (64+1)×6 |

Total = **1,310 trainable model-layer parameters**. The second convolution sees eight learned channels, not the original RGB three. Each of its 16 filters is 2×2×8. It combines local patterns identified by previous filters. A deeper receptive field covers more of the original image, though boundaries/pooling influence which inputs matter.

The smaller head (64 input values versus 32,768) explains much of the lower parameter count; using Functional does not magically reduce parameters. Aggressive pooling also discards detail; fewer parameters do not guarantee higher accuracy. These are different tasks and models, not a controlled comparison.

Softmax takes six logits and makes the outputs nonnegative and sum to one. Example [0.02,0.05,0.13,0.10,0.65,0.05] predicts class 4 by argmax. Categorical cross-entropy compares that distribution with the one-hot truth; for class 4 it penalizes -log(0.65). If logits are used instead of softmax, configure the matching loss with from_logits=True. Never apply softmax twice or mark probabilities as logits. Integer class IDs instead use sparse categorical cross-entropy.

### 5.3 Why use Functional when a chain would suffice?

Next comes skip connections, which are impossible to express as a simple list of ordinary single-input/single-output layers. A tiny unrelated example:

~~~python
x = tf.keras.Input(shape=(8,))
h = tfl.Dense(8, activation="relu")(x)
h = tfl.Dense(8)(h)
skip = tfl.Add()([x, h])      # list of two compatible tensors
y = tfl.Dense(3)(skip)
residual_model = tf.keras.Model(x, y)
~~~

The identity path bypasses the transformations and adds the original signal back. Both shapes must be compatible. This wiring pattern will appear in ResNet and later Transformer blocks. The actual architectures differ: self-attention mixes information among tokens, not by using this image sliding filter. The shared engineering skills are tensor shapes, residuals, nonlinearities, normalization, losses and gradient flow.

## 6. How training happens without writing backward loops

Happy uses compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']), fit(X_train,Y_train,epochs=10,batch_size=16), evaluate(X_test,Y_test). Signs uses compile with categorical_crossentropy; batches via Dataset.from_tensor_slices((X_train,Y_train)).batch(64), and fit(train_dataset, epochs=100, validation_data=test_dataset).

Compile selects objective, optimizer, metrics. It does not learn from the dataset. At each training step:
1. Get a batch of images and paired labels.
2. Forward through layers; use training-mode BatchNorm if present.
3. Compute cross-entropy against labels; average losses using the configured reduction.
4. Autodiff calculates gradients of loss through Dense, Flatten, pooling, ReLU, normalization and convolution.
5. Adam uses gradient moments to update trainable weights and biases. BatchNorm moving values are maintained separately.
6. Repeat for the next batch; record metrics. An epoch is one pass through the training dataset under normal finite-dataset defaults.

For 1080 training examples batched by 64: 16 full batches + last batch of 56 = 17 steps per epoch. Validation 120 examples: 64+56, two batches. By default batch does not drop the remainder. The dataset pipeline in this export does not explicitly shuffle; for independent training add training-only shuffle before batch if suitable. Do not shuffle inputs and labels independently. Do not provide batch_size again to fit when dataset batches are already formed.

Evaluation is forward with inference behavior and loss/metric computation, not optimizer updates. Predict returns outputs for new images, no ground-truth labels required. Apply exact same preprocessing and keep batch dimension. For binary prediction threshold; multiclass use argmax(axis=-1).

## 7. History and the important evaluation trap

fit returns a History object; history.history is a dictionary from metric name to lists of values, one per logged epoch. Convert to pandas DataFrame, choose columns, plot curves; cookbook has an independent complete mini-example. Accuracy describes decisions while loss measures confidence and mistakes. Falling train loss with rising validation loss suggests overfitting; both high suggests possible underfitting, poor data/optimization or a difficult task, not a diagnosis by itself. Compare to baseline and inspect errors.

**Course 3 lesson in real life:** The lab's variable test_dataset is passed to validation_data on every epoch. It acts as a validation set and does not update gradients, but choosing architecture or epochs based on those curves uses information from it. In production split into training, validation and untouched final test data, with appropriate group/time boundaries, and use final test only after model selection. No actual accuracy is recoverable from the exported script alone. The assignment's narrative describing ~80% is not evidence of this learner's run.

## 8. Your learning evidence — no monkey labels

- Earlier NumPy CNN lab: difficult 4D slicing, height versus width, output-index-to-input-window mapping, selecting one filter/bias and accumulating upstream gradients. With hints, you completed the convolution and backward operations; pooling forward reused the sliding-window pattern successfully. Your mask and distribution exercises demonstrated progress. Continue practicing axis/shape literacy rather than repeating an entire course.
- Happy: correct padding, Conv2D configuration, Dense output; asked why axis=3, which is an excellent semantic question. Initially used a lowercase pooling function name instead of the Keras layer constructor.
- Signs: initially copied sample Conv2D hyperparameters rather than actual requirements, and inserted two equals signs. Corrected the filter/size/stride/padding and symbolic wiring. Later Conv2D, ReLU, pooling, Flatten and Dense attempts match the export with correct chained inputs. ReLU class construction avoids ambiguity over activation-string casing.
- Distinguish constructor vs function call, string literal vs object, tuple describing dimensions vs multiplication giving a number. The same themes appeared in TensorFlow one-hot and the earlier NumPy lab. Improvement: moved from laborious manual indexing to describing whole operations with meaningful shape and layer parameters; independent transfer to a new architecture is not yet demonstrated.

Practical routine: draw input/output shapes; extract actual exercise settings rather than example settings; check layer class name (case sensitive), parameter names and brackets; instantiate and connect; compare model.summary; run the tests; investigate first divergent shape before training. Reference docs are allowed in professional engineering.

## 9. Future mini-practice, not a detour

After the specialization, build a different small CNN from a blank file (e.g. 16×16 grayscale three-class synthetic shapes): predict all shapes, compute parameters manually, wire it in both APIs, run one forward batch, choose correct loss, train/validate/test, inspect curves, save/reload and predict. Add a tiny compatible residual connection, and intentionally debug a channel mismatch. Use a shape ledger to translate NHWC into PyTorch NCHW (batch,channels,height,width) and back. Review feature axis normalization, loss/logit alignment and upstream gradient provenance.

For telecom, a privacy-safe example would use synthetic time-frequency or time×metric grids for anomaly classification. CNNs assume nearby positions have useful structure, so do not treat arbitrary shuffled KPI columns as images without testing that assumption. For LLM engineering, apply the same discipline to batch×sequence×hidden, embeddings, attention masks, residual wiring and vocabulary logits. Do not conflate softmax over six image classes with attention softmax over token positions or next-token softmax over vocabulary.

## 10. References and environment notes

The original export imports course-specific cnn_utils and test_utils and needs datasets; it is not a standalone script. The lab uses older Keras conventions including input_shape= in the first Sequential layer; a separate Input layer is idiomatic for modern examples. The original implementation is retained in the learner's private lab file; only original notes and independently authored examples are checked into the public learning repo.

Official docs: [Sequential](https://www.tensorflow.org/guide/keras/sequential_model), [Functional](https://www.tensorflow.org/guide/keras/functional), [Conv2D](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2D), [BatchNormalization](https://www.tensorflow.org/api_docs/python/tf/keras/layers/BatchNormalization), [MaxPool2D](https://www.tensorflow.org/api_docs/python/tf/keras/layers/MaxPool2D), [Model](https://www.tensorflow.org/api_docs/python/tf/keras/Model). The [cookbook](PYTHON_ML_CODING_CHEAT_SHEET.md#dls-c4-w1--cnn-and-functional-keras-recipes) collects the reusable syntax.
