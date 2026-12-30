# ResNet-50 — the ELI5 field guide
Deep Learning Specialization · Course 4 · Week 2 · Assignment 1 · 2026-12-30

## 1. The big idea: keep what works
Imagine a good email that needs a correction. A plain block rewrites the email; a residual block receives the email and learns an adjustment. The original travels along a shortcut while the main branch computes the adjustment. Both branches execute during training AND inference. This is not conditional layer skipping, nor a computational saving from skipping layers.

In simplified notation, a plain block learns y = F(x); a residual block learns y = x + F(x). If the desired output is 12 and the input is 10, the residual branch needs to produce 2. If 10 is already ideal, it can produce zero. This is a different parameterization, not a guarantee that learning small numbers is always easier. In our actual post-activation block, y = ReLU(x + F(x)). Exact identity with zero residual requires nonnegative input and matching shapes. The main branch can also subtract information; the shortcut does not guarantee all features survive.

## 2. Why training benefits
Two separate problems: degradation (deeper plain models can have worse TRAINING error, not merely overfitting) and vanishing gradients (early layers receive weak learning signals). Residual parameterization makes identity solutions easier to represent and provides extra gradient paths.

Toy scalar chain: if each of ten derivatives is 0.1, the product is 0.0000000001. In a simplified residual block the derivative is 1 + F'(x). If F'(x)=0.1, the derivative is 1.1 instead of 0.1. The direct term comes from differentiating x itself. For vectors, the corresponding expression is I + J_F. In the actual lab, final ReLU also gates the gradient, and a projected shortcut has its own derivative rather than I. Cancellation, exploding gradients and inactive ReLUs remain possible. ResNets mitigate problems, not magically eliminate them.

Backward feedback analogy: passing a whispered message through many people can weaken it. A shortcut gives earlier people another route to receive feedback. This is the intuition that helped the learner understand training. All main-branch parameters still receive gradients through their own paths; the identity branch has no trainable parameters.

## 3. Tensor literacy
Keras channels-last tensors: (batch, height, width, channels), abbreviated NHWC. Input(shape=(64,64,3)) omits batch, which Keras represents as None. A feature channel is a spatial map, not an individual neuron or necessarily a human-interpretable object.
A convolution filter spans all input channels. A 1x1 filter at an RGB location [2,4,6] with weights [.1,.2,.3] yields 2.8 before bias. Multiple filters create multiple output channels. A 1x1 convolution mixes channels independently at each spatial position; a 3x3 convolution also sees neighboring positions. Number of filters controls output depth; stride controls sampling; kernel size controls spatial receptive field.

For dilation 1, valid output length = floor((N-K)/S)+1. Same padding output length = ceil(N/S); at stride 1 it preserves H and W. Valid means no padding, not necessarily shrinking. A 1x1 valid convolution with stride 1 preserves spatial size; with stride 2 it samples every other position. For odd N=15 it produces 8, not 7. A 3x3 valid convolution on 64 gives 62; same gives 64 at stride 1. Explicit zero padding adds zeros before convolution.

## 4. Bottleneck design
Illustrative input (10,64,64,256), filters [64,64,256], f=3.
| Operation | Output |
|---|---|
| Save original | (10,64,64,256) |
| 1x1, 64 filters | (10,64,64,64) |
| 3x3 same, 64 filters | (10,64,64,64) |
| 1x1, 256 filters | (10,64,64,256) |
| Add original, ReLU | (10,64,64,256) |

Compression, spatial processing, expansion. Direct 3x3 256-to-256 has 589824 kernel weights. Bottleneck has 16384+36864+16384=69632, about 88.2% fewer, ignoring biases and normalization. These architectures are not mathematically equivalent. Compression is a design choice, not a requirement for every residual block.

## 5. BatchNorm and ReLU
BatchNormalization(axis=3) keeps statistics per channel, reducing across batch and spatial axes in NHWC. For values 10,20,30, mean 20, population standard deviation about 8.165, standardized values about -1.225,0,1.225 (ignoring epsilon). Then learned gamma and beta scale and shift them. Training uses batch statistics and updates moving mean/variance; inference uses stored moving statistics. Gamma and beta are trainable parameters, moving statistics are nontrainable state. This is different from dividing raw pixels by 255.
ReLU(x)=max(0,x). The first two convolutions have BN then ReLU. The third ends with BN so corrections can be negative: original 10, residual -3 gives 7 after addition and ReLU. Premature ReLU would discard -3 and give 10. The projection shortcut also has no ReLU before addition.

## 6. Exercise 1: identity block
Source: completed C4W2_Assignment_1.py, lines 169–212. The provided first component and learner-completed second, third and merge follow this contract:
| Branch step | Filters | Kernel | Stride | Padding | Follow-up |
|---|---|---|---|---|---|
| Main 1 | F1 | 1 | 1 | valid | BN, ReLU |
| Main 2 | F2 | f | 1 | same | BN, ReLU |
| Main 3 | F3 | 1 | 1 | valid | BN |
| Shortcut | — | — | — | — | original tensor |
| Merge | — | — | — | — | Add, ReLU |

F1,F2,F3 = filters unpacks a three-item list. X_shortcut = X retains a reference to the original tensor; assigning X to a new layer output does not overwrite that original. The shortcut is an identity mapping, not a claim that the entire block always behaves as identity. F3 must equal input channels for this intended identity merge.
The learner initially hardcoded the middle kernel to 1 instead of f and tried tf.Add. Both corrected. User reported identity tests passed.

## 7. Exercise 2: projection block
Source lines 333–384. Same main branch except first stride is s. Shortcut applies 1x1 Conv2D with F3 filters, stride s, valid padding, followed by BN. Both paths must end at the same shape. Example (10,64,64,256), filters [128,128,512], s=2: main shapes (10,32,32,128), (10,32,32,128), (10,32,32,512); shortcut (10,32,32,512). A projection is a learned adapter, not an unchanged copy. It can change channels even with stride 1. Its parameters are trained too.
Learner's five main-branch lines were correct first time. Shortcut initially consumed X rather than X_shortcut and used ReLU instead of BN. Both corrected. The important debugging skill is tracking tensor provenance, not merely matching dimensions. No independent test output is available in the exported script.

## 8. Exercise 3: assembling ResNet-50
Source lines 459–537. Each block call creates new layers and separate weights; reusing Python functions does not share weights. Same seed may give identical initial values for matching shapes, but variables remain independent.
| Stage | Filters | f | First stride | Identity blocks | Output HWC |
|---|---|---|---|---|---|
| Input | — | — | — | — | 64x64x3 |
| Zero pad 3 | — | — | — | — | 70x70x3 |
| Stem conv | 64 | 7 | 2 | — | 32x32x64 |
| Max pool | — | 3 | 2 | — | 15x15x64 |
| 2 | 64,64,256 | 3 | 1 | 2 | 15x15x256 |
| 3 | 128,128,512 | 3 | 2 | 3 | 8x8x512 |
| 4 | 256,256,1024 | 3 | 2 | 5 | 4x4x1024 |
| 5 | 512,512,2048 | 3 | 2 | 2 | 2x2x2048 |
| Avg pool | — | 2 | 2 | — | 1x1x2048 |
| Flatten | — | — | — | — | 2048 |
| Dense softmax | 6 | — | — | — | 6 |

Four projection blocks and twelve identity blocks = sixteen blocks. 16*3 + stem conv + dense = 50 conventionally counted layers. Four extra projection convolutions are not included in that count; BN, pooling and activation layers also excluded. The code creates 53 convolution layers in total. The learner completed all 14 missing lines correctly on first attempt by inspection. This demonstrates specification-following and modular assembly, not independent architecture design.
AveragePooling2D() defaults to 2x2 window and stride 2; averages each channel independently. For [[1,3],[5,7]], result 4. Max pool would yield 7. Flatten reshapes without trainable weights. Dense maps 2048 features to 6 logits then softmax gives six probabilities summing to one.

## 9. Keras cookbook
Functional API: layer = Conv2D(8,3,padding='same'); y = layer(x). First call constructs/configures a layer, second applies it. Sequential is convenient for a single chain; Functional API explicitly represents branches and merges.
```python
from tensorflow.keras.layers import Input, Dense, Add, Activation
from tensorflow.keras.models import Model
inp = Input(shape=(4,))
correction = Dense(4)(inp)
out = Activation('relu')(Add()([correction, inp]))
model = Model(inputs=inp, outputs=out)
```
This independent toy example is not the graded CNN solution. Add performs elementwise addition, not concatenation. [1,2]+[3,4] as tensors gives [4,6], not [1,2,3,4]. Use imported Add or tf.keras.layers.Add, not tf.Add. tf.add is a different low-level operation. For intended residual merges check exact shapes.
Conv2D accepts integer or pair for square kernel and stride. BatchNormalization(axis=3)(x) assumes rank-four NHWC. Activation('relu')(x) applies a layer. ZeroPadding2D((3,3))(x) pads three pixels on each side of both spatial axes. MaxPooling2D((3,3),strides=(2,2))(x) downsamples. AveragePooling2D()(x) averages 2x2 windows. Flatten()(x) preserves batch. Dense(6,activation='softmax')(x) produces class probabilities.
Initializer is a callable factory. initializer(seed=0) constructs an initializer, not zero weights. Identity block defaults to random_uniform; projection block to glorot_uniform (Xavier, scales range by fan-in/out). Keep seed zero for grader. The test can inject lambda seed=0: constant(value=1), making arithmetic predictable. Do not change graded signatures.
Input and Model define a graph; compile configures optimization; fit learns weights. The unused training=False parameter in the lab's ResNet50 factory does not itself control BatchNorm. Modern Keras propagates training mode through model calls; legacy set_learning_phase in the notebook may be unavailable in newer versions.

## 10. Training, evaluation and prediction
The source compiles with Adam(learning_rate=0.00015), categorical_crossentropy, accuracy. Images divided by 255; six-class labels one-hot encoded and transposed to (examples,6). Fit uses 10 epochs, batch size 32. Each batch: forward through both branches, calculate loss, backpropagate, Adam updates parameters. For 1080 examples this is ceil(1080/32)=34 updates per epoch, 340 over ten epochs. The notebook's example log shows 31.11% to 94.91% training accuracy, expected test accuracy >70%; these are reference expectations, not measured learner results. A stale comment says two epochs but executable fit uses ten. Evaluation does not update weights. Accuracy is fraction correct; cross-entropy penalizes low probability on true class. Example true-class probability .8 gives loss -ln(.8)=.223.
The notebook separately loads ./models/resnet50.h5, a pretrained SIGNS model; this is not necessarily the weights just trained. Optional own-image pipeline loads/resizes to 64x64, converts to array, adds batch axis with np.expand_dims(x,axis=0), divides by 255, predicts and uses argmax. Example shape (64,64,3) becomes (1,64,64,3); output (1,6). For multiple examples use argmax(axis=1). Different lighting, backgrounds, framing and preprocessing can create distribution shift. Collect representative data and evaluate on target distribution.
ResNet50V2 is imported but not used to construct the graded model. Do not confuse this post-activation educational ResNet with V2 or assume ImageNet preprocessing applies to SIGNS.

## 11. Debugging checklist
Check kernel f, stride s only at stage entry and projection, F3 matches merge depth, original shortcut reference, BN on both paths before merge, no premature ReLU, correct Add namespace and order, correct block counts, seed, output shape, label format. Run block tests before model summary comparison and training. A model can have correct shape yet wrong wiring; numeric tests with known weights help catch it. A passing architecture comparator does not establish generalization.

## 12. Active recall (answer before reading)
1. Are layers skipped during inference? No, both branches execute.
2. Why can zero residual help? It allows identity for nonnegative input in this block.
3. Why does backprop benefit? An additional gradient route contributes the identity derivative in the simplified case.
4. Why no third ReLU? Preserve signed corrections until addition.
5. Why does 1x1 stride 2 change H/W? It samples fewer positions.
6. Can projection use stride 1? Yes, e.g. stage 2 changes channels.
7. Do repeated block calls share weights? No.
8. Why 50 rather than 54? Conventional count excludes four projection convolutions.
9. What does axis=3 mean? Per-channel normalization across other axes.
10. Why might own-image predictions fail? Target distribution differs from training.
Independent practice after the course: draw both branches from memory; predict shapes for odd spatial sizes; implement a toy dense residual block without a skeleton; compare gradient norms of plain and residual chains with matched initialization. No detour required now.

## 13. Learning checkpoint and LLM bridge
The learner initially thought skip meant conditional execution during inference. The email-correction analogy helped forward intuition; the backward feedback route clarified training. Coding showed strong progress with explicit architecture instructions and reuse, with remaining weakness in branch tensor tracking and careful operation ordering. Guided success is not independent mastery. Preserve these for the planned post-specialization diagnostic.
Transformers also use residual additions around attention and feedforward sublayers. They refine token representations and support gradient propagation. Normalization placement and type differ; attention is not convolution. MoE conditional expert routing is a separate concept.
## Provenance and verification
Based on the supplied completed assignment and tutoring discussion. Original notebook not republished. Source inspected and Python syntax parsed; TensorFlow, external public_tests, dataset and model artifacts unavailable in local verification environment, so no independent execution or accuracy claim. Identity pass reported by learner; other exercises reviewed statically. Reference: He et al., Deep Residual Learning for Image Recognition (2015), https://arxiv.org/abs/1512.03385 (as cited in assignment).
