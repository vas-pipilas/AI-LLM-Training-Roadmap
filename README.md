# AI / LLM Engineering Training Roadmap

This repository is my long-term learning record for moving from Voice / Telecom engineering into AI and LLM engineering.

The goal is not to collect courses or badges. I want to understand the technology well enough to design, build, debug, deploy, and operate real AI systems. My existing telecom background is part of the plan rather than something to leave behind: over time I want to combine AI engineering with real Voice, IMS, SIP, SS7, Diameter, observability, and troubleshooting problems.

## Where I am now

**Current phase: Deep Learning Specialization — started 2026-11-05**

### Completed

- ✅ **Python foundation — Complete**
  - Jose Portilla — *Complete Python Bootcamp: From Zero to Hero in Python* (Udemy)
  - Completed September 2026.
  - This is the end of the generic Python-course phase. From here Python should improve mainly by writing code and using it in ML/AI projects.

### Next

- ✅ **Machine Learning Specialization study material and completed labs documented** (external certificate status not independently checked)
- ▶️ **IN PROGRESS: Andrew Ng — Deep Learning Specialization, Course 4 Week 1: Convolutional Neural Networks** (started DLS 2026-11-05; see evidence tracker for observed labs and unverified certificate status)
- After this: PyTorch for Deep Learning, Transformers/LLM engineering and production ML/LLMOps
- Keep writing Python alongside the course instead of only watching lectures.
- Build small exercises/projects that force me to start from an empty file, reason about the problem, implement it, test it, and explain what I built.

See [ROADMAP.md](ROADMAP.md) for the full path and [LEARNING_LOG.md](LEARNING_LOG.md) for progress and things worth revisiting.

## Adaptive, personalized learning policy

[**Adaptive ML/LLM Engineering Training Contract**](knowledge/ADAPTIVE_ML_LLM_TRAINING_CONTRACT.md) — a standing requirement to evaluate my questions, my independently written code, mistakes, learning pace and interests, then adjust the course path toward a real ML/LLM engineering career. No generic certificate conveyor belt. [ROADMAP.md](ROADMAP.md) records the agreed updated sequence: Deep Learning Specialization → PyTorch → Transformers/LLM → production systems and telecom portfolio.

**Current course evidence:** [Deep Learning Specialization Progress Tracker](knowledge/DEEP_LEARNING_SPECIALIZATION_PROGRESS.md). This records student-reported milestones, observed code/tests, recurring blockers and teaching adjustments; it does not fabricate progress.

## Working principle

The loop for this project is:

**Learn → implement → get stuck → understand why → document the useful part → build → certify when the knowledge is real.**

Course completion is useful, but it is not the finish line. Projects and the ability to explain/debug my own work matter more.

## Python coding cheat sheet — start here

[**Canonical Python ML Coding Cheat Sheet**](knowledge/PYTHON_ML_CODING_CHEAT_SHEET.md) — an indexed, beginner-to-intermediate syntax reference for Python essentials, NumPy, Matplotlib, TensorFlow/Keras, sklearn preprocessing, evaluation, and regularization. Includes runnable examples, expected shapes, common mistakes, and copy-friendly recipes.

Extend this same canonical file as I learn new coding topics. Keep the focused notes below as deeper references. GitHub is the durable source of truth; chat memory cannot store the full sheet verbatim.


## Complete Machine Learning Specialization Booklet — Courses 1, 2, and 3

[**Read the full Machine Learning Specialization booklet**](knowledge/MACHINE_LEARNING_SPECIALIZATION_COMPLETE_BOOKLET.md) — the one continuous, human-readable theory/code guide for all three courses: regression and classification; neural networks, evaluation, trees and ensembles; K-means, anomaly detection, recommenders, PCA and Lunar Lander DQN. It consolidates verified notes and lab lessons, without replacing the canonical Python cheat sheet or overstating assessment status.

## Deep Learning history and philosophy

- [Geoffrey Hinton Interview — Complete Guided Study](knowledge/GEOFFREY_HINTON_INTERVIEW_COMPLETE_STUDY.md) — the full 40-minute Heroes of Deep Learning interview explained in accessible but technically faithful language: early backprop and word embeddings, Boltzmann machines, variational inference, ReLU, biological learning, fast weights, capsules, predictable representations, research advice and the symbolic-AI versus vector-thought argument. Includes the exact interview timeline, caveats and links to previous labs.

## ML Engineering Strategy & System Design

[**DLS Course 3 — ML Engineering Strategy & System Design**](knowledge/ML_ENGINEERING_STRATEGY_AND_SYSTEM_DESIGN.md) — evaluation, Bayes error, training-dev diagnostics, error analysis, transfer, multi-task and end-to-end learning, with telecom/LLM applications.

## Deep Learning Specialization — Convolutional Neural Networks

- [**C4 W1 — Keras CNNs: ELI5 brain-cell resurrection guide**](knowledge/DLS_C4_W1_KERAS_CNN_ELI5.md) — Dense vs convolution, NumPy-to-Keras transition, Sequential vs Functional, BatchNorm axes, Happy and SIGNS shape/parameter ledgers, automatic training and validation pitfalls.
- [CNN Python cookbook recipes](knowledge/PYTHON_ML_CODING_CHEAT_SHEET.md#dls-c4-w1--cnn-and-functional-keras-recipes) — reusable layer calls, indexing, dataset and training syntax.

## Core knowledge notes

When a subject becomes foundational enough that I will need it again later, it gets its own detailed reference under `knowledge/`. These are not copied course notes. They are written around the explanations, mistakes, questions, and mental models that actually helped the subject click for me.

They should work both as a deeper refresher when I cannot watch a lecture and as a quick reference months later.

- [Gradient Descent](knowledge/GRADIENT_DESCENT.md) — cost, derivatives/gradients, learning rate, parameter updates, convergence, scientific notation, and the connection to later deep learning.
- [Python for ML — Quick Reference](knowledge/PYTHON_FOR_ML_QUICK_REFERENCE.md) — the Python patterns I keep seeing in ML labs: loops, functions, shapes, accumulation, normalization, feature engineering, and a code-reading checklist.
- [NumPy for ML — Detailed Cheat Sheet](knowledge/NUMPY_FOR_ML.md) — arrays, shapes, indexing, dot products, vectorization, broadcasting, boolean masks, reshaping, neural-network weight matrices, and prediction thresholding.
- [TensorFlow / Keras for ML — Detailed Cheat Sheet](knowledge/TENSORFLOW_KERAS_FOR_ML.md) — Dense layers, Sequential models, input/output shapes, activations, parameters, normalization, training, prediction, and the bridge from NumPy to neural networks.
- [Course 2 Week 1 — Neural Networks, ELI5 Study Guide](knowledge/COURSE_2_WEEK_1_NEURAL_NETWORKS.md) — a worked path from 20 × 20 digit pixels through the 400 → 25 → 15 → 1 network, with shapes, Keras and NumPy forward passes, common mistakes, and self-checks.

- [Course 2 — Backpropagation using a Computation Graph, ELI5 Guide](knowledge/COURSE_2_BACKPROPAGATION_COMPUTATION_GRAPH.md) — tiny-nudge derivatives, forward and backward passes, the chain rule, two worked lab examples, and how gradients feed parameter updates.
- [Fit, Transform, and Predict — ELI5 Deep Dive](knowledge/FIT_TRANSFORM_PREDICT_DEEP_DIVE.md) — what each fit learns, scaler overwrite behavior, train-only preparation, polynomial features, shapes, model selection, and the prediction path from raw inputs.
- [sklearn Preprocessing — Copy-Friendly Cheat Sheet](knowledge/SKLEARN_PREPROCESSING_CHEAT_SHEET.md) — runnable manual and Pipeline examples, CV degree selection, matching preprocessing/model objects, and binary classification evaluation.

- [Decision Trees — Detailed Study Note](knowledge/DECISION_TREES.md) — the supplied Andrew Ng ungraded lab reproduced with verified calculations, a separate illustrative example, safer Python helpers, sklearn usage, overfitting controls and telecom applications.

- [Unsupervised ML and K-means — Detailed Study Note](knowledge/UNSUPERVISED_LEARNING_AND_KMEANS.md) — coordinates, samples/centroids, nested loops, min versus argmin, assignment/update, convergence, scaling, limitations and clustering LLM embeddings versus self-supervised pretraining.

- [Anomaly Detection — complete lab explained](knowledge/ANOMALY_DETECTION.md) — the uploaded server lab from packages and shapes through Gaussian fitting, epsilon selection, TP/FP/FN → precision/recall → F1, plots and actual 11-feature results. Reusable syntax lives in the [canonical anomaly section](knowledge/PYTHON_ML_CODING_CHEAT_SHEET.md#12d-anomaly-detection).

This section should grow selectively. Not every lesson deserves a document; core concepts that later knowledge depends on do.


## Course 3 — consolidated learning booklet

- [**Complete Course 3 Learning Booklet**](knowledge/COURSE_3_COMPLETE_BOOKLET.md) — one human-readable, detailed reading path across K-means, anomaly detection, collaborative filtering, content-based recommendation, PCA, and reinforcement learning, with equations, code, lessons learned, limitations and real-world engineering connections. This is the consolidated booklet, not a duplicate canonical code cheat sheet.
- [**Deep Q-Learning / Lunar Lander — Complete Lab Reference**](knowledge/REINFORCEMENT_LEARNING_DQN_LUNAR_LANDER.md) — explains where the eight state inputs and rewards originate, experience replay, Bellman targets, two Q-networks, TensorFlow tensor shapes, training loop and the completed 650-episode run.
- [**Canonical Python ML Coding Cheat Sheet**](knowledge/PYTHON_ML_CODING_CHEAT_SHEET.md) — now also includes the Reinforcement Learning algorithm and DQN implementation section. Reusable syntax stays here.

## Repository map

- [ROADMAP.md](ROADMAP.md) — the evolving long-term plan and current phase.
- [LEARNING_LOG.md](LEARNING_LOG.md) — milestones, concepts I struggled with, useful explanations, and subjects worth revisiting.
- [knowledge/](knowledge/) — detailed human-readable reference notes for core concepts I will repeatedly need.
- [PROJECTS.md](PROJECTS.md) — training projects and portfolio ideas.
- [CERTIFICATIONS.md](CERTIFICATIONS.md) — certification candidates and, importantly, when I should actually attempt them.

This repository is deliberately written as a human learning journal, not as a corporate project plan. It should change when my knowledge, interests, or the AI ecosystem changes.



- [DLS Course 1 — Shallow Neural Network ELI5 lab study](knowledge/DLS_C1_SHALLOW_NEURAL_NETWORK_ELI5.md) — two-layer forward pass, dimensions, binary cross-entropy and calculus-to-code translation, including actual reported test results.
