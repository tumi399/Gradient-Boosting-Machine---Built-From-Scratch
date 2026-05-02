# Gradient Boosting Machine (GBM) - Built From Scratch

## Introduction

Gradient Boosting Machine (GBM) is one of the most powerful ensemble learning algorithms in machine learning. Instead of relying on a single model, GBM combines multiple weak learners to gradually build a stronger and more accurate predictive model.

The core idea behind GBM is *boosting*: models are trained sequentially, where each new model focuses on correcting the mistakes made by the previous ones. In this project, **Regression Trees** are used as the weak learners. Each tree is trained to fit the residual errors produced during the previous iteration, allowing the overall model to continuously improve over time.

This project was built to deeply understand and implement the internal mechanics of the Gradient Boosting Machine algorithm from scratch using only Python and NumPy, without depending entirely on high-level machine learning libraries.

To evaluate its effectiveness, the custom implementation is applied to the Breast Cancer dataset for tumor classification and directly compared against the industry-standard `scikit-learn` implementation.

---

## Highlights

- **GBM From Scratch:** Implemented the Gradient Boosting workflow manually, including boosting iterations, residual learning, and prediction updates.
- **Regression Trees as Weak Learners:** Built custom Regression Trees that serve as the weak models inside the boosting process.
- **Custom Evaluation Metrics:** Accuracy, Confusion Matrix, and Classification Report were implemented manually while maintaining a familiar output format.
- **Direct Benchmarking:** Provides side-by-side comparisons between the custom implementation and `scikit-learn` in terms of performance and execution speed.
- **Educational Focus:** Designed primarily to understand the mathematical intuition and internal workflow of GBM rather than simply using prebuilt APIs.

---

## 📂 Core Components

### Models

Python files containing the core machine learning logic:

- `decision_tree.py` → Custom implementation of the Regression Tree algorithm.
- `gradient_boosting.py` → Implementation of the Gradient Boosting classifier using Regression Trees as weak learners.

### Metrics

Custom-built evaluation utilities for:

- Accuracy
- Confusion Matrix
- Classification Report

### Execution Scripts

Ready-to-run scripts for training and evaluating both implementations:

- `main_custom.py`
- `main_sklean.py`

---

## 🚀 How to Run & Preview

You can explore and run the project in two different ways depending on your preference.

### A. Interactive Preview (Jupyter Notebooks)

For a step-by-step walkthrough and visual exploration of the training process, open the provided notebooks.

#### `GBM_sklearn_Custom.ipynb`

Demonstrates how the custom-built GBM model works internally, including training behavior and prediction results.

#### `GBM_sklearn.ipynb`

Runs the same classification pipeline using `scikit-learn` to provide a performance benchmark and comparison reference.

---

### B. Quick Execution via Terminal

If you prefer running the project directly from the terminal, use the following scripts.

#### 1. Run the custom GBM implementation

```bash
python main_custom.py
```

> **Note:** Training may take longer because the tree-splitting logic is implemented primarily with standard Python loops for educational clarity.

#### 2. Run the Scikit-learn implementation

```bash
python main_sklean.py
```
