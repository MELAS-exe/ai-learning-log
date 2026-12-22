# Day 5: a digit recognizer in pure numpy (MNIST)

**Source:** Samson Zhang, [Building a neural network from scratch](https://www.youtube.com/watch?v=w8yWXqWQYmU) (extra, outside the plan)
**Code:** [`mnist_from_scratch.ipynb`](mnist_from_scratch.ipynb)

In micrograd (Day 1) every number was its own `Value` object. Here the same ideas run on **whole matrices at once** with numpy, which is how real libraries work. The network reads a 28×28 image (784 pixels) and outputs a probability for each digit 0–9.

## The network

```
input 784  →  hidden 10 (ReLU)  →  output 10 (softmax)
```

| Step | Formula | Shape |
|---|---|---|
| Input | `A0 = X` (pixels / 255) | 784 × m |
| Hidden | `Z1 = W1·A0 + b1`, `A1 = ReLU(Z1)` | 10 × m |
| Output | `Z2 = W2·A1 + b2`, `A2 = softmax(Z2)` | 10 × m |

`m` is the number of images. Each column is one image, so one matrix product handles the whole dataset.

- **ReLU** `max(0, z)` is the hidden activation. It's cheap, and its derivative is just `z > 0`.
- **Softmax** turns the 10 output scores into probabilities that sum to 1. Subtracting the max before `exp` keeps it numerically stable.

## Loss and backpropagation

The loss is the **cross-entropy**: `L = -(1/m) Σ Y·log(A2)`, where `Y` is the one-hot label. It's large when the network gives a low probability to the right digit.

Combined with softmax, its derivative is simply `dZ2 = A2 - Y`. From there it's the chain rule, as in micrograd, but with matrices:

```python
dZ2 = A2 - one_hot_Y
dW2 = 1/m * dZ2.dot(A1.T)
db2 = 1/m * np.sum(dZ2, axis=1, keepdims=True)
dZ1 = W2.T.dot(dZ2) * deriv_ReLU(Z1)   # gradient flows back through W2, then through ReLU
dW1 = 1/m * dZ1.dot(X.T)
db1 = 1/m * np.sum(dZ1, axis=1, keepdims=True)
```

Then gradient descent updates every parameter: `W := W - α·dW`, with `α = 0.1` for 500 iterations.

**Link to Day 1:** `dZ1 = W2.T·dZ2 * g'(Z1)` is exactly micrograd's rule "local derivative × gradient from above", done for every neuron and every image at once.

## Data

- `mnist_train_small.csv` from Colab's `sample_data`: 20,000 images, one row per image, label in column 0. **The file has no header row**, hence `header=None`.
- Shuffled, then split into 1,000 images for **dev** (to check accuracy on images the model never trained on) and the rest for training.

## Result

**88.7% accuracy on the dev set** after 500 iterations (from the earlier run; re-run in Colab to refresh the outputs). Training accuracy is about the same, so the model isn't overfitting. It's simply small.

## Fixes made to the tutorial code

- **Bug:** `W1, db1, W2, b2, = update_params(...)` assigned the result to `db1`, so `b1` was never updated. Fixed to `W1, b1, W2, b2 = ...`.
- `header=None` in `read_csv`, otherwise the first image is used as column names and lost.
- The loss is now described correctly as cross-entropy, with `A2 - Y` as its derivative with respect to `Z2`.

## Ideas to improve it

- **64–128 hidden neurons** instead of 10: more capacity, usually 95%+.
- **He initialization** (`randn * sqrt(2/n_in)`) instead of `* 0.01`: better suited to ReLU, so training starts faster.
- **Mini-batches** (e.g. 64 images per update): many more updates per pass over the data.
- **Confusion matrix** on the dev set: see which digits get mixed up (4 vs 9, 3 vs 5...).
