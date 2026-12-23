# Supervised vs Unsupervised Machine Learning

## What is Machine Learning?

> Arthur Samuel (1959) described machine learning as the field of study that gives computers the ability to learn without being explicitly programmed.

In general, the more good-quality data a learning algorithm gets, the better it performs, up to the limit of what the model and features can express.

The main types of machine learning are:

- **Supervised learning**
- **Unsupervised learning**
- **Reinforcement learning:** an agent learns by acting and receiving rewards.

**Recommender systems** are a major application area, which can use these approaches.

## Terminology

| Term | Notation | Meaning |
|---|---|---|
| Training set | | The data the model learns from. In supervised learning it includes the correct answers |
| Number of training examples | $m$ | Number of rows in the training set |
| Training example | $(x, y)$ | One row. The $i$-th row is $(x^{(i)}, y^{(i)})$ (an index, not a power) |
| Input / feature | $x$ | What the model receives to make a prediction |
| Output / target | $y$ | The true value associated with $x$ |
| Prediction / estimate | $\hat y$ | What the model outputs |
| Model / hypothesis | $f$ | The function mapping $x$ to $\hat y$. Training looks for an $f$ such that $\hat y \approx y$ |
| Parameters | $w, b$ | The values learned during training |

A good model predicts well on **new data**, not only on the training set.

## Supervised Learning

> The model learns a mapping $x \rightarrow y$ from examples that include the right answers.

| Input ($x$) | Output ($y$) | Application |
|---|---|---|
| Email | Spam? | Spam filtering |
| Audio | Text transcript | Speech recognition |
| English | Spanish | Machine translation |
| Ad, user info | Click? | Online advertising |
| Image, radar info | Positions of other cars | Self-driving cars |
| Image of a phone | Defect? | Visual inspection |

### Regression

> Predicts a **number**, with infinitely many possible outputs.

Example: predicting a house's price from its size. We fit a function to the known prices, then use it for sizes we haven't seen. The function can be a **line** or a **curve**.

![House price regression](image.png)

### Classification

> Predicts a **category**, from a limited set of possible outputs.

Example: deciding whether a breast tumour is **benign** ($0$) or **malignant** ($1$) from its size. By convention, $1$ marks the class we are trying to detect.

![Tumour classification](image-1.png)

## Unsupervised Learning

> The data has no labels. The algorithm looks for structure on its own.

- **Clustering:** grouping similar items (e.g. Google News stories, DNA microarray data).
- **Anomaly detection:** finding unusual data points (e.g. fraud).
- **Dimensionality reduction:** representing data with fewer features while keeping most of the information.

## Linear Regression

> A supervised algorithm that models $y$ as a straight-line function of $x$.

With one input variable:

$$f_{w,b}(x) = wx + b$$

- $w$: the slope (how much $\hat y$ changes when $x$ increases by 1)
- $b$: the intercept (the prediction when $x = 0$)

Training means finding $w$ and $b$ such that $\hat y^{(i)} \approx y^{(i)}$.

## Cost Function

> Measures how far the model's predictions are from the true values across the training set.

**Squared error cost:**

$$J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}\left(\hat y^{(i)} - y^{(i)}\right)^2$$

The $\frac{1}{2}$ only makes the derivative tidier. Training means finding the parameters that **minimise** $J$.

## Gradient Descent

> An iterative algorithm that adjusts the model's parameters to reduce the cost.

Repeat until convergence:

$$w := w - \alpha \frac{\partial J}{\partial w} \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

- $:=$ means assignment
- $\alpha$ is the learning rate
- $\frac{\partial J}{\partial w}$ is the partial derivative of the cost with respect to $w$

For linear regression with squared error:

$$\frac{\partial J}{\partial w} = \frac{1}{m}\sum_{i=1}^{m}\left(\hat y^{(i)} - y^{(i)}\right)x^{(i)} \qquad \frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\left(\hat y^{(i)} - y^{(i)}\right)$$

**Update simultaneously:** compute all the gradients first, then update all the parameters.

![Gradient descent](image-2.png)

In general, gradient descent can end up in a local minimum. The squared error cost of linear regression is **convex**, so any minimum it has is the global one.

### Learning Rate

> Controls the size of each update step.

- **Too small:** training is very slow.
- **Too large:** steps can overshoot the minimum, and the cost may oscillate or diverge.

With a fixed $\alpha$, steps naturally shrink near a minimum because the gradient approaches zero.

**Tip:** plot $J$ against the iteration number. It should go down steadily. Try values such as 0.001, 0.01 and 0.1.