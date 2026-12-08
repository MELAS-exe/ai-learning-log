# Day 1: micrograd, building a neural network from scratch

**Source:** Andrej Karpathy, *Neural Networks: Zero to Hero*, video 1: "The spelled-out intro to neural networks and backpropagation: building micrograd" ([karpathy.ai/zero-to-hero](https://karpathy.ai/zero-to-hero.html))
**Code:** [`micrograd.ipynb`](micrograd.ipynb)

In one sentence: **a neural network is a big math expression; training it means computing how the loss changes with each weight (backpropagation), then nudging every weight in the direction that lowers the loss (gradient descent).**

---

## 1. Derivatives: how sensitive is the output to an input?

The derivative of `f` at `x` says how much `f` moves if you nudge `x` a tiny bit:

```python
def f(x):
  return 3*x**2 - 4*x + 5

h = 0.00001
x = 2/3
(f(x + h) - f(x)) / h   # ≈ 0: at x = 2/3 the curve is flat (its minimum)
```

With several inputs, each input has its own derivative (a *partial derivative*). For `d = a*b + c`, nudging `c` by `h` moves `d` by `h`, so `dd/dc = 1`. In the same way, `dd/da = b` and `dd/db = a`.

Computing derivatives numerically like this is useful **to check** your gradients. It's far too slow to train a network with.

## 2. The `Value` object: a number that remembers where it came from

Each `Value` stores:

| Field | Meaning |
|---|---|
| `data` | the number itself |
| `grad` | derivative of the final output (the loss) with respect to this value. Starts at `0.0` |
| `_prev` | the values it was computed from (its children in the graph) |
| `_op` | the operation that produced it (`+`, `*`, `tanh`, ...) |
| `_backward` | a small function that passes the gradient down to its children |

Every operation builds a node in a **computation graph**, and every operation knows its own **local derivative**:

| Operation | Local derivative passed to the inputs |
|---|---|
| `out = a + b` | `a.grad += out.grad`, `b.grad += out.grad` (a `+` just routes the gradient through) |
| `out = a * b` | `a.grad += b.data * out.grad`, `b.grad += a.data * out.grad` |
| `out = tanh(x)` | `x.grad += (1 - t**2) * out.grad` |
| `out = exp(x)` | `x.grad += out.data * out.grad` |
| `out = x**k` | `x.grad += k * x.data**(k-1) * out.grad` |

Subtraction and division don't need their own backward. They're built from the operations above: `a - b = a + (-b)` and `a / b = a * b**-1`. The `__r...__` methods (`__radd__`, `__rmul__`, `__rsub__`, `__rtruediv__`) make `2 * a`, `1 - a` and `2 / a` work when the plain number is on the left.

```python
def __mul__(self, other):
  other = other if isinstance(other, Value) else Value(other)
  out = Value(self.data * other.data, (self, other), '*')

  def _backward():
    self.grad += other.data * out.grad   # chain rule: local derivative × gradient from above
    other.grad += self.data * out.grad

  out._backward = _backward
  return out
```

## 3. Backpropagation = the chain rule, applied backward

**Chain rule:** if `z` depends on `y` and `y` depends on `x`, then `dz/dx = dz/dy * dy/dx`.

So each node only needs two things: its **local** derivative and the gradient arriving **from above** (`out.grad`). Starting from the output (`grad = 1.0`, because `do/do = 1`) and walking backward, **one pass gives the gradient of every value in the graph**. That's why training big networks is affordable.

The nodes must be processed in **topological order, reversed**: a node's gradient has to be complete before it's passed further down.

```python
def backward(self):
  topo, visited = [], set()
  def build_topo(v):
    if v not in visited:
      visited.add(v)
      for child in v._prev:
        build_topo(child)
      topo.append(v)          # a node is added only after all its children
  build_topo(self)

  self.grad = 1.0
  for node in reversed(topo):  # output first, inputs last
    node._backward()
```

### Why `+=` and not `=`
If a value is used more than once (e.g. `b = a + a`), gradients from each path must **add up** (multivariable chain rule). With `=`, the second path would overwrite the first and give wrong gradients.

## 4. A neuron

A neuron computes a weighted sum of its inputs plus a bias, then squashes it with an **activation function**:

```
out = tanh(w1*x1 + w2*x2 + ... + b)
```

- **Weights `w`** say how much each input matters. The **bias `b`** shifts the neuron's trigger point.
- **`tanh`** squashes any number into (-1, 1). This non-linearity is what lets stacked layers learn more than a straight line.
- You can implement `tanh` as one operation, or build it from `exp`, `-` and `/`. Both give the **same gradients**, which shows that the level of detail of an operation is your choice, as long as you know its local derivative.

## 5. Same thing in PyTorch

PyTorch does exactly what micrograd does, but on **tensors** (arrays of numbers) instead of single scalars, which makes it fast:

```python
x1 = torch.Tensor([2.0]).double(); x1.requires_grad = True
...
o = torch.tanh(x1*w1 + x2*w2 + b)
o.backward()
x1.grad.item()   # -1.5, same as micrograd
```

My micrograd gradients matched PyTorch's.

## 6. Neuron → Layer → MLP

```python
class Neuron:  # nin inputs → 1 output
class Layer:   # nout neurons side by side, all seeing the same inputs
class MLP:     # layers in sequence: each layer's output is the next one's input

n = MLP(3, [4, 4, 1])   # 3 inputs → 4 neurons → 4 neurons → 1 output (41 parameters)
```

**MLP** = multi-layer perceptron. `parameters()` collects every weight and bias so the training loop can update them all.

## 7. Loss and training

The **loss** is one number that measures how wrong the network is. Here it's the sum of squared errors:

```python
loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
```

It's 0 when every prediction equals its target, and grows the further off they are.

**The training loop** (gradient descent) repeats 4 steps:

```python
for k in range(20):
  ypred = [n(x) for x in xs]                                  # 1. forward pass
  loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

  for p in n.parameters():                                    # 2. reset gradients
    p.grad = 0.0
  loss.backward()                                             # 3. backward pass

  for p in n.parameters():                                    # 4. update
    p.data += -0.1 * p.grad
```

- **Minus sign:** the gradient points toward *increasing* loss, so we step the other way.
- **Reset gradients:** `_backward` uses `+=`, so without the reset, gradients from earlier iterations pile up and each step is too big and points the wrong way. (In PyTorch this is `optimizer.zero_grad()`.)
- **Learning rate (`0.1`):** the step size. Too big and you overshoot, so the loss bounces or explodes. Too small and training is very slow.

A real run of the corrected notebook: the loss went **6.24 → 3.74 → 1.88 → 1.34 → 1.40 → 1.58 → 0.06 → ... → 0.01**. Notice the small rise at steps 4–5: the step overshot a bit before settling. That's the learning rate trade-off in action.

---

## Corrections made to the notebook

- `_children={}` → `_children=()`: a `{}` default is a dict (not a set) and a **mutable default argument**, a classic Python trap.
- Added `__rsub__` and `__rtruediv__` so `1 - a` and `2 / a` work. Checked against a numeric derivative: `-0.5` vs `-0.49999975`.
- The training cell now creates a **fresh `MLP`** first, so re-running it shows the full loss curve instead of continuing from an already-trained network.

> Outputs saved in the notebook come from the previous Colab run. Re-run it top to bottom in Colab to refresh them.

## Questions I answered (self-check)

1. **Why go backward?** So the chain rule can be applied step by step: each node multiplies its local derivative by the gradient from above, and one pass gives every gradient.
2. **Why `+=`?** A value used in several places gets gradient from each path, and those must be summed, not overwritten.
3. **Why reset gradients?** Otherwise they accumulate across iterations and the updates are wrong.
4. **Learning rate too big?** You overshoot the minimum and the loss can explode.

## Key vocabulary

**gradient** · **chain rule** · **backpropagation** · **computation graph** · **topological sort** · **neuron / weight / bias** · **activation function (tanh)** · **MLP** · **forward pass** · **loss (squared error)** · **gradient descent** · **learning rate**
