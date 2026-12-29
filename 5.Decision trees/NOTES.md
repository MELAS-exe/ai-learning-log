# Decision Trees

## 1. What is it?

> A decision tree is a series of yes/no questions that leads to a final answer. It can be used for **classification** (answer = a category) or **regression** (answer = a number).

![Decision tree example](image.png)

Every question has a **True/False** answer, but the data can be of several types: boolean (IsFemale), numerical (heart rate), ranked (appetite from 1 to 5) or multiple choice (colour).

## 2. Structure

A tree is read from top to bottom.

| Node | Arrows | Role |
|---|---|---|
| **Root** | out | The first question |
| **Internal node** | in and out | A follow-up question |
| **Leaf** | in | The final answer |

- Different leaves can give the same answer.
- The same feature can appear in several places, **including further down the same branch**, with a different cutoff.

![Same feature with different cutoffs](image-1.png)

## 3. Measuring a split

### Gini

> Gini impurity measures how mixed the classes are in a group. $0$ means pure. With two classes, the maximum is $0.5$.

**For one leaf**, where $p$ is the proportion of True among the samples that reached it:

$$g_{leaf} = 1 - p^2 - (1 - p)^2$$

**For a split**, take the average of the two sides, weighted by their size:

$$g_{split} = \frac{n_{left}}{n}\,g_{left} + \frac{n_{right}}{n}\,g_{right}$$

**The lower, the better.**

**Example:** 10 samples, 4 True and 6 False, so the impurity before splitting is $0.48$.

| Side | True | False | Gini |
|---|---|---|---|
| Left (4) | 3 | 1 | 0.375 |
| Right (6) | 1 | 5 | 0.278 |

$$g_{split} = 0.4 \times 0.375 + 0.6 \times 0.278 = 0.317$$

This is lower than $0.48$, so the split helps.

### Entropy

**Entropy** is an alternative impurity measure: $H = -p\log_2 p - (1-p)\log_2(1-p)$. The value of the entropy ranges from $0$ to $\log_2k$ with 1 being a completly impure subset (*So the lower the entropy the better*).

The entropy measures the impurity of the leaf. Splitting a decision tree aims at getting completly pure subsets. So the drop in entropy after a split is the **information gain**.

The information gain is used to determine whiche configuration of the decision tree to chose. The higher the better. The formula for the information gain is as follows.

$$\text{Gain} = H_{node} - \sum_{i = 0}^{k}\frac{n_i}{n}H_i$$

## 4. Candidate questions for each data type

| Type | Candidate splits |
|---|---|
| Boolean | True / False |
| Numerical | Sort the values, then try $x < t$ for each midpoint $t$ between adjacent distinct values |
| Ranked | Try $x \leq r$ for each rank $r$ except the highest |
| Multiple choice | Try each category and each combination, except all of them at once |

## 5. Building the tree

1. **Start** with all the samples at the root.
2. **Try every candidate split** of every feature.
3. **Pick** the split with the lowest weighted Gini.
4. **Keep it only if** it is lower than the Gini of the current node. Otherwise the node becomes a leaf.
5. **Repeat** on each side, using only the samples that reached it.

A leaf predicts the **majority class** of its samples.

The algorithm is **greedy**: it picks the best split now, without looking ahead.

## 6. Avoiding overfitting

A tree grown without limits can memorise the training data. Ways to control it:

- **Maximum depth**
- **Minimum samples** per node or leaf
- **Pruning:** removing branches that add little
- **Random forests:** combining many different trees

## 7. Regression trees

Instead of Gini, choose the split that most reduces the **squared error** (variance). A leaf predicts the **mean** of its samples.

