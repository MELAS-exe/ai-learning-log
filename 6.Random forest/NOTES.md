# Random Forest

Decision trees are easy to build, use and interpret, but they are unstable and often inaccurate on new samples. Random forests keep much of their simplicity while reducing this weakness.

## Principle

> A random forest is a collection of decision trees. Each tree receives the input, and the final prediction is the **majority vote** (for regression, the **average**).

To build one:

1. Create a **bootstrapped dataset**, the same size as the original, by randomly picking samples **with replacement**. The same sample can be picked more than once.
2. Grow a decision tree on it, considering only a **random subset of features at each split**.
3. Repeat until you have the desired number of trees.

> **Bagging** (bootstrap aggregating) means training models on bootstrapped datasets and combining their predictions. A random forest is bagging **plus** random feature subsets.

## Why It Works

A single tree changes a lot when the data changes. Bootstrapping and random features make the trees **different**, so their individual mistakes partly cancel out in the vote. Without random features, most trees would choose the same strong features first.

## Evaluation: Out-of-Bag (OOB)

Each bootstrapped dataset leaves out some rows, typically about **37%**. These are that tree's **out-of-bag** rows.

To evaluate the forest:

1. For each row, collect the votes of **only the trees that did not train on it**.
2. Take the majority of those votes.
3. Compare it with the true label.

The **OOB error** is the proportion of rows classified incorrectly. It estimates performance on new data without a separate validation set.

## Main Settings

| Setting | Effect |
|---|---|
| **Number of trees** | More is steadier, then the score levels off. It does not cause more overfitting, but training takes longer |
| **Features per split** | Fewer gives more varied but individually weaker trees. A common start for classification is $\sqrt{\text{number of features}}$ |
| **Maximum depth / minimum leaf size** | Limits how complex each tree can be |

These can be tuned using the OOB error or cross-validation.