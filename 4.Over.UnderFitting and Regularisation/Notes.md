# Overfitting, Underfitting and Regularisation
 
Two of the most common problems in training come from a mismatch between the **complexity of the model** and the data available: **overfitting** and **underfitting**.
 
## Overfitting
 
> The model is too complex for the data: it learns the noise in the training set as if it were a rule.
 
Example: fitting a high-degree polynomial to data that is roughly linear or quadratic.
 
The training score can be excellent, while the score on unseen data is much worse.
 
![Overfitting](image-1.png)
 
## Underfitting
 
> The model is too simple to capture the pattern in the data.
 
Example: fitting a straight line to quadratic data, where polynomial regression would do better.
 
![Underfitting](image.png)
 
## Bias and Variance
 
- **High bias** (underfitting): the model's assumptions are too restrictive.
- **High variance** (overfitting): the model changes a lot when the training data changes.
 
## Detecting the Problem
 
| | Training error | Validation error |
|---|---|---|
| Underfitting | High | High, close to training |
| Overfitting | Low | Much higher than training |
| Good fit | Low | Low, close to training |
 
What counts as "high" depends on the task, so compare with a baseline.
 
Use the **validation (dev) set** to make choices, and the **test set** only once at the end. A large gap between validation and test scores can mean the sets are too small, come from different distributions, or that many choices were tuned to the validation set. **Cross-validation** gives a steadier estimate on small datasets.
 
![Detecting a bad fit](image-2.png)
 
## Fixes
 
| Underfitting | Overfitting |
|---|---|
| Use a more powerful model | Use a simpler model |
| Add useful features | Remove features |
| Reduce regularisation | Increase regularisation |
| Train longer, if not converged | Get more data, or stop early |
 
## Regularisation
 
> Adds a penalty on model complexity to the training objective.
 
$$\text{Objective} = \text{Loss} + \lambda \times \text{Penalty}$$
 
- $\lambda = 0$: no regularisation.
- $\lambda$ too large: the model becomes too simple and underfits.
 
| Type | Penalty | Effect |
|---|---|---|
| **L2 (ridge)** | $\sum_j w_j^2$ | Shrinks weights towards 0 |
| **L1 (lasso)** | $\sum_j \lvert w_j \rvert$ | Can set some weights exactly to 0 |
 
The bias $b$ is usually not penalised. **Scale the features** first, so that the penalty treats them comparably.
 
With the usual scaling, L2 adds $\frac{\lambda}{2m}\sum_j w_j^2$ to the cost and $\frac{\lambda}{m} w_j$ to each gradient.
 
**Controls in other models:**
 
- **SVM:** $C$ (smaller means stronger regularisation), and $\gamma$ for the RBF kernel (smaller means a smoother boundary)
- **Decision trees:** maximum depth, minimum samples per leaf
- **Neural networks:** L2 (weight decay), L1, dropout, early stopping
 
## Feature Engineering
 
Adding features increases model complexity, and removing them reduces it.
 
- **Polynomial features:** from $x_1, x_2$ to $x_1, x_2, x_1x_2, x_1^2, x_2^2$
- **$\log(x)$:** for positive, right-skewed data
- **$\log(1 + x)$:** the same, when $x$ can be 0
- **Encoding categorical variables:** e.g. dummy variables
- **Combinations:** e.g. length × width = area
 
## Getting More Data
 
More data usually helps with **overfitting**. It rarely helps with **underfitting**, because the model cannot represent the pattern however many examples it sees.
 
![Effect of more data](image-3.png)
 