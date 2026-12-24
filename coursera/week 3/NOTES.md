# Logistic Regression
 
## Definition
 
> **Logistic regression** models the probability of a **dichotomous** dependent variable, one with only two values (present or not, buying or not). Despite its name, it is used for **classification**.
 
**Example:** predicting whether a person has disease A from **age**, **gender** and **smoking**, where $0$ = not diseased and $1$ = diseased. The model estimates the probability of class $1$, and shows which variables are associated with the disease.
 
![Logistic regression overview](image.png)
 
![Data set example](image-1.png)
 
**Why not linear regression?** A probability must lie in $[0, 1]$, but a straight line can go below 0 or above 1.
 
![Linear regression leaving the valid range](image-2.png)
 
![Logistic regression curve](image-3.png)
 
## Model
 
First compute a linear score, then pass it through the **sigmoid** function:
 
$$z = a + \sum_{j=1}^{n} b_j x_j \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$
 
$$\hat y = P(y = 1 \mid x_1, \dots, x_n) = \sigma(z)$$
 
The coefficients are found by **maximum likelihood**: choose the values that make the observed labels most probable.
 
### Interpreting coefficients
 
$$\ln\frac{\hat y}{1 - \hat y} = z$$
 
The left side is the **log-odds**. Increasing $x_j$ by one unit, with the others held constant, multiplies the odds by $e^{b_j}$ (the **odds ratio**).
 
## Decision Boundary
 
> The surface that separates the points predicted as one class from the other. With $n$ input variables, it has $n - 1$ dimensions.
 
A **threshold** turns a probability into a class. With a threshold of $0.5$, we predict $1$ when $\hat y \geq 0.5$, which is when $z \geq 0$. The boundary is therefore $z = 0$: a line for two inputs, a **hyperplane** in general. Adding features such as $x^2$ allows curved boundaries.
 
The threshold can be changed. For disease screening, a lower threshold misses fewer sick people but raises more false alarms.
 
## Cost Function
 
**Binary cross-entropy** (log loss):
 
$$J = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log \hat y^{(i)} + (1 - y^{(i)})\log(1 - \hat y^{(i)})\right]$$
 
It heavily penalises confident wrong predictions. Minimising it is the same as maximising the likelihood. It is **convex** for logistic regression, unlike squared error applied to a sigmoid.
 
## Gradients
 
$$\frac{\partial J}{\partial b_j} = \frac{1}{m}\sum_{i=1}^{m}(\hat y^{(i)} - y^{(i)})\,x_j^{(i)} \qquad \frac{\partial J}{\partial a} = \frac{1}{m}\sum_{i=1}^{m}(\hat y^{(i)} - y^{(i)})$$
 
These look like the linear regression gradients, but here $\hat y = \sigma(z)$.
 
## Evaluating the Classifier
 
| | Predicted 1 | Predicted 0 |
|---|---|---|
| **Actual 1** | True positive (TP) | False negative (FN) |
| **Actual 0** | False positive (FP) | True negative (TN) |
 
- **Accuracy:** $(TP + TN) / \text{total}$. Misleading when one class is rare.
- **Precision:** $TP / (TP + FP)$. Of those predicted positive, how many are?
- **Recall:** $TP / (TP + FN)$. Of the actual positives, how many did we find?
 
## Chi-Square Test (Likelihood Ratio Test)
 
> Tests whether the model is significantly better than a model with **no independent variables** (the *null model*):
 
$$P(y = 1) = \frac{1}{1 + e^{-a}}$$
 
$$\chi^2 = 2\,(\ln L_{model} - \ln L_{null})$$
 
where $L$ is the likelihood, and the degrees of freedom equal the number of added coefficients.
 
- **$p < 0.05$:** the model is significantly better than the null model. The independent variables, taken together, are informative.
- **$p \geq 0.05$:** there is not enough evidence that they improve on the null model.
 
A significant result does not by itself mean the predictions are good.
 
## Pseudo $R^2$
 
Logistic regression has no $R^2$ with the same "share of variance explained" meaning as linear regression. Several substitutes compare the model with the null model:
 
- **McFadden:** $1 - \dfrac{\ln L_{model}}{\ln L_{null}}$
- **Cox & Snell:** $1 - \left(\dfrac{L_{null}}{L_{model}}\right)^{2/m}$. Its maximum is below 1.
- **Nagelkerke:** Cox & Snell rescaled so that the maximum is 1.
 
Their values differ, so always say which one you report.
 