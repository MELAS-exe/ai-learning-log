# Multiple Linear Regression

## Definition

> **Multiple linear regression** is a method for modelling the relationship between one numeric variable and two or more other variables. It can be used to **explain** (infer how variables are related) or to **predict**.

**Example:** predicting a person's salary from their education level, weekly working hours and age.

![Multiple linear regression overview](image.png)

- **Independent variables** (predictors, features): the variables used to make the prediction, $x_1, \dots, x_p$.
- **Dependent variable** (target, response): the variable we want to predict, $y$.

*Simple* linear regression has one independent variable. *Multiple* linear regression has two or more.

## The Model

$$y = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_p x_p + \varepsilon = b_0 + \sum_{j=1}^{p} b_j x_j + \varepsilon$$

| Symbol | Meaning |
|---|---|
| $b_0$ | Intercept: predicted $y$ when all predictors are 0 |
| $b_j$ | Coefficient (weight) of predictor $x_j$ |
| $\varepsilon$ | Error: the part of $y$ the model does not explain |
| $p$ | Number of predictors |
| $n$ | Number of observations |

The prediction is written $\hat y$ (the same equation without $\varepsilon$). The **residual** $e_i = y_i - \hat y_i$ is our estimate of the error for observation $i$.

**Interpreting a coefficient:** $b_j$ is the expected change in $y$ when $x_j$ increases by one unit, **holding the other predictors constant**.

### How the coefficients are found

The usual method is **Ordinary Least Squares (OLS)**, which picks the coefficients that minimise the sum of squared residuals:

$$\min_{b_0, \dots, b_p} \sum_{i=1}^{n} (y_i - \hat y_i)^2$$

## Assumptions

### 1. Linearity

The mean of $y$ should be a linear function of the coefficients. Check this with a plot of residuals against predicted values (there should be no curve or pattern), or with partial regression plots. Plotting each predictor against $y$ is a useful first look, but it can mislead because it ignores the other predictors.

A curved relationship can often still be modelled by transforming variables, for example using $\log x$ or $x^2$.

![Linear and non-linear relationships](image-1.png)

### 2. Independence of Errors

The error of one observation should not be related to the error of another. This is often violated in time series data.

![Independence of errors](image-2.png)

**Test:** Durbin-Watson, which detects correlation between *consecutive* residuals. It ranges from 0 to 4:

- about 2: no autocorrelation
- well below 2: positive autocorrelation
- well above 2: negative autocorrelation

### 3. Homoscedasticity

The variance of the errors should be constant. Plot residuals (y-axis) against predicted values (x-axis): the vertical spread should be roughly the same everywhere. A funnel shape indicates **heteroscedasticity**.

![Homoscedasticity](image-3.png)

**Tests:** Breusch-Pagan, White.

### 4. Normally Distributed Errors

The errors should be approximately normally distributed. This applies to the errors, not to the variables themselves. It matters mostly for confidence intervals and p-values in small samples.

![Normality of errors](image-4.png)

**Checks (on the residuals):** QQ-plot, histogram, or the Shapiro-Wilk test.

### 5. No Severe Multicollinearity

> **Multicollinearity** means that an independent variable is highly correlated with one or more of the other independent variables.

The individual effects of the variables then become hard to separate: coefficients are unstable and have large standard errors.

It matters less if the goal is only **prediction** (on data similar to the training data), but it is a real problem if the goal is to **assess the influence** of each predictor.

#### How to detect it

For a model $\hat y = b_0 + b_1 x_1 + b_2 x_2 + b_3 x_3$:

**Step 1.** Fit an auxiliary regression that predicts one predictor from the others. For $x_1$:

$$\hat x_1 = c_0 + c_2 x_2 + c_3 x_3$$

These coefficients are new ones, different from those of the original model.

**Step 2.** Compute $R^2$ for this auxiliary regression:

$$R_1^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum_{i=1}^{n}(x_{1,i}-\hat x_{1,i})^2}{\sum_{i=1}^{n}(x_{1,i}-\bar x_1)^2}, \qquad \bar x_1 = \frac{1}{n}\sum_{i=1}^{n}x_{1,i}$$

A high $R_1^2$ means $x_1$ carries information that is largely redundant with the other predictors.

**Step 3.** Compute the tolerance or the Variance Inflation Factor:

$$T_1 = 1 - R_1^2 \qquad VIF_1 = \frac{1}{T_1} = \frac{1}{1 - R_1^2}$$

**Step 4.** Repeat for every predictor.

A common rule of thumb flags $VIF > 10$, which is the same as $T < 0.1$. Some people use a stricter limit of $VIF > 5$.

#### How to address it

- Remove one of the correlated variables, chosen using domain knowledge.
- Combine the correlated variables into one.
- Use regularisation (e.g. ridge regression) or dimensionality reduction (e.g. PCA).

## Evaluating the Model

**Coefficient of determination**, the share of the variability of $y$ explained by the model:

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}$$

$R^2$ never decreases when you add a predictor, even a useless one. **Adjusted $R^2$** corrects for this:

$$R^2_{adj} = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$$

Other useful measures:

- **RMSE / MAE:** typical size of the prediction error, in the units of $y$.
- **F-test:** tests whether the predictors, taken together, explain anything.
- **t-tests:** test whether each individual coefficient differs from 0.

To judge predictive ability, evaluate on data not used for fitting (test set or cross-validation).

## Regression with Nominal Variables

> **Nominal variables** represent categories with **no natural order** (gender, vehicle type, etc.).

To use them in a regression, we encode them as **dummy variables** that take the value 0 or 1.

**Two categories:** one dummy is enough, e.g. Male = 0, Female = 1. The choice of which gets 0 is arbitrary.

**More than two categories:** numbering them 0, 1, 2 would invent an order and equal spacing. Instead, use $k - 1$ dummies for $k$ categories. For Sedan, Sports car and Family van:

| Vehicle type | IsSportsCar | IsFamilyVan |
|---|---|---|
| Sedan (reference) | 0 | 0 |
| Sports car | 1 | 0 |
| Family van | 0 | 1 |

A third dummy, IsSedan, would be redundant because $IsSedan = 1 - IsSportsCar - IsFamilyVan$. Including all three along with an intercept causes perfect multicollinearity (the **dummy variable trap**).

Each dummy coefficient is the expected difference in $y$ compared with the **reference category**, other predictors being equal.

# Polynomial regression