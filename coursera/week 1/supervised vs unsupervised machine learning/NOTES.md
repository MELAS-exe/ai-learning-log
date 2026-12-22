# Supervised vs Unsupervised Machine learning

## Terminology
- **Training dataset**: the dataset that will have the correct answers which the model will be allowed to see. It is used to train the model.
- **Number of training exemples**: usually noted $m$, it is the number of training exemples, the training exemples is the total number of rows in the training dataset.
- **Single training exemple**: usually noted $(x,y)$, it is a single row of the training exemple dataset. To be more precise we usually accompany the notation with an index $i$ to indicate the corresponding row $(x^{(i)},y^{(i)})$.
- **Input variable/feature**: usually noted $x$, it is the value that the model will take as an entry and will use to make it's prediction.
- **Output/target variable**: usually noted $y$, it is the value that corresponds to the input $x$ in the training set.
- **Estimate**: usually noted $\hat y$, it is the value that our trained model outputs, a good model outputs an estimate close to the real value given an input $x$ from the training set.
- **Function/hypothesis**: usually noted $f$, it is the function that takes $x$ as an input and outputs $\hat y$. The model learns by refining the function as in $\hat y \approx y$.

## What is machine learning
> According to Arthur Samuel (1959), machine learning is the field of study that gives computers the ability to learn without being explicitly programmed.

In general the more opportunities we give a learning algorithm to learn the better it performs.

The main types of machine learning algorithms are:
- **Supervised learning**
- **Unsupervised learning** 
- **Recommender Systems**
- **Reinfocement learning**

## Supervised learning
> Supervised machine learning is teaching the model by showing it the right answers. Given an input $x$ and an output $y$. The machine learns by studying $x \rightarrow y$. 

It has plenty of applications:
|Input($x$)|Output ($y$)|Application|
|-|-|-|
|email|spam?|spam filtering|
|audio|text transcripts|speech recognition|
|English|Spanish|machine translation|
|ad, user info|click|online advertising|
|image, radar info|position of other cars|self-driving car|
|image of phone|defect?|visual inspection|

### Case study: Regression
> Regression is supervised machine learning algorithm that tries to predict a number from an infinitely many possible outputs.

Let's say we want to make a housing price prediction model. Given the fluctuation in prices for the given sizes, we can draw a function that predicts the prices for unknown values. The function can be as simple as a **line**, or as complex as a **curve**.

![alt text](image.png)

### Case study: Classification
> Classification algorithms predicts categories. They predict values among a small number of possible outputs. 

Let's say we want to make a model that detects Breast cancer. We need to know weither a tumor is **malignant** or **benign**. If we assign the malignant tumors the value $0$ and the benign tumors the value $1$. We can plot the size of the tumor to it's class. Here we have a problem where we have to predict a value among two possible outputs.

![alt text](image-1.png)

## Unsupervised learning
> In unsupervised learning we do not give the right answers to the model, we give it the unlabeled data and ask it to find something interesting.

An exemple of unsupervised learning is **Clustering**. Clustering is simply finding and grouping elements that are similar to each other. It is used in *Google News*, *DNA microarray* etc...

## Regression model

### Linear Regression
> Linear regressions is a supervised machine learning algorithm that consist in finding a line that predicts the next value in a graph, if we have a couple $(x,y)$ with $x$ the input and $y$ the output the model is trying to find the couple $(w,b)$ so that $y \approx w*x + b$

## Cost function
> A cost function measures how close the predictions of our model is to the actual value given an input in the training set. 

For our linear regression problem we could have used the **Squared error cost function**. The formula is as follows:

$$J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}(\hat y^{(i)} - y^{(i)})^2$$

Training an algorithm means nudging the values that affect the cost function (in our situation it's $w$ and $b$) to minimze the cost function. 

## Gradient descent
> Gradient descent is an algorithm that helps nudging the parameters of the cost function to reach a local minima.

Here is the formula of the algorithm for the parameter $w$ is as follow:

$$w = w - \alpha * \frac{d}{dw}J(w,b)$$

With: 
- *$=$: an assignement*
- *$\alpha$: the learning rate*
- *$\frac{d}{dw}J(w,b)$: the derivative term of the cost function relative to $w$*

This work has to be done for every single variable of cost function. It is important to compute all and store all of the new values of the parameters in temporary variables first before assinging them to avoid errors.

![alt text](image-2.png)

### Learning rate
>The learning rate is the value by which we nudge the parameters to move toward the local minima.

It is important to choose the learning rate well:
- if it is too small the gradient descent will take too long to complete, which can increase exponentionally the time of training.
- If it is too large we might pass the local minima and have our cost function start increasing to great values.

For a fixed learning rate as we go near a local minimum, the derivative becomes smaller which in turn makes the update steps become smaller.
