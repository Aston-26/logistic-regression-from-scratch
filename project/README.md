# Logistic regression from scratch
#### Video Demo:  https://youtu.be/VZQb5tTwf2Y
#### Description: My final project for Harvard's CS50P (CS50's Introduction to Programming with Python)! An implementation of logistic regression in Python from scratch, using NumPy for linear algebra and Scikit-Learn for random generation of datasets. Supports random generation of datasets with specific parameters and control over training parameters.

## How to run
- Install dependencies
```bash
pip install -r requirements.txt
```
- Run the main program
```bash
python project.py
```
- Run the test program
```bash
pytest test_project.py
```

## Key terms
- Samples - The number of data points
- Features - The number of attributes of each data point
- Epochs - The number of iterations over the entire dataset (all samples)
- Simulations - How many times to run the program with the same parameters, using a new random dataset each time
- Learning rate - The amount the weights are updated during gradient descent, a greater learning rate means larger steps are taken.

## In-depth file overview
- **`project.py`** - Used to run the machine learning algorithm and change parameters using the command line interface

  - `sigmoid(z)` - Takes a 1D array `z` as input and calculates the activation values using the sigmoid function $1 / (1 + e^{-z})$

  - `train(X, y, a, epochs)` - Takes four inputs, the main two being a 2D NumPy array `X` of all data points and their corresponding features, and a 1D array `y` storing their corresponding known labels. `a` is the learning rate and `epochs` is simply the number of epochs, both of which can be changed using the global variables provided in `project.py`. The function will then use gradient descent and return a 1D array `w` of weights and a single real number `b` representing the bias.

  - `predict(X, w, b)` - Takes three inputs, `X`, `w` and `b` all as described above, then applies the learned parameters `w` and `b` to `X`. It uses the sigmoid function along with the results from training to classify each data point,  then returns a 1D array `y_predicted` of boolean predictions.

  - `simulate(samples, features, epochs, seed)` - Takes `samples`, `features`, `epochs` and `seed` as input, the former three as described above. Seed is an optional input allowing the same data set to be used in multiple different simulations, which is useful in testing the effect of changing one of the parameters. It randomly generates the dataset using Scikit-Learn and then returns `accuracy`, which is how accurate the predictions are to the actual data, along with `weight_diff` and `bias_diff`, the largest differences from Scikit-Learn's weights and bias.

  - `main()` - Manages the command line interface for the program, getting user input, calling appropriate functions and printing results.

- **`test_project.py`** - Provides unit testing for the `sigmoid()`, `predict()`, `simulate()` and `train()` functions

- **`requirements.txt`** - List of dependencies to run the `project.py` and `test_project.py` programs


## Effect of changing parameters

This is a combination of what is expected and what I observed when varying one parameter while keeping the rest constant.

- Number of samples - More samples means the measured accuracy is more consistent between simulations since random fluctuations have less effect on the final result
- Number of features - More features can potentially improve classification accuracy, but also increase the complexity of training and computation required
- Number of epochs - More epochs give more opportunities to reach the minimum of the cost function, but after converging to the minimum more epochs are essentially useless and increase computation required
- Number of simulations - More simulations means more consistent final accuracy results as random variation between simulations is averaged out
- Learning rate - A higher learning rate can speed up training and reduce the number of epochs required but can also cause the model to overshoot or never converge to the optimal value

## Checking against Scikit-Learn
`simulate()` also trains Scikit-Learn's `LogisticRegression` (with regularisation turned off) on the same data and compares its weights and bias to mine. Running 100 simulations with 1000 samples, 10 features and 20000 epochs the largest differences were on the order of $10^{-7}$, confirming that my implementation is correct.

This comparison also showed why just checking my model gave the same classifications as Scikit-Learn is not enough on its own. With the old parameters of 0.05 for learning rate and 1000 epochs, the accuracy of my model was almost identical to Scikit-Learn's, but its weights could differ by more than 1, for example 3.4 instead of 5.5, because gradient descent had not finished converging. Increasing the learning rate to 0.2 and the number of epochs fixed this.

## Limitations
- Each simulation tests the model on the same data it is trained on, so we can only test the training accuracy of the model, not its ability to classify unseen data
- The program has long runtimes for complex input parameters, e.g. a large number of features or samples
- The current program only uses a linear decision boundary, but a polynomial decision boundary may provide a better fit to the data, thus improving accuracy


## Optimisation
- In the predict function where previously it classified using python loops, NumPy vectorisation was introduced to reduce runtime

```python
# Before
y_predicted = []
for y in y_hat:
    if y >= 0.5:
        y_predicted.append(1)
    else:
        y_predicted.append(0)

# After
y_predicted = y_hat >= 0.5
```
