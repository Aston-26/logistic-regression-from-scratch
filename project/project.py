import numpy as np # numpy used for linear algebra
from sklearn.datasets import make_classification # scikit-learn used to create random datasets
from sklearn.linear_model import LogisticRegression # used to compare my results to a model that is known to be correct

# Value of constants can be changed here if required
DEFAULT_SAMPLES = 200
DEFAULT_FEATURES = 2
DEFAULT_LR = 0.20
DEFAULT_EPOCHS = 50000
DEFAULT_SEED = None

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(X, y, a=DEFAULT_LR, epochs=DEFAULT_EPOCHS):
    m, n = X.shape # m x n matrix

    w = np.zeros(n)
    b = 0 # bias

    # see README for information about epochs
    for epoch in range(epochs):

        z = X @ w + b
        # array of predicted probabilities of positive outcome / class 1
        # the same as E[Y∣X]
        y_hat = sigmoid(z)

        # use formula for derivatives to update weights and biases
        dJdw = (1/m) * X.T @ (y_hat - y)
        dJdb = (1/m) * np.sum(y_hat - y)
        w -= a * dJdw
        b -= a * dJdb

    return w, b


def predict(X, w, b):
    z = X @ w + b
    y_hat = sigmoid(z)
    y_predicted = y_hat >= 0.5

    return y_predicted


def simulate(samples=DEFAULT_SAMPLES, features=DEFAULT_FEATURES, epochs=DEFAULT_EPOCHS, seed=DEFAULT_SEED):

    X, y = make_classification(
        n_samples = samples,
        n_features = features,
        n_classes = 2,
        n_informative=features,
        n_redundant=0,
        random_state = seed
        )

    w, b = train(X, y, DEFAULT_LR, epochs)
    model = LogisticRegression(C=np.inf, tol=1e-10, max_iter=10000).fit(X, y) # C=np.inf turns off the scikit-learn penalty so it solves the same problem as my model
    weight_diff = np.max(np.abs(w - model.coef_))
    bias_diff = abs(b - model.intercept_[0])
    y_predicted = predict(X, w, b)
    accuracy = np.mean(y_predicted == y)

    return accuracy, weight_diff, bias_diff


def main():
    flag = int(input("Enter 0 if you want to use preset parameters, or 1 if you want to change the parameters: "))

    if flag == 0:
        print(f"Samples: {DEFAULT_SAMPLES}")
        print(f"Features: {DEFAULT_FEATURES}")
        print(f"Learning rate: {DEFAULT_LR}")
        print(f"Epochs: {DEFAULT_EPOCHS}")
        accuracy, weight_diff, bias_diff = simulate()
        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"Largest difference from scikit-learn's weights: {weight_diff:.1e}")
        print(f"Difference from scikit-learn's bias: {bias_diff:.1e}")

    elif flag == 1:
        accuracies = []
        weight_differences = []
        bias_differences = []
        samples = int(input("Number of samples: "))
        features = int(input("Number of features: "))
        epochs = int(input("Number of epochs: "))
        simulations = int(input("Number of simulations: "))
        print("-"*40)

        for i in range(simulations):
            accuracy, weight_diff, bias_diff = simulate(samples, features, epochs)
            accuracies.append(accuracy)
            weight_differences.append(weight_diff)
            bias_differences.append(bias_diff)
            print(f"Accuracy in simulation {i + 1}: {accuracy * 100:.2f}%")
            print("-"*40)

        print(f"Average accuracy over {simulations} simulations is {np.mean(accuracies) * 100:.2f}%")
        print(f"Largest difference from any of scikit-learn's weights: {np.max(weight_differences):.1e}")
        print(f"Largest difference from scikit-learn's bias: {np.max(bias_differences):.1e}")

    else:
        print("Invalid input")


if __name__ == "__main__":
    main()
