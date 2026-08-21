import numpy as np # numpy used for linear algebra
from sklearn.datasets import make_classification # scikit-learn used to create random datasets

# Value of constants can be changed here if required
DEFAULT_SAMPLES = 200
DEFAULT_FEATURES = 2
DEFAULT_LR = 0.05
DEFAULT_EPOCHS = 1000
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
    y_predicted = predict(X, w, b)
    accuracy = np.mean(y_predicted == y)

    return accuracy


def main():
    flag = int(input("Enter 0 if you want to use preset parameters, or 1 if you want to change the parameters: "))

    if flag == 0:
        print(f"Samples: {DEFAULT_SAMPLES}")
        print(f"Features: {DEFAULT_FEATURES}")
        print(f"Learning rate: {DEFAULT_LR}")
        print(f"Epochs: {DEFAULT_EPOCHS}")
        accuracy = simulate()
        print(f"Accuracy: {accuracy * 100:.2f}%")

    elif flag == 1:
        accuracies = []
        samples = int(input("Number of samples: "))
        features = int(input("Number of features: "))
        epochs = int(input("Number of epochs: "))
        simulations = int(input("Number of simulations: "))
        print("-"*40)

        for i in range(simulations):
            accuracy = simulate(samples, features, epochs)
            accuracies.append(accuracy)
            print(f"Accuracy in simulation {i + 1}: {accuracy * 100:.2f}%")
            print("-"*40)

        print(f"Average accuracy over {simulations} simulations is {np.mean(accuracies) * 100:.2f}%")

    else:
        print("Invalid input")


if __name__ == "__main__":
    main()