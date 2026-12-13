import numpy as np
from project import sigmoid, predict, simulate, train

def test_sigmoid():
    assert sigmoid(0) == 0.5
    test_values = np.array([-5, 5]) # numpy array used to ensure array sigmoid accepts numpy arrays correctly
    assert sigmoid(test_values[0]) < 0.01 # testing sigmoid of large negative is very close to zero
    assert sigmoid(test_values[1]) > 0.99 # testing sigmoid of large positive is very close to one


def test_predict():
    X = np.array([[5, 5], [-5, -5]])
    w = np.array([1, 1])
    b = 0

    # Ensuring predictions are classified correctly
    # Doing the calculations by hand with the test data we find:
    # 1st case: 5 x 1 + 5 x 1 = 10, sigmoid(10) > 0.5 (since 10 > 0) so should evaluate to True
    # 2nd case: 5 x -1 + 5 x -1 = -10, sigmoid(-10) < 0.5 (since -10 < 0) so should evaluate to False
    predicted = predict(X, w, b)
    assert predicted[0] == True
    assert predicted[1] == False


def test_train():
    # test data, positive number corresponds to label 1, negative number corresponds to label 0
    X = np.array([[5], [-5]])
    y = np.array([1, 0])

    # since there is one feature, the length of the weight array/vector should be just one
    # for the model to classify a positive number as label 1, the weight should be positive, so we test w[0] > 0
    w, b = train(X, y)
    assert w[0] > 0
    assert len(w) == 1

    # as the test data is perfectly symmetrical there should be no bias, but we allow a margain for floating point errors
    assert -0.01 < b < 0.01


def test_simulate():
    accuracy1, _, _ = simulate(100, 2)
    accuracy2, _, _ = simulate(10000, 5, 100)

    assert 0 <= accuracy1 <= 1
    assert 0 <= accuracy2 <= 1
