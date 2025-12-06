import numpy as np
import matplotlib.pyplot as plt



def ensembleLS(P, N=2):

    W = np.random.randn(N + 1)
    X = np.random.randn(P, N)

    X = np.hstack((np.ones((P, 1)), X))

    y = np.sign(X @ W)
    y[y == 0] = 1

    if N == 2:

        x_vals = np.linspace(np.min(X[:, 1]) - 1, np.max(X[:, 1]) + 1, 100)
        if W[2] != 0:
            y_vals = -(W[0] + W[1] * x_vals) / W[2]

    return X, y, W


P = 10
X, y, W = ensembleLS(P, N=2)
