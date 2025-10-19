import numpy as np
from scipy.io import loadmat

def load_binary_usps(digit1=3, digit2=8, path="usps_resampled.mat"):

    data = loadmat(path)

    train_patterns = data["train_patterns"]
    train_labels = data["train_labels"]
    test_patterns  = data["test_patterns"]
    test_labels  = data["test_labels"]

    IND1 = train_labels[digit1, :] == 1
    IND2 = train_labels[digit2, :] == 1
    X_train = np.hstack((train_patterns[:, IND1], train_patterns[:, IND2])).T
    y_train = np.hstack((np.ones(np.sum(IND1)), -np.ones(np.sum(IND2))))

    ITE1 = test_labels[digit1, :] == 1
    ITE2 = test_labels[digit2, :] == 1
    X_test = np.hstack((test_patterns[:, ITE1], test_patterns[:, ITE2])).T
    y_test = np.hstack((np.ones(np.sum(ITE1)), -np.ones(np.sum(ITE2))))

    return X_train, y_train, X_test, y_test