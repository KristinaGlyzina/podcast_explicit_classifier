import numpy as np


def split_train_and_test(x, y, test_size=0.25, random_state=42):
    random_val = np.random.RandomState(random_state)
    pos_id = np.where(y == 1.0)[0]
    neg_id = np.where(y == -1.0)[0]
    random_val.shuffle(pos_id)
    random_val.shuffle(neg_id)
    n_pos_test = int(len(pos_id) * test_size)
    n_neg_test = int(len(neg_id) * test_size)
    test_idx = np.concatenate([pos_id[:n_pos_test], neg_id[:n_neg_test]])
    train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
    random_val.shuffle(test_idx)
    random_val.shuffle(train_idx)
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx], train_idx, test_idx


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def moving_average(x, window_size=25):
    if len(x) < window_size:
        return np.array(x)
    return np.convolve(x, np.ones(window_size) / window_size, mode="valid")
