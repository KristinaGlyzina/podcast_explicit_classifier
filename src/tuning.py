from itertools import product
from src.models import LinearClassifierGD
from src.utils import split_train_and_test, accuracy


def grid_search_gd(
    X, y,
    losses=("logistic", "hinge", "exponential"),
    lrs=(1e-2, 3e-3, 1e-3),
    l1_grid=(0.0, 1e-4, 1e-3, 1e-2),
    l2_grid=(0.0, 1e-4, 1e-3, 1e-2),
    n_iters=400,
    random_state=42,
):
    x_train, x_test, y_train, y_test, *_ = split_train_and_test(X, y, test_size=0.25, random_state=random_state)
    x_train2, x_val, y_train2, y_val, *_ = split_train_and_test(
        x_train, y_train, test_size=0.25, random_state=random_state + 1
    )

    results = []
    for loss, lr, l1, l2 in product(losses, lrs, l1_grid, l2_grid):
        clf = LinearClassifierGD(loss=loss, l1=l1, l2=l2, lr=lr, n_iters=n_iters)
        clf.fit(x_train2, y_train2, record_every=10)
        val_acc = accuracy(y_val, clf.predict(x_val))
        results.append((val_acc, {"loss": loss, "lr": lr, "l1": l1, "l2": l2}))

    best = max(results, key=lambda x: x[0]) if results else None
    return best, results, (x_train, x_test, y_train, y_test)
