import os
import json
import argparse
import numpy as np

from src.data import load_dataset, get_target_column, to_binary_target, make_numeric_features
from src.utils import accuracy
from src.models import LinearClassifierGD, ridge_regression_classifier
from src.tuning import grid_search_gd
from src.plots import plot_train_risk, learning_curve_test_with_ci, plot_test_curve_with_ci, coef_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./data/data.csv")
    parser.add_argument("--out_dir", default="./out")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = load_dataset(args.data)
    target_col = get_target_column(df, "explicit_flag")
    y, y_mapping = to_binary_target(df[target_col])
    feature_df = make_numeric_features(df, target_col)
    X = feature_df.values.astype(float)

    best_gd, _, (X_train, X_test, y_train, y_test) = grid_search_gd(
        X, y,
        losses=("logistic", "hinge", "exponential"),
        lrs=(1e-2, 3e-3, 1e-3),
        l1_grid=(0.0, 1e-4, 1e-3, 1e-2),
        l2_grid=(0.0, 1e-4, 1e-3, 1e-2),
        n_iters=400,
        random_state=17,
    )
    best_val_acc, best_params = best_gd

    clf_best = LinearClassifierGD(**best_params, n_iters=800)
    clf_best.fit(X_train, y_train, record_every=1)
    test_acc_gd = accuracy(y_test, clf_best.predict(X_test))

    ridge_grid = [0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    ridge_accs = [accuracy(y_test, ridge_regression_classifier(X_train, y_train, X_test, lam)[2]) for lam in ridge_grid]
    best_ridge_idx = int(np.argmax(ridge_accs))
    test_acc_ridge = float(ridge_accs[best_ridge_idx])

    plot_train_risk(clf_best, os.path.join(args.out_dir, "learning_curve_train_risk.png"))

    curve_data = learning_curve_test_with_ci(X, y, best_params, n_splits=5, seed=2025)
    plot_test_curve_with_ci(*curve_data, test_acc_ridge, os.path.join(args.out_dir, "learning_curve_test_ci.png"))

    l_grid = np.logspace(-6, 1, 10)
    coef_paths(
        X_train, y_train, list(feature_df.columns), best_params,
        n_iters=300, l1_grid=l_grid, l2_grid=l_grid, top_k=15,
        out_path_l1=os.path.join(args.out_dir, "coef_paths_L1.png"),
        out_path_l2=os.path.join(args.out_dir, "coef_paths_L2.png"),
    )

    metrics = {
        "target_mapping": y_mapping,
        "best_validation_accuracy": float(best_val_acc),
        "best_gd_params": best_params,
        "test_accuracy_gd": float(test_acc_gd),
        "test_accuracy_ridge": float(test_acc_ridge),
        "best_ridge_lambda": float(ridge_grid[best_ridge_idx]),
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
