import numpy as np
import matplotlib.pyplot as plt

from src.models import LinearClassifierGD
from src.utils import accuracy, moving_average, split_train_and_test


def plot_train_risk(clf, out_path):
    train_risk = np.array(clf.train_risk_history)
    iters_axis = np.array(clf.f_history)
    smoothed_risk = moving_average(train_risk, window_size=25)
    smoothed_iters = iters_axis[len(iters_axis) - len(smoothed_risk):]
    plt.figure(figsize=(8, 5))
    plt.plot(smoothed_iters, smoothed_risk)
    plt.title("Эмпирический риск (train)")
    plt.xlabel("Итерация")
    plt.ylabel("Эмпирический риск")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def learning_curve_test_with_ci(X, y, params, n_splits=5, n_iters=600, eval_every=20, seed=100):
    iteration_points = np.arange(eval_every, n_iters + 1, eval_every)
    scores_by_iter = {iter_num: [] for iter_num in iteration_points}

    for i in range(n_splits):
        X_train, X_test, y_train, y_test, *_ = split_train_and_test(X, y, test_size=0.25, random_state=seed + i)
        clf = LinearClassifierGD(**params, n_iters=n_iters)
        clf.w = np.zeros(X_train.shape[1], dtype=float)
        clf.b = 0.0

        for iter_num in range(1, n_iters + 1):
            clf.step(X_train, y_train)
            if iter_num % eval_every == 0:
                y_pred = clf.predict(X_test)
                scores_by_iter[iter_num].append(accuracy(y_test, y_pred))

    means, ci_low, ci_high = [], [], []
    for iter_num in iteration_points:
        s = np.asarray(scores_by_iter[iter_num], dtype=float)
        if s.size:
            mean = s.mean()
            sd = s.std(ddof=1) if s.size > 1 else 0.0
            half = 1.96 * sd / np.sqrt(s.size)
            means.append(mean)
            ci_low.append(mean - half)
            ci_high.append(mean + half)
        else:
            means.append(np.nan)
            ci_low.append(np.nan)
            ci_high.append(np.nan)

    return iteration_points, np.array(means), np.array(ci_low), np.array(ci_high)


def plot_test_curve_with_ci(iters_pts, mean_acc, lo_acc, hi_acc, ridge_acc, out_path):
    plt.figure(figsize=(8, 5))
    plt.plot(iters_pts, mean_acc, label="Средняя точность (test)")
    plt.fill_between(iters_pts, lo_acc, hi_acc, alpha=0.2, label="95% ДИ")
    plt.axhline(y=ridge_acc, linestyle="--", linewidth=1.0, label=f"Ридж (acc={ridge_acc:.3f})")
    plt.title("Кривая обучения: метрика на тесте с доверительным интервалом")
    plt.xlabel("Итерация")
    plt.ylabel("Точность (accuracy)")
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def coef_paths(X, y, feature_names, base_params, n_iters=300, l1_grid=None, l2_grid=None, top_k=15, out_path_l1=None, out_path_l2=None):
    lr = base_params["lr"]
    loss = base_params["loss"]

    def top_idx_from(w, k):
        k = min(k, w.size)
        return np.argsort(np.abs(w))[::-1][:k]

    if l1_grid is not None:
        grid = np.array(sorted(l1_grid, reverse=True))
        clf = LinearClassifierGD(loss=loss, l1=float(grid[0]), l2=0.0, lr=lr, n_iters=n_iters)
        clf.fit(X, y, record_every=max(1, n_iters // 10))
        W = [clf.w.copy()]
        for lambda_l1 in grid[1:]:
            clf.l1 = float(lambda_l1)
            clf.fit(X, y, record_every=max(1, n_iters // 10))
            W.append(clf.w.copy())
        W = np.vstack(W)
        grid_plot = grid[::-1]
        W_plot = W[::-1]
        top_feature_indices = top_idx_from(W_plot[0], top_k)
        top_feature_names = [feature_names[i] for i in top_feature_indices]

        if out_path_l1:
            plt.figure(figsize=(8, 5))
            for order, feature_index in enumerate(top_feature_indices):
                plt.plot(grid_plot, W_plot[:, feature_index], label=top_feature_names[order])
            plt.xscale("log")
            plt.xlabel("Коэффициент L1 (лог шкала)")
            plt.ylabel("Значение веса")
            plt.title("Пути коэффициентов по L1 (L2=0)")
            plt.grid(True, linestyle="--", linewidth=0.5)
            plt.legend(fontsize=8, ncol=2)
            plt.tight_layout()
            plt.savefig(out_path_l1, dpi=150)
            plt.close()

    if l2_grid is not None:
        grid = np.array(sorted(l2_grid, reverse=True))
        clf = LinearClassifierGD(loss=loss, l1=0.0, l2=float(grid[0]), lr=lr, n_iters=n_iters)
        clf.fit(X, y, record_every=max(1, n_iters // 10))
        W = [clf.w.copy()]
        for lambda_l2 in grid[1:]:
            clf.l2 = float(lambda_l2)
            clf.fit(X, y, record_every=max(1, n_iters // 10))
            W.append(clf.w.copy())
        W = np.vstack(W)
        grid_plot = grid[::-1]
        W_plot = W[::-1]
        top_feature_indices = top_idx_from(W_plot[0], top_k)
        top_feature_names = [feature_names[i] for i in top_feature_indices]

        if out_path_l2:
            plt.figure(figsize=(8, 5))
            for order, feature_index in enumerate(top_feature_indices):
                plt.plot(grid_plot, W_plot[:, feature_index], label=top_feature_names[order])
            plt.xscale("log")
            plt.xlabel("Коэффициент L2")
            plt.ylabel("Значение веса")
            plt.title("Пути коэффициентов по L2 (L1=0)")
            plt.grid(True, linestyle="--", linewidth=0.5)
            plt.legend(fontsize=8, ncol=2)
            plt.tight_layout()
            plt.savefig(out_path_l2, dpi=150)
            plt.close()
