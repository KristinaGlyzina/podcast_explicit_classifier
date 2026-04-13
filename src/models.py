import numpy as np


class LinearClassifierGD:
    def __init__(self, loss="logistic", l1=0.0, l2=0.0, lr=1e-2, n_iters=500):
        assert loss in ("logistic", "exponential", "hinge")
        self.loss = loss
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.n_iters = int(n_iters)
        self.w = None
        self.b = 0.0
        self.train_risk_history = []
        self.obj_history = []
        self.f_history = []

    @staticmethod
    def _sigmoid(z):
        return 0.5 * (1.0 + np.tanh(0.5 * z))

    def _grad_fn(self, margins, y):
        if self.loss == "logistic":
            negative_margin_probs = self._sigmoid(-margins)
            return -y * negative_margin_probs
        if self.loss == "exponential":
            exp_negative_margins = np.exp(-margins)
            return -y * exp_negative_margins
        misclassified_mask = (margins < 1.0).astype(float)
        return -y * misclassified_mask

    def _empirical_loss(self, margins):
        if self.loss == "logistic":
            return np.mean(np.log1p(np.exp(-margins)))
        if self.loss == "exponential":
            return np.mean(np.exp(-margins))
        return np.mean(np.maximum(0.0, 1.0 - margins))

    @staticmethod
    def _soft_threshold(z, tau):
        return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)

    def step(self, X, y):
        f = X @ self.w + self.b
        margins = y * f
        grad_f = self._grad_fn(margins, y)
        grad_w = (X.T @ grad_f) / len(X) + self.l2 * self.w
        grad_b = grad_f.mean()
        w_tmp = self.w - self.lr * grad_w
        self.w = self._soft_threshold(w_tmp, self.lr * self.l1) if self.l1 > 0 else w_tmp
        self.b = self.b - self.lr * grad_b
        return self

    def fit(self, X, y, record_every=1):
        _, d = X.shape
        self.w = np.zeros(d, dtype=float)
        self.b = 0.0
        self.train_risk_history, self.obj_history, self.f_history = [], [], []
        for t in range(1, self.n_iters + 1):
            self.step(X, y)
            if t % record_every == 0:
                f = X @ self.w + self.b
                margins = y * f
                emp = self._empirical_loss(margins)
                obj = emp + 0.5 * self.l2 * np.sum(self.w ** 2) + self.l1 * np.sum(np.abs(self.w))
                self.train_risk_history.append(emp)
                self.obj_history.append(obj)
                self.f_history.append(t)
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1.0, -1.0)


def ridge_regression_classifier(X_train, y_train, X_test, l2_lambda=1e-2):
    x_with_bias = np.column_stack([X_train, np.ones(len(X_train))])
    reg_matrix = np.eye(x_with_bias.shape[1])
    reg_matrix[-1, -1] = 0.0
    params = np.linalg.solve(x_with_bias.T @ x_with_bias + l2_lambda * reg_matrix, x_with_bias.T @ y_train)
    w, b = params[:-1], params[-1]
    f_test = X_test @ w + b
    return w, b, np.sign(f_test), f_test
