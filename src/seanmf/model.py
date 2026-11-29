"""
Short Text Topic Modeling via SeaNMF
"""

import logging
import time

import numpy as np
from numpy.linalg import norm

from ._validation import matrix, nonnegative_float, positive_integer, seed

logger = logging.getLogger(__name__)


def _normalize_columns(value, name):
    lengths = norm(value, axis=0)
    if (lengths == 0).any():
        raise ValueError(f"{name} must not contain zero columns")
    value /= lengths


class SeaNMFL1(object):
    def __init__(
        self,
        A,
        S,
        IW1=None,
        IW2=None,
        IH=None,
        alpha=1.0,
        beta=0.1,
        n_topic=10,
        max_iter=100,
        max_err=1e-3,
        rand_init=True,
        fix_seed=False,
        random_state=None,
        verbose=False,
    ):
        """
        0.5*||A-WH^T||_F^2+0.5*alpha*||S-WW_c^T||_F^2+0.5*beta*||W||_1^2
        W = W1
        Wc = W2
        """
        # Keep the research implementation's seeded sequence for reproducibility.
        self._rng = np.random.RandomState(seed(0 if fix_seed else random_state))
        self.verbose = verbose

        self.A = matrix(A, "A")
        self.S = matrix(S, "S", (self.A.shape[0], self.A.shape[0]))

        self.n_row, self.n_col = self.A.shape

        self.n_topic = positive_integer(n_topic, "n_topic")
        self.max_iter = positive_integer(max_iter, "max_iter")
        self.alpha = nonnegative_float(alpha, "alpha")
        self.beta = nonnegative_float(beta, "beta")
        self.B = np.ones([self.n_topic, 1])
        self.max_err = nonnegative_float(max_err, "max_err")

        if rand_init:
            self.nmf_init_rand()
        else:
            self.nmf_init(IW1, IW2, IH)
        self.nmf_iter()

    def nmf_init_rand(self):
        self.W1 = self._rng.random((self.n_row, self.n_topic))
        self.W2 = self._rng.random((self.n_row, self.n_topic))
        self.H = self._rng.random((self.n_col, self.n_topic))

        for k in range(self.n_topic):
            self.W1[:, k] /= norm(self.W1[:, k])
            self.W2[:, k] /= norm(self.W2[:, k])

    def nmf_init(self, IW1, IW2, IH):
        self.W1 = matrix(IW1, "IW1", (self.n_row, self.n_topic))
        self.W2 = matrix(IW2, "IW2", (self.n_row, self.n_topic))
        self.H = matrix(IH, "IH", (self.n_col, self.n_topic))
        _normalize_columns(self.W1, "IW1")
        _normalize_columns(self.W2, "IW2")

    def nmf_iter(self):
        loss_old = 1e20
        if self.verbose:
            logger.info("Training SeaNMF")
        start_time = time.perf_counter()
        for i in range(self.max_iter):
            self.nmf_solver()
            loss = self.nmf_loss()
            self.n_iter_ = i + 1
            if self.verbose:
                logger.info(
                    "Step=%d Loss=%g Time=%.3fs",
                    self.n_iter_,
                    loss,
                    time.perf_counter() - start_time,
                )
            if loss_old - loss < self.max_err:
                break
            loss_old = loss

    def nmf_solver(self):
        """
        using BCD framework
        """
        epss = 1e-20
        # Update W1
        AH = np.dot(self.A, self.H)
        SW2 = np.dot(self.S, self.W2)
        HtH = np.dot(self.H.T, self.H)
        W2tW2 = np.dot(self.W2.T, self.W2)
        W11 = self.W1.dot(self.B)

        for k in range(self.n_topic):
            num0 = HtH[k, k] * self.W1[:, k] + self.alpha * W2tW2[k, k] * self.W1[:, k]
            num1 = AH[:, k] + self.alpha * SW2[:, k]
            num2 = (
                np.dot(self.W1, HtH[:, k])
                + self.alpha * np.dot(self.W1, W2tW2[:, k])
                + self.beta * W11[0]
            )
            self.W1[:, k] = num0 + num1 - num2
            self.W1[:, k] = np.maximum(self.W1[:, k], epss)  # project > 0
            self.W1[:, k] /= norm(self.W1[:, k]) + epss  # normalize
        # Update W2
        W1tW1 = self.W1.T.dot(self.W1)
        StW1 = np.dot(self.S, self.W1)
        for k in range(self.n_topic):
            self.W2[:, k] = self.W2[:, k] + StW1[:, k] - np.dot(self.W2, W1tW1[:, k])
            self.W2[:, k] = np.maximum(self.W2[:, k], epss)
        # Update H
        AtW1 = np.dot(self.A.T, self.W1)
        for k in range(self.n_topic):
            self.H[:, k] = self.H[:, k] + AtW1[:, k] - np.dot(self.H, W1tW1[:, k])
            self.H[:, k] = np.maximum(self.H[:, k], epss)

    def nmf_loss(self):
        """
        Calculate loss
        """
        loss = norm(self.A - np.dot(self.W1, np.transpose(self.H)), "fro") ** 2 / 2.0
        if self.alpha > 0:
            loss += (
                self.alpha * norm(np.dot(self.W1, np.transpose(self.W2)) - self.S, "fro") ** 2 / 2.0
            )
        if self.beta > 0:
            loss += self.beta * norm(self.W1, 1) ** 2 / 2.0

        return loss

    def get_lowrank_matrix(self):
        return self.W1, self.W2, self.H

    def save_format(self, W1file="W.txt", W2file="Wc.txt", Hfile="H.txt"):
        np.savetxt(W1file, self.W1)
        np.savetxt(W2file, self.W2)
        np.savetxt(Hfile, self.H)


"""
Topic Modeling via NMF
"""


class NMF(object):
    def __init__(
        self,
        A,
        IW=None,
        IH=None,
        n_topic=10,
        max_iter=100,
        max_err=1e-3,
        rand_init=True,
        fix_seed=False,
        random_state=None,
        verbose=False,
    ):
        """
        A = WH^T
        """
        self._rng = np.random.RandomState(seed(0 if fix_seed else random_state))
        self.verbose = verbose
        self.A = matrix(A, "A")
        self.n_row, self.n_col = self.A.shape

        self.n_topic = positive_integer(n_topic, "n_topic")
        self.max_iter = positive_integer(max_iter, "max_iter")
        self.max_err = nonnegative_float(max_err, "max_err")

        self.obj = []
        if rand_init:
            self.nmf_init_rand()
        else:
            self.nmf_init(IW, IH)
        self.nmf_iter()

    def nmf_init_rand(self):
        self.W = self._rng.random((self.n_row, self.n_topic))
        self.H = self._rng.random((self.n_col, self.n_topic))

        for k in range(self.n_topic):
            self.W[:, k] /= norm(self.W[:, k])

    def nmf_init(self, IW, IH):
        self.W = matrix(IW, "IW", (self.n_row, self.n_topic))
        self.H = matrix(IH, "IH", (self.n_col, self.n_topic))
        _normalize_columns(self.W, "IW")

    def nmf_iter(self):
        loss_old = 1e20
        if self.verbose:
            logger.info("Training NMF")
        start_time = time.perf_counter()
        for i in range(self.max_iter):
            self.nmf_solver()
            loss = self.nmf_loss()
            self.n_iter_ = i + 1
            self.obj.append(loss)
            if self.verbose:
                logger.info(
                    "Step=%d Loss=%g Time=%.3fs",
                    self.n_iter_,
                    loss,
                    time.perf_counter() - start_time,
                )
            if loss_old - loss < self.max_err:
                break
            loss_old = loss

    def nmf_solver(self):
        """
        regular NMF without constraint.
        Block Coordinate Decent
        """
        epss = 1e-20

        HtH = self.H.T.dot(self.H)
        AH = self.A.dot(self.H)
        for k in range(self.n_topic):
            tmpW = self.W[:, k] * HtH[k, k] + AH[:, k] - np.dot(self.W, HtH[:, k])
            self.W[:, k] = np.maximum(tmpW, epss)
            self.W[:, k] /= norm(self.W[:, k]) + epss

        WtW = self.W.T.dot(self.W)
        AtW = self.A.T.dot(self.W)
        for k in range(self.n_topic):
            self.H[:, k] = self.H[:, k] * WtW[k, k] + AtW[:, k] - np.dot(self.H, WtW[:, k])
            self.H[:, k] = np.maximum(self.H[:, k], epss)

    def nmf_loss(self):
        loss = norm(self.A - np.dot(self.W, np.transpose(self.H)), "fro") ** 2 / 2.0
        return loss

    def get_loss(self):
        return np.array(self.obj)

    def get_lowrank_matrix(self):
        return self.W, self.H

    def save_format(self, Wfile="W.txt", Hfile="H.txt"):
        np.savetxt(Wfile, self.W)
        np.savetxt(Hfile, self.H)
