#!/usr/bin/env python3
"""Tabbed GUI for variance-ratio calculations from two permutation models."""

from __future__ import annotations

import csv
import json
import os
import platform
import queue
import re
import sys
import threading
import time
import tkinter as tk
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.linalg import eigh

RESULTS_FILE = Path(__file__).with_name("max_variance_ratios.csv")
ARTIFACTS_FILE = Path(__file__).with_name("variance_ratio_artifacts.json")
APP_VERSION = "2.1.0"
MINIMUM_N = 2
NECKLACE_MODEL = "necklace"
STRONG_MODEL = "strongly_additive_permutations"
RATIO_B = "V_over_B"
RATIO_D = "V_over_D"
Q1_ABS_EIGENVALUE_1 = "Q1_abs_eigenvalue_1"
Q1_ABS_EIGENVALUE_2 = "Q1_abs_eigenvalue_2"
Q1_ABS_EIGENVALUE_3 = "Q1_abs_eigenvalue_3"
Q2_ABS_EIGENVALUE_1 = "Q2_abs_eigenvalue_1"
LATEX_B = r"$\max_{\mathbf{a}\ne\mathbf{0}}\frac{V_n(\mathbf{a})}{B_n(\mathbf{a})}$"
LATEX_D = r"$\max_{\mathbf{a}\ne\mathbf{0}}\frac{V_n(\mathbf{a})}{D_n(\mathbf{a})}$"
LATEX_Q1_1 = r"$|\lambda_1(Q_1)|$"
LATEX_Q1_2 = r"$|\lambda_2(Q_1)|$"
LATEX_Q1_3 = r"$|\lambda_3(Q_1)|$"
LATEX_Q2_1 = r"$\max_j |\lambda_j(Q_2)|$"

NECKLACE_DEFINITIONS = r"""
OVERVIEW

This tab studies linear statistics on multisets of necklaces. For a fixed
prime power q and size n, the application calculates

    max_{c != 0} V_n(a) / B_n(a).

The maximum is the largest generalized eigenvalue of

    V a = lambda B a.

The application supports several prime-power q values, saves every result in
the common CSV file, draws a 2D graph for a selected q, and draws a 3D surface
for the q values currently entered in the q field.

NOTATION

q       Prime-power parameter. When q is a prime power, the model can be
        interpreted using monic polynomials over the finite field F_q.

n       Total weight of the random multiset.

pi(j)   Number of basic objects of weight j:

            pi(j) = (1/j) * sum_{d|j} mu(d) q^(j/d),

        where mu is the Moebius function.

k_j(a)  Number of components of weight j in the multiset a.

c       Coefficient vector a = (a_1, ..., a_n)^T.

h(a; g) Linear statistic

            h(a; g) = sum_{j=1}^n a_j k_j(a).

V_n(a)  Variance of h(a; g) under the uniform distribution on objects of
        total weight n.

QUADRATIC FORMS

The variance is

    V_n(a)
      = sum_{j k <= n} a_j^2 pi(j) k q^(-j k)
        - sum_{i l + j k > n, i l <= n, j k <= n}
            a_i a_j pi(i) pi(j) q^(-i l - j k).

The reference quadratic form is

    B_n(a) = sum_{j k <= n} a_j^2 pi(j) k q^(-j k).

The article also introduces

    R_n(a) = sum_{m <= n} m q^(-2m)
             (sum_{j|m} a_j pi(j))^2.

MATRICES

B is diagonal, with

    B[j,j] = pi(j) * sum_{k <= n/j} k q^(-j k).

The symmetric variance matrix V is B minus the correction matrix C, where

    C[i,j] = pi(i) pi(j)
             * sum_{i l + j k > n, i l <= n, j k <= n}
                 q^(-i l - j k).

Thus

    V_n(a) = a^T V c,
    B_n(a) = a^T B c.

Because B is positive definite, the requested maximum is

    max_{c != 0} (a^T V c)/(a^T B c)
      = lambda_max(B^(-1/2) V B^(-1/2)).

IMPLEMENTATION NOTES

Calculations begin at n = 2. The q input may contain individual values and
ranges. Values that are not prime powers are excluded from calculation and
plotting. Existing results are loaded from the shared CSV file.
"""

STRONGLY_ADDITIVE_DEFINITIONS = r"""
OVERVIEW

This tab studies strongly additive functions on uniformly random
permutations. For each n, the application calculates

    max_{a != 0} V_n(a) / B_n(a),
    max_{a != 0} V_n(a) / D_n(a),

the three largest eigenvalue magnitudes of Q_1, and the largest eigenvalue
magnitude of Q_2. All quantities depend only on n, so this tab uses 2D plots.

PERMUTATION AND CYCLE NOTATION

S_n          Symmetric group on n elements, equipped with the uniform
             probability measure.

kappa_j      Number of cycles of length j in a random permutation.

bar{kappa}_j Cycle-presence indicator

                 bar{kappa}_j = 1{kappa_j >= 1}.

a             Coefficient vector a = (a_1, ..., a_n)^T.

h(a)          Strongly additive statistic

                 h(a) = sum_{j=1}^n a_j bar{kappa}_j.

p_j(n)        Probability that at least one j-cycle occurs:

                 p_j(n) = sum_{l >= 1, j l <= n}
                            (-1)^(l+1)/(j^l l!).

p_{i,j}(n)    Joint probability that an i-cycle and a j-cycle both occur,
             for i != j:

                 p_{i,j}(n)
                   = sum_{l,k >= 1, i l + j k <= n}
                       (-1)^(l+k)/(i^l l! j^k k!).

V_n(a)        Exact variance of h(a).

REFERENCE QUADRATIC FORMS

    B_n(a) = sum_{j <= n} a_j^2 / j.

    D_n(a) = sum_{j <= n} a_j^2 p_j(n).

    S_n(a) = sum_{j <= n} a_j^2 p_j(n)(1 - p_j(n)).

    U_n(a) = sum_{j <= n} j a_j^2 p_j(n)^2.

DECOMPOSITION OF THE VARIANCE

The exact decomposition used in the article is

    V_n(a) = D_n(a) - Delta_1(a) - Delta_2(a) - R_n(a),

where

    Delta_1(a)
      = sum_{i,j <= n, i+j > n} a_i a_j p_i(n) p_j(n),

    Delta_2(a)
      = sum_{i+j <= n, i != j}
          a_i a_j [p_i(n)p_j(n) - p_{i,j}(n)],

    R_n(a) = sum_{j <= n/2} a_j^2 p_j(n)^2.

Equivalently,

    V_n(a) = S_n(a) - Delta_1(a) - Delta_2(a)
             + sum_{n/2 < j <= n} a_j^2 p_j(n)^2.

EXACT VARIANCE MATRIX

Let V be the covariance matrix of the indicators bar{kappa}_j. Its entries
are

    V[j,j] = p_j(n)(1 - p_j(n)),

and, for i != j,

    V[i,j] = p_{i,j}(n) - p_i(n)p_j(n).

The denominator matrices are diagonal:

    B[j,j] = 1/j,
    D[j,j] = p_j(n).

Therefore the two maximum ratios are the largest generalized eigenvalues of

    V a = lambda B a,
    V a = lambda D a.

NORMALIZED MATRICES Q_1 AND Q_2

Use the change of variables

    x_j = a_j sqrt(p_j(n)).

Then D_n(a) = x^T x, and

    Delta_1(a) = x^T Q_1 x,
    Delta_2(a) = x^T Q_2 x.

The entries of Q_1 are

    Q_1[i,j] = 1{i+j > n} sqrt(p_i(n)p_j(n)).

This includes the diagonal entries for 2i > n.

The entries of Q_2 are

    Q_2[i,j]
      = 1{i+j <= n, i != j}
        * [p_i(n)p_j(n) - p_{i,j}(n)]
          / sqrt(p_i(n)p_j(n)),

with zero diagonal.

EIGENVALUES REPORTED BY THE APPLICATION

For Q_1, the application sorts all eigenvalues by absolute value and reports

    |lambda_1(Q_1)| >= |lambda_2(Q_1)| >= |lambda_3(Q_1)|.

For Q_2, the application reports its spectral radius

    max_j |lambda_j(Q_2)|.

These eigenvalue magnitudes quantify the largest normalized contributions of
Delta_1 and Delta_2 relative to D_n.

IMPLEMENTATION NOTES

Calculations begin at n = 2. Results for the two variance ratios and all four
eigenvalue series are stored in the same CSV file as the necklace-model
results. The checkboxes determine which saved series are shown in the 2D
plot.
"""


NECKLACE_DEFINITION_BLOCKS = [
    ("title", "Multisets of Necklaces"),
    ("subtitle", "Definitions, quadratic forms, matrices, and calculation overview"),
    ("heading", "Overview"),
    (
        "paragraph",
        "For a fixed prime-power parameter q and total weight n, the application studies a linear statistic on a uniformly selected multiset of necklaces. It calculates the largest possible variance relative to the reference quadratic form B_n.",
    ),
    ("formula", r"\max_{\bar{a}\ne\mathbf{0}}\frac{V_n(\bar{a})}{B_n(\bar{a})}"),
    (
        "paragraph",
        "The maximum is obtained as the largest generalized eigenvalue of the variance matrix V relative to the positive-definite matrix B. The tab supports bulk prime-power q calculations, a 2D graph for one q, and a 3D surface over the q values entered in the q field.",
    ),
    ("heading", "Basic notation"),
    (
        "definition",
        (
            r"q",
            "Prime-power model parameter. For prime-power q, the model has the finite-field interpretation using monic polynomials over the field F_q.",
        ),
    ),
    (
        "definition",
        (r"n", "Total weight of the random multiset. Calculations begin at n = 2."),
    ),
    ("definition", (r"\mu(d)", "The Moebius function.")),
    ("formula", r"\pi(j)=\frac{1}{j}\sum_{d\mid j}\mu(d)q^{j/d}"),
    ("definition", (r"\pi(j)", "Number of basic objects of weight j.")),
    ("definition", (r"k_j(g)", "Number of components of weight j in the multiset g.")),
    (
        "definition",
        (
            r"\bar{a}=(a_1,\ldots,a_n)^{\mathrm{T}}",
            "Real coefficient vector defining the statistic.",
        ),
    ),
    ("heading", "Linear statistic and variance"),
    ("formula", r"h(\bar{a};g)=\sum_{j=1}^{n}a_jk_j(g)"),
    (
        "paragraph",
        "The quantity V_n(c) is the variance of this statistic under the uniform distribution on multisets having total weight n.",
    ),
    (
        "formula",
        r"V_n(\bar{a})=\sum_{jk\leq n}a_j^2\pi(j)kq^{-jk}-\!\!\sum_{i\ell+jk>n;\ i\ell\leq n;\ jk\leq n}a_ia_j\pi(i)\pi(j)q^{-i\ell-jk}",
    ),
    ("heading", "Reference quadratic forms"),
    ("formula", r"B_n(\bar{a})=\sum_{jk\leq n}a_j^2\pi(j)kq^{-jk}"),
    (
        "formula",
        r"R_n(\bar{a})=\sum_{m\leq n}mq^{-2m}\left(\sum_{j\mid m}a_j\pi(j)\right)^2",
    ),
    (
        "paragraph",
        "The form B_n is the denominator used by the application. The auxiliary form R_n appears in the effective upper and lower variance bounds in the article.",
    ),
    ("heading", "Matrix representation"),
    (
        "formula",
        r"V_n(\bar{a})=\bar{a}^{\mathrm{T}}V\bar{a},\qquad B_n(\bar{a})=\bar{a}^{\mathrm{T}}B\bar{a}",
    ),
    ("formula", r"B_{jj}=\pi(j)\sum_{k\leq n/j}kq^{-jk}"),
    (
        "formula",
        r"C_{ij}=\pi(i)\pi(j)\!\!\sum_{i\ell+jk>n;\ i\ell\leq n;\ jk\leq n}q^{-i\ell-jk},\qquad V=B-C",
    ),
    ("heading", "Optimization performed by the application"),
    ("formula", r"V\bar{a}=\lambda B\bar{a}"),
    (
        "formula",
        r"\max_{\bar{a}\ne\mathbf{0}}\frac{\bar{a}^{\mathrm{T}}V\bar{a}}{\bar{a}^{\mathrm{T}}B\bar{a}}=\lambda_{\max}\!\left(B^{-1/2}VB^{-1/2}\right)",
    ),
    (
        "paragraph",
        "Input ranges are expanded first. Values of q that are not prime powers are excluded from calculation and graphing. Existing results are loaded from the shared CSV file, and only missing q,n combinations are calculated.",
    ),
]

STRONGLY_ADDITIVE_DEFINITION_BLOCKS = [
    ("title", "Strongly Additive Functions on Random Permutations"),
    (
        "subtitle",
        "Definitions, variance decomposition, normalized matrices, and calculated spectra",
    ),
    ("heading", "Overview"),
    (
        "paragraph",
        "For every n, this tab constructs the exact covariance matrix of cycle-presence indicators for a uniformly random permutation. It calculates two maximum variance ratios, three largest eigenvalue magnitudes of Q_1, and the spectral radius of Q_2.",
    ),
    (
        "formula",
        r"\max_{\mathbf{a}\ne\mathbf{0}}\frac{V_n(\mathbf{a})}{B_n(\mathbf{a})},\qquad \max_{\mathbf{a}\ne\mathbf{0}}\frac{V_n(\mathbf{a})}{D_n(\mathbf{a})}",
    ),
    (
        "formula",
        r"|\lambda_1(Q_1)|\geq|\lambda_2(Q_1)|\geq|\lambda_3(Q_1)|,\qquad \rho(Q_2)=\max_j|\lambda_j(Q_2)|",
    ),
    ("heading", "Permutation and cycle notation"),
    (
        "definition",
        (
            r"S_n",
            "Symmetric group on n elements, equipped with the uniform probability measure.",
        ),
    ),
    (
        "definition",
        (r"\kappa_j", "Number of cycles of length j in the random permutation."),
    ),
    ("formula", r"\bar\kappa_j=\mathbf{1}_{\{\kappa_j\geq1\}}"),
    (
        "definition",
        (r"\bar\kappa_j", "Indicator that at least one cycle of length j occurs."),
    ),
    (
        "definition",
        (r"\mathbf{a}=(a_1,\ldots,a_n)^{\mathrm{T}}", "Real coefficient vector."),
    ),
    ("formula", r"h(\mathbf{a})=\sum_{j=1}^{n}a_j\bar\kappa_j"),
    ("heading", "Occurrence probabilities"),
    (
        "formula",
        r"p_j(n)=\sum_{\ell\geq1;\ j\ell\leq n}\frac{(-1)^{\ell+1}}{j^{\ell}\ell!}",
    ),
    (
        "paragraph",
        "The quantity p_j(n) is the probability that at least one j-cycle occurs.",
    ),
    (
        "formula",
        r"p_{i,j}(n)=\sum_{\ell,k\geq1;\ i\ell+jk\leq n}\frac{(-1)^{\ell+k}}{i^{\ell}\ell!\,j^kk!},\qquad i\ne j",
    ),
    (
        "paragraph",
        "The quantity p_{i,j}(n) is the joint probability that an i-cycle and a j-cycle both occur.",
    ),
    ("heading", "Reference quadratic forms"),
    ("formula", r"B_n(\mathbf{a})=\sum_{j\leq n}\frac{a_j^2}{j}"),
    ("formula", r"D_n(\mathbf{a})=\sum_{j\leq n}a_j^2p_j(n)"),
    ("formula", r"S_n(\mathbf{a})=\sum_{j\leq n}a_j^2p_j(n)\left(1-p_j(n)\right)"),
    ("formula", r"U_n(\mathbf{a})=\sum_{j\leq n}ja_j^2p_j(n)^2"),
    ("heading", "Exact variance decomposition"),
    (
        "formula",
        r"V_n(\mathbf{a})=D_n(\mathbf{a})-\Delta_1(\mathbf{a})-\Delta_2(\mathbf{a})-R_n(\mathbf{a})",
    ),
    ("formula", r"\Delta_1(\mathbf{a})=\sum_{i,j\leq n;\ i+j>n}a_ia_jp_i(n)p_j(n)"),
    (
        "formula",
        r"\Delta_2(\mathbf{a})=\sum_{i+j\leq n;\ i\ne j}a_ia_j\left[p_i(n)p_j(n)-p_{i,j}(n)\right]",
    ),
    ("formula", r"R_n(\mathbf{a})=\sum_{j\leq n/2}a_j^2p_j(n)^2"),
    (
        "formula",
        r"V_n(\mathbf{a})=S_n(\mathbf{a})-\Delta_1(\mathbf{a})-\Delta_2(\mathbf{a})+\sum_{n/2<j\leq n}a_j^2p_j(n)^2",
    ),
    ("heading", "Exact variance and denominator matrices"),
    ("formula", r"V_{jj}=p_j(n)\left(1-p_j(n)\right)"),
    ("formula", r"V_{ij}=p_{i,j}(n)-p_i(n)p_j(n),\qquad i\ne j"),
    ("formula", r"B_{jj}=\frac{1}{j},\qquad D_{jj}=p_j(n)"),
    (
        "formula",
        r"V\mathbf{a}=\lambda B\mathbf{a},\qquad V\mathbf{a}=\lambda D\mathbf{a}",
    ),
    (
        "paragraph",
        "The largest generalized eigenvalue in each problem is the corresponding maximum variance ratio displayed by the application.",
    ),
    ("heading", "Normalized matrices Q_1 and Q_2"),
    (
        "formula",
        r"x_j=a_j\sqrt{p_j(n)},\qquad D_n(\mathbf{a})=\mathbf{x}^{\mathrm{T}}\mathbf{x}",
    ),
    (
        "formula",
        r"\Delta_1(\mathbf{a})=\mathbf{x}^{\mathrm{T}}Q_1\mathbf{x},\qquad \Delta_2(\mathbf{a})=\mathbf{x}^{\mathrm{T}}Q_2\mathbf{x}",
    ),
    ("formula", r"(Q_1)_{ij}=\mathbf{1}_{\{i+j>n\}}\sqrt{p_i(n)p_j(n)}"),
    ("paragraph", "The Q_1 formula includes diagonal entries whenever 2i > n."),
    (
        "formula",
        r"(Q_2)_{ij}=\mathbf{1}_{\{i+j\leq n,\,i\ne j\}}\frac{p_i(n)p_j(n)-p_{i,j}(n)}{\sqrt{p_i(n)p_j(n)}}",
    ),
    (
        "paragraph",
        "The matrix Q_2 has zero diagonal. Both Q_1 and Q_2 are real symmetric matrices, so all reported eigenvalues are real.",
    ),
    ("heading", "Spectral quantities reported by the application"),
    ("formula", r"|\lambda_1(Q_1)|\geq|\lambda_2(Q_1)|\geq|\lambda_3(Q_1)|"),
    ("formula", r"\rho(Q_2)=\max_j|\lambda_j(Q_2)|"),
    (
        "paragraph",
        "The Q_1 values measure the three strongest normalized directions of Delta_1 relative to D_n. The Q_2 spectral radius measures the largest absolute normalized contribution of Delta_2 relative to D_n. All results are stored in the same CSV file and may be selected independently for 2D plotting.",
    ),
]


def mobius_sieve(n_max: int) -> np.ndarray:
    """Return Mobius-function values mu(0), ..., mu(n_max)."""
    if n_max < 1:
        raise ValueError("n_max must be at least 1.")

    mu = np.zeros(n_max + 1, dtype=np.int64)
    primes: list[int] = []
    is_composite = np.zeros(n_max + 1, dtype=bool)
    mu[1] = 1

    for number in range(2, n_max + 1):
        if not is_composite[number]:
            primes.append(number)
            mu[number] = -1

        for prime in primes:
            product = number * prime
            if product > n_max:
                break
            is_composite[product] = True
            if number % prime == 0:
                mu[product] = 0
                break
            mu[product] = -mu[number]

    return mu


def is_prime_power(value: int) -> bool:
    """Return True exactly when value equals p**k for a prime p and k >= 1."""
    if value < 2:
        return False

    smallest_divisor = None
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            smallest_divisor = divisor
            break
        divisor += 1

    if smallest_divisor is None:
        return True

    remaining = value
    while remaining % smallest_divisor == 0:
        remaining //= smallest_divisor
    return remaining == 1


def parse_q_candidates(text: str) -> list[int]:
    """Expand comma-separated integers and inclusive integer ranges."""
    if not text.strip():
        raise ValueError("Enter at least one q value.")

    values: set[int] = set()
    for item in text.split(","):
        token = item.strip()
        if not token:
            raise ValueError("The q list contains an empty item.")
        match = re.fullmatch(r"([+-]?\d+)\s*-\s*([+-]?\d+)", token)
        if match:
            start = int(match.group(1))
            end = int(match.group(2))
            if start > end:
                raise ValueError(f"Invalid descending q range: {token}")
            values.update(range(start, end + 1))
        else:
            try:
                values.add(int(token))
            except ValueError as error:
                raise ValueError(f"Invalid q value or range: {token}") from error
    return sorted(values)


def parse_q_values(text: str) -> list[int]:
    """Return only prime powers from the entered q values and ranges."""
    values = [q for q in parse_q_candidates(text) if is_prime_power(q)]
    if not values:
        raise ValueError("The q field does not contain any prime powers.")
    return values


def excluded_q_values(text: str) -> list[int]:
    """Return entered q candidates that are not prime powers."""
    return [q for q in parse_q_candidates(text) if not is_prime_power(q)]


def calculate_necklace_counts(q: int, n_max: int) -> np.ndarray:
    """Calculate pi(j) for j = 1, ..., n_max."""
    mu = mobius_sieve(n_max)
    pi_values = np.zeros(n_max + 1, dtype=np.float64)
    for j in range(1, n_max + 1):
        numerator = sum(
            int(mu[d]) * q ** (j // d) for d in range(1, j + 1) if j % d == 0
        )
        if numerator % j != 0:
            raise ArithmeticError(f"pi({j}) is unexpectedly non-integral.")
        pi_values[j] = float(numerator // j)
    return pi_values


def necklace_matrices(
    n: int,
    q: int,
    pi_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the necklace-model V and B matrices."""
    b_diagonal = np.zeros(n, dtype=np.float64)
    for j in range(1, n + 1):
        b_diagonal[j - 1] = pi_values[j] * sum(
            k * q ** (-j * k) for k in range(1, n // j + 1)
        )

    b_matrix = np.diag(b_diagonal)
    correction = np.zeros((n, n), dtype=np.float64)
    for i in range(1, n + 1):
        for j in range(i, n + 1):
            value = 0.0
            for ell in range(1, n // i + 1):
                minimum_k = max(1, (n - i * ell) // j + 1)
                for k in range(minimum_k, n // j + 1):
                    value += q ** (-i * ell - j * k)
            value *= pi_values[i] * pi_values[j]
            correction[i - 1, j - 1] = value
            correction[j - 1, i - 1] = value

    v_matrix = b_matrix - correction
    return 0.5 * (v_matrix + v_matrix.T), b_matrix


def largest_generalized_eigenvalue(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> float:
    """Return the largest eigenvalue of numerator*x=lambda*denominator*x."""
    dimension = numerator.shape[0]
    value = eigh(
        numerator,
        denominator,
        eigvals_only=True,
        subset_by_index=[dimension - 1, dimension - 1],
        check_finite=True,
    )[0]
    return float(value)


def calculate_necklace_ratio(n: int, q: int, pi_values: np.ndarray) -> float:
    """Calculate the necklace-model maximum V_n/B_n."""
    v_matrix, b_matrix = necklace_matrices(n, q, pi_values)
    return largest_generalized_eigenvalue(v_matrix, b_matrix)


@lru_cache(maxsize=None)
def occurrence_probability(n: int, j: int) -> float:
    """Calculate p_j(n)=P(kappa_j >= 1) by finite inclusion-exclusion."""
    total = 0.0
    term = 1.0
    for count in range(1, n // j + 1):
        term *= -1.0 / (j * count)
        total -= term
    return total


@lru_cache(maxsize=None)
def joint_occurrence_probability(n: int, i: int, j: int) -> float:
    """Calculate P(kappa_i >= 1, kappa_j >= 1) for distinct i and j."""
    total = 0.0
    i_term = 1.0
    for left_count in range(1, n // i + 1):
        i_term *= -1.0 / (i * left_count)
        j_term = 1.0
        maximum_right = (n - i * left_count) // j
        for right_count in range(1, maximum_right + 1):
            j_term *= -1.0 / (j * right_count)
            total += i_term * j_term
    return total


@lru_cache(maxsize=256)
def strongly_additive_matrices(
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct the exact V, B, D, Q1, and Q2 matrices.

    With x_j = a_j * sqrt(p_j(n)), Delta_1/D_n and Delta_2/D_n
    are represented by Q1 and Q2, respectively.
    """
    probabilities = np.array(
        [occurrence_probability(n, j) for j in range(1, n + 1)],
        dtype=np.float64,
    )
    v_matrix = np.zeros((n, n), dtype=np.float64)
    q1_matrix = np.zeros((n, n), dtype=np.float64)
    q2_matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(1, n + 1):
        p_i = probabilities[i - 1]
        v_matrix[i - 1, i - 1] = p_i * (1.0 - p_i)
        if 2 * i > n:
            q1_matrix[i - 1, i - 1] = p_i

        for j in range(i + 1, n + 1):
            p_j = probabilities[j - 1]
            root_probability = np.sqrt(p_i * p_j)
            p_ij = joint_occurrence_probability(n, i, j)
            covariance = p_ij - p_i * p_j
            v_matrix[i - 1, j - 1] = covariance
            v_matrix[j - 1, i - 1] = covariance

            if i + j > n:
                q1_value = root_probability
                q1_matrix[i - 1, j - 1] = q1_value
                q1_matrix[j - 1, i - 1] = q1_value
            else:
                q2_value = (p_i * p_j - p_ij) / root_probability
                q2_matrix[i - 1, j - 1] = q2_value
                q2_matrix[j - 1, i - 1] = q2_value

    b_matrix = np.diag([1.0 / j for j in range(1, n + 1)])
    d_matrix = np.diag(probabilities)
    return (
        0.5 * (v_matrix + v_matrix.T),
        b_matrix,
        d_matrix,
        0.5 * (q1_matrix + q1_matrix.T),
        0.5 * (q2_matrix + q2_matrix.T),
    )


def largest_absolute_eigenvalues(
    matrix: np.ndarray,
    count: int,
) -> tuple[float | None, ...]:
    """Return the largest eigenvalue magnitudes in descending order."""
    magnitudes = np.sort(np.abs(np.linalg.eigvalsh(matrix)))[::-1]
    selected = magnitudes[: min(count, len(magnitudes))]
    values: list[float | None] = [float(value) for value in selected]
    values.extend([None] * (count - len(values)))
    return tuple(values)


def calculate_strongly_additive_statistics(
    n: int,
) -> tuple[
    float,
    float,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """Calculate V/B, V/D, three Q1 magnitudes, and the Q2 spectral radius."""
    if n < MINIMUM_N:
        raise ValueError(f"n must be at least {MINIMUM_N}.")

    v_matrix, b_matrix, d_matrix, q1_matrix, q2_matrix = strongly_additive_matrices(n)
    q1_eigenvalues = largest_absolute_eigenvalues(q1_matrix, 3)
    q2_eigenvalue = largest_absolute_eigenvalues(q2_matrix, 1)[0]
    return (
        largest_generalized_eigenvalue(v_matrix, b_matrix),
        largest_generalized_eigenvalue(v_matrix, d_matrix),
        q1_eigenvalues[0],
        q1_eigenvalues[1],
        q1_eigenvalues[2],
        q2_eigenvalue,
    )


def largest_generalized_eigenpair(
    numerator: np.ndarray,
    denominator: np.ndarray,
    normalization: str = "denominator",
) -> tuple[float, np.ndarray]:
    """Return the largest generalized eigenvalue and a normalized eigenvector."""
    dimension = numerator.shape[0]
    values, vectors = eigh(
        numerator,
        denominator,
        subset_by_index=[dimension - 1, dimension - 1],
        check_finite=True,
    )
    vector = vectors[:, 0].astype(float)
    if normalization == "euclidean":
        scale = float(np.linalg.norm(vector))
    elif normalization == "max":
        scale = float(np.max(np.abs(vector)))
    else:
        scale = float(np.sqrt(vector @ denominator @ vector))
    if scale <= 0:
        raise ArithmeticError("The maximizing vector has zero normalization.")
    vector /= scale
    if vector[np.argmax(np.abs(vector))] < 0:
        vector *= -1
    return float(values[0]), vector


def rayleigh_quotient(
    vector: np.ndarray, numerator: np.ndarray, denominator: np.ndarray
) -> float:
    """Evaluate a generalized Rayleigh quotient."""
    return float((vector @ numerator @ vector) / (vector @ denominator @ vector))


def validate_matrices(
    numerator: np.ndarray,
    denominator: np.ndarray,
    eigenvalue: float | None = None,
    eigenvector: np.ndarray | None = None,
    tolerance: float = 1e-9,
) -> dict[str, object]:
    """Run symmetry, definiteness, PSD, and eigenpair checks."""
    symmetry_error = float(np.max(np.abs(numerator - numerator.T)))
    denominator_symmetry = float(np.max(np.abs(denominator - denominator.T)))
    denominator_min = float(np.min(np.linalg.eigvalsh(denominator)))
    numerator_min = float(np.min(np.linalg.eigvalsh(numerator)))
    result: dict[str, object] = {
        "symmetry_error": symmetry_error,
        "denominator_symmetry_error": denominator_symmetry,
        "denominator_min_eigenvalue": denominator_min,
        "numerator_min_eigenvalue": numerator_min,
        "passed": bool(
            symmetry_error <= tolerance
            and denominator_symmetry <= tolerance
            and denominator_min > 0
            and numerator_min >= -100 * tolerance
        ),
    }
    if eigenvalue is not None and eigenvector is not None:
        residual = numerator @ eigenvector - eigenvalue * denominator @ eigenvector
        residual_norm = float(np.linalg.norm(residual))
        quotient_error = abs(
            rayleigh_quotient(eigenvector, numerator, denominator) - eigenvalue
        )
        result["eigenpair_residual"] = residual_norm
        result["rayleigh_error"] = quotient_error
        result["passed"] = bool(
            result["passed"] and residual_norm <= 1e-6 and quotient_error <= 1e-8
        )
    return result


def theoretical_vectors(n: int) -> dict[str, np.ndarray]:
    """Return the three article-inspired coefficient vectors."""
    probabilities = np.array([occurrence_probability(n, j) for j in range(1, n + 1)])
    j = np.arange(1, n + 1, dtype=float)
    return {
        "a1": 1.0 / probabilities,
        "a2": (3.0 * j - 2.0 * n - 1.0) / probabilities,
        "a3": (10.0 * j**2 - 6.0 * (2.0 * n + 1.0) * j + 3.0 * n**2 + 3.0 * n + 2.0)
        / probabilities,
    }


def evaluate_theoretical_vectors(n: int) -> dict[str, dict[str, float]]:
    """Evaluate V/B, V/D, and V/S for the theoretical vectors."""
    v, b, d, _, _ = strongly_additive_matrices(n)
    probabilities = np.diag(d)
    s_matrix = np.diag(probabilities * (1.0 - probabilities))
    output: dict[str, dict[str, float]] = {}
    for name, vector in theoretical_vectors(n).items():
        output[name] = {
            "V/B": rayleigh_quotient(vector, v, b),
            "V/D": rayleigh_quotient(vector, v, d),
            "V/S": rayleigh_quotient(vector, v, s_matrix),
        }
    return output


class ArtifactStore:
    """Persist maximizing vectors, validations, metadata, and calculation timing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, object] = {
            "application_version": APP_VERSION,
            "environment": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
            "records": {},
        }
        self.load()

    @staticmethod
    def key(model: str, metric: str, n: int, q: int | None = None) -> str:
        return f"{model}|{metric}|{'' if q is None else q}|{n}"

    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and "records" in loaded:
                    self.data = loaded
            except (OSError, json.JSONDecodeError):
                pass

    def save(self) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(temporary, self.path)

    def set_record(
        self,
        model: str,
        metric: str,
        n: int,
        value: float,
        q: int | None = None,
        vector: np.ndarray | None = None,
        normalization: str | None = None,
        validation: dict[str, object] | None = None,
        elapsed_seconds: float | None = None,
    ) -> None:
        records = self.data.setdefault("records", {})
        assert isinstance(records, dict)
        records[self.key(model, metric, n, q)] = {
            "model": model,
            "metric": metric,
            "q": q,
            "n": n,
            "value": value,
            "vector": None if vector is None else vector.tolist(),
            "normalization": normalization,
            "validation": validation,
            "elapsed_seconds": elapsed_seconds,
            "calculated_at": datetime.now(timezone.utc).isoformat(),
            "algorithm_version": APP_VERSION,
        }

    def get_record(
        self, model: str, metric: str, n: int, q: int | None = None
    ) -> dict[str, object] | None:
        records = self.data.get("records", {})
        if not isinstance(records, dict):
            return None
        record = records.get(self.key(model, metric, n, q))
        return record if isinstance(record, dict) else None

    def delete(
        self,
        model: str,
        metric: str | None = None,
        q: int | None = None,
        n_min: int | None = None,
        n_max: int | None = None,
    ) -> int:
        records = self.data.get("records", {})
        if not isinstance(records, dict):
            return 0
        remove = []
        for key, raw in records.items():
            if not isinstance(raw, dict):
                continue
            if raw.get("model") != model:
                continue
            if metric and raw.get("metric") != metric:
                continue
            if q is not None and raw.get("q") != q:
                continue
            n = int(raw.get("n", -1))
            if n_min is not None and n < n_min:
                continue
            if n_max is not None and n > n_max:
                continue
            remove.append(key)
        for key in remove:
            del records[key]
        return len(remove)


class ResultsStore:
    """Store both models and all ratios in one backward-compatible CSV file."""

    FIELDNAMES = ["model", "metric", "q", "n", "value"]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[tuple[str, str, int | None, int], float] = {}
        self.load()

    def load(self) -> None:
        self.data.clear()
        if not self.path.exists():
            return

        with self.path.open("r", newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            if reader.fieldnames is None:
                return

            if {"model", "metric", "q", "n", "value"}.issubset(reader.fieldnames):
                for row in reader:
                    n = int(row["n"])
                    if n < MINIMUM_N:
                        continue
                    q_text = row["q"].strip()
                    q = int(q_text) if q_text else None
                    key = (row["model"], row["metric"], q, n)
                    self.data[key] = float(row["value"])
                return

            legacy = {"q", "n", "max_Vn_over_Bn"}
            if legacy.issubset(reader.fieldnames):
                for row in reader:
                    n = int(row["n"])
                    if n >= MINIMUM_N:
                        key = (NECKLACE_MODEL, RATIO_B, int(row["q"]), n)
                        self.data[key] = float(row["max_Vn_over_Bn"])
                return

            raise ValueError(f"Invalid results file format: {self.path}")

    def save(self, retries: int = 3, delay: float = 0.25) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            with temporary.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=self.FIELDNAMES)
                writer.writeheader()
                for (model, metric, q, n), value in sorted(
                    self.data.items(),
                    key=lambda item: (
                        item[0][0],
                        item[0][1],
                        -1 if item[0][2] is None else item[0][2],
                        item[0][3],
                    ),
                ):
                    writer.writerow(
                        {
                            "model": model,
                            "metric": metric,
                            "q": "" if q is None else q,
                            "n": n,
                            "value": f"{value:.16g}",
                        }
                    )
                output_file.flush()
                os.fsync(output_file.fileno())

            for attempt in range(retries):
                try:
                    os.replace(temporary, self.path)
                    return
                except PermissionError:
                    if attempt + 1 == retries:
                        raise
                    time.sleep(delay)
        except PermissionError as error:
            if temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass
            raise PermissionError(
                f"Cannot update {self.path.name}. Close it in Excel or another "
                "program, then use the save button."
            ) from error

    def set_value(
        self,
        model: str,
        metric: str,
        n: int,
        value: float,
        q: int | None = None,
    ) -> None:
        self.data[(model, metric, q, n)] = value

    def get_value(
        self,
        model: str,
        metric: str,
        n: int,
        q: int | None = None,
    ) -> float | None:
        return self.data.get((model, metric, q, n))

    def series(
        self,
        model: str,
        metric: str,
        n_cap: int,
        q: int | None = None,
    ) -> list[tuple[int, float]]:
        return sorted(
            (n, value)
            for (saved_model, saved_metric, saved_q, n), value in self.data.items()
            if saved_model == model
            and saved_metric == metric
            and saved_q == q
            and MINIMUM_N <= n <= n_cap
        )

    def delete_values(
        self,
        model: str,
        metric: str | None = None,
        q: int | None = None,
        n_min: int | None = None,
        n_max: int | None = None,
    ) -> int:
        """Delete selected result rows and return the number removed."""
        keys = []
        for key in self.data:
            saved_model, saved_metric, saved_q, n = key
            if saved_model != model:
                continue
            if metric and saved_metric != metric:
                continue
            if q is not None and saved_q != q:
                continue
            if n_min is not None and n < n_min:
                continue
            if n_max is not None and n > n_max:
                continue
            keys.append(key)
        for key in keys:
            del self.data[key]
        return len(keys)


class BaseTab(ttk.Frame):
    """Common tab services for status reporting and safe saving."""

    def __init__(self, master: ttk.Notebook, app: VarianceRatioApp) -> None:
        super().__init__(master)
        self.app = app

    def save_results(self) -> bool:
        return self.app.save_results()

    def show_definitions(
        self,
        title: str,
        blocks: list[tuple[str, object]],
    ) -> None:
        """Display a scrollable, article-style document with MathText formulas."""
        window = tk.Toplevel(self)
        window.title(title)
        window.geometry("940x760")
        window.minsize(720, 520)
        window.transient(self.winfo_toplevel())

        outer = ttk.Frame(window)
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, background="white", highlightthickness=0)
        vertical = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vertical.set)
        canvas.pack(side="left", fill="both", expand=True)
        vertical.pack(side="right", fill="y")

        document = tk.Frame(canvas, background="white", padx=34, pady=26)
        document_window = canvas.create_window((0, 0), window=document, anchor="nw")
        document.columnconfigure(0, weight=1)

        def update_scroll_region(_event: tk.Event[tk.Misc] | None = None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def resize_document(event: tk.Event[tk.Misc]) -> None:
            canvas.itemconfigure(document_window, width=event.width)

        document.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", resize_document)

        def scroll(event: tk.Event[tk.Misc]) -> None:
            delta = getattr(event, "delta", 0)
            if delta:
                canvas.yview_scroll(int(-delta / 120), "units")

        canvas.bind_all("<MouseWheel>", scroll)
        window.bind("<Destroy>", lambda _event: canvas.unbind_all("<MouseWheel>"))

        row = 0
        for block_type, value in blocks:
            if block_type == "title":
                widget = tk.Label(
                    document,
                    text=str(value),
                    background="white",
                    foreground="#17365d",
                    font=("Cambria", 22, "bold"),
                    anchor="w",
                    justify="left",
                )
                widget.grid(row=row, column=0, sticky="ew", pady=(0, 4))
            elif block_type == "subtitle":
                widget = tk.Label(
                    document,
                    text=str(value),
                    background="white",
                    foreground="#555555",
                    font=("Cambria", 11, "italic"),
                    anchor="w",
                    justify="left",
                )
                widget.grid(row=row, column=0, sticky="ew", pady=(0, 18))
            elif block_type == "heading":
                widget = tk.Label(
                    document,
                    text=str(value),
                    background="white",
                    foreground="#1f4e79",
                    font=("Cambria", 15, "bold"),
                    anchor="w",
                    justify="left",
                    pady=3,
                )
                widget.grid(row=row, column=0, sticky="ew", pady=(16, 5))
                separator = ttk.Separator(document, orient="horizontal")
                separator.grid(row=row + 1, column=0, sticky="ew", pady=(0, 7))
                row += 1
            elif block_type == "paragraph":
                widget = tk.Label(
                    document,
                    text=str(value),
                    background="white",
                    foreground="#222222",
                    font=("Cambria", 11),
                    anchor="nw",
                    justify="left",
                    wraplength=800,
                )
                widget.grid(row=row, column=0, sticky="ew", pady=(3, 8))
            elif block_type == "definition":
                symbol, description = value
                definition_row = tk.Frame(document, background="white")
                definition_row.grid(row=row, column=0, sticky="ew", pady=(3, 7))
                definition_row.columnconfigure(1, weight=1)
                symbol_figure = plt.Figure(figsize=(2.1, 0.38), dpi=100)
                symbol_figure.patch.set_facecolor("white")
                symbol_axes = symbol_figure.add_axes((0, 0, 1, 1))
                symbol_axes.axis("off")
                symbol_axes.text(
                    0.02,
                    0.5,
                    f"${symbol}$",
                    fontsize=12,
                    va="center",
                    ha="left",
                    color="#111111",
                )
                symbol_canvas = FigureCanvasTkAgg(symbol_figure, master=definition_row)
                symbol_canvas.draw()
                symbol_canvas.get_tk_widget().grid(
                    row=0, column=0, sticky="nw", padx=(0, 12)
                )
                tk.Label(
                    definition_row,
                    text=str(description),
                    background="white",
                    foreground="#222222",
                    font=("Cambria", 11),
                    anchor="nw",
                    justify="left",
                    wraplength=590,
                ).grid(row=0, column=1, sticky="ew")
            elif block_type == "formula":
                formula = str(value)
                estimated_width = min(8.0, max(4.6, 0.075 * len(formula)))
                formula_figure = plt.Figure(
                    figsize=(estimated_width, 0.72),
                    dpi=100,
                )
                formula_figure.patch.set_facecolor("white")
                formula_axes = formula_figure.add_axes((0, 0, 1, 1))
                formula_axes.axis("off")
                formula_axes.text(
                    0.5,
                    0.5,
                    f"${formula}$",
                    fontsize=13,
                    va="center",
                    ha="center",
                    color="#111111",
                )
                formula_canvas = FigureCanvasTkAgg(formula_figure, master=document)
                formula_canvas.draw()
                formula_canvas.get_tk_widget().configure(background="white")
                formula_canvas.get_tk_widget().grid(
                    row=row,
                    column=0,
                    pady=(5, 10),
                )
            row += 1

        controls = ttk.Frame(window, padding=(10, 7))
        controls.pack(fill="x")
        ttk.Label(
            controls,
            text="Formulas are rendered with Matplotlib MathText.",
        ).pack(side="left")
        ttk.Button(controls, text="Close", command=window.destroy).pack(side="right")
        window.focus_set()


class NecklaceTab(BaseTab):
    """Necklace-model bulk calculation and 2D/3D plotting tab."""

    def __init__(self, master: ttk.Notebook, app: VarianceRatioApp) -> None:
        super().__init__(master, app)
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.pause_event = threading.Event()
        self.cancel_event = threading.Event()
        self.table_refresh_job: str | None = None
        self.q_var = tk.StringVar(value="2")
        self.n_var = tk.StringVar(value="100")
        self.graph_q_var = tk.StringVar()
        self.progress_var = tk.DoubleVar(value=0.0)
        self.figure = plt.Figure(figsize=(6.5, 5.0), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self._build()
        self.n_var.trace_add("write", self._schedule_table_refresh)
        self.refresh()
        self.after(100, self._process_events)

    def _schedule_table_refresh(self, *_args: object) -> None:
        """Refresh the table shortly after the maximum-n field changes."""
        if self.table_refresh_job is not None:
            self.after_cancel(self.table_refresh_job)
        self.table_refresh_job = self.after(150, self._refresh_table_from_n_field)

    def _refresh_table_from_n_field(self) -> None:
        """Apply a valid maximum-n field to the necklace results table."""
        self.table_refresh_job = None
        try:
            self._n_cap()
        except ValueError:
            return
        self.refresh_table()

    def _build(self) -> None:
        controls = ttk.LabelFrame(self, text="Multisets of necklaces")
        controls.pack(fill="x", padx=10, pady=10)
        controls.columnconfigure(2, weight=1)

        ttk.Label(controls, text="q values:").grid(
            row=0, column=0, padx=(8, 5), pady=7, sticky="w"
        )
        ttk.Entry(controls, textvariable=self.q_var, width=18).grid(
            row=0, column=1, padx=5, pady=7, sticky="w"
        )
        ttk.Label(
            controls,
            text="Ranges allowed; non-prime-powers are skipped",
        ).grid(row=0, column=2, padx=10, pady=7, sticky="w")
        ttk.Label(controls, text="Maximum n:").grid(
            row=0, column=3, padx=5, pady=7, sticky="e"
        )
        ttk.Entry(controls, textvariable=self.n_var, width=8).grid(
            row=0, column=4, padx=5, pady=7, sticky="e"
        )
        self.run_button = ttk.Button(
            controls,
            text="Calculate",
            command=self._start,
        )
        self.run_button.grid(row=0, column=5, padx=(8, 4), pady=7, sticky="e")
        ttk.Button(controls, text="Pause/Resume", command=self._toggle_pause).grid(
            row=0, column=6, padx=4
        )
        ttk.Button(controls, text="Cancel", command=self._cancel).grid(
            row=0, column=7, padx=(4, 10)
        )

        ttk.Label(controls, text="2D q:").grid(
            row=1, column=0, padx=(8, 5), pady=7, sticky="w"
        )
        self.q_box = ttk.Combobox(
            controls,
            textvariable=self.graph_q_var,
            state="readonly",
            width=12,
        )
        self.q_box.grid(row=1, column=1, padx=5, pady=7, sticky="w")

        plot_buttons = ttk.Frame(controls)
        plot_buttons.grid(row=1, column=2, columnspan=3, padx=10, pady=7, sticky="e")
        ttk.Button(plot_buttons, text="Plot 2D", command=self._plot_2d).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(
            plot_buttons,
            text="Plot 3D surface",
            command=self._plot_3d,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            plot_buttons,
            text="Definitions",
            command=lambda: self.show_definitions(
                "Necklace model: definitions and calculations",
                NECKLACE_DEFINITION_BLOCKS,
            ),
        ).pack(side="left")

        ttk.Button(controls, text="Save", command=self.save_results).grid(
            row=1, column=5, padx=(8, 10), pady=7, sticky="e"
        )
        ttk.Progressbar(
            controls,
            variable=self.progress_var,
            maximum=100,
        ).grid(
            row=2,
            column=0,
            columnspan=8,
            sticky="ew",
            padx=8,
            pady=(5, 9),
        )

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        table_frame = ttk.LabelFrame(body, text="Results")
        plot_frame = ttk.LabelFrame(body, text="Graph")
        body.add(table_frame, weight=2)
        body.add(plot_frame, weight=3)
        self.table = self._make_table(table_frame, ("q", "n", "value"))
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _make_table(parent: ttk.Frame, columns: tuple[str, ...]) -> ttk.Treeview:
        table = ttk.Treeview(parent, columns=columns, show="headings")
        titles = {"q": "q", "n": "n", "value": "max V_n/B_n"}
        for column in columns:
            table.heading(column, text=titles[column])
            table.column(column, width=110, anchor="center")
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scrollbar.set)
        table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return table

    def _n_cap(self) -> int:
        try:
            value = int(self.n_var.get())
        except ValueError as error:
            raise ValueError("Maximum n must be an integer.") from error
        if value < MINIMUM_N:
            raise ValueError("Maximum n must be at least 2.")
        return value

    def _toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.app.set_status("Calculation resumed.")
        else:
            self.pause_event.set()
            self.app.set_status("Calculation paused after the current item.")

    def _cancel(self) -> None:
        self.cancel_event.set()
        self.pause_event.clear()
        self.app.set_status("Cancellation requested.")

    def _start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            q_values = parse_q_values(self.q_var.get())
            n_max = self._n_cap()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return

        tasks = [
            (q, n)
            for q in q_values
            for n in range(MINIMUM_N, n_max + 1)
            if self.app.store.get_value(NECKLACE_MODEL, RATIO_B, n, q) is None
        ]
        if not tasks:
            self.app.set_status("All requested necklace results are already saved.")
            return

        excluded = excluded_q_values(self.q_var.get())
        suffix = f" Excluded q: {', '.join(map(str, excluded))}." if excluded else ""
        self.app.set_status(f"Calculating {len(tasks)} necklace results.{suffix}")
        self.cancel_event.clear()
        self.pause_event.clear()
        self.run_button.configure(state="disabled")
        self.progress_var.set(0)
        self.worker = threading.Thread(
            target=self._worker,
            args=(q_values, n_max, tasks),
            daemon=True,
        )
        self.worker.start()

    def _worker(
        self, q_values: list[int], n_max: int, tasks: list[tuple[int, int]]
    ) -> None:
        try:
            grouped: dict[int, list[int]] = {}
            for q, n in tasks:
                grouped.setdefault(q, []).append(n)
            position = 0
            for q in q_values:
                if q not in grouped:
                    continue
                pi_values = calculate_necklace_counts(q, n_max)
                for n in grouped[q]:
                    while self.pause_event.is_set():
                        time.sleep(0.1)
                    if self.cancel_event.is_set():
                        self.events.put(("cancelled", None))
                        return
                    started = time.perf_counter()
                    v_matrix, b_matrix = necklace_matrices(n, q, pi_values)
                    value, vector = largest_generalized_eigenpair(v_matrix, b_matrix)
                    validation = validate_matrices(v_matrix, b_matrix, value, vector)
                    elapsed = time.perf_counter() - started
                    position += 1
                    self.events.put(
                        (
                            "result",
                            (
                                q,
                                n,
                                value,
                                vector,
                                validation,
                                elapsed,
                                position,
                                len(tasks),
                            ),
                        )
                    )
            self.events.put(("finished", q_values))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _process_events(self) -> None:
        changed = False
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "result":
                    (
                        q,
                        n,
                        value,
                        vector,
                        validation,
                        elapsed,
                        position,
                        total,
                    ) = payload
                    self.app.store.set_value(NECKLACE_MODEL, RATIO_B, n, value, q)
                    self.app.artifacts.set_record(
                        NECKLACE_MODEL,
                        RATIO_B,
                        n,
                        value,
                        q=q,
                        vector=vector,
                        normalization="B_n(a)=1",
                        validation=validation,
                        elapsed_seconds=elapsed,
                    )
                    self.app.unsaved = True
                    self.progress_var.set(100 * position / total)
                    changed = True
                elif event == "finished":
                    q_values = payload
                    self.run_button.configure(state="normal")
                    self.save_results()
                    self.refresh()
                    if len(q_values) > 1:
                        self._plot_3d()
                    else:
                        self.graph_q_var.set(str(q_values[0]))
                        self._plot_2d()
                    self.app.set_status("Necklace calculation completed.")
                elif event == "cancelled":
                    self.run_button.configure(state="normal")
                    self.save_results()
                    self.app.set_status(
                        "Calculation cancelled; completed results were saved."
                    )
                elif event == "error":
                    self.run_button.configure(state="normal")
                    messagebox.showerror("Calculation failed", str(payload))
        except queue.Empty:
            pass
        if changed:
            self.refresh_table()
        self.after(100, self._process_events)

    def refresh(self) -> None:
        q_values = sorted(
            {
                q
                for model, metric, q, _ in self.app.store.data
                if model == NECKLACE_MODEL and metric == RATIO_B and q is not None
            }
        )
        choices = [str(q) for q in q_values]
        self.q_box["values"] = choices
        if choices and self.graph_q_var.get() not in choices:
            self.graph_q_var.set(choices[0])
        self.refresh_table()

    def refresh_table(self) -> None:
        for item in self.table.get_children():
            self.table.delete(item)
        try:
            n_cap = self._n_cap()
        except ValueError:
            n_cap = 10**9
        for (model, metric, q, n), value in sorted(self.app.store.data.items()):
            if model == NECKLACE_MODEL and metric == RATIO_B and n <= n_cap:
                self.table.insert("", "end", values=(q, n, f"{value:.12f}"))

    def _reset_axes(self, projection: str | None = None) -> None:
        self.figure.clear()
        self.axes = self.figure.add_subplot(111, projection=projection)

    def _plot_2d(self) -> None:
        try:
            q = int(self.graph_q_var.get())
            n_cap = self._n_cap()
        except ValueError as error:
            messagebox.showerror("Invalid graph input", str(error))
            return
        series = self.app.store.series(NECKLACE_MODEL, RATIO_B, n_cap, q)
        if not series:
            messagebox.showinfo("No data", "No matching saved results are available.")
            return
        self._reset_axes()
        self.axes.plot([n for n, _ in series], [v for _, v in series], marker="o")
        self.axes.set_title(LATEX_B + rf" for $q={q}$")
        self.axes.set_xlabel(r"$n$")
        self.axes.set_ylabel(LATEX_B)
        self.axes.set_xlim(MINIMUM_N, n_cap)
        self.axes.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _plot_3d(self) -> None:
        try:
            requested_q = parse_q_values(self.q_var.get())
            n_cap = self._n_cap()
        except ValueError as error:
            messagebox.showerror("Invalid graph input", str(error))
            return
        filtered = {
            (q, n): value
            for (model, metric, q, n), value in self.app.store.data.items()
            if model == NECKLACE_MODEL
            and metric == RATIO_B
            and q in requested_q
            and MINIMUM_N <= n <= n_cap
        }
        available_q = sorted({q for q, _ in filtered})
        n_values = sorted({n for _, n in filtered})
        if len(available_q) < 2 or len(n_values) < 2:
            messagebox.showinfo(
                "Insufficient data", "A surface needs at least two q and two n values."
            )
            return
        q_grid, n_grid = np.meshgrid(available_q, n_values, indexing="ij")
        z_grid = np.full(q_grid.shape, np.nan)
        qi = {q: index for index, q in enumerate(available_q)}
        ni = {n: index for index, n in enumerate(n_values)}
        for (q, n), value in filtered.items():
            z_grid[qi[q], ni[n]] = value
        self._reset_axes("3d")
        surface = self.axes.plot_surface(
            q_grid,
            n_grid,
            np.ma.masked_invalid(z_grid),
            cmap="viridis",
            edgecolor="none",
        )
        self.axes.set_title(LATEX_B)
        self.axes.set_xlabel(r"$q$")
        self.axes.set_ylabel(r"$n$")
        self.axes.set_zlabel(LATEX_B, labelpad=12)
        self.axes.set_xticks(requested_q)
        self.axes.set_xlim(min(requested_q), max(requested_q))
        self.axes.set_ylim(MINIMUM_N, n_cap)
        self.figure.colorbar(surface, ax=self.axes, shrink=0.65, pad=0.1, label=LATEX_B)
        self.figure.tight_layout()
        self.canvas.draw_idle()


class StronglyAdditiveTab(BaseTab):
    """Strongly additive ratios and normalized Delta-matrix eigenvalues."""

    METRICS = (
        RATIO_B,
        RATIO_D,
        Q1_ABS_EIGENVALUE_1,
        Q1_ABS_EIGENVALUE_2,
        Q1_ABS_EIGENVALUE_3,
        Q2_ABS_EIGENVALUE_1,
    )

    def __init__(self, master: ttk.Notebook, app: VarianceRatioApp) -> None:
        super().__init__(master, app)
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.pause_event = threading.Event()
        self.cancel_event = threading.Event()
        self.table_refresh_job: str | None = None
        self.n_var = tk.StringVar(value="100")
        self.show_b_var = tk.BooleanVar(value=True)
        self.show_d_var = tk.BooleanVar(value=True)
        self.show_q1_1_var = tk.BooleanVar(value=False)
        self.show_q1_2_var = tk.BooleanVar(value=False)
        self.show_q1_3_var = tk.BooleanVar(value=False)
        self.show_q2_var = tk.BooleanVar(value=False)
        self.progress_var = tk.DoubleVar(value=0)
        self.figure = plt.Figure(figsize=(7.0, 5.0), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self._build()
        self.n_var.trace_add("write", self._schedule_table_refresh)
        self.refresh()
        self.after(100, self._process_events)

    def _schedule_table_refresh(self, *_args: object) -> None:
        if self.table_refresh_job is not None:
            self.after_cancel(self.table_refresh_job)
        self.table_refresh_job = self.after(150, self._refresh_table_from_n_field)

    def _refresh_table_from_n_field(self) -> None:
        self.table_refresh_job = None
        try:
            self._n_cap()
        except ValueError:
            return
        self.refresh()

    def _build(self) -> None:
        controls = ttk.LabelFrame(
            self,
            text="Strongly additive functions on permutations",
        )
        controls.pack(fill="x", padx=10, pady=10)
        controls.columnconfigure(7, weight=1)

        ttk.Label(controls, text="Maximum n:").grid(
            row=0, column=0, padx=(8, 5), pady=8, sticky="w"
        )
        ttk.Entry(controls, textvariable=self.n_var, width=10).grid(
            row=0, column=1, padx=5, pady=8, sticky="w"
        )
        self.run_button = ttk.Button(
            controls,
            text="Calculate",
            command=self._start,
        )
        self.run_button.grid(row=0, column=2, padx=10, pady=8, sticky="w")
        ttk.Button(controls, text="Pause/Resume", command=self._toggle_pause).grid(
            row=0, column=5, padx=4
        )
        ttk.Button(controls, text="Cancel", command=self._cancel).grid(
            row=0, column=6, padx=4
        )

        ttk.Checkbutton(controls, text="Show V/B", variable=self.show_b_var).grid(
            row=0, column=3, padx=6, pady=8, sticky="w"
        )
        ttk.Checkbutton(controls, text="Show V/D", variable=self.show_d_var).grid(
            row=0, column=4, padx=6, pady=8, sticky="w"
        )
        ttk.Checkbutton(
            controls, text="Show |lambda 1(Q1)|", variable=self.show_q1_1_var
        ).grid(row=1, column=0, columnspan=2, padx=8, pady=5, sticky="w")
        ttk.Checkbutton(
            controls, text="Show |lambda 2(Q1)|", variable=self.show_q1_2_var
        ).grid(row=1, column=2, padx=6, pady=5, sticky="w")
        ttk.Checkbutton(
            controls, text="Show |lambda 3(Q1)|", variable=self.show_q1_3_var
        ).grid(row=1, column=3, padx=6, pady=5, sticky="w")
        ttk.Checkbutton(
            controls, text="Show max |lambda(Q2)|", variable=self.show_q2_var
        ).grid(row=1, column=4, columnspan=2, padx=6, pady=5, sticky="w")
        ttk.Button(
            controls,
            text="Definitions",
            command=lambda: self.show_definitions(
                "Strongly additive permutations: definitions and calculations",
                STRONGLY_ADDITIVE_DEFINITION_BLOCKS,
            ),
        ).grid(row=1, column=8, columnspan=2, padx=(8, 10), pady=5, sticky="e")

        ttk.Button(controls, text="Plot 2D", command=self._plot).grid(
            row=0, column=8, padx=8, pady=8, sticky="e"
        )
        ttk.Button(controls, text="Save", command=self.save_results).grid(
            row=0, column=9, padx=(0, 10), pady=8, sticky="e"
        )
        ttk.Progressbar(
            controls,
            variable=self.progress_var,
            maximum=100,
        ).grid(
            row=2,
            column=0,
            columnspan=10,
            sticky="ew",
            padx=8,
            pady=(5, 9),
        )

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        table_frame = ttk.LabelFrame(body, text="Results")
        plot_frame = ttk.LabelFrame(body, text="2D graph")
        body.add(table_frame, weight=3)
        body.add(plot_frame, weight=3)

        table_container = ttk.Frame(table_frame)
        table_container.pack(fill="both", expand=True)
        self.table = ttk.Treeview(
            table_container,
            columns=("n", "b", "d", "q11", "q12", "q13", "q2"),
            show="headings",
        )
        headings = {
            "n": "n",
            "b": "max V_n/B_n",
            "d": "max V_n/D_n",
            "q11": "|lambda 1(Q1)|",
            "q12": "|lambda 2(Q1)|",
            "q13": "|lambda 3(Q1)|",
            "q2": "max |lambda(Q2)|",
        }
        for column, heading in headings.items():
            self.table.heading(column, text=heading)
            width = 55 if column == "n" else 140
            self.table.column(
                column,
                width=width,
                anchor="center" if column == "n" else "e",
            )

        vertical_scrollbar = ttk.Scrollbar(
            table_container,
            orient="vertical",
            command=self.table.yview,
        )
        horizontal_scrollbar = ttk.Scrollbar(
            table_container,
            orient="horizontal",
            command=self.table.xview,
        )
        self.table.configure(
            yscrollcommand=vertical_scrollbar.set,
            xscrollcommand=horizontal_scrollbar.set,
        )
        self.table.grid(row=0, column=0, sticky="nsew")
        vertical_scrollbar.grid(row=0, column=1, sticky="ns")
        horizontal_scrollbar.grid(row=1, column=0, sticky="ew")
        table_container.rowconfigure(0, weight=1)
        table_container.columnconfigure(0, weight=1)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _n_cap(self) -> int:
        try:
            value = int(self.n_var.get())
        except ValueError as error:
            raise ValueError("Maximum n must be an integer.") from error
        if value < MINIMUM_N:
            raise ValueError("Maximum n must be at least 2.")
        return value

    def _toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.app.set_status("Calculation resumed.")
        else:
            self.pause_event.set()
            self.app.set_status("Calculation paused after the current item.")

    def _cancel(self) -> None:
        self.cancel_event.set()
        self.pause_event.clear()
        self.app.set_status("Cancellation requested.")

    def _start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            n_max = self._n_cap()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return

        tasks = [
            n
            for n in range(MINIMUM_N, n_max + 1)
            if any(
                self.app.store.get_value(STRONG_MODEL, metric, n) is None
                for metric in self.METRICS
            )
        ]
        if not tasks:
            self.app.set_status(
                "All requested strongly additive results are already saved."
            )
            return

        self.cancel_event.clear()
        self.pause_event.clear()
        self.run_button.configure(state="disabled")
        self.progress_var.set(0)
        self.app.set_status(f"Calculating {len(tasks)} strongly additive n values...")
        self.worker = threading.Thread(
            target=self._worker,
            args=(tasks,),
            daemon=True,
        )
        self.worker.start()

    def _worker(self, tasks: list[int]) -> None:
        try:
            for position, n in enumerate(tasks, start=1):
                while self.pause_event.is_set():
                    time.sleep(0.1)
                if self.cancel_event.is_set():
                    self.events.put(("cancelled", None))
                    return
                started = time.perf_counter()
                statistics = calculate_strongly_additive_statistics(n)
                v_matrix, b_matrix, d_matrix, _, _ = strongly_additive_matrices(n)
                b_value, b_vector = largest_generalized_eigenpair(v_matrix, b_matrix)
                d_value, d_vector = largest_generalized_eigenpair(v_matrix, d_matrix)
                validations = {
                    RATIO_B: validate_matrices(v_matrix, b_matrix, b_value, b_vector),
                    RATIO_D: validate_matrices(v_matrix, d_matrix, d_value, d_vector),
                }
                vectors = {RATIO_B: b_vector, RATIO_D: d_vector}
                elapsed = time.perf_counter() - started
                self.events.put(
                    (
                        "result",
                        (
                            n,
                            statistics,
                            vectors,
                            validations,
                            elapsed,
                            position,
                            len(tasks),
                        ),
                    )
                )
            self.events.put(("finished", None))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _process_events(self) -> None:
        changed = False
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "result":
                    (
                        n,
                        statistics,
                        vectors,
                        validations,
                        elapsed,
                        position,
                        total,
                    ) = payload
                    for metric, value in zip(self.METRICS, statistics):
                        if value is not None:
                            self.app.store.set_value(
                                STRONG_MODEL,
                                metric,
                                n,
                                value,
                            )
                            self.app.artifacts.set_record(
                                STRONG_MODEL,
                                metric,
                                n,
                                value,
                                vector=vectors.get(metric),
                                normalization=(
                                    "B_n(a)=1"
                                    if metric == RATIO_B
                                    else "D_n(a)=1"
                                    if metric == RATIO_D
                                    else None
                                ),
                                validation=validations.get(metric),
                                elapsed_seconds=elapsed,
                            )
                    self.app.unsaved = True
                    self.progress_var.set(100 * position / total)
                    self.app.set_status(
                        f"Strongly additive n={n}: {position} of {total}."
                    )
                    changed = True
                elif event == "finished":
                    self.run_button.configure(state="normal")
                    self.save_results()
                    self.refresh()
                    self._plot()
                    self.app.set_status("Strongly additive calculation completed.")
                elif event == "cancelled":
                    self.run_button.configure(state="normal")
                    self.save_results()
                    self.app.set_status(
                        "Calculation cancelled; completed results were saved."
                    )
                elif event == "error":
                    self.run_button.configure(state="normal")
                    messagebox.showerror("Calculation failed", str(payload))
        except queue.Empty:
            pass

        if changed:
            self.refresh()
        self.after(100, self._process_events)

    def refresh(self) -> None:
        """Show all saved strongly additive rows through the current maximum n."""
        for item in self.table.get_children():
            self.table.delete(item)

        try:
            n_cap = self._n_cap()
        except ValueError:
            return

        saved_n_values = sorted(
            {
                n
                for model, metric, q, n in self.app.store.data
                if model == STRONG_MODEL
                and metric in self.METRICS
                and q is None
                and MINIMUM_N <= n <= n_cap
            }
        )
        for n in saved_n_values:
            values = [
                self.app.store.get_value(STRONG_MODEL, metric, n)
                for metric in self.METRICS
            ]
            self.table.insert(
                "",
                "end",
                values=(
                    n,
                    *("" if value is None else f"{value:.12f}" for value in values),
                ),
            )

    def _plot(self) -> None:
        try:
            n_cap = self._n_cap()
        except ValueError as error:
            messagebox.showerror("Invalid graph input", str(error))
            return

        selections = [
            (self.show_b_var.get(), RATIO_B, LATEX_B),
            (self.show_d_var.get(), RATIO_D, LATEX_D),
            (self.show_q1_1_var.get(), Q1_ABS_EIGENVALUE_1, LATEX_Q1_1),
            (self.show_q1_2_var.get(), Q1_ABS_EIGENVALUE_2, LATEX_Q1_2),
            (self.show_q1_3_var.get(), Q1_ABS_EIGENVALUE_3, LATEX_Q1_3),
            (self.show_q2_var.get(), Q2_ABS_EIGENVALUE_1, LATEX_Q2_1),
        ]
        if not any(selected for selected, _, _ in selections):
            messagebox.showinfo(
                "Nothing selected", "Select at least one series to plot."
            )
            return

        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        plotted = False
        for selected, metric, label in selections:
            if not selected:
                continue
            series = self.app.store.series(STRONG_MODEL, metric, n_cap)
            if not series:
                continue
            self.axes.plot(
                [n for n, _ in series],
                [value for _, value in series],
                marker="o",
                markersize=3,
                label=label,
            )
            plotted = True

        if not plotted:
            messagebox.showinfo("No data", "No selected saved results are available.")
            return

        self.axes.set_title("Strongly additive functions on random permutations")
        self.axes.set_xlabel(r"$n$")
        self.axes.set_ylabel("Ratio or absolute eigenvalue")
        self.axes.set_xlim(MINIMUM_N, n_cap)
        self.axes.grid(True, alpha=0.3)
        self.axes.legend()
        self.figure.tight_layout()
        self.canvas.draw_idle()


class ResearchToolsTab(BaseTab):
    """Maximizers, asymptotics, theoretical vectors, matrices, and result management."""

    def __init__(self, master: ttk.Notebook, app: VarianceRatioApp) -> None:
        super().__init__(master, app)
        self.figure = plt.Figure(figsize=(7.4, 5.2), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.model_var = tk.StringVar(value=STRONG_MODEL)
        self.metric_var = tk.StringVar(value=RATIO_D)
        self.q_var = tk.StringVar(value="2")
        self.n_var = tk.StringVar(value="20")
        self.normalization_var = tk.StringVar(value="denominator")
        self.analysis_mode_var = tk.StringVar(value="sequence")
        self.limit_var = tk.StringVar(value="1.5")
        self.parity_var = tk.StringVar(value="all")
        self.matrix_var = tk.StringVar(value="Q1")
        self.delete_from_var = tk.StringVar(value="2")
        self.delete_to_var = tk.StringVar(value="100")
        self._build()

    def _build(self) -> None:
        controls = ttk.LabelFrame(self, text="Research tools")
        controls.pack(fill="x", padx=10, pady=10)
        labels = [
            ("Model", self.model_var, (NECKLACE_MODEL, STRONG_MODEL)),
            (
                "Metric",
                self.metric_var,
                (
                    RATIO_B,
                    RATIO_D,
                    Q1_ABS_EIGENVALUE_1,
                    Q1_ABS_EIGENVALUE_2,
                    Q1_ABS_EIGENVALUE_3,
                    Q2_ABS_EIGENVALUE_1,
                ),
            ),
            ("q", self.q_var, None),
            ("n", self.n_var, None),
        ]
        for column, (text, variable, choices) in enumerate(labels):
            ttk.Label(controls, text=text + ":").grid(
                row=0, column=2 * column, padx=(7, 3), pady=6
            )
            if choices:
                ttk.Combobox(
                    controls,
                    textvariable=variable,
                    values=choices,
                    state="readonly",
                    width=22,
                ).grid(row=0, column=2 * column + 1, padx=3)
            else:
                ttk.Entry(controls, textvariable=variable, width=9).grid(
                    row=0, column=2 * column + 1, padx=3
                )

        actions = ttk.Frame(controls)
        actions.grid(row=1, column=0, columnspan=8, sticky="ew", padx=7, pady=6)
        ttk.Button(
            actions, text="Show maximizing vector", command=self.show_maximizer
        ).pack(side="left", padx=3)
        ttk.Button(
            actions, text="Analyze convergence", command=self.analyze_convergence
        ).pack(side="left", padx=3)
        ttk.Button(
            actions, text="Theoretical vectors", command=self.show_theoretical
        ).pack(side="left", padx=3)
        ttk.Button(actions, text="Inspect matrix", command=self.inspect_matrix).pack(
            side="left", padx=3
        )
        ttk.Button(
            actions, text="Validation report", command=self.show_validation
        ).pack(side="left", padx=3)
        ttk.Button(actions, text="Metadata", command=self.show_metadata).pack(
            side="left", padx=3
        )

        options = ttk.Frame(controls)
        options.grid(row=2, column=0, columnspan=8, sticky="ew", padx=7, pady=5)
        ttk.Label(options, text="Analysis:").pack(side="left")
        ttk.Combobox(
            options,
            textvariable=self.analysis_mode_var,
            state="readonly",
            width=17,
            values=(
                "sequence",
                "error",
                "scaled n^(1/3)",
                "log-log error",
                "successive difference",
            ),
        ).pack(side="left", padx=4)
        ttk.Label(options, text="Limit:").pack(side="left")
        ttk.Entry(options, textvariable=self.limit_var, width=7).pack(
            side="left", padx=4
        )
        ttk.Label(options, text="Parity:").pack(side="left")
        ttk.Combobox(
            options,
            textvariable=self.parity_var,
            state="readonly",
            width=7,
            values=("all", "even", "odd"),
        ).pack(side="left", padx=4)
        ttk.Label(options, text="Matrix:").pack(side="left")
        ttk.Combobox(
            options,
            textvariable=self.matrix_var,
            state="readonly",
            width=8,
            values=("V", "B", "D", "Q1", "Q2", "Spectrum"),
        ).pack(side="left", padx=4)

        manager = ttk.LabelFrame(self, text="Results management")
        manager.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(manager, text="Delete/recalculate n from").pack(
            side="left", padx=(8, 3), pady=6
        )
        ttk.Entry(manager, textvariable=self.delete_from_var, width=7).pack(
            side="left", padx=3
        )
        ttk.Label(manager, text="to").pack(side="left", padx=3)
        ttk.Entry(manager, textvariable=self.delete_to_var, width=7).pack(
            side="left", padx=3
        )
        ttk.Button(
            manager, text="Delete selected results", command=self.delete_results
        ).pack(side="left", padx=8)
        ttk.Button(
            manager, text="Delete and recalculate", command=self.recalculate_results
        ).pack(side="left", padx=8)
        ttk.Button(
            manager, text="Clear numerical caches", command=self.clear_caches
        ).pack(side="left", padx=8)

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        table_frame = ttk.LabelFrame(body, text="Details")
        plot_frame = ttk.LabelFrame(body, text="Graph / heatmap")
        body.add(table_frame, weight=2)
        body.add(plot_frame, weight=3)
        self.table = ttk.Treeview(
            table_frame, columns=("name", "value"), show="headings"
        )
        self.table.heading("name", text="Item")
        self.table.heading("value", text="Value")
        self.table.column("name", width=170)
        self.table.column("value", width=190, anchor="e")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _selection(self) -> tuple[str, str, int, int | None]:
        model = self.model_var.get()
        metric = self.metric_var.get()
        n = int(self.n_var.get())
        q = int(self.q_var.get()) if model == NECKLACE_MODEL else None
        return model, metric, n, q

    def _replace_rows(self, rows: list[tuple[str, object]]) -> None:
        for item in self.table.get_children():
            self.table.delete(item)
        for name, value in rows:
            if isinstance(value, float):
                value = f"{value:.12g}"
            self.table.insert("", "end", values=(name, value))

    def show_maximizer(self) -> None:
        try:
            model, metric, n, q = self._selection()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return
        record = self.app.artifacts.get_record(model, metric, n, q)
        if not record or not record.get("vector"):
            messagebox.showinfo(
                "No vector",
                "No saved maximizing vector. Recalculate this result with version 2.0.",
            )
            return
        vector = np.asarray(record["vector"], dtype=float)
        self._replace_rows([(f"a_{i}", float(v)) for i, v in enumerate(vector, 1)])
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        self.axes.plot(np.arange(1, len(vector) + 1), vector, marker="o", markersize=3)
        self.axes.set_title(f"Maximizing vector: {model}, {metric}, n={n}")
        self.axes.set_xlabel(r"$j$")
        self.axes.set_ylabel(r"$a_j$")
        self.axes.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def analyze_convergence(self) -> None:
        try:
            model, metric, n_cap, q = self._selection()
            limit = float(self.limit_var.get())
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return
        series = self.app.store.series(model, metric, n_cap, q)
        parity = self.parity_var.get()
        if parity != "all":
            series = [x for x in series if x[0] % 2 == (0 if parity == "even" else 1)]
        if len(series) < 2:
            messagebox.showinfo("No data", "At least two saved values are required.")
            return
        x = np.asarray([n for n, _ in series], float)
        y = np.asarray([v for _, v in series], float)
        error = np.abs(limit - y)
        mode = self.analysis_mode_var.get()
        if mode == "error":
            z = error
            ylabel = "absolute error"
        elif mode == "scaled n^(1/3)":
            z = x ** (1 / 3) * error
            ylabel = r"$n^{1/3}|L-r_n|$"
        elif mode == "log-log error":
            keep = error > 0
            x = x[keep]
            z = error[keep]
            ylabel = "absolute error"
        elif mode == "successive difference":
            x = x[1:]
            z = np.diff(y)
            ylabel = r"$r_n-r_{n-1}$"
        else:
            z = y
            ylabel = "value"
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        if mode == "log-log error":
            self.axes.loglog(x, z, marker="o")
        else:
            self.axes.plot(x, z, marker="o", markersize=3)
        if mode == "sequence":
            self.axes.axhline(
                limit, color="red", linestyle="--", label=f"benchmark {limit:g}"
            )
            self.axes.legend()
        self.axes.set_xlabel(r"$n$")
        self.axes.set_ylabel(ylabel)
        self.axes.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        rows = [
            ("observations", len(x)),
            ("last value", float(y[-1])),
            ("benchmark", limit),
            ("last absolute error", float(error[-1])),
        ]
        if len(x) >= 3 and np.all(error[-min(10, len(error)) :] > 0):
            xx = np.log(
                np.asarray(
                    [a for a in [*range(len(error))][-min(10, len(error)) :] if True],
                    float,
                )
                + 1
            )
            ns = np.log(np.asarray([n for n, _ in series][-len(xx) :], float))
            ee = np.log(error[-len(xx) :])
            slope = float(np.polyfit(ns, ee, 1)[0])
            rows.append(("estimated error exponent", slope))
        self._replace_rows(rows)

    def show_theoretical(self) -> None:
        try:
            n = int(self.n_var.get())
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return
        values = evaluate_theoretical_vectors(n)
        rows = []
        for name, metrics in values.items():
            for metric, value in metrics.items():
                rows.append((f"{name}: {metric}", value))
        self._replace_rows(rows)
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        names = list(values)
        positions = np.arange(len(names))
        width = 0.25
        for offset, metric in enumerate(("V/B", "V/D", "V/S")):
            self.axes.bar(
                positions + (offset - 1) * width,
                [values[name][metric] for name in names],
                width,
                label=metric,
            )
        self.axes.set_xticks(positions, names)
        self.axes.legend()
        self.axes.grid(True, axis="y", alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def inspect_matrix(self) -> None:
        try:
            model, _, n, q = self._selection()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return
        choice = self.matrix_var.get()
        if model == STRONG_MODEL:
            v, b, d, q1, q2 = strongly_additive_matrices(n)
            matrices = {"V": v, "B": b, "D": d, "Q1": q1, "Q2": q2}
        else:
            pi = calculate_necklace_counts(int(q), n)
            v, b = necklace_matrices(n, int(q), pi)
            matrices = {"V": v, "B": b, "D": b, "Q1": v - b, "Q2": v - b}
        matrix = matrices.get(choice if choice != "Spectrum" else "V", v)
        eigenvalues = np.linalg.eigvalsh(matrix)
        self._replace_rows(
            [
                ("dimension", n),
                ("minimum", float(np.min(matrix))),
                ("maximum", float(np.max(matrix))),
                ("Frobenius norm", float(np.linalg.norm(matrix))),
                ("spectral norm", float(np.max(np.abs(eigenvalues)))),
                ("condition number", float(np.linalg.cond(matrix))),
            ]
        )
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        if choice == "Spectrum":
            self.axes.plot(np.arange(1, n + 1), eigenvalues, marker="o", markersize=3)
            self.axes.set_xlabel("index")
            self.axes.set_ylabel("eigenvalue")
        else:
            image = self.axes.imshow(matrix, cmap="coolwarm", aspect="auto")
            self.figure.colorbar(image, ax=self.axes, shrink=0.8)
            self.axes.set_title(choice)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def show_validation(self) -> None:
        try:
            model, metric, n, q = self._selection()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return
        record = self.app.artifacts.get_record(model, metric, n, q)
        validation = record.get("validation") if record else None
        if not isinstance(validation, dict):
            messagebox.showinfo(
                "No validation", "No validation record. Recalculate with version 2.0."
            )
            return
        self._replace_rows(list(validation.items()))

    def show_metadata(self) -> None:
        try:
            model, metric, n, q = self._selection()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return
        record = self.app.artifacts.get_record(model, metric, n, q)
        rows = list(self.app.artifacts.data.get("environment", {}).items())
        rows.extend(
            (k, v)
            for k, v in (record or {}).items()
            if k not in {"vector", "validation"}
        )
        self._replace_rows(rows)

    def _delete_selection(self, confirmation_text: str) -> bool:
        try:
            model, metric, _, q = self._selection()
            n_min = int(self.delete_from_var.get())
            n_max = int(self.delete_to_var.get())
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return False
        if n_min > n_max:
            messagebox.showerror(
                "Invalid range", "The first n must not exceed the last n."
            )
            return False
        if not messagebox.askyesno(
            "Confirm operation",
            confirmation_text.format(
                model=model,
                metric=metric,
                n_min=n_min,
                n_max=n_max,
            ),
        ):
            return False
        removed = self.app.store.delete_values(model, metric, q, n_min, n_max)
        self.app.artifacts.delete(model, metric, q, n_min, n_max)
        self.app.store.save()
        self.app.artifacts.save()
        self.app.refresh_all_tabs()
        self.app.set_status(f"Deleted {removed} result rows.")
        return True

    def delete_results(self) -> None:
        self._delete_selection("Delete {model}/{metric} for n={n_min}..{n_max}?")

    def recalculate_results(self) -> None:
        if not self._delete_selection(
            "Delete and recalculate {model}/{metric} for n={n_min}..{n_max}?"
        ):
            return
        model = self.model_var.get()
        if model == STRONG_MODEL:
            self.app.strong_tab.n_var.set(self.delete_to_var.get())
            self.app.strong_tab._start()
        else:
            self.app.necklace_tab.q_var.set(self.q_var.get())
            self.app.necklace_tab.n_var.set(self.delete_to_var.get())
            self.app.necklace_tab._start()

    def clear_caches(self) -> None:
        occurrence_probability.cache_clear()
        joint_occurrence_probability.cache_clear()
        strongly_additive_matrices.cache_clear()
        self.app.set_status("Numerical caches cleared.")


class VarianceRatioApp(tk.Tk):
    """Main tabbed application."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Variance Ratio Explorer")
        self.geometry("1240x820")
        self.minsize(980, 660)
        self._configure_style()
        self.store = ResultsStore(RESULTS_FILE)
        self.artifacts = ArtifactStore(ARTIFACTS_FILE)
        self.unsaved = False
        self.status_var = tk.StringVar(value="Ready")

        header = ttk.Frame(self, style="Header.TFrame", padding=(20, 14))
        header.pack(fill="x")
        ttk.Label(
            header,
            text="Variance Ratio Explorer",
            style="HeaderTitle.TLabel",
        ).pack(side="left")
        ttk.Label(
            header,
            text="Necklace and strongly additive permutation models",
            style="HeaderSubtitle.TLabel",
        ).pack(side="left", padx=(16, 0), pady=(5, 0))
        ttk.Label(
            header,
            text=f"v{APP_VERSION}",
            style="Version.TLabel",
        ).pack(side="right", pady=(2, 0))

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=12, pady=(12, 8))
        self.necklace_tab = NecklaceTab(notebook, self)
        self.strong_tab = StronglyAdditiveTab(notebook, self)
        self.research_tab = ResearchToolsTab(notebook, self)
        notebook.add(self.necklace_tab, text="Necklace model")
        notebook.add(self.strong_tab, text="Strongly additive permutations")
        notebook.add(self.research_tab, text="Analysis and tools")

        status_bar = ttk.Frame(self, style="Status.TFrame", padding=(12, 7))
        status_bar.pack(fill="x", padx=12, pady=(0, 10))
        ttk.Label(
            status_bar,
            text="●",
            style="StatusIndicator.TLabel",
        ).pack(side="left", padx=(0, 7))
        ttk.Label(status_bar, textvariable=self.status_var, anchor="w").pack(
            side="left", fill="x", expand=True
        )
        ttk.Label(
            status_bar,
            text=f"Results: {RESULTS_FILE.name}",
            style="Muted.TLabel",
        ).pack(side="right")

        self.bind_all("<Control-s>", lambda _event: self.save_results())
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_style(self) -> None:
        """Apply a restrained cross-platform visual theme."""
        self.configure(background="#f4f6f8")
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        default_font = ("Segoe UI", 10)
        self.option_add("*Font", default_font)
        style.configure(".", font=default_font)
        style.configure("TFrame", background="#f4f6f8")
        style.configure("TLabel", background="#f4f6f8", foreground="#263238")
        style.configure("Header.TFrame", background="#17365d")
        style.configure(
            "HeaderTitle.TLabel",
            background="#17365d",
            foreground="white",
            font=("Segoe UI Semibold", 18),
        )
        style.configure(
            "HeaderSubtitle.TLabel",
            background="#17365d",
            foreground="#d9e6f2",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Version.TLabel",
            background="#2b527d",
            foreground="white",
            padding=(8, 4),
        )
        style.configure("Status.TFrame", background="#e8edf2", relief="flat")
        style.configure(
            "StatusIndicator.TLabel", background="#e8edf2", foreground="#238636"
        )
        style.configure("Muted.TLabel", background="#e8edf2", foreground="#65727e")
        style.configure("TNotebook", background="#f4f6f8", borderwidth=0)
        style.configure(
            "TNotebook.Tab", padding=(14, 8), font=("Segoe UI Semibold", 10)
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#ffffff"), ("!selected", "#dfe5eb")],
            foreground=[("selected", "#17365d"), ("!selected", "#52616b")],
        )
        style.configure("TLabelframe", background="#ffffff", padding=6)
        style.configure(
            "TLabelframe.Label",
            background="#ffffff",
            foreground="#17365d",
            font=("Segoe UI Semibold", 10),
        )
        style.configure("TButton", padding=(9, 5))

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def save_results(self) -> bool:
        try:
            self.store.save()
            self.artifacts.save()
        except PermissionError as error:
            self.unsaved = True
            messagebox.showerror("Could not save results", str(error))
            self.set_status(str(error))
            return False
        self.unsaved = False
        self.set_status(f"All results saved to {RESULTS_FILE}.")
        return True

    def refresh_all_tabs(self) -> None:
        self.necklace_tab.refresh()
        self.strong_tab.refresh()

    def _on_close(self) -> None:
        if self.unsaved:
            answer = messagebox.askyesnocancel(
                "Unsaved results",
                "Some results are not saved. Save before closing?",
            )
            if answer is None:
                return
            if answer and not self.save_results():
                return
        self.destroy()


def main() -> None:
    app = VarianceRatioApp()
    app.mainloop()


if __name__ == "__main__":
    main()
