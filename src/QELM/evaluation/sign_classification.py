"""One-shot sign classification of an isotropic observable (issue #451).

**Task.** Pure input states ``psi`` of a 2-design on the ``N`` qubits (Haar or
uniform stabilizer states), a fixed traceless observable
``O = sum_{alpha != 0} o_alpha P_alpha`` with ``o_alpha ~ N(0, 1)``, and the
label ``y = sgn <psi|O|psi>``. Each input is sent **once** through the
monitored circuit (``K = 1``); the record ``m`` is read by the optimal linear
decoder ``f(m) = E[<O> | m] = Tr(O e_m) / (d + 1)``, ``e_m = E_m / Tr E_m``
(the one-hot least-squares readout, #442), and ``y_hat = sgn f(m)``.

**Exact accuracy.** With ``M = E_psi[sgn(<psi|O|psi>) |psi><psi|]`` (a fixed
operator, :func:`sign_kernel`),

    Acc = 1/2 + 1/2 sum_m sgn f(m) Tr(M E_m)
        = 1/2 + 1/2 E_{m ~ Tr E_m / d}[ sgn f(m) q(m) ],   q(m) = d Tr(M e_m),

an average over the Born records of ``I / d`` with an O(1) relative variance
per record (direct Monte Carlo of ``y_hat == y`` has an O(1) absolute
variance for a signal ``Acc - 1/2 < 1/d``). The Bayes classifier
``sgn q(m)`` gives ``1/2 + E|q| / 2``.

**Predictions.** ``R^2(K=1) = E f(m)^2 / Var <O>``, ``Var <O> =
Tr O^2 / (d (d + 1))``, and

- *Sheppard*: ``1/2 + arcsin(sqrt(R^2)) / pi``, exact if ``(<O>, f)`` are
  jointly Gaussian;
- *Gaussian target only*: if ``<O>`` and ``<psi|A|psi>`` are jointly Gaussian
  (large ``d``), ``E[sgn(<O>) <A>] = sqrt(2/pi) Cov / sigma``, so
  ``Acc = 1/2 + E|f(m)| / (sqrt(2 pi) sigma)``. It equals Sheppard (at small
  ``R^2``) only when ``f(m)`` itself is Gaussian over the records; in
  general ``E|f| <= sqrt(E f^2)``.
- *Averaged over O*: ``Tr(O e_m)`` is Gaussian with variance
  ``W(m) = d Tr e_m^2 - 1`` (#442), so

      Acc - 1/2 = E_m[sqrt(W(m))] / (pi (d + 1) sqrt(d - 1)),
      Sheppard:   sqrt(E_m[W(m)]) / (pi (d + 1) sqrt(d - 1))   (small R^2),

  the same up to ``E sqrt(W) <= sqrt(E W)``: Sheppard on the mean ``R^2``
  overestimates the accuracy whenever the purity of the record fluctuates. In
  Clifford, ``W = 2^{N - Delta} - 1`` with ``Delta`` the entropy of the
  references (#438), so the normalised advantage is

      a(T) = pi (d + 1) (Acc - 1/2) = E_circuits sqrt((2^{N - Delta} - 1) / (d - 1))
           ~ E[2^{-Delta / 2}]

  (:func:`clifford_advantage`), at most 1 (``Delta = 0``): ``Acc - 1/2 <=
  1 / (pi (2^N + 1))`` in every phase.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.blackbox_k1 import Circuit
from QELM.evaluation.haar_mipt import apply_pair


def isotropic_observable(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``O = sum_{alpha != 0} o_alpha P_alpha``, ``o_alpha ~ N(0, 1)``.

    The normalised Paulis ``P / sqrt(d)`` are an orthonormal basis of the
    Hermitian matrices, and an i.i.d. standard Gaussian vector keeps its law
    under any orthogonal change of basis: ``O = sqrt(d) (H - Tr H / d)``, ``H``
    with i.i.d. ``N(0, 1)`` coefficients in the basis ``E_ii``,
    ``(E_ij + E_ji) / sqrt 2``, ``i (E_ij - E_ji) / sqrt 2`` (GUE). No Pauli
    string is enumerated.

    Returns:
        ``(2^n, 2^n)`` complex Hermitian traceless matrix,
        ``E Tr O^2 = d (d^2 - 1)``.
    """
    d = 2**n
    a = rng.standard_normal((d, d))
    b = rng.standard_normal((d, d))
    off = np.triu(a, 1) + 1j * np.triu(b, 1)
    h = (off + off.conj().T) / np.sqrt(2) + np.diag(np.diag(a))
    h = h - np.trace(h).real / d * np.eye(d)
    return np.asarray(np.sqrt(d) * h, dtype=complex)


def pauli_coefficients(obs: np.ndarray) -> np.ndarray:
    """Coefficients ``o_alpha = Tr(P_alpha O) / d`` on all ``4^n`` Pauli strings.

    For tests and small ``n`` only. Strings are ordered by the base-4 digits
    ``(I, X, Y, Z)`` of qubit 0 first.
    """
    d = obs.shape[0]
    n = int(round(np.log2(d)))
    paulis = [
        np.eye(2, dtype=complex),
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.diag([1.0, -1.0]).astype(complex),
    ]
    out = np.zeros(4**n)
    for idx in range(4**n):
        digits = [(idx // 4 ** (n - 1 - q)) % 4 for q in range(n)]
        p = np.array([[1.0 + 0j]])
        for g in digits:
            p = np.kron(p, paulis[g])
        out[idx] = float(np.trace(p @ obs).real) / d
    return out


TIE_TOL = 1e-9


def zero_ties(fhat: np.ndarray, sigma2: float) -> np.ndarray:
    """Set to 0 the predictions that are zero up to rounding.

    A record that carries no information (``W(m) = 0``, e.g. no measurement
    yet) has ``f(m) = Tr(O) / ((d + 1) d) = 0``, but in floating point the sum
    leaves a residue of order ``1e-16``, of a sign fixed by ``O`` and not by
    the record. Its sign would then always pick the same class and turn the
    class imbalance of the fixed ``O`` into a spurious accuracy shift. Such a
    record is a tie (``y_hat`` is a fair coin, accuracy 1/2). A record with
    information has ``|f| >= ~ 1 / (d + 1)`` in units of ``sigma``, far above
    ``TIE_TOL * sigma``.
    """
    f = np.array(fhat, dtype=float, copy=True)
    f[np.abs(f) < TIE_TOL * np.sqrt(sigma2)] = 0.0
    return f


def target_variance(obs: np.ndarray) -> float:
    """``Var <psi|O|psi> = Tr O^2 / (d (d + 1))`` for 2-design inputs, ``Tr O = 0``."""
    d = obs.shape[0]
    return float(np.trace(obs @ obs).real) / (d * (d + 1))


def sign_kernel(
    obs: np.ndarray, n_samples: int, rng: np.random.Generator, chunk: int = 4096
) -> np.ndarray:
    """``M = E[sgn(<psi|O|psi>) |psi><psi|]`` for Haar inputs (Monte Carlo).

    Haar invariance makes ``M`` diagonal in the eigenbasis of ``O``. With
    ``psi = z / |z|``, ``z`` complex Gaussian, ``|z_i|^2 = e_i`` i.i.d.
    exponential, so ``M_ii = E[sgn(sum_j lambda_j e_j) e_i / sum_j e_j]``:
    only ``d`` positive numbers per sample.

    Returns:
        ``(d, d)`` Hermitian matrix.
    """
    lam, vec = np.linalg.eigh(obs)
    d = lam.size
    acc = np.zeros(d)
    done = 0
    while done < n_samples:
        s = min(chunk, n_samples - done)
        e = rng.exponential(size=(s, d))
        sgn = np.sign(e @ lam)
        acc += (sgn[:, None] * e / e.sum(axis=1, keepdims=True)).sum(axis=0)
        done += s
    m = acc / n_samples
    return np.asarray((vec * m) @ vec.conj().T)


@dataclass(frozen=True)
class RecordTerms:
    """Per-record quantities along Born records of ``I / d``.

    Arrays of shape ``(n_records, n_checkpoints)``.

    Attributes:
        checkpoints: Numbers of half-layers.
        fhat: ``f(m) = Tr(O e_m) / (d + 1)``, the LMMSE prediction.
        q: ``d Tr(M e_m)`` (zero if no kernel was given).
        weight: ``W(m) = d Tr e_m^2 - 1``.
    """

    checkpoints: np.ndarray
    fhat: np.ndarray
    q: np.ndarray
    weight: np.ndarray


def record_terms(
    circuit: Circuit,
    checkpoints: Sequence[int],
    obs: np.ndarray,
    kernel: np.ndarray | None,
    n_records: int,
    rng: np.random.Generator,
) -> RecordTerms:
    """``f``, ``q`` and ``W`` of the circuit along ``n_records`` Born records.

    Same Kraus evolution as :func:`QELM.evaluation.blackbox_k1.exact_reference`:
    ``k[s] = K |s> / sqrt(d)``, so ``E_m = conj(k) @ k.T`` up to normalisation.
    """
    n = circuit.n
    d = 2**n
    cps = sorted(set(int(c) for c in checkpoints))
    if not cps or cps[0] < 1 or cps[-1] > circuit.depth:
        raise ValueError(f"checkpoints must be in [1, {circuit.depth}], got {cps}.")
    fhat = np.zeros((n_records, len(cps)))
    q = np.zeros((n_records, len(cps)))
    w = np.zeros((n_records, len(cps)))
    obs_t = obs.T
    ker_t = None if kernel is None else kernel.T
    for r in range(n_records):
        k = np.eye(d, dtype=complex) / np.sqrt(d)
        ci = 0
        for t in range(cps[-1]):
            for a, b, u in circuit.gates[t]:
                k = apply_pair(k, n, a, b, u)
            for site in circuit.measured[t]:
                v = k.reshape(d, 2**site, 2, -1)
                total = float(np.sum(np.abs(k) ** 2))
                p0 = float(np.sum(np.abs(v[:, :, 0, :]) ** 2)) / total
                o = 0 if rng.random() < p0 else 1
                v[:, :, 1 - o, :] = 0.0
                k /= np.sqrt(np.sum(np.abs(k) ** 2))
            while ci < len(cps) and cps[ci] == t + 1:
                e = k.conj() @ k.T
                e = e / np.trace(e).real
                fhat[r, ci] = float(np.sum(obs_t * e).real) / (d + 1)
                if ker_t is not None:
                    q[r, ci] = d * float(np.sum(ker_t * e).real)
                w[r, ci] = d * float(np.vdot(e, e).real) - 1.0
                ci += 1
    fhat = zero_ties(fhat, target_variance(obs))
    return RecordTerms(checkpoints=np.array(cps), fhat=fhat, q=q, weight=w)


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    se = float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0
    return float(x.mean()), se


def accuracies(
    fhat: np.ndarray, q: np.ndarray, weight: np.ndarray, sigma2: float, d: int
) -> dict[str, tuple[float, float]]:
    """Exact accuracies and their predictions from per-record terms.

    Args:
        fhat, q, weight: 1-d arrays over records (and circuits).
        sigma2: ``Var <psi|O|psi>`` (:func:`target_variance`).
        d: ``2^N``.

    Returns:
        ``{name: (value, standard error)}`` with

        - ``lmmse``: exact accuracy of ``sgn f(m)`` (needs the kernel);
        - ``bayes``: exact accuracy of the Bayes classifier ``sgn q(m)``;
        - ``gaussian``: ``1/2 + E|f| / (sqrt(2 pi) sigma)``;
        - ``sheppard``: ``1/2 + arcsin(sqrt(R^2)) / pi``, ``R^2 = E f^2 / sigma^2``;
        - ``purity``: ``1/2 + E sqrt(W) / (pi (d + 1) sqrt(d - 1))`` (O-averaged);
        - ``sheppard_iso``: Sheppard on ``R^2_iso = E W / ((d + 1)^2 (d - 1))``;
        - ``r2`` and ``r2_iso`` themselves.

        Errors of the Sheppard values are propagated to first order.
    """
    sigma = np.sqrt(sigma2)
    out: dict[str, tuple[float, float]] = {}
    m, s = _mean_se(np.sign(fhat) * q)
    out["lmmse"] = (0.5 + m / 2, s / 2)
    m, s = _mean_se(np.abs(q))
    out["bayes"] = (0.5 + m / 2, s / 2)
    m, s = _mean_se(np.abs(fhat))
    c = 1.0 / (np.sqrt(2 * np.pi) * sigma)
    out["gaussian"] = (0.5 + c * m, c * s)
    for name, x, norm in (
        ("", fhat**2, sigma2),
        ("_iso", weight, (d + 1) ** 2 * (d - 1)),
    ):
        m, s = _mean_se(x)
        r2 = max(m / norm, 0.0)
        out["r2" + name] = (r2, s / norm)
        root = np.sqrt(r2)
        val = 0.5 + np.arcsin(min(root, 1.0)) / np.pi
        # d/dR2 [arcsin(sqrt R2) / pi] = 1 / (2 pi sqrt(R2 (1 - R2)))
        der = 1.0 / (2 * np.pi * np.sqrt(max(r2 * (1 - r2), 1e-300)))
        out["sheppard" + name] = (val, der * s / norm)
    m, s = _mean_se(np.sqrt(np.maximum(weight, 0.0)))
    c = 1.0 / (np.pi * (d + 1) * np.sqrt(d - 1))
    out["purity"] = (0.5 + c * m, c * s)
    return out


def direct_accuracy(
    circuit: Circuit,
    psi: np.ndarray,
    obs: np.ndarray,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """The experiment itself: one shot per input, ``y_hat = sgn f(m)``.

    Each input state ``psi[s]`` is run once through the circuit; its record is
    drawn with the Born rule of ``psi[s]`` and the Kraus operator along that
    record is carried with it to evaluate ``f(m)``.

    Args:
        circuit: The circuit.
        psi: ``(S, d)`` input states.
        obs: The observable ``O``.
        checkpoints: Depths at which ``f(m)`` is evaluated.
        rng: Random generator of the outcomes.

    Returns:
        ``(y, fhat)``: labels ``sgn <psi|O|psi>``, shape ``(S,)``, and the
        predictions ``f(m)``, shape ``(S, n_checkpoints)``, ties set to 0
        (:func:`zero_ties`); score a tie as 1/2 (:func:`direct_hits`).
    """
    n = circuit.n
    d = 2**n
    size = psi.shape[0]
    cps = sorted(set(int(c) for c in checkpoints))
    if not cps or cps[0] < 1 or cps[-1] > circuit.depth:
        raise ValueError(f"checkpoints must be in [1, {circuit.depth}], got {cps}.")
    y = np.sign(np.einsum("si,ij,sj->s", psi.conj(), obs, psi).real)
    k = np.broadcast_to(np.eye(d, dtype=complex), (size, d, d)).copy()
    fhat = np.zeros((size, len(cps)))
    rows = np.arange(size)
    ci = 0
    for t in range(cps[-1]):
        for a, b, u in circuit.gates[t]:
            k = apply_pair(k, n, a, b, u)
        for site in circuit.measured[t]:
            state = np.einsum("sd,sdj->sj", psi, k)
            sv = state.reshape(size, 2**site, 2, -1)
            norm = np.sum(np.abs(state) ** 2, axis=1)
            p0 = np.sum(np.abs(sv[:, :, 0, :]) ** 2, axis=(1, 2)) / norm
            o = (rng.random(size) >= p0).astype(np.int64)
            v = k.reshape(size, d, 2**site, 2, -1)
            v[rows, :, :, 1 - o, :] = 0.0
            k /= np.sqrt(np.sum(np.abs(k) ** 2, axis=(1, 2)))[:, None, None]
        while ci < len(cps) and cps[ci] == t + 1:
            # Tr(O E) = sum_j k[:, j]^H O^T k[:, j]; Tr E = |k|^2.
            tr_oe = np.sum(k.conj() * np.matmul(obs.T, k), axis=(1, 2)).real
            fhat[:, ci] = tr_oe / np.sum(np.abs(k) ** 2, axis=(1, 2)) / (d + 1)
            ci += 1
    return y, zero_ties(fhat, target_variance(obs))


def direct_hits(y: np.ndarray, fhat: np.ndarray) -> np.ndarray:
    """Per-shot score of ``y_hat = sgn f``: 1 if right, 0 if wrong, 1/2 on a tie."""
    yy = np.asarray(y)
    if fhat.ndim > yy.ndim:
        yy = yy[..., None]
    s = np.sign(fhat)
    return np.where(s == 0, 0.5, (s == yy).astype(float))


def clifford_advantage(delta: np.ndarray, n: int) -> np.ndarray:
    """Normalised one-shot advantage per circuit, Clifford, averaged over ``O``.

    ``pi (d + 1) (Acc - 1/2) = sqrt((2^{N - Delta} - 1) / (2^N - 1))``, computed
    as ``2^{-Delta/2} sqrt((1 - 2^{Delta - N}) / (1 - 2^{-N}))`` so that large
    ``N`` does not overflow.
    """
    dl = np.asarray(delta, dtype=float)
    return np.asarray(
        2.0 ** (-dl / 2) * np.sqrt(np.maximum(1 - 2.0 ** (dl - n), 0.0) / (1 - 2.0**-n))
    )


def accuracy_gain(
    delta: np.ndarray, n: int, i1: int, i2: int
) -> tuple[np.ndarray, np.ndarray]:
    """Depth gain of the normalised advantage, ``a(T_2) - a(T_1)``.

    Args:
        delta: ``(n_circuits, n_p, n_depths)`` samples of ``Delta``.
        n: Number of qubits.
        i1, i2: Indices of ``T_1`` and ``T_2`` in the depths.

    Returns:
        ``(mean, sem)`` over circuits, shape ``(n_p,)``. The raw accuracy gain
        is this divided by ``pi (2^N + 1)``.
    """
    a = clifford_advantage(delta, n)
    g = a[..., i2] - a[..., i1]
    return g.mean(axis=0), g.std(axis=0, ddof=1) / np.sqrt(g.shape[0])
