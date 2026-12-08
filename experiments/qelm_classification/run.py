"""Accuracy of a QELM classifier against the measurement rate ``p`` (issue #TBD).

One job = one task, one size ``N``, one ``p`` and one circuit: draw the circuit
(fixed gates and measured sites, ``T = 4N`` half-layers, no final readout), draw
fresh training and test inputs, sample ``K_max`` shots per input, then fit the
ridge readout for every ``K`` and feature order. Each job appends one JSON line
to ``<out>/<task>_N<N>.jsonl``; finished jobs are skipped on restart.

Tasks:

- ``mnist-angle``: MNIST 3 vs 5, PCA to ``N`` components, one angle per qubit;
- ``mnist-amplitude``: MNIST 3 vs 5 resized to ``2^(N/2)`` x ``2^(N/2)``
  pixels, amplitude encoded;
- ``basis``: random basis states ``|b>`` read out once, several labels fitted on
  the same records (negative control): ``local`` = ``b_i`` (weight 1, every
  ``i``), ``pair`` = ``b_i xor b_(i+N/2)`` (weight 2, far apart, ``N/2`` pairs),
  ``half`` = parity of the ``N/2`` sites ``i .. i+N/2-1`` (every ``i``),
  ``parity`` = parity of all of ``b`` (weight ``N``). The accuracy of a kind is
  averaged over its labels, which removes most of the circuit lottery of one
  site.
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from QELM.evaluation.born_spectrum import draw_circuit  # noqa: E402
from QELM.evaluation.qelm_classification import (  # noqa: E402
    amplitude_states,
    angle_states,
    basis_states,
    resize_images,
    ridge_classify_many,
    sample_records,
    shot_features,
)

TASKS = ("mnist-angle", "mnist-amplitude", "basis")
_MNIST: dict[str, np.ndarray] = {}


def _mnist(root: str) -> dict[str, np.ndarray]:
    if not _MNIST:
        from QELM.datasets.images import load_digit_classes

        data = load_digit_classes("mnist", (3, 5), root=root)
        _MNIST.update(
            x_train=data.x_train,
            y_train=data.y_train,
            x_test=data.x_test,
            y_test=data.y_test,
        )
    return _MNIST


def make_inputs(
    task: str, n: int, n_train: int, n_test: int, rng: np.random.Generator, root: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(states_train, y_train, states_test, y_test)`` for one job."""
    if task.startswith("mnist"):
        d = _mnist(root)
        tr = rng.choice(len(d["y_train"]), n_train, replace=False)
        te = rng.choice(len(d["y_test"]), n_test, replace=False)
        x_tr, y_tr = d["x_train"][tr], d["y_train"][tr]
        x_te, y_te = d["x_test"][te], d["y_test"][te]
        if task == "mnist-angle":
            from QELM.datasets.preprocess import AngleEncoder

            # PCA fitted on the whole MNIST 3/5 training set, the same for every job.
            enc = AngleEncoder(n).fit(d["x_train"])
            return (
                angle_states(enc.transform(x_tr)),
                y_tr,
                angle_states(enc.transform(x_te)),
                y_te,
            )
        side = 2 ** (n // 2)
        return (
            amplitude_states(resize_images(x_tr, side)),
            y_tr,
            amplitude_states(resize_images(x_te, side)),
            y_te,
        )
    if task != "basis":
        raise ValueError(f"unknown task {task!r}")
    b = rng.integers(0, 2, (n_train + n_test, n))
    y = basis_labels(b)
    s = basis_states(b)
    return s[:n_train], y[:n_train], s[n_train:], y[n_train:]


def basis_labels(b: np.ndarray) -> np.ndarray:
    """Labels of :func:`label_kinds` order, shape ``(M, L)``, for bit strings ``b``."""
    n = b.shape[1]
    h = n // 2
    cols = [b[:, i] for i in range(n)]
    cols += [b[:, i] ^ b[:, i + h] for i in range(h)]
    cols += [b[:, [(i + j) % n for j in range(h)]].sum(axis=1) % 2 for i in range(n)]
    cols.append(b.sum(axis=1) % 2)
    return np.stack(cols, axis=1)


def label_kinds(task: str, n: int) -> list[str]:
    """Kind of each label column of a task."""
    if task != "basis":
        return ["class"]
    return ["local"] * n + ["pair"] * (n // 2) + ["half"] * n + ["parity"]


def run_job(args: dict) -> dict:
    """Run one job and return its JSON record."""
    task, n, p, c = args["task"], args["n"], args["p"], args["circuit"]
    seed = zlib.crc32(f"{task}|{n}|{p:.4f}|{c}|{args['seed']}".encode())
    rng = np.random.default_rng(seed)
    circuit = draw_circuit(n, p, args["depth_factor"] * n, rng)
    s_tr, y_tr, s_te, y_te = make_inputs(
        task, n, args["train"], args["test"], rng, args["mnist_root"]
    )
    k_max = max(args["shots"])
    bits_tr = sample_records(circuit, s_tr, k_max, rng)
    bits_te = sample_records(circuit, s_te, k_max, rng)
    n_bits = int(circuit.mask.sum())
    kinds = label_kinds(task, n)
    y_tr2 = y_tr.reshape(len(y_tr), -1)
    y_te2 = y_te.reshape(len(y_te), -1)
    results = []
    for order in args["orders"]:
        for k in args["shots"]:
            if n_bits == 0:
                fits = [None] * len(kinds)
            else:
                fits = ridge_classify_many(
                    shot_features(bits_tr, order, k),
                    y_tr2,
                    shot_features(bits_te, order, k),
                    y_te2,
                )
            for kind in dict.fromkeys(kinds):
                sel = [f for f, kd in zip(fits, kinds, strict=True) if kd == kind]
                if sel[0] is None:
                    acc = {
                        "accuracy": 0.5,
                        "accuracy_sd": 0.0,
                        "train_accuracy": 0.5,
                        "alpha": float("nan"),
                        "score": 0.0,
                        "r2": 0.0,
                        "labels": len(sel),
                    }
                else:
                    a = np.array([f.accuracy for f in sel])
                    acc = {
                        "accuracy": float(a.mean()),
                        "accuracy_sd": float(a.std()),
                        "train_accuracy": float(
                            np.mean([f.train_accuracy for f in sel])
                        ),
                        "alpha": float(np.median([f.alpha for f in sel])),
                        "score": float(np.mean([f.score for f in sel])),
                        "r2": float(np.mean([f.r2 for f in sel])),
                        "labels": len(sel),
                    }
                results.append({"order": order, "shots": k, "kind": kind, **acc})
    return {
        "task": task,
        "n": n,
        "p": p,
        "circuit": c,
        "n_bits": n_bits,
        "train": args["train"],
        "test": args["test"],
        "depth": args["depth_factor"] * n,
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--p", type=float, nargs="+", required=True)
    ap.add_argument("--circuits", type=int, default=8)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--depth-factor", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mnist-root", default="data/mnist")
    ap.add_argument("--out", default="outputs/qelm_classification")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    done: set[tuple[int, str, int]] = set()
    for n in a.n:
        path = out / f"{a.task}_N{n}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                done.add((r["n"], f"{r['p']:.4f}", r["circuit"]))
        for c in range(a.circuits):
            for p in a.p:
                if (n, f"{p:.4f}", c) in done:
                    continue
                jobs.append(
                    {
                        "task": a.task,
                        "n": n,
                        "p": p,
                        "circuit": c,
                        "shots": a.shots,
                        "orders": a.orders,
                        "train": a.train,
                        "test": a.test,
                        "depth_factor": a.depth_factor,
                        "seed": a.seed,
                        "mnist_root": a.mnist_root,
                    }
                )
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        futures = [pool.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures)):
            r = fut.result()
            with open(out / f"{r['task']}_N{r['n']}.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            best = max(x["accuracy"] for x in r["results"])
            print(
                f"[{i + 1}/{len(jobs)}] N={r['n']} p={r['p']:.3f} c={r['circuit']} "
                f"best acc={best:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
