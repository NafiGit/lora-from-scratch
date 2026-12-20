"""LoRA from scratch in numpy, on a synthetic regression problem.

A frozen 64x64 weight W0 must adapt to a target that differs from it by a
rank-4 update. We compare full fine-tuning of the delta against LoRA, where
the delta is B @ A with A (r x 64) and B (64 x r). Gradients are derived by hand.

Run:  python3 demo.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

SEED = 0
D_IN = 64
D_OUT = 64
N_SAMPLES = 512
TRUE_RANK = 4
SINGULAR_VALUES = np.linspace(4.0, 1.0, TRUE_RANK)  # strength of each true direction
NOISE_STD = 0.05
RANKS = [1, 2, 4, 8]
STEPS = 800
BASE_LR = 0.06
A_INIT_STD = 0.01


def make_data(rng):
    """Build the synthetic problem: frozen W0, low-rank shift, inputs, targets."""
    W0 = rng.standard_normal((D_OUT, D_IN)) / np.sqrt(D_IN)
    # Orthonormal factors, so SINGULAR_VALUES are exactly those of the delta.
    U, _ = np.linalg.qr(rng.standard_normal((D_OUT, TRUE_RANK)))
    V, _ = np.linalg.qr(rng.standard_normal((D_IN, TRUE_RANK)))
    delta = (U * SINGULAR_VALUES) @ V.T
    W_target = W0 + delta
    X = rng.standard_normal((N_SAMPLES, D_IN))
    Y = X @ W_target.T + NOISE_STD * rng.standard_normal((N_SAMPLES, D_OUT))
    return W0, X, Y


def learning_rate(step):
    """Cosine decay from BASE_LR down to 10 percent of BASE_LR."""
    cosine = 0.5 * (1.0 + np.cos(np.pi * step / STEPS))
    return BASE_LR * (0.1 + 0.9 * cosine)


def mse_and_grad(W, X, Y):
    """Return the MSE over all entries and the gradient used for updates.

    With E = X W^T - Y, the training objective is ||E||^2 / (2 N), whose
    gradient with respect to W is E^T X / N. It is the reported MSE times
    D_OUT / 2, so both have the same minimiser.
    """
    E = X @ W.T - Y
    return np.mean(E**2), E.T @ X / len(X)


def train_full(W0, X, Y):
    """Full fine-tuning: train every entry of a 64x64 delta."""
    delta = np.zeros_like(W0)
    history = []
    for step in range(STEPS):
        loss, G = mse_and_grad(W0 + delta, X, Y)
        history.append(loss)
        delta -= learning_rate(step) * G
    history.append(mse_and_grad(W0 + delta, X, Y)[0])
    return np.array(history)


def train_lora(W0, X, Y, rank, rng):
    """LoRA: W = W0 + B A with W0 frozen.

    Chain rule, with G the gradient with respect to W:
        dL/dA = B^T G      (r x 64)
        dL/dB = G A^T      (64 x r)
    B starts at zero, so the model initially equals the pretrained one.
    """
    A = A_INIT_STD * rng.standard_normal((rank, D_IN))
    B = np.zeros((D_OUT, rank))
    history = []
    for step in range(STEPS):
        loss, G = mse_and_grad(W0 + B @ A, X, Y)
        history.append(loss)
        grad_A = B.T @ G
        grad_B = G @ A.T
        lr = learning_rate(step)
        A -= lr * grad_A
        B -= lr * grad_B
    history.append(mse_and_grad(W0 + B @ A, X, Y)[0])
    return np.array(history)


def lora_params(d_out, d_in, rank):
    return rank * d_in + d_out * rank


def print_table(rows, full_count):
    header = f"{'method':<20}{'trainable params':>18}{'% of full':>12}{'final MSE':>14}"
    print(header)
    print("-" * len(header))
    for name, count, history in rows:
        percent = 100.0 * count / full_count
        print(f"{name:<20}{count:>18d}{percent:>11.2f}%{history[-1]:>14.6f}")


def plot(rows, path):
    background = "#111111"
    text = "#e8e6df"
    # (color, line style, width) per method; styles keep overlapping curves visible.
    styles = {
        "full fine-tuning": ("#f4f1e8", "-", 3.2),
        "LoRA rank 1": ("#c8901f", "-", 2.0),
        "LoRA rank 2": ("#ffd66b", "-", 2.0),
        "LoRA rank 4": ("#1fa89a", "--", 2.4),
        "LoRA rank 8": ("#7ff0e0", ":", 2.4),
    }
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    for name, _, history in rows:
        color, line, width = styles[name]
        ax.plot(history, label=name, color=color, linestyle=line, linewidth=width)
    ax.set_yscale("log")
    ax.set_xlabel("gradient descent step", color=text)
    ax.set_ylabel("MSE (log scale)", color=text)
    ax.set_title("LoRA vs full fine-tuning on synthetic regression (true update rank 4)",
                 color=text)
    ax.tick_params(colors=text, which="both")
    for spine in ax.spines.values():
        spine.set_color("#555555")
    ax.grid(True, which="major", color="#333333", linewidth=0.8)
    ax.legend(facecolor=background, edgecolor="#555555", labelcolor=text)
    fig.tight_layout()
    fig.savefig(path, facecolor=background, dpi=150)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    W0, X, Y = make_data(rng)
    full_count = D_OUT * D_IN

    rows = [("full fine-tuning", full_count, train_full(W0, X, Y))]
    for rank in RANKS:
        history = train_lora(W0, X, Y, rank, rng)
        rows.append((f"LoRA rank {rank}", lora_params(D_OUT, D_IN, rank), history))

    print("SYNTHETIC DATA: randomly generated regression, not a real model or dataset.")
    print(f"d_in={D_IN}, d_out={D_OUT}, samples={N_SAMPLES}, true update rank={TRUE_RANK}, "
          f"noise std={NOISE_STD}, seed={SEED}")
    print(f"MSE before adaptation: {rows[0][2][0]:.6f}   steps: {STEPS}")
    print()
    print_table(rows, full_count)

    big = 4096
    big_full = big * big
    big_lora = lora_params(big, big, 8)
    print()
    print(f"Parameter count example, one {big}x{big} layer at rank 8:")
    print(f"  full={big_full}, lora={big_lora}, {100.0 * big_lora / big_full:.3f} percent")

    plot(rows, "results.png")
    print()
    print("Saved results.png")


if __name__ == "__main__":
    main()
