"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


SPECIES_NAMES = {0: "setosa", 1: "versicolor", 2: "virginica"}
CLASS_COLORS = {0: "#2F6FB5", 1: "#D9792A", 2: "#238B6B"}
DEFAULT_PALETTE = tuple(CLASS_COLORS[i] for i in range(3))


def _label_key(label):
    return int(label)


def _label_color(label):
    key = _label_key(label)
    return CLASS_COLORS.get(key, DEFAULT_PALETTE[key % len(DEFAULT_PALETTE)])


def _label_name(label):
    key = _label_key(label)
    return SPECIES_NAMES.get(key, str(label))


def _set_2d_style(ax, xx, yy, title):
    ax.set_xlim(float(np.min(xx)), float(np.max(xx)))
    ax.set_ylim(float(np.min(yy)), float(np.max(yy)))
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title(title)


def _set_3d_style(ax, X, title):
    pad = 0.15
    ax.set_xlim(X[:, 0].min() - pad, X[:, 0].max() + pad)
    ax.set_ylim(X[:, 1].min() - pad, X[:, 1].max() + pad)
    ax.set_zlim(X[:, 2].min() - pad, X[:, 2].max() + pad)
    ax.set_xlabel("x₂ · sepal width (cm)")
    ax.set_ylabel("x₃ · petal length (cm)")
    ax.set_zlabel("x₄ · petal width (cm)")
    ax.set_title(title)
    ax.view_init(elev=22, azim=-58)


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx,
                 yy, region, X, y):

    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    region = np.asarray(region)
    if region.shape != xx.shape:
        region = region.reshape(xx.shape)

    classes = np.unique(region)
    if classes.size == 1:
        ax.pcolormesh(
            xx,
            yy,
            np.full_like(xx, 0.5, dtype=float),
            cmap="Greys",
            shading="auto",
            alpha=0.18,
        )
    else:
        boundaries = np.concatenate(
            (
                [classes[0] - 0.5],
                (classes[:-1] + classes[1:]) / 2.0,
                [classes[-1] + 0.5],
            )
        )
        colors = [_label_color(value) for value in classes]
        ax.contourf(
            xx,
            yy,
            region,
            levels=boundaries,
            colors=colors,
            alpha=0.32,
            antialiased=True,
        )

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    for label in np.unique(y):
        mask = y == label
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            s=26,
            c=_label_color(label),
            edgecolors="white",
            linewidths=0.5,
            label=_label_name(label),
            zorder=3,
        )
    ax.legend(title="Observed", loc="upper left", fontsize=8, frameon=True)
    _set_2d_style(ax, xx, yy, "Predicted species regions")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):

    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim == 2:
        probabilities = probabilities[..., None]

    axes = np.ravel(np.asarray(axes, dtype=object))
    names = list(class_names)
    levels = np.linspace(0.0, 1.0, 21)
    panel_count = min(len(axes), probabilities.shape[-1], len(names))

    for index in range(panel_count):
        ax = axes[index]
        image = ax.contourf(
            xx,
            yy,
            probabilities[..., index],
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            extend="neither",
            antialiased=True,
        )
        colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_ticks([0.0, 0.5, 1.0])
        colorbar.set_label("Predicted probability")
        _set_2d_style(ax, xx, yy, f"P({names[index]})")

    for ax in axes[panel_count:]:
        ax.set_visible(False)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    w = np.asarray(model.coef_, dtype=float).ravel()
    b = float(np.asarray(model.intercept_, dtype=float).ravel()[0])

    if abs(w[2]) < 1e-12:
        raise ValueError("The x4 coefficient is zero, so the boundary is not a solved plane.")

    x2_grid = np.linspace(X[:, 0].min() - 0.15, X[:, 0].max() + 0.15, 30)
    x3_grid = np.linspace(X[:, 1].min() - 0.15, X[:, 1].max() + 0.15, 30)
    X2, X3 = np.meshgrid(x2_grid, x3_grid)
    X4 = -(w[0] * X2 + w[1] * X3 + b) / w[2]
    x4_low = X[:, 2].min() - 0.15
    x4_high = X[:, 2].max() + 0.15
    X4 = np.where((X4 >= x4_low) & (X4 <= x4_high), X4, np.nan)

    ax.plot_surface(X2, X3, X4, color="#777777", alpha=0.35, linewidth=0, antialiased=True)

    for label in np.unique(y):
        mask = y == label
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            s=26,
            c=_label_color(label),
            edgecolors="black",
            linewidths=0.35,
            depthshade=False,
            label=_label_name(label),
        )
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    _set_3d_style(ax, X, "P(virginica) = 0.5 boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    x2_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3_values = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x4_values = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    mesh = np.meshgrid(x2_values, x3_values, x4_values, indexing="ij")
    probes = np.column_stack([axis.ravel() for axis in mesh])

    probabilities = model.predict_proba(probes)
    classes = np.asarray(model.classes_)
    virginica_positions = np.flatnonzero(classes == 2)
    virginica_column = int(virginica_positions[0]) if virginica_positions.size else probabilities.shape[1] - 1
    q = probabilities[:, virginica_column]

    probes_artist = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=q,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=16,
        marker="s",
        alpha=0.62,
        depthshade=False,
    )
    colorbar = ax.figure.colorbar(probes_artist, ax=ax, shrink=0.62, pad=0.08)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label("P(virginica) at probe")

    for label in np.unique(y):
        mask = y == label
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            s=30,
            c=_label_color(label),
            edgecolors="black",
            linewidths=0.4,
            depthshade=False,
            label=f"{_label_name(label)} (observed)",
        )
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    _set_3d_style(ax, X, "P(virginica) on a 3D probe grid")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):

    if len(state) == 3:
        W, b, scaler = state
        score_grid = scaler.transform(grid)
        score_X = scaler.transform(X)
    else:
        W, b = state
        score_grid = np.asarray(grid, dtype=float)
        score_X = np.asarray(X, dtype=float)

    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    if score_grid.shape[1] != W.shape[0]:
        raise ValueError("The probe grid does not match the saved weight shape.")

    if np.prod(np.asarray(shape)) != score_grid.shape[0]:
        raise ValueError("The reshape target does not match the number of probes.")

    scores = score_grid @ W + b
    predicted = np.arange(W.shape[1])[scores.argmax(axis=1)]
    x_values = np.unique(np.asarray(grid)[:, 0])
    y_values = np.unique(np.asarray(grid)[:, 1])
    region = predicted.reshape(y_values.size, x_values.size)

    classes = np.arange(W.shape[1])
    if classes.size == 1:
        ax.pcolormesh(
            x_values,
            y_values,
            np.zeros_like(region),
            cmap="Greys",
            shading="auto",
            alpha=0.18,
        )
    else:
        boundaries = np.concatenate(([classes[0] - 0.5], (classes[:-1] + classes[1:]) / 2.0, [classes[-1] + 0.5]))
        ax.contourf(
            x_values,
            y_values,
            region,
            levels=boundaries,
            colors=[_label_color(value) for value in classes],
            alpha=0.72,
            antialiased=True,
        )

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    for label in np.unique(y):
        mask = y == label
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            s=18,
            c=_label_color(label),
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )
    ax.set_xlim(x_values.min(), x_values.max())
    ax.set_ylim(y_values.min(), y_values.max())
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Saved classifier state")


def plot_learning_replay(output_path=None, epochs=(0, 15, 300)):

    project_root = Path(__file__).resolve().parent
    output = Path(output_path) if output_path is not None else project_root / "outputs" / "learning_replay.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    iris = load_iris()
    X = iris.data[:, 2:4]
    y = iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])

    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 120), np.linspace(-0.1, 2.8, 90))
    grid = np.c_[xx.ravel(), yy.ravel()]

    saved = np.load(project_root / "data" / "learning_states.npz")
    weights = saved["weights"]
    biases = saved["biases"]

    history = []
    with open(project_root / "data" / "learning_history.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            history.append(
                (
                    int(float(row["epoch"])),
                    float(row["train_accuracy"]),
                    float(row["val_accuracy"]),
                )
            )
    accuracy = np.asarray(history, dtype=float)
    accuracy_by_epoch = {int(row[0]): row[1:] for row in accuracy}

    fig = plt.figure(figsize=(13, 7.5), layout="constrained")
    grid_spec = fig.add_gridspec(2, len(epochs), height_ratios=[2.1, 1.0])

    for index, epoch in enumerate(epochs):
        ax = fig.add_subplot(grid_spec[0, index])
        draw_frame(ax, (weights[epoch], biases[epoch], scaler), grid, xx.shape, X, y)
        ax.set_title(f"Epoch {epoch}")

    ax_curve = fig.add_subplot(grid_spec[1, :])
    ax_curve.plot(accuracy[:, 0], accuracy[:, 1], color="#2F6FB5", label="Training")
    ax_curve.plot(accuracy[:, 0], accuracy[:, 2], color="#D9792A", linestyle="--", label="Validation")
    for epoch in epochs:
        ax_curve.axvline(epoch, color="#888888", linestyle=":", linewidth=1)
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Accuracy")
    ax_curve.set_ylim(0, 1)
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(loc="lower right")
    ax_curve.set_title("Accuracy across saved states")

    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output