"""Regenerate the scientific figures directly from saved forecasts."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .criticality import METRIC_NAMES

PAPER = "#FAFBF8"
INK = "#122B38"
MUTED = "#4D6270"
TEAL = "#007B72"
ORANGE = "#CE622A"
PLUM = "#8154A2"
GRID = "#D7E0E1"
SERIES = {
    "reference": ("Reference", INK),
    "lrt": ("Liquid Transformer", TEAL),
    "no_feedback": ("No feedback", ORANGE),
    "teacher": ("Teacher-forced", PLUM),
}
SCALE = LinearSegmentedColormap.from_list(
    "field", ["#183455", "#236E94", "#83BFCC", "#F5F2DE", "#FCC367", "#D76531", "#7F233E"]
)


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.facecolor": PAPER, "figure.facecolor": PAPER,
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
        "grid.color": GRID, "grid.linewidth": 0.75, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "path.simplify": False, "savefig.facecolor": PAPER, "savefig.dpi": 165,
    })


def finish(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def header(fig, title, subtitle, left=.055):
    fig.text(left, .962, title, va="top", weight="bold", fontsize=21)
    fig.text(left, .902, subtitle, va="top", fontsize=11, color=MUTED)


def view3d(ax, coords, color, limits, lw=.62, alpha=.65, axes=True):
    ax.set_proj_type("ortho")
    ax.view_init(elev=23, azim=-52)
    ax.set_box_aspect((1, 1, 1), zoom=1.05)
    ax.plot(*coords[:, :3].T, color=color, lw=lw, alpha=alpha)
    for j, axis in enumerate([ax.xaxis, ax.yaxis, ax.zaxis]):
        axis.set_pane_color((0.91, .94, .94, .28))
        axis.set_major_locator(MaxNLocator(nbins=3))
        axis.set_tick_params(labelsize=8, pad=-2)
        if not axes:
            axis.set_ticklabels([])
        else:
            axis.labelpad = -3
            axis.set_label_text(["x₀", "x₁", "x₂"][j], weight="bold", fontsize=10)
    ax.set(xlim=limits, ylim=limits, zlim=limits)


def read_arrays(root, seed, names=tuple(SERIES)):
    run = Path(root) / "runs" / str(seed)
    with np.load(Path(root) / "reference.npz") as reference:
        vals = {"reference": reference["truth"]}
    for name in names:
        if name != "reference":
            vals[name] = np.load(run / name / "forecast.npy", mmap_mode="r")
    return vals


def overview(root, plots, seed=101, path=0):
    style()
    root = Path(root)
    data = read_arrays(root, seed, ["lrt"])
    ref, pred = (x[path] for x in data.values())
    evaluation = json.loads((root / "runs" / str(seed) / "lrt" / "evaluation.json").read_text())
    row = evaluation["per_path"][path]
    vpt = row["vpt_steps"]
    horizon = len(ref)
    show = min(320, horizon)
    fig = plt.figure(figsize=(14.4, 8.3))
    header(fig, "Lorenz96    /    Closed-loop inference",
           f"64 sites   ·   {horizon:,} predicted steps   ·   Training seed {seed}   ·   Held-out start {path+1}   ·   "
           "The model receives only the initial 16 states")
    limits = (np.floor(min(ref[:, :3].min(), pred[:, :3].min())) - .5,
              np.ceil(max(ref[:, :3].max(), pred[:, :3].max())) + .5)
    vmin = np.floor(min(ref[:show].min(), pred[:show].min()))
    vmax = np.ceil(max(ref[:show].max(), pred[:show].max()))
    for i, (name, series) in enumerate([("reference", ref), ("lrt", pred)]):
        title, color = SERIES[name]
        y = .195 + .329 * (1 - i)
        fig.text(.055, y + .27, title, color=color, weight="bold", fontsize=13)
        ax = fig.add_axes([.055, y, .354, .246])
        im = ax.imshow(series[:show].T, origin="lower", aspect="auto", cmap=SCALE,
                       vmin=vmin, vmax=vmax, interpolation="nearest", extent=(.5, show+.5, -.5, 63.5))
        ax.set_ylabel("Site")
        ax.set_yticks([0, 16, 32, 48, 63])
        ax.set_xticks([1, 80, 160, 240, 320] if show == 320 else np.linspace(1, show, 4, dtype=int))
        if not i:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Forecast step")
        if vpt < show:
            ax.axvline(vpt + .5, color="#FFFFFF", lw=3, alpha=.85)
            ax.axvline(vpt + .5, color=INK, lw=1.3, ls=(0, (4, 3)))
    bar = fig.colorbar(im, cax=fig.add_axes([.055, .092, .155, .013]), orientation="horizontal")
    bar.ax.tick_params(labelsize=9)
    bar.outline.set_visible(False)
    fig.text(.221, .093, "State value", color=MUTED, fontsize=10)
    fig.text(.055, .026, f"Dashed line marks the end of {vpt} valid steps (normalized RMSE ≤ 0.5).",
             color=MUTED, fontsize=10)
    for i, (name, series) in enumerate([("reference", ref), ("lrt", pred)]):
        title, color = SERIES[name]
        ax = fig.add_axes([.434 + .266*i, .51, .27, .345], projection="3d")
        view3d(ax, series, color, limits, lw=.58, alpha=.71)
        fig.text(.569 + .266*i, .452, f"{title}  ·  {horizon:,} steps",
                 ha="center", color=color, fontsize=11, weight="bold")
    ax = fig.add_axes([.486, .15, .466, .22])
    ax.set_title("Fluctuation energy", pad=10)
    base = ref.mean(axis=0)
    win = min(250, horizon)
    for name, arr in [("reference", ref), ("lrt", pred)]:
        e = np.square(arr-base).mean(axis=1)
        ax.plot(np.arange(win, horizon+1), np.convolve(e, np.ones(win)/win, "valid"),
                color=SERIES[name][1], lw=1.6, label=SERIES[name][0])
    ax.set_xlim(0, horizon)
    ax.grid(axis="y")
    ax.set_xlabel("Forecast step")
    ax.set_ylabel(f"{win}-step mean")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.015, .99), fontsize=9)
    fig.text(.486, .026, f"Energy relative to reference    {row['ke_ratio_all']:.3f}× overall    ·    "
             f"{row['ke_ratio_late']:.3f}× in the final third", color=MUTED, fontsize=10)
    finish(fig, Path(plots) / "lorenz96_inference.png")


def montage(root, plots, seed=101, path=0):
    style()
    arrays = read_arrays(root, seed)
    final = arrays["reference"].shape[1]
    horizons = np.linspace(0, final, 7, dtype=int)[1:]
    lo = min(a[path, :, :3].min() for a in arrays.values())
    hi = max(a[path, :, :3].max() for a in arrays.values())
    limits = (np.floor(lo), np.ceil(hi))
    fig = plt.figure(figsize=(17.6, 11.3))
    fig.text(.038, .961, "Lorenz96 attractor projections", va="top", fontsize=22, weight="bold")
    fig.text(.038, .911,
             f"Cumulative paths in (x₀, x₁, x₂)   ·   Common axes from {limits[0]:.0f} to {limits[1]:.0f}   ·   "
             f"Training seed {seed}   ·   Held-out start {path+1}", color=MUTED, fontsize=12)
    captions = {
        "reference": "RK4 simulation",
        "lrt": "Recirculation, GeneRec\nand criticality",
        "no_feedback": "Criticality and\nrollout training",
        "teacher": "Increment MSE\ntraining only",
    }
    for row, (key, paths) in enumerate(arrays.items()):
        label, color = SERIES[key]
        y = .664 - row * .205
        fig.text(.033, y + .119, label, color=color, fontsize=12, weight="bold")
        fig.text(.033, y + .098, captions[key], va="top", color=MUTED, fontsize=10, linespacing=1.42)
        for col, step in enumerate(horizons):
            x = .166 + col * .136
            if row == 0:
                fig.text(x + .065, .855, f"{step:,} steps", ha="center", fontsize=11, weight="bold")
            ax = fig.add_axes([x, y, .13, .191], projection="3d")
            view3d(ax, paths[path, :step], color, limits, lw=.48, alpha=.74, axes=False)
    fig.text(.033, .024, "The same observed history starts every forecast. After trajectories separate, "
             "compare the occupied region and the distribution of states.", color=MUTED, fontsize=10)
    finish(fig, Path(plots) / f"lorenz96_{final}_attractor_comparison.png")


def criticality_plots(root, plots, seed=101):
    style()
    folder = Path(root) / "runs" / str(seed) / "lrt"
    with np.load(folder / "training.npz") as train, np.load(folder / "diagnostics.npz") as diag:
        burn = train["burn_in_metrics"]
        task = train["train_metrics"]
        infer = diag["metrics"]
        target = diag["targets"]
        legacy = diag["legacy"]
        steps = diag["steps"]
    # The phase spans are equal for legibility. Within each phase, spacing
    # is proportional to actual optimizer steps or actual forecast steps.
    with np.load(folder / "training.npz") as train:
        burn_x = train["burn_in_steps"]
        task_x = train["train_steps"]
    phases = [(burn, burn_x, "Burn-in", "#2C6CAB"),
              (task, task_x, "Multistep training", ORANGE),
              (infer, steps, "Autonomous forecast", TEAL)]
    fig, grid = plt.subplots(10, 5, figsize=(23, 28.2))
    fig.subplots_adjust(top=.923, bottom=.045, left=.045, right=.982, hspace=.72, wspace=.285)
    fig.text(.03, .979, "Fifty network diagnostics across training and inference",
             weight="bold", fontsize=24, va="top")
    fig.text(.03, .956,
             f"Training seed {seed}   ·   {len(infer)} snapshots at site 0 of held-out start 1   ·   "
             "Equal plot width per phase   ·   Each panel has its own vertical scale",
             color=MUTED, fontsize=13)
    lines = [Line2D([], [], lw=2.3, color=c, label=name) for _, _, name, c in phases]
    lines.append(Line2D([], [], lw=1.3, ls="--", color=MUTED, label="Optimization target"))
    fig.legend(handles=lines, loc="upper left", bbox_to_anchor=(.026, .953), ncol=4, fontsize=12)
    for j, (name, ax) in enumerate(zip(METRIC_NAMES, grid.flat)):
        for i, (values, x, _, color) in enumerate(phases):
            ax.plot(i + x / x[-1], values[:, j], color=color, lw=1.12)
            if i:
                ax.axvline(i, color=GRID, lw=.85)
        ax.axhline(target[j], color=MUTED, lw=.9, ls=(0, (4, 3)))
        ax.set_title(name, size=10.5, pad=9)
        ax.grid(axis="y", lw=.55)
        ax.set_xlim(0, 3)
        ax.set_xticks([.5, 1.5, 2.5], ["Burn-in", "Training", "Forecast"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8.5)
    fig.text(.03, .016, "These local measurements are research proxies. The spectrum of a hidden-layer "
             "Jacobian does not give the physical attractor dimension. GeneRec surprise uses a post-run reference step.",
             color=MUTED, fontsize=12)
    finish(fig, Path(plots) / "criticality_50_metrics_phases.png")

    fig, grid = plt.subplots(3, 2, figsize=(14.6, 9.25))
    fig.subplots_adjust(left=.072, right=.955, top=.803, bottom=.133, hspace=.61, wspace=.19)
    header(fig, "Three diagnostics during autonomous inference",
           f"Training seed {seed}   ·   Site 0 of held-out start 1   ·   {len(steps)} snapshots   ·   "
           "Original functional forms evaluated on the same source block")
    fig.text(.072, .847, "Redesigned measurement", weight="bold", color=TEAL, fontsize=13)
    fig.text(.555, .847, "Original functional form", weight="bold", color=INK, fontsize=13)
    for j, (idx, title) in enumerate([(4, "Fisher–Shannon"), (9, "Koopman–Fisher"), (10, "Manifold Ricci")]):
        for col, (values, color) in enumerate(((infer[:, idx], TEAL), (legacy[:, j], INK))):
            ax = grid[j, col]
            ax.plot(steps, values, color=color, lw=1.25)
            ax.set_xlim(0, steps[-1])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_title(title, size=11)
            ax.text(1., 1.05, f"Mean {values.mean():.3f}    SD {values.std():.3f}",
                    transform=ax.transAxes, color=MUTED, ha="right", va="bottom", fontsize=10)
            ax.grid(axis="y")
            ax.tick_params(labelsize=9.5)
            if j == 2:
                ax.set_xlabel("Forecast step")
    fig.text(.055, .025, "Panels use separate scales. The inverse measure compares layers. The new velocity "
             "compares successive states. The Ricci formula is effectively unchanged.", fontsize=10.5, color=MUTED)
    finish(fig, Path(plots) / "divergence_root_cause_comparison.png")


def invariants(root, plots, seed=101):
    """Separate pointwise skill from spatial and temporal climate."""
    style()
    series = read_arrays(root, seed)
    truth = series["reference"]
    paths, horizon, sites = truth.shape
    fig, grid = plt.subplots(2, 2, figsize=(14.7, 9.4))
    fig.subplots_adjust(left=.079, right=.953, bottom=.119, top=.763, wspace=.212, hspace=.46)
    header(fig, "Short-term prediction and long-run dynamics",
           f"Training seed {seed}   ·   {paths} held-out starts   ·   {horizon:,} steps per trajectory   ·   Identical observed prefixes")
    error, energy, spatial, density = grid.flat
    colors = [INK, TEAL, ORANGE, PLUM]
    handles = []
    styles = ["-", "-", (0, (5, 3)), (0, (2, 2))]
    bins = np.linspace(min(x.min() for x in series.values()), max(x.max() for x in series.values()), 100)
    width = min(300, horizon)
    n = min(300, horizon)
    for i, (name, arr) in enumerate(series.items()):
        color = colors[i]
        props = dict(color=color, ls=styles[i], lw=[2.7, 2.1, 1.6, 1.6][i], alpha=.94)
        handles.append(Line2D([], [], label=SERIES[name][0], **props))
        if name != "reference":
            rmse = np.mean((arr[:, :n] - truth[:, :n])**2, -1)**.5 / truth.std(axis=(1, 2))[:, None]
            error.plot(np.arange(1, n+1), np.median(rmse, axis=0), **props)
        fl = arr - truth.mean(axis=1, keepdims=True)
        ke = np.square(fl).mean(axis=(0, 2))
        energy.plot(np.arange(width, horizon+1), np.convolve(ke, np.ones(width)/width, "valid"), **props)
        power = np.abs(np.fft.rfft(arr - arr.mean(axis=(1, 2), keepdims=True), axis=-1))**2
        p = power.mean(axis=1)
        p = p / p.sum(axis=-1, keepdims=True)
        spatial.plot(np.arange(sites//2 + 1), p.mean(axis=0), **props)
        heights, _ = np.histogram(arr[:, horizon//2:].ravel(), bins=bins, density=True)
        density.plot((bins[1:]+bins[:-1])/2, heights, **props)
    error.axhline(.5, color=MUTED, ls="--", lw=1.)
    error.text(.985, .52, "Validity threshold", ha="right", va="bottom",
               color=MUTED, fontsize=9, transform=error.get_yaxis_transform())
    error.set_title("A    Prediction error across starts", pad=12)
    error.set(xlim=(0, n), xlabel="Forecast step", ylabel="Median normalized RMSE")
    energy.set_title("B    Fluctuation energy over time", pad=12)
    energy.set(xlim=(0, horizon), xlabel="Forecast step", ylabel=f"{width}-step mean across starts")
    energy.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    spatial.set_title("C    Spatial spectrum across all sites", pad=12)
    spatial.set(xlim=(0, sites//2), ylim=(0, None), xlabel="Wavenumber", ylabel="Fraction of power")
    density.set_title("D    State distribution in the second half", pad=12)
    density.set(xlabel="State value", ylabel="Probability density", ylim=(0, None))
    for ax in grid.flat:
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(labelsize=10)
    fig.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(.046, .876),
               handlelength=3.2, columnspacing=2.6)
    fig.text(.055, .026, "Long-run agreement concerns distributions. The forecast and the reference "
             "can occupy similar regions after they stop matching point by point.", color=MUTED, fontsize=10.5)
    finish(fig, Path(plots) / "attractor_spectral_invariant_match.png")


def render_all(root, plots, seed=101):
    overview(root, plots, seed)
    montage(root, plots, seed)
    criticality_plots(root, plots, seed)
    invariants(root, plots, seed)
    differences(root, plots, seed)


def differences(root, plots, seed=101, path=0):
    """Compare synchronized values and errors. A cumulative cloud discards timing."""
    style()
    arrays = read_arrays(root, seed)
    ref = arrays.pop("reference")[path]
    horizon, sites = ref.shape
    zoom = min(horizon, 240)
    marker = min(1000, max(1, horizon // 2))
    start = max(1, marker - 80)
    stop = min(horizon, marker + 80)
    xs = np.arange(start, stop+1)
    ref_trace = ref[start-1:stop, 0]
    diffs = [np.abs(v[path, :zoom]-ref[:zoom]) for v in arrays.values()]
    upper = max(np.ceil(max(x.max() for x in diffs)), 1)
    palette = LinearSegmentedColormap.from_list(
        "absolute_error", ["#EFF3F0", "#90C8C3", "#257C8B", "#28366F", "#29103C"]
    )
    traces = np.stack([ref_trace]+[v[path, start-1:stop, 0] for v in arrays.values()])
    lo, hi = np.floor(traces.min()) - 1., np.ceil(traces.max()) + 1.
    fig = plt.figure(figsize=(14.5, 9.2))
    header(fig, "Where the forecasts separate",
           f"Training seed {seed}   ·   Held-out start {path+1}   ·   Same observed history and reference for all three models")
    fig.text(.179, .806, f"Absolute error by site    /    First {zoom} steps", weight="bold", fontsize=13)
    fig.text(.605, .806, f"Site 0    /    Steps {start:,}–{stop:,}", weight="bold", fontsize=13)
    ref_line = Line2D([], [], color=INK, lw=1.6, ls=(0, (4, 2)), label="Reference")
    fig.legend(handles=[ref_line], bbox_to_anchor=(.957, .837), loc="upper right", fontsize=10)
    for i, ((key, values), delta) in enumerate(zip(arrays.items(), diffs)):
        label, color = SERIES[key]
        pred = values[path]
        err = np.sqrt(np.mean((pred-ref)**2, axis=1)) / (ref.std() + 1e-6)
        bad = np.flatnonzero(err > .5)
        vpt = int(bad[0]) if len(bad) else horizon
        y = .573 - .213*i
        label = {"lrt": "Liquid\nTransformer", "teacher": "Teacher-forced",
                 "no_feedback": "No feedback"}[key]
        fig.text(.031, y + .112, label, fontsize=12.5, color=color, weight="bold", va="center")
        fig.text(.031, y + .047, f"{vpt} valid steps", fontsize=10.5, color=MUTED)
        ax = fig.add_axes([.179, y, .36, .183])
        field = ax.imshow(delta.T, cmap=palette, vmin=0, vmax=upper, origin="lower",
                          interpolation="nearest", aspect="auto", extent=(.5,zoom+.5,-.5,sites-.5))
        ax.set_yticks([0, sites//2, sites-1])
        ax.set_ylabel("Site")
        tick_x = [1, 40, 80, 120, 160, 200, 240] if zoom == 240 else np.linspace(1,zoom,4,dtype=int)
        ax.set_xticks(tick_x)
        if vpt < zoom:
            ax.axvline(vpt+.5, lw=3, color=PAPER)
            ax.axvline(vpt+.5, lw=1.7, color=ORANGE, ls=(0, (4, 2)))
        ax.tick_params(labelbottom=i==2, labelsize=9.5)
        if i == 2:
            ax.set_xlabel("Forecast step")
        ax = fig.add_axes([.605, y, .342, .183])
        ax.plot(xs, ref_trace, color=INK, lw=1.55, ls=(0, (4, 2)))
        ax.plot(xs, pred[start-1:stop, 0], color=color, lw=2.1)
        ax.axvline(marker, color=MUTED, lw=1, ls=":")
        ax.scatter([marker]*2, [ref[marker-1, 0], pred[marker-1, 0]],
                   s=43, color=[INK, color], edgecolor=PAPER, zorder=5)
        ax.grid(axis="y")
        ax.set(ylim=(lo,hi), xlim=(start,stop), ylabel="State")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xticks(np.linspace(start,stop,5,dtype=int))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.tick_params(labelbottom=i==2, labelsize=9.5)
        ax.text(1, 1.012, f"At step {marker:,}    {pred[marker-1,0]:+.2f}    /    Reference {ref[marker-1,0]:+.2f}",
                va="bottom", ha="right", transform=ax.transAxes, color=color, weight="bold", fontsize=9.5)
        if i == 2:
            ax.set_xlabel("Forecast step")
    cbar = fig.colorbar(field, cax=fig.add_axes([.179,.049,.174,.012]), orientation="horizontal")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=9)
    fig.text(.362, .049, "Absolute state error", fontsize=10, color=MUTED)
    fig.text(.60, .044, "The orange line marks the end of the valid forecast.\n"
             "The threshold uses all sites and a normalized RMSE of 0.5.",
             va="center", fontsize=10, color=MUTED, linespacing=1.45)
    finish(fig, Path(plots) / "lorenz96_model_differences.png")
