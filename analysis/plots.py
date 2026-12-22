"""Render study figures from cohort summaries and pooled calibration bins."""
from math import isclose, isfinite

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

_INK, _MUTED, _GRID = "#142e45", "#425d73", "#dce5ec"
_COLORS = ("#495f91", "#cc611e", "#00796c")
_STYLE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": _INK,
          "axes.labelcolor": _MUTED, "xtick.color": _MUTED, "ytick.color": _MUTED,
          "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
          "axes.spines.left": False, "axes.spines.bottom": False}


def _save(fig, destination):
    fig.savefig(destination, format="pdf", facecolor="white", metadata={
        "CreationDate": None, "ModDate": None, "Creator": None, "Producer": None
    })


def _header(fig, heading, subtitle):
    fig.text(.05, .942, heading, weight="bold", fontsize=19)
    fig.text(.05, .903, subtitle, color=_MUTED, fontsize=11)


def reliability(rows, destination):
    """Show pooled calibration and counts using the public display bins only."""
    models = {"F": "Standard fusion", "M": "Masking-trained fusion", "I": "Image only"}
    policies = {"raw": "Unscaled", "T_native": "Native temperature", "T_mix": "Mixture temperature"}
    bins = {(m, p): [] for m in models for p in policies}
    for r in rows:
        bins[r["model"], r["policy"]].append(r)
    for series in bins.values():
        series.sort(key=lambda r: float(r["lower"]))
        if len(series) != 12 or sum(int(r["instances"]) for r in series) != 47130:
            raise ValueError("Expected 12 display bins and 47,130 predictions per series.")
        for j, row in enumerate(series, start=4):
            if not isclose(float(row["upper"]), j / 15) or not isclose(
                float(row["lower"]), 0.0 if j == 4 else (j - 1) / 15
            ):
                raise ValueError("Unexpected display bin edges.")
            if int(row["instances"]) < 1 or not all(
                0 <= float(row[key]) <= 1 for key in ("mean_confidence", "empirical_accuracy")
            ):
                raise ValueError("Invalid count or probability.")
    with rc_context(_STYLE):
        fig = Figure(figsize=(13, 10))
        _header(fig, "Reliability under 50% random field removal",
                "ISIC 2019   /   3,142 complete-metadata images   /   3 training seeds × 5 masks   /   47,130 prediction instances per series")
        markers = ("o", "s", "^")
        handles = [Line2D([], [], color=c, marker=s, label=p, markersize=5)
                   for c, s, p in zip(_COLORS, markers, policies.values())]
        handles.append(Line2D([], [], color=_MUTED, ls="--", label="Perfect calibration"))
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .86),
                   ncol=4, frameon=False, columnspacing=3)
        for i, (model, label) in enumerate(models.items()):
            left = .082 + .31*i
            ax = fig.add_axes((left, .532, .26, .255))
            gap = fig.add_axes((left, .377, .26, .13))
            ax.set_title(f"{label} ({model})", fontsize=12, weight="bold", pad=10)
            for panel in (ax, gap):
                panel.set_xlim(.15, 1.01)
                panel.set_xticks((.2, .4, .6, .8, 1))
                panel.tick_params(length=0, pad=5, labelsize=9)
                panel.grid(color=_GRID, lw=.7)
                panel.set_axisbelow(True)
            ax.tick_params(labelbottom=False)
            ax.set_ylim(.15, 1.01)
            ax.set_yticks((.2, .4, .6, .8, 1))
            ax.plot([.15, 1], [.15, 1], "--", color=_MUTED, lw=1)
            gap.axhline(0, color=_MUTED, lw=1, ls="--")
            gap.set_ylim(-13, 5)
            gap.set_yticks((-10, -5, 0, 5))
            gap.set_xlabel("Mean confidence", labelpad=4)
            if i == 0:
                ax.set_ylabel("Observed accuracy")
                gap.set_ylabel("Gap (pp)")
            for policy, color, marker in zip(policies, _COLORS, markers):
                series = bins[model, policy]
                x = [float(b["mean_confidence"]) for b in series]
                y = [float(b["empirical_accuracy"]) for b in series]
                for panel, values in ((ax, y), (gap, [100*(b-a) for a,b in zip(x,y)])):
                    panel.plot(x, values, color=color, marker=marker, markersize=4.5,
                               lw=1.4, markeredgewidth=.5, markeredgecolor="white")
        fig.text(.05, .292, "Pooled prediction counts", weight="bold", fontsize=12)
        fig.text(.95, .292, "Confidence bin upper edge (%)", color=_MUTED, ha="right")
        table = fig.add_axes((.05, .098, .90, .18))
        table.set(xlim=(-2.8, 12), ylim=(9.5, -.6))
        table.set_axis_off()
        for j, b in enumerate(bins["F", "raw"]):
            table.text(j+.5, 0, f'{100*float(b["upper"]):.1f}', fontsize=9,
                       ha="center", va="center", weight="bold")
        for i, ((model, policy), series) in enumerate(bins.items()):
            y = i+1
            if (i//3) % 2 == 0:
                table.add_patch(Rectangle((-2.8, y-.5), 14.8, 1, color="#eef4f7", lw=0))
            table.text(-2.68, y, f"{model}   {policies[policy]}", color=_COLORS[i%3],
                       fontsize=8.6, va="center", weight="bold")
            for j, b in enumerate(series):
                table.text(j+.5, y, f'{int(b["instances"]):,}', ha="center", va="center", fontsize=9)
        fig.text(.05, .061, "Gap = observed accuracy minus confidence, in percentage points (pp). The two scaled curves coincide for the image-only model.", color=_MUTED)
        fig.text(.05, .036, "Bins 1–4 are merged for this display. Reported calibration errors use the original 15 bins. Counts refer to pooled prediction instances.", color=_MUTED)
        _save(fig, destination)


def matched(rows, destination):
    """Show point estimates, paired group intervals and three fitted-seed contrasts."""
    rows = list(rows)
    records = {(r["analysis"], r["contrast"], float(r["field_removal_probability"]), r["endpoint"]): r for r in rows}
    order = [("original_primary", "M - F", .5, "Primary")]
    order += [("post_hoc_secondary", contrast, p, "Post hoc baseline")
              for p in (.25, .5) for contrast in ("I - F", "I - M")]
    order += [("post_hoc_pilot_sensitivity", "M - F", .5, "Post hoc pilot exclusion")]
    if len(records) != 12 or len(rows) != 12:
        raise ValueError("Expected 12 distinct matched estimates.")
    for k, row in records.items():
        if int(row["n"]) != (2986 if k[0] == "post_hoc_pilot_sensitivity" else 3142):
            raise ValueError("Check the matched comparison cohort.")
        if not all(isfinite(float(row[name])) for name in
                   ("paired_difference", "ci95_low", "ci95_high", "seed0", "seed1", "seed2")):
            raise ValueError("Invalid paired estimate.")
    with rc_context(_STYLE):
        fig = Figure(figsize=(14, 8.5))
        _header(fig, "Matched differences under random field removal",
                "ISIC 2019   /   Mixture temperature   /   First model minus second model   /   Negative values favor the first model")
        colors = ("#546f92", "#cb631f", "#8c568c")
        markers = ("o", "^", "s")
        handles = [Line2D([], [], lw=2, color=_INK, marker="D", label="Mean and paired 95% interval")]
        handles += [Line2D([], [], marker=s, color=c, ls="", label=f"Seed {k}")
                    for k, (s, c) in enumerate(zip(markers, colors))]
        fig.legend(handles=handles, bbox_to_anchor=(.5, .852), loc="center",
                   ncol=4, columnspacing=3, frameon=False)
        panels = [
            ("multiclass_brier", "Brier score", (-.046, .026), [-.04, -.02, 0, .02], 5),
            ("retained_error_at_fixed_80", "Retained error at 80% coverage (pp)", (-3.8, 2.3), [-3,-2,-1,0,1,2], 2)
        ]
        for j, (endpoint, title, limits, ticks, decimals) in enumerate(panels):
            ax = fig.add_axes((.28 + .36*j, .213, .313, .56))
            ax.set(xlim=limits, ylim=(5.55, -.55), xticks=ticks, yticks=[])
            ax.tick_params(length=0, pad=6)
            ax.set_title(title, fontsize=12, weight="bold", pad=10)
            ax.grid(axis="x", color=_GRID, lw=.8)
            ax.axvline(0, color=_MUTED, linewidth=1, ls="--")
            for i, (analysis, contrast, p, label) in enumerate(order):
                r = records[analysis, contrast, p, endpoint]
                point, low, high = (float(r[k]) for k in ("paired_difference", "ci95_low", "ci95_high"))
                if i in (0, 5):
                    ax.axhspan(i-.49, i+.49, color="#eaf4f3", zorder=-2, lw=0)
                if j == 0:
                    ax.text(-.733, i-.11, label, transform=ax.get_yaxis_transform(),
                            va="center", weight="bold", fontsize=10)
                    detail = f'{contrast.replace(" - ", " − ")}    /    {p:.0%} removed    /    n = {int(r["n"]):,}'
                    ax.text(-.733, i+.17, detail, transform=ax.get_yaxis_transform(),
                            color=_MUTED, va="center", fontsize=9.5)
                ax.errorbar(point, i-.27, xerr=[[point-low], [high-point]], fmt="D",
                            color=_INK, markersize=6, capsize=4, elinewidth=2)
                for k, (marker, color) in enumerate(zip(markers, colors)):
                    ax.plot(float(r[f"seed{k}"]), i+.012, marker=marker, ms=6,
                            color=color, mec="white", mew=.5)
                def number(x):
                    return f"{x:+.{decimals}f}".replace("-", "−")
                ax.text(.5, i+.285, f"{number(point)}   [{number(low)}, {number(high)}]",
                        transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=10,
                        bbox=dict(facecolor="#eaf4f3" if i in (0, 5) else "white", edgecolor="none", pad=.8))
        fig.text(.05, .129, "I = image only.   F = standard fusion.   M = masking-trained fusion.   pp = percentage points.   n counts complete-metadata images.", color=_MUTED)
        fig.text(.05, .094, "Original intervals used 2,000 paired lesion-group bootstrap draws, conditional on the fitted models. Symbols show seed differences.", color=_MUTED)
        fig.text(.05, .059, "The sensitivity analysis excluded all groups overlapping the pilot. The 80% retention rule was applied again to the reduced cohort.", color=_MUTED)
        _save(fig, destination)
