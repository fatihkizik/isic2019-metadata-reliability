"""Check the reduced aggregate release without loading images or fitted models."""

import csv
import json
import math
import tempfile
import zipfile
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import fmean, median, quantiles, stdev

import pypdfium2 as pdfium
from IPython.display import HTML, display

from . import plots

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("0", "1", "2")
MODELS = ("I", "F", "M")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(observed, reference, label):
    require(math.isclose(float(observed), float(reference), abs_tol=1e-10, rel_tol=0),
            f"{label}: computed {observed}, reference {reference}")


def avg(records, field):
    return fmean(float(x[field]) for x in records)


def grid(records, *fields):
    groups = defaultdict(list)
    for item in records:
        groups[tuple(item[field] for field in fields)].append(item)
    return groups


def bounds(ranks):
    """Linear 95% percentile interval for 2,000 draws, using one-based ranks.

    The 2.5th and 97.5th percentiles occur at ranks 50.975 and 1950.025.
    The release contains only the four neighboring values. This checks the
    interpolation conditional on the supplied ranks, not the resampling.
    """
    require(set(ranks) == {50, 51, 1950, 1951}, "Missing percentile boundary")
    a, b, c, d = (float(ranks[i]) for i in (50, 51, 1950, 1951))
    require(a <= b <= c <= d, "Non-monotone order statistics")
    return a + 0.975 * (b - a), c + 0.025 * (d - c)


def load(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, strict=True))


def show(items, columns=None):
    columns = columns or list(items[0])

    def format_cell(value):
        try:
            number = float(value)
            return str(int(number)) if number.is_integer() else f"{number:.5f}"
        except ValueError:
            return escape(str(value)) or "—"

    header = "".join(f"<th>{escape(k.replace('_', ' '))}</th>" for k in columns)
    rows = ["".join(f"<td>{format_cell(row[k])}</td>" for k in columns) for row in items]
    body = "".join(f"<tr>{row}</tr>" for row in rows)
    display(HTML(f'<div style="overflow:auto"><table><thead><tr>{header}</tr></thead>'
                 f'<tbody>{body}</tbody></table></div>'))


def preview(file):
    with pdfium.PdfDocument(file) as document:
        require(len(document) == 1, file.name)
        page = document[0]
        pixels = page.render(scale=1100 / page.get_width())
        display(pixels.to_pil().convert("RGB").copy())
        pixels.close()
        page.close()


def same_rows(computed, recorded, name):
    require(len(computed) == len(recorded), name)
    for i, (left, right) in enumerate(zip(computed, recorded), 1):
        require(left.keys() == right.keys(), f"{name} columns")
        for field, value in left.items():
            if str(value) != right[field]:
                close(value, right[field], f"{name} row {i}, {field}")


class Report:
    """Recalculate table entries where sufficient aggregate inputs are available."""

    def __init__(self):
        parent = ROOT / "generated"
        parent.mkdir(exist_ok=True)
        self.out = Path(tempfile.mkdtemp(dir=parent, prefix="report-"))
        self.tables = {}
        self.audit = {}
        self.completed = []

    def save(self, name, rows, source="summary", *, reference_only=False):
        if not reference_only:
            same_rows(rows, load(source + "/" + name), name)
        with (self.out / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        self.tables[name] = len(rows)

    def setup(self):
        self.training = load("training")
        selected = []
        for (kind,), configs in sorted(grid(self.training, "kind").items()):
            cells = grid(configs, "lr", "dropout")
            require(len(cells) == 4, "Hyperparameter combinations")
            for runs in cells.values():
                require(tuple(sorted(r["seed"] for r in runs)) == SEEDS, "Training seeds")
            best = max(cells.values(), key=lambda r: (avg(r, "val_ba"), avg(r, "val_macro_f1")))
            selected.append(dict(kind=kind, lr=best[0]["lr"], dropout=best[0]["dropout"],
                                 val_ba=avg(best, "val_ba"), val_macro_f1=avg(best, "val_macro_f1")))
        require(len(self.training) == 60 and len(selected) == 5, "Training grid")
        self.save("selection", selected)
        self.core = load("core_metrics")
        self.index = {(r["model"], r["seed"], r["condition"], r["policy"]): r for r in self.core}
        require(len(self.index) == len(self.core) == 1395, "Core metrics grid")
        self.audit.update(core_grid=len(self.index), training_grid=len(self.training))
        show(selected)

    def records(self, model, condition, policy="T_mix", masks=1):
        names = [condition.format(k) for k in range(masks)]
        return [self.index[model, seed, name, policy] for seed in SEEDS for name in names]

    def matched(self):
        """Compute prespecified and post hoc contrasts from matched summaries."""
        counts = {(r["cohort"], r["selection"]): (int(r["images"]), int(r["groups"]))
                  for r in load("matched/pilot_reconciliation")}
        for cohort, start, end in [("all", (3493, 1773), (3333, 1722)),
                                   ("complete", (3142, 1493), (2986, 1446))]:
            require(counts[cohort, "original"] == start and counts[cohort, "sensitivity"] == end,
                    "Cohort denominators")
            excluded = tuple(a - b for a, b in zip(start, end))
            require(counts[cohort, "groups_excluded"] == excluded, "Pilot group subtraction")

        records = load("matched/replicate_endpoints")
        matched = {}
        for r in records:
            cohort, model, seed, mask = r["cohort"], r["model"], r["seed"], int(r["mask_id"])
            rate = float(r["rate"])
            condition = f"rate{rate:.2f}_k{mask}"
            require(r["condition"] == condition, "Mask key")
            n = counts["complete", cohort][0]
            require(int(r["n"]) == n and int(r["retained"]) == round(.8 * n), "Fixed coverage")
            if cohort == "original":
                saved = self.index[model, seed, condition, "T_mix"]
                close(r["brier"], saved["brier"], "Core Brier score")
                close(r["retained_error_proportion"], saved["risk_review20_maxp"], "Core risk")
            matched[cohort, rate, model, seed, mask] = r
        require(len(matched) == len(records) == 120, "Replicate key count")
        edges = load("matched/interval_edges")
        boundaries = defaultdict(dict)
        for r in edges:
            require(int(r["draws"]) == 2000, "Historical draw count")
            key = r["cohort"], float(r["rate"]), r["contrast"], r["endpoint"], r["unit"]
            boundaries[key][int(r["rank"])] = float(r["difference"])
        require(len(edges) == 48 and len(boundaries) == 12, "Boundary count")

        plan = [("original_primary", "original", .50, "M", "F")]
        for rate in (.25, .50):
            for other in ("F", "M"):
                plan.append(("post_hoc_secondary", "original", rate, "I", other))
        plan.append(("post_hoc_pilot_sensitivity", "sensitivity", .50, "M", "F"))
        endpoints = [("multiclass_brier", "brier", 1, "score", "score"),
                     ("retained_error_at_fixed_80", "retained_error_proportion", 100,
                      "percent", "percentage_points")]
        estimates, seeds = [], []
        for label, cohort, rate, first, second in plan:
            n, groups = counts["complete", cohort]
            direction = first + " - " + second
            for endpoint, metric, scale, units, difference_unit in endpoints:
                tag = dict(analysis=label, cohort=cohort, n=n, groups=groups,
                           retained_per_replicate=round(.8 * n), field_removal_probability=rate,
                           contrast=direction, endpoint=endpoint, model_unit=units, difference_unit=difference_unit)
                values = []
                for seed in SEEDS:
                    # Each model contributes five matched masks to a single seed mean.
                    a, b = [scale * avg([matched[cohort, rate, model, seed, k] for k in range(5)], metric)
                            for model in (first, second)]
                    seeds.append(dict(**tag, seed=seed, model_a=a, model_b=b, paired_difference=a - b))
                    values.append((a, b, a - b))
                left, right, differences = zip(*values)
                lo, hi = bounds(boundaries[cohort, rate, direction, endpoint, difference_unit])
                estimates.append(dict(**tag, model_a=fmean(left), model_b=fmean(right),
                                      paired_difference=fmean(differences), ci95_low=lo, ci95_high=hi,
                                      seed_sd=stdev(differences), seed0=differences[0], seed1=differences[1],
                                      seed2=differences[2], valid_draws=2000))
        changes = []
        for primary, reduced in zip(estimates[:2], estimates[-2:]):
            x, y = primary["paired_difference"], reduced["paired_difference"]
            changes.append(dict(endpoint=primary["endpoint"], difference_unit=primary["difference_unit"],
                                original=x, sensitivity=y, change=y-x,
                                original_low=primary["ci95_low"], original_high=primary["ci95_high"],
                                sensitivity_low=reduced["ci95_low"], sensitivity_high=reduced["ci95_high"]))
        self.save("contrasts", estimates, "matched")
        self.save("seed_differences", seeds, "matched")
        self.save("sensitivity_changes", changes, "matched")
        self.audit.update(replicate_rows=120, original_core_matches=90, paired_endpoints=12, seed_contrasts=36,
                          interval_edge_values=48, interval_method="Linear interpolation of supplied ranks",
                          pilot_check="Cohort subtraction only")
        show(estimates, ["analysis", "n", "field_removal_probability", "contrast", "endpoint",
                         "model_a", "model_b", "paired_difference", "ci95_low", "ci95_high", "difference_unit"])
        show(changes)
        plots.matched(estimates, self.out / "Matched.pdf")
        preview(self.out / "Matched.pdf")

    def section(self, i):
        require(i == len(self.completed) + 1 and 1 <= i <= 7, "Run RQ1 through RQ7 in order")
        name = f"RQ{i}"
        rows = getattr(self, name.lower())()
        self.save(name, rows, reference_only=(i == 6))
        show(rows)
        self.completed.append(i)

    def rq1(self):
        result = []
        for cohort, condition in [("native test cohort", "native"), ("complete-metadata subset", "rate0.00_k0")]:
            for model in (*MODELS, "D"):
                rows = self.records(model, condition, "raw")
                result.append(dict(cohort=cohort, model=model, images=rows[0]["n"], groups=rows[0]["n_lesion_units"],
                                   ba=avg(rows, "ba"), macro_f1=avg(rows, "macro_f1"), auroc=avg(rows, "auroc")))
        return result

    def rq2(self):
        result = []
        for rate in (0., .25, .5, .75, 1.):
            masks = 5 if 0 < rate < 1 else 1
            for model in (*MODELS, "M50"):
                rows = self.records(model, f"rate{rate:.2f}_k{{}}", "T_native", masks)
                seed_means = [avg(s, "brier") for s in grid(rows, "seed").values()]
                mask_means = [avg(s, "brier") for s in grid(rows, "condition").values()]
                result.append(dict(rate=rate, model=model, masks=masks, ba=avg(rows, "ba"),
                                   macro_f1=avg(rows, "macro_f1"), brier=avg(rows, "brier"),
                                   seed_sd=stdev(seed_means), mask_sd=stdev(mask_means) if masks > 1 else "",
                                   nll=avg(rows, "nll")))
        return result

    def rq3(self):
        conditions = {"Native": ("native", 1), "Random 50%": ("rate0.50_k{}", 5),
                      "Site withheld": ("pattern_site", 1), "Structured (age by site)": ("struct_k{}", 5)}
        scenarios = load("summary/RQ3")
        require(len(scenarios) == len(conditions), "Scenario count")
        for row in scenarios:
            condition, masks = conditions[row["scenario"]]
            for model in (*MODELS, "M50"):
                subset = self.records(model, condition, masks=masks)
                require(all(r["cohort"] == row["cohort"] for r in subset), "Scenario cohort")
                row[model] = avg(subset, "ba")
            row["M_minus_F"] = row["M"] - row["F"]
            # Scenario intervals are retained from the historical analysis.
        return scenarios

    def rq4(self):
        series = load("summary/RQ4")
        bins = load("reliability_display")
        pooled = grid(bins, "model", "policy")
        require(len(pooled) == len(series) == 9, "Calibration series count")
        for row in series:
            model, policy = row["model"], row["policy"]
            cell = pooled[model, policy]
            n = sum(int(c["instances"]) for c in cell)
            require(len(cell) == 12 and n == 47130 == int(row["instances"]), "Display bins")
            require(int(row["images"]) == 3142, "Calibration image count")
            records = self.records(model, "rate0.50_k{}", policy, 5)
            row.update(brier=avg(records, "brier"), nll=avg(records, "nll"), mean_ece15=avg(records, "ece15"))
            # Pooled 15-bin ECE cannot be recovered from merged display bins.
        plots.reliability(bins, self.out / "Reliability.pdf")
        preview(self.out / "Reliability.pdf")
        return series

    def rq5(self):
        totals = load("review_totals")
        counts = {(r["model"], r["seed"], r["condition"]): r for r in totals}
        require(len(counts) == len(totals) == 45, "Pooled review cells")
        result = []
        for model in MODELS:
            rows = self.records(model, "rate0.50_k{}", masks=5)
            for r in rows:
                t = counts[model, r["seed"], r["condition"]]
                require(int(t["n_true"]) == 3142 and int(t["n_retained"]) == 2514, "Review totals")
                close(int(t["n_retained_errors"]) / 2514, r["risk_review20_maxp"], "Pooled review risk")
            for ranking in ("maxp", "ent"):
                result.append(dict(model=model, ranking=ranking, fixed_retained=2514,
                                   fixed_error=avg(rows, "risk_review20_" + ranking),
                                   transfer_coverage=avg(rows, "thr_coverage_" + ranking),
                                   transfer_error=avg(rows, "thr_risk_" + ranking)))
        self.audit["pooled_review_cells"] = len(totals)
        return result

    def rq6(self):
        effects = load("summary/RQ6_field_ablation")
        controls = load("summary/RQ6")
        require(len(effects) == 9 and len(controls) == 24, "Explanation summaries")
        require(all(int(r["n"]) == (72 if r["field"] == "site" else 80) for r in effects), "Ablation counts")
        require(all(int(r["n"]) == 80 and float(r["low"]) <= float(r["high"]) for r in controls),
                "Explanation sample and interval order")
        self.save("RQ6_field_ablation", effects, reference_only=True)
        print("Historical explanation summaries. Only support and interval order are checked.")
        show(effects)
        return controls

    def rq7(self):
        times = load("timings")
        require(len(times) == 1800 and all(t["device"] == "Tesla T4" for t in times), "Recorded timings")
        result = []
        for model in MODELS:
            row = {"model": model}
            for scope in ("model_only", "end_to_end"):
                calls = [t for t in times if (t["model"], t["scope"]) == (model, scope)]
                require(all(len(grid(calls, "seed")[seed,]) == 100 for seed in SEEDS), "Timing repeats")
                durations = [float(t["latency_ms"]) for t in calls]
                row[scope + "_median_ms"] = median(durations)
                row[scope + "_p95_ms"] = quantiles(durations, n=100, method="inclusive")[94]
            row["head_search_seconds"] = sum(float(r["train_seconds"]) for r in self.training if r["kind"] == model)
            result.append(row)
        probe, = load("feasibility")
        batch = float(probe["median_training_batch_seconds"]) + float(probe["decode_preprocess_seconds_per_batch"])
        projection = batch * int(probe["planned_total_steps"]) * float(probe["overhead_multiplier"])
        close(projection, probe["estimated_total_seconds"], "Training-only projection")
        cap = int(probe["time_budget_seconds"])
        require(projection > cap == 7200 and int(probe["probe_training_images"]) == 32 and
                int(probe["test_images_used"]) == 0 and probe["passes_prespecified_time_cap"] == "False",
                "Fine-tuning budget decision")
        self.audit.update(historical_timings=len(times), projected_seconds=projection, cap_seconds=cap)
        print(f"Projected {projection:,.1f} seconds against {cap:,} seconds. Fine-tuning benefit unmeasured.")
        return result

    def subgroups(self):
        rows = load("summary/subgroup_support_summary")
        require(len(rows) == 9 and all(int(r["images"]) == 3493 for r in rows), "Subgroup summary size")
        for row in rows:
            require(0 <= int(row["limited_BA"]) <= int(row["reported"]), "Reported support flags")
        self.save("subgroup_support_summary", rows, reference_only=True)
        show(rows)

    def finish(self):
        require(len(self.completed) == 7 and len(self.tables) == 13, "Run every reporting step")
        info = dict(status="PASS", scope="Aggregate reporting", csv_rows=self.tables, **self.audit,
                    reference_only=["RQ3 scenario intervals", "RQ4 pooled ECE", "RQ6", "subgroup support"],
                    GPU_run=False, case_data_used=False, new_bootstrap=False)
        receipt = self.out / "checks.json"
        receipt.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        archive = self.out / "Aggregate_reports.zip"
        names = [name + ".csv" for name in self.tables] + ["checks.json", "Reliability.pdf", "Matched.pdf"]
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
            for name in names:
                z.write(self.out / name, name)
            for notice in ["DEJAVU_NOTICE.txt", "ATTRIBUTION_ISIC2019.txt"]:
                z.write(ROOT / "docs" / notice, notice)
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, "Report ZIP integrity")
        print("PASS. Aggregate reporting only.")
        print("Output", archive.relative_to(ROOT).as_posix())
        return archive
