"""
run_simulation.py
=================

Runs the complete simulation study and reproduces every table of the chapter

    "From Staircase Rules to Confidence-Driven Bayesian Control: A Simulation
     Study of Adaptive Algorithms for N-Back Working Memory Training".

What it does
------------
1. Simulates the four controllers and the 1-up/1-down benchmark in all six
   learning x noise conditions (500 participants x 1,000 trials each).
2. Runs the sensitivity analyses for lambda and gamma with the same seeds.
3. Builds every results table of the chapter and the statistics quoted in the
   Results text, prints them and writes them to CSV files. The table numbers
   are taken from ``chapter_values.TABLE_NUMBER``.
4. Checks every value against the numbers printed in the chapter
   (``chapter_values.py``) and reports the number of matches.

How to run
----------
    python run_simulation.py                    full study, results in ./results
    python run_simulation.py --outdir my_dir    choose the output folder
    python run_simulation.py --participants 50  quick trial run (no self-check)
    python run_simulation.py --quiet            print only progress and the self-check

In Visual Studio or VS Code, open the project folder and press F5.

Runtime: about one minute on a typical laptop. The exit code is 0 when the
self-check passes (or was skipped) and 1 when any value differs.

Requirements: Python 3.9 or later, NumPy, SciPy, pandas.
"""

from __future__ import annotations

import argparse
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import chapter_values as cv
import nback_simulation as nb

CONDITIONS = nb.CONDITIONS
MAIN = nb.MAIN_CONTROLLERS
ALL = list(nb.CONTROLLERS)                       # main controllers + 1-up/1-down benchmark
LEARN = {"none": "None", "weak": "Weak", "strong": "Strong"}
NOISE = {"low": "Low", "high": "High"}
LABEL = {key: c.label for key, c in nb.CONTROLLERS.items()}
LEARNING_CONDITIONS = [c for c in CONDITIONS if c[0] != "none"]   # rho is defined here only
TN = cv.TABLE_NUMBER                             # numbers of the tables in the chapter


def table_file(key: str, suffix: str) -> str:
    """Name of an output file, for example table06_zone."""
    return f"table{TN[key]:02d}_{suffix}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fmt(x, nd: int) -> str:
    """Format with conventional rounding (halves away from zero), as in the chapter."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    q = Decimal(1).scaleb(-nd)
    text = str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))
    return text[1:] if text.startswith("-") and float(text) == 0 else text    # no "-0.00"


def cond_label(cond) -> str:
    return "Overall" if cond == "overall" else f"{LEARN[cond[0]]} / {NOISE[cond[1]]}"


def mean_ci(diff: np.ndarray):
    """Mean of paired differences with its 95% CI, mean +/- 1.96 SE (Equation 21)."""
    mean = float(diff.mean())
    half = 1.96 * float(diff.std(ddof=1)) / np.sqrt(len(diff))
    return mean, mean - half, mean + half, half


class Study:
    """Container for the per-participant results of all runs."""

    def __init__(self, n_participants: int):
        self.n = n_participants
        self.per = {}        # (learning, noise, controller key) -> measures
        self.lam = {}        # (lambda, learning, noise)         -> measures
        self.gam = {}        # (gamma, learning, noise)          -> measures
        self.rtype = {}      # (learning, noise)                 -> response-type analysis
        self.level_share = {}  # (learning, noise, controller key) -> % of trials at levels 1-9
        self.mean_level = {} # (learning, noise, controller key) -> mean level per trial
        self.mean_push = {}  # (learning, noise)                 -> mean push per trial (Push HMM)

    # condition mean of one measure
    def m(self, cond, key, measure, table="per"):
        store = getattr(self, table)
        return float(np.nanmean(store[(cond[0], cond[1], key)][measure])) if table == "per" \
            else float(np.nanmean(store[(key, cond[0], cond[1])][measure]))

    # percentage of trials presented at one n-back level
    def share(self, cond, key, level):
        return float(self.level_share[(cond[0], cond[1], key)][level - 1])

    # expected % correct implied by the distribution of presented levels (no learning only)
    def expected_accuracy(self, cond, key):
        z, beta = nb.latent_ability(cond[0])[0], nb.BETA[cond[1]]
        shares = self.level_share[(cond[0], cond[1], key)]
        return float(np.sum(shares * nb.logistic(beta * (z - nb.LEVELS))))

    # mean over conditions of the condition means
    def overall(self, key, measure, conds=CONDITIONS, table="per"):
        return float(np.mean([self.m(c, key, measure, table) for c in conds]))

    # paired difference a - b, averaged within participant over the given conditions
    def paired(self, a, b, measure, conds=CONDITIONS):
        diff = np.mean([self.per[(l, n, a)][measure] - self.per[(l, n, b)][measure]
                        for l, n in conds], axis=0)
        return mean_ci(diff)


# ---------------------------------------------------------------------------
# 1. Simulation
# ---------------------------------------------------------------------------
def run_study(n_participants: int = nb.N_PARTICIPANTS, log=print) -> Study:
    study = Study(n_participants)
    for learning, noise in CONDITIONS:
        log(f"  simulating: {'no' if learning == 'none' else learning} learning, {noise} noise ...")
        z = nb.latent_ability(learning)
        beta = nb.BETA[noise]
        u, b, e = nb.draw_random_streams(learning, noise, n_participants)

        sims = {}
        for key, controller in nb.CONTROLLERS.items():
            sims[key] = nb.simulate(controller, z, beta, u, b, e)
            study.per[(learning, noise, key)] = nb.performance_measures(sims[key], z, controller.gam)
            study.mean_level[(learning, noise, key)] = sims[key]["level"].mean(axis=0)
            study.level_share[(learning, noise, key)] = nb.level_distribution(sims[key])
        study.mean_push[(learning, noise)] = sims["push_hmm"]["push"].mean(axis=0)
        study.rtype[(learning, noise)] = nb.response_type_analysis(sims["rt_push_hmm"], z)

        # sensitivity to lambda (gamma = 0); lambda = 0 and 1 are the main runs
        for lam in nb.LAMBDA_GRID:
            if lam == 0.0:
                measures = study.per[(learning, noise, "standard_hmm")]
            elif lam == nb.LAMBDA:
                measures = study.per[(learning, noise, "push_hmm")]
            else:
                c = nb.Controller(f"lambda_{lam}", f"lambda = {lam}", "hmm", lam=lam, gam=0.0)
                measures = nb.performance_measures(nb.simulate(c, z, beta, u, b, e), z, 0.0)
            study.lam[(lam, learning, noise)] = measures

        # sensitivity to gamma (lambda = 1.0); gamma = 0 and 0.05 are the main runs
        for gam in nb.GAMMA_GRID:
            if gam == 0.0:
                measures = study.per[(learning, noise, "push_hmm")]
            elif gam == nb.GAMMA:
                measures = study.per[(learning, noise, "rt_push_hmm")]
            else:
                c = nb.Controller(f"gamma_{gam}", f"gamma = {gam}", "hmm", lam=nb.LAMBDA, gam=gam)
                measures = nb.performance_measures(nb.simulate(c, z, beta, u, b, e), z, gam)
            study.gam[(gam, learning, noise)] = measures
    return study


# ---------------------------------------------------------------------------
# 2. Tables (numeric data frames; rounding is applied only for display)
# ---------------------------------------------------------------------------
def table_by_condition(study: Study, measure: str, keys, conds=CONDITIONS, overall=True):
    rows = []
    for cond in conds:
        rows.append({"condition": cond_label(cond), **{LABEL[k]: study.m(cond, k, measure) for k in keys}})
    if overall:
        rows.append({"condition": "Overall", **{LABEL[k]: study.overall(k, measure, conds) for k in keys}})
    return pd.DataFrame(rows)


def build_tables(study: Study) -> dict:
    """Return {name: (data frame, decimals, title)} for every table of the chapter."""
    t = {}

    # main results: means by condition
    t[table_file("main", "zone")] = (table_by_condition(study, "zone", MAIN), 2,
                                     f"Table {TN['main']}a. Zone keeping (%)")
    t[table_file("main", "mae")] = (table_by_condition(study, "mae", MAIN), 3,
                                    f"Table {TN['main']}b. Mean absolute error (levels)")
    t[table_file("main", "rho")] = (table_by_condition(study, "rho", MAIN, LEARNING_CONDITIONS), 3,
                                    f"Table {TN['main']}c. Tracking correlation (undefined without learning)")

    # descriptive statistics across replications
    t_crit = stats.t.ppf(0.975, study.n - 1)
    for key, measure, nd, title in (("descriptive_zone", "zone", 2, "Zone keeping (%)"),
                                    ("descriptive_mae", "mae", 3, "Mean absolute error (levels)"),
                                    ("descriptive_rho", "rho", 3, "Tracking correlation")):
        rows = []
        for k in MAIN:
            for c in (LEARNING_CONDITIONS if measure == "rho" else CONDITIONS):
                x = study.per[(c[0], c[1], k)][measure]
                mean, sd = np.nanmean(x), np.nanstd(x, ddof=1)
                se = sd / np.sqrt(np.sum(~np.isnan(x)))
                rows.append({"controller": LABEL[k], "condition": cond_label(c), "M": mean, "SD": sd,
                             "SE": se, "CI lower": mean - t_crit * se, "CI upper": mean + t_crit * se,
                             "min": np.nanmin(x), "max": np.nanmax(x)})
        t[table_file(key, f"descriptive_{measure}")] = (
            pd.DataFrame(rows), nd,
            f"Table {TN[key]}. {title}: descriptive statistics across replications")

    # correct responses and signed difference
    t[table_file("accuracy", "pct_correct")] = (
        table_by_condition(study, "pct_correct", MAIN, overall=False), 1,
        f"Table {TN['accuracy']}a. Correct responses (%)")
    t[table_file("accuracy", "signed")] = (
        table_by_condition(study, "signed", MAIN, overall=False), 2,
        f"Table {TN['accuracy']}b. Mean signed difference, d - z (levels)")

    # change from low to high noise under strong learning
    lo, hi = ("strong", "low"), ("strong", "high")
    rows = [{"controller": LABEL[k],
             "decline in zone keeping (pp)": study.m(lo, k, "zone") - study.m(hi, k, "zone"),
             "increase in MAE (levels)": study.m(hi, k, "mae") - study.m(lo, k, "mae"),
             "decline in rho": study.m(lo, k, "rho") - study.m(hi, k, "rho")}
            for k in ["rt_push_hmm", "push_hmm", "standard_hmm", "staircase_3d1u", "staircase_1u1d"]]
    t[table_file("noise", "noise_effect")] = (
        pd.DataFrame(rows), {"decline in zone keeping (pp)": 2},
        f"Table {TN['noise']}. Effect of response noise under strong learning")

    # 3-down/1-up versus 1-up/1-down staircase
    rows = []
    for cond in CONDITIONS + ["overall"]:
        def val(key, measure, conds=CONDITIONS):
            if cond == "overall":
                return study.overall(key, measure, conds)
            return study.m(cond, key, measure)
        has_rho = cond == "overall" or cond[0] != "none"
        rows.append({
            "condition": cond_label(cond),
            "zone 3d1u": val("staircase_3d1u", "zone"), "zone 1u1d": val("staircase_1u1d", "zone"),
            "MAE 3d1u": val("staircase_3d1u", "mae"), "MAE 1u1d": val("staircase_1u1d", "mae"),
            "rho 3d1u": val("staircase_3d1u", "rho", LEARNING_CONDITIONS) if has_rho else np.nan,
            "rho 1u1d": val("staircase_1u1d", "rho", LEARNING_CONDITIONS) if has_rho else np.nan,
            "% correct 1u1d": np.nan if cond == "overall" else val("staircase_1u1d", "pct_correct"),
        })
    t[table_file("staircase_benchmark", "staircase_benchmark")] = (
        pd.DataFrame(rows), {"zone 3d1u": 2, "zone 1u1d": 2, "% correct 1u1d": 1},
        f"Table {TN['staircase_benchmark']}. 3-down/1-up and target-matched 1-up/1-down staircases")

    # paired differences among the HMM-based controllers
    rows = []
    for cond in CONDITIONS + ["overall"]:
        conds = CONDITIONS if cond == "overall" else [cond]
        for a, b in (("push_hmm", "standard_hmm"), ("rt_push_hmm", "push_hmm")):
            zm, zl, zh, _ = study.paired(a, b, "zone", conds)
            mm, ml, mh, _ = study.paired(a, b, "mae", conds)
            rows.append({"condition": cond_label(cond), "comparison": f"{LABEL[a]} - {LABEL[b]}",
                         "zone diff": zm, "zone lower": zl, "zone upper": zh,
                         "MAE diff": mm, "MAE lower": ml, "MAE upper": mh})
    t[table_file("paired", "paired_differences")] = (
        pd.DataFrame(rows), {"zone diff": 2, "zone lower": 2, "zone upper": 2},
        f"Table {TN['paired']}. Paired differences, mean and 95% CI")

    # strict and inclusive zone without learning
    nl, nh = ("none", "low"), ("none", "high")
    rows = [{"controller": LABEL[k],
             "low |d-z|<1": study.m(nl, k, "zone"), "low |d-z|<=1": study.m(nl, k, "zone_inclusive"),
             "low % 4-back": study.share(nl, k, 4), "low % 6-back": study.share(nl, k, 6),
             "high |d-z|<1": study.m(nh, k, "zone"), "high |d-z|<=1": study.m(nh, k, "zone_inclusive")}
            for k in MAIN]
    frame = pd.DataFrame(rows)
    frame.attrs["default_decimals"] = 2
    t[table_file("inclusive", "inclusive_zone")] = (
        frame, {"low % 4-back": 1, "low % 6-back": 1},
        f"Table {TN['inclusive']}. Zone keeping without learning, strict and inclusive criteria")

    # entropy, push and reaction-time statistics
    rows = [{"condition": cond_label(c),
             "mean entropy 301-1000": study.m(c, "push_hmm", "entropy_301_1000"),
             "minimum entropy": study.m(c, "push_hmm", "entropy_min"),
             "mean push 301-1000": study.m(c, "push_hmm", "push_301_1000"),
             "% altered by push": study.m(c, "push_hmm", "pct_altered_push"),
             "mean |gamma r|": study.m(c, "rt_push_hmm", "rt_term_abs"),
             "% altered by RT": study.m(c, "rt_push_hmm", "pct_altered_rt")}
            for c in CONDITIONS]
    frame = pd.DataFrame(rows)
    frame.attrs["default_decimals"] = 2
    t[table_file("mechanism", "mechanism")] = (
        frame, {"% altered by push": 1, "mean |gamma r|": 3, "% altered by RT": 1},
        f"Table {TN['mechanism']}. Entropy, push and reaction-time statistics")

    # level changes
    t[table_file("level_changes", "level_changes")] = (
        table_by_condition(study, "level_changes", ALL, overall=False), 1,
        f"Table {TN['level_changes']}. Trials on which the presented level changed (%)")

    # sensitivity analyses
    def sensitivity_row(value, table):
        return {"overall zone": study.overall(value, "zone", table=table),
                "overall MAE": study.overall(value, "mae", table=table),
                "MAE strong/low": study.m(("strong", "low"), value, "mae", table),
                "MAE strong/high": study.m(("strong", "high"), value, "mae", table),
                "zone none/low": study.m(("none", "low"), value, "zone", table),
                "% correct": study.overall(value, "pct_correct", table=table)}
    rows = [{"lambda": lam, **sensitivity_row(lam, "lam")} for lam in nb.LAMBDA_GRID]
    dec = {"lambda": 2, "overall zone": 2, "zone none/low": 2, "% correct": 1}
    t[table_file("lambda", "lambda")] = (
        pd.DataFrame(rows), dec, f"Table {TN['lambda']}. Sensitivity to the maximum push (gamma = 0)")
    rows = []
    for gam in nb.GAMMA_GRID:
        altered = [study.m(c, gam, "pct_altered_rt", "gam") for c in CONDITIONS]
        rows.append({"gamma": gam, **sensitivity_row(gam, "gam"),
                     "% altered min": min(altered), "% altered max": max(altered)})
    dec = {"gamma": 2, "overall zone": 2, "zone none/low": 2, "% correct": 1,
           "% altered min": 1, "% altered max": 1}
    t[table_file("gamma", "gamma")] = (
        pd.DataFrame(rows), dec,
        f"Table {TN['gamma']}. Sensitivity to the reaction-time weight (lambda = 1.0)")
    return t


def text_statistics(study: Study) -> pd.DataFrame:
    """Statistics that the Results text reports outside the tables (long format)."""
    rows = []

    def add(group, statistic, condition, value):
        rows.append({"group": group, "statistic": statistic, "condition": condition, "value": value})

    # overall paired differences against the two staircases
    for (a, b) in cv.TEXT_OVERALL_CONTRASTS:
        for measure in ("zone", "mae"):
            mean, lower, upper, _ = study.paired(a, b, measure)
            for name, value in (("mean", mean), ("lower", lower), ("upper", upper)):
                add("overall paired difference", f"{LABEL[a]} - {LABEL[b]}: {measure} {name}", "Overall", value)

    mean, lower, upper, _ = study.paired("staircase_1u1d", "staircase_3d1u", "zone")
    for name, value in (("mean", mean), ("lower", lower), ("upper", upper)):
        add("overall paired difference", f"{LABEL['staircase_1u1d']} - {LABEL['staircase_3d1u']}: zone {name}",
            "Overall", value)
    for cond in cv.TEXT_STANDARD_MINUS_STAIRCASE_HIGH:
        add("paired difference", "Standard HMM - Staircase, 3-down/1-up: zone", cond_label(cond),
            study.paired("standard_hmm", "staircase_3d1u", "zone", [cond])[0])

    # half-widths of the CIs of all paired differences among the four main controllers
    halves = {"zone": [], "mae": []}
    for i, a in enumerate(MAIN):
        for b in MAIN[i + 1:]:
            for cond in CONDITIONS:
                for measure in halves:
                    halves[measure].append(study.paired(a, b, measure, [cond])[3])
    add("CI half-width", "zone, minimum", "all pairs and conditions", min(halves["zone"]))
    add("CI half-width", "zone, maximum", "all pairs and conditions", max(halves["zone"]))
    add("CI half-width", "MAE, maximum", "all pairs and conditions", max(halves["mae"]))

    # MAE by phase under strong learning
    for noise in ("low", "high"):
        for k in ("push_hmm", "standard_hmm"):
            c = ("strong", noise)
            add("MAE by phase", f"{LABEL[k]}: trials 1-300", cond_label(c), study.m(c, k, "mae_1_300"))
            add("MAE by phase", f"{LABEL[k]}: trials 301-1,000", cond_label(c), study.m(c, k, "mae_301_1000"))

    # mean SD across replications, averaged over the six conditions
    for measure in ("zone", "mae"):
        for k in MAIN:
            add("mean SD across replications", f"{LABEL[k]}: {measure}", "Overall", mean_sd(study, k, measure))

    # entropy and push of the Push HMM over all trials; presented level at the end of training
    for c in CONDITIONS:
        add("Push HMM, all trials", "mean normalised entropy", cond_label(c), study.m(c, "push_hmm", "entropy_all"))
        add("Push HMM, all trials", "mean push", cond_label(c), study.m(c, "push_hmm", "push_all"))
        for k in MAIN:
            add("end of training", f"{LABEL[k]}: mean level, trials 901-1,000", cond_label(c),
                float(study.mean_level[(c[0], c[1], k)][900:].mean()))
    c = ("none", "low")
    add("expected accuracy", "Push HMM: predicted % correct at 6-back", cond_label(c),
        100.0 * float(nb.logistic(nb.BETA["low"] * (5.0 - 6.0))))
    add("expected accuracy", "Push HMM: % correct expected from the levels presented", cond_label(c),
        study.expected_accuracy(c, "push_hmm"))
    add("lambda", "zone keeping, standard HMM minus lambda = 0.50", "Overall",
        study.overall(0.0, "zone", table="lam") - study.overall(0.50, "zone", table="lam"))

    # onset of training
    for c in CONDITIONS:
        for k in nb.HMM_CONTROLLERS:
            add("onset", f"{LABEL[k]}: mean level on trial 2", cond_label(c), study.m(c, k, "level_trial2"))
        add("onset", "Push HMM: mean push, trials 1-20", cond_label(c), study.m(c, "push_hmm", "push_1_20"))

    # reaction-time signal and baseline of the RT-Push HMM
    for c in CONDITIONS:
        k = "rt_push_hmm"
        add("RT signal", "within-run SD of r_t", cond_label(c), study.m(c, k, "rt_signal_sd"))
        add("RT signal", "mean |gamma r_t|", cond_label(c), study.m(c, k, "rt_term_abs"))
        add("RT signal", "mean r_t", cond_label(c), study.m(c, k, "rt_signal_mean"))
        add("RT baseline", "mean overload, trials 1-20", cond_label(c), study.m(c, k, "overload_1_20"))
        add("RT baseline", "mean overload, trials 21-1,000", cond_label(c), study.m(c, k, "overload_21_on"))

    # response types
    for c in CONDITIONS:
        r = study.rtype[c]
        add("response types", "correlation of r_t with accuracy", cond_label(c), r["corr_speed_accuracy"])
        add("response types", "mean r_t when d <= z", cond_label(c), r["rt_signal_not_overloaded"])
        add("response types", "mean r_t when d > z", cond_label(c), r["rt_signal_overloaded"])
        for kind in ("correct_fast", "correct_slow", "error_fast", "error_slow"):
            for stat, value in r[kind].items():
                add("response types", f"{kind}: {stat}", cond_label(c), value)
    return pd.DataFrame(rows)


def mean_sd(study: Study, key: str, measure: str) -> float:
    """SD across replications, averaged over the six conditions."""
    return float(np.mean([np.nanstd(study.per[(l, n, key)][measure], ddof=1) for l, n in CONDITIONS]))


def level_distribution_table(study: Study) -> pd.DataFrame:
    """Percentage of trials presented at each n-back level, by condition and controller."""
    rows = []
    for (learning, noise, key), shares in study.level_share.items():
        rows.append({"condition": cond_label((learning, noise)), "controller": LABEL[key],
                     **{f"{int(k)}-back": s for k, s in zip(nb.LEVELS, shares)}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Self-check against the chapter
# ---------------------------------------------------------------------------
class Checker:
    def __init__(self):
        self.total = 0
        self.failed = []

    def add(self, label, got, want, nd):
        """A value matches when it equals the printed value to the printed precision."""
        if want is None:
            return
        self.total += 1
        if not abs(float(got) - float(want)) <= 0.5 * 10 ** (-nd) + 1e-9:
            self.failed.append((label, got, want, nd))

    def at_least(self, label, got, bound, nd):
        self.total += 1
        if not float(got) >= bound - 0.5 * 10 ** (-nd) - 1e-9:
            self.failed.append((label, got, f">= {bound}", nd))


def self_check(study: Study) -> Checker:
    ck = Checker()
    m, overall = study.m, study.overall

    # main results; correct responses and signed difference
    for name, measure, nd, table in (
            (f"Table {TN['main']} zone", "zone", 2, cv.MAIN_ZONE),
            (f"Table {TN['main']} MAE", "mae", 3, cv.MAIN_MAE),
            (f"Table {TN['main']} rho", "rho", 3, cv.MAIN_RHO),
            (f"Table {TN['accuracy']} % correct", "pct_correct", 1, cv.ACCURACY_PCT_CORRECT),
            (f"Table {TN['accuracy']} signed", "signed", 2, cv.ACCURACY_SIGNED)):
        conds = [c for c in table if c != "overall"]
        for cond, values in table.items():
            for k, want in zip(MAIN, values):
                got = overall(k, measure, conds) if cond == "overall" else m(cond, k, measure)
                ck.add(f"{name} {cond_label(cond)} {k}", got, want, nd)

    # effect of noise
    label = f"Table {TN['noise']}"
    lo, hi = ("strong", "low"), ("strong", "high")
    for k, (dz, dm, dr) in cv.NOISE_EFFECT.items():
        ck.add(f"{label} zone {k}", m(lo, k, "zone") - m(hi, k, "zone"), dz, 2)
        ck.add(f"{label} MAE {k}", m(hi, k, "mae") - m(lo, k, "mae"), dm, 3)
        ck.add(f"{label} rho {k}", m(lo, k, "rho") - m(hi, k, "rho"), dr, 3)

    # staircase benchmark
    label = f"Table {TN['staircase_benchmark']}"
    k = "staircase_1u1d"
    for cond, (zone, mae, rho, pc) in cv.STAIRCASE_BENCHMARK.items():
        if cond == "overall":
            ck.add(f"{label} zone overall", overall(k, "zone"), zone, 2)
            ck.add(f"{label} MAE overall", overall(k, "mae"), mae, 3)
            ck.add(f"{label} rho overall", overall(k, "rho", LEARNING_CONDITIONS), rho, 3)
        else:
            ck.add(f"{label} zone {cond_label(cond)}", m(cond, k, "zone"), zone, 2)
            ck.add(f"{label} MAE {cond_label(cond)}", m(cond, k, "mae"), mae, 3)
            ck.add(f"{label} rho {cond_label(cond)}", m(cond, k, "rho") if rho is not None else 0, rho, 3)
            ck.add(f"{label} % correct {cond_label(cond)}", m(cond, k, "pct_correct"), pc, 1)

    # paired differences and the overall contrasts in the text
    def check_contrast(name, a, b, conds, want):
        for measure, nd, expected in (("zone", 2, want[0]), ("mae", 3, want[1])):
            got = study.paired(a, b, measure, conds)[:3]
            for part, g, w in zip(("mean", "lower", "upper"), got, expected):
                ck.add(f"{name} {measure} {part}", g, w, nd)
    for table, a, b in ((cv.PAIRED_PUSH_MINUS_STANDARD, "push_hmm", "standard_hmm"),
                        (cv.PAIRED_RTPUSH_MINUS_PUSH, "rt_push_hmm", "push_hmm")):
        for cond, want in table.items():
            conds = CONDITIONS if cond == "overall" else [cond]
            check_contrast(f"Table {TN['paired']} {a}-{b} {cond_label(cond)}", a, b, conds, want)
    for (a, b), want in cv.TEXT_OVERALL_CONTRASTS.items():
        check_contrast(f"Text {a}-{b} overall", a, b, CONDITIONS, want)

    # strict and inclusive zone
    nl, nh = ("none", "low"), ("none", "high")
    for k, want in cv.INCLUSIVE_ZONE.items():
        got = (m(nl, k, "zone"), m(nl, k, "zone_inclusive"), study.share(nl, k, 4),
               study.share(nl, k, 6), m(nh, k, "zone"), m(nh, k, "zone_inclusive"))
        for g, w, nd, col in zip(got, want, (2, 2, 1, 1, 2, 2), range(6)):
            ck.add(f"Table {TN['inclusive']} {k} column {col + 1}", g, w, nd)

    # entropy, push and reaction-time statistics
    for cond, want in cv.MECHANISM.items():
        got = (m(cond, "push_hmm", "entropy_301_1000"), m(cond, "push_hmm", "entropy_min"),
               m(cond, "push_hmm", "push_301_1000"), m(cond, "push_hmm", "pct_altered_push"),
               m(cond, "rt_push_hmm", "rt_term_abs"), m(cond, "rt_push_hmm", "pct_altered_rt"))
        for g, w, nd, col in zip(got, want, (2, 2, 2, 1, 3, 1), range(6)):
            ck.add(f"Table {TN['mechanism']} {cond_label(cond)} column {col + 1}", g, w, nd)

    # level changes
    for cond, values in cv.LEVEL_CHANGES.items():
        for k, want in zip(ALL, values):
            ck.add(f"Table {TN['level_changes']} {cond_label(cond)} {k}", m(cond, k, "level_changes"), want, 1)

    # sensitivity analyses
    def sensitivity(value, table):
        return (overall(value, "zone", table=table), overall(value, "mae", table=table),
                m(("strong", "low"), value, "mae", table), m(("strong", "high"), value, "mae", table),
                m(("none", "low"), value, "zone", table), overall(value, "pct_correct", table=table))
    for lam, want in cv.LAMBDA_SENSITIVITY.items():
        for g, w, nd, col in zip(sensitivity(lam, "lam"), want, (2, 3, 3, 3, 2, 1), range(6)):
            ck.add(f"Table {TN['lambda']} lambda={lam} column {col + 1}", g, w, nd)
    for gam, want in cv.GAMMA_SENSITIVITY.items():
        altered = [m(c, gam, "pct_altered_rt", "gam") for c in CONDITIONS]
        got = sensitivity(gam, "gam") + (min(altered), max(altered))
        for g, w, nd, col in zip(got, want, (2, 3, 3, 3, 2, 1, 1, 1), range(8)):
            ck.add(f"Table {TN['gamma']} gamma={gam} column {col + 1}", g, w, nd)

    # descriptive statistics
    t_crit = stats.t.ppf(0.975, study.n - 1)
    for name, measure, nd, table in (
            (f"Table {TN['descriptive_zone']}", "zone", 2, cv.DESCRIPTIVE_ZONE),
            (f"Table {TN['descriptive_mae']}", "mae", 3, cv.DESCRIPTIVE_MAE),
            (f"Table {TN['descriptive_rho']}", "rho", 3, cv.DESCRIPTIVE_RHO)):
        for (k, learning, noise), want in table.items():
            x = study.per[(learning, noise, k)][measure]
            mean, sd = np.nanmean(x), np.nanstd(x, ddof=1)
            se = sd / np.sqrt(len(x))
            got = (mean, sd, se, mean - t_crit * se, mean + t_crit * se, np.nanmin(x), np.nanmax(x))
            for g, w, part in zip(got, want, ("M", "SD", "SE", "CI lower", "CI upper", "min", "max")):
                ck.add(f"{name} {k} {learning}/{noise} {part}", g, w, nd)

    # Statistics in the Results text
    halves = {"zone": [], "mae": []}
    for i, a in enumerate(MAIN):
        for b in MAIN[i + 1:]:
            for cond in CONDITIONS:
                for measure in halves:
                    halves[measure].append(study.paired(a, b, measure, [cond])[3])
    ck.add("Text CI half-width zone minimum", min(halves["zone"]), cv.TEXT_HALF_WIDTHS["zone_min"], 2)
    ck.add("Text CI half-width zone maximum", max(halves["zone"]), cv.TEXT_HALF_WIDTHS["zone_max"], 2)
    ck.add("Text CI half-width MAE maximum", max(halves["mae"]), cv.TEXT_HALF_WIDTHS["mae_max"], 3)

    for noise, by_controller in cv.TEXT_MAE_PHASES.items():
        for k, (early, late) in by_controller.items():
            ck.add(f"Text MAE 1-300 strong/{noise} {k}", m(("strong", noise), k, "mae_1_300"), early, 3)
            ck.add(f"Text MAE 301-1000 strong/{noise} {k}", m(("strong", noise), k, "mae_301_1000"), late, 3)

    trial2 = [m(c, k, "level_trial2") for c in CONDITIONS for k in nb.HMM_CONTROLLERS]
    ck.add("Text level on trial 2 minimum", min(trial2), cv.TEXT_ONSET["level_trial2_min"], 2)
    ck.add("Text level on trial 2 maximum", max(trial2), cv.TEXT_ONSET["level_trial2_max"], 2)
    for noise in ("low", "high"):
        early = [m((l, noise), "push_hmm", "push_1_20") for l in nb.LEARNING_CODES]
        ck.add(f"Text push trials 1-20 {noise} minimum", min(early), cv.TEXT_ONSET[f"push_1_20_{noise}_min"], 2)
        ck.add(f"Text push trials 1-20 {noise} maximum", max(early), cv.TEXT_ONSET[f"push_1_20_{noise}_max"], 2)

    k = "rt_push_hmm"
    sds = [m(c, k, "rt_signal_sd") for c in CONDITIONS]
    terms = [m(c, k, "rt_term_abs") for c in CONDITIONS]
    ck.add("Text SD of r_t minimum", min(sds), cv.TEXT_RT_SIGNAL["rt_signal_sd_min"], 2)
    ck.add("Text SD of r_t maximum", max(sds), cv.TEXT_RT_SIGNAL["rt_signal_sd_max"], 2)
    ck.add("Text mean |gamma r_t| minimum", min(terms), cv.TEXT_RT_SIGNAL["rt_term_abs_min"], 3)
    ck.add("Text mean |gamma r_t| maximum", max(terms), cv.TEXT_RT_SIGNAL["rt_term_abs_max"], 3)
    for noise, (early, late, mean_r) in cv.TEXT_BASELINE_STRONG.items():
        c = ("strong", noise)
        ck.add(f"Text overload trials 1-20 strong/{noise}", m(c, k, "overload_1_20"), early, 2)
        ck.add(f"Text overload trials 21-1000 strong/{noise}", m(c, k, "overload_21_on"), late, 2)
        ck.add(f"Text mean r_t strong/{noise}", m(c, k, "rt_signal_mean"), mean_r, 2)
    other = [m(c, k, "rt_signal_mean") for c in CONDITIONS if c[0] != "strong"]
    ck.add("Text mean r_t none/weak minimum", min(other), cv.TEXT_BASELINE_OTHER[0], 2)
    ck.add("Text mean r_t none/weak maximum", max(other), cv.TEXT_BASELINE_OTHER[1], 2)

    for cond, want in cv.TEXT_STANDARD_MINUS_STAIRCASE_HIGH.items():
        ck.add(f"Text standard HMM - staircase zone {cond_label(cond)}",
               study.paired("standard_hmm", "staircase_3d1u", "zone", [cond])[0], want, 2)
    got = study.paired("staircase_1u1d", "staircase_3d1u", "zone")[:3]
    for part, g, w in zip(("mean", "lower", "upper"), got, cv.TEXT_SC11_MINUS_SC_ZONE):
        ck.add(f"Text 1-up/1-down - 3-down/1-up zone {part}", g, w, 2)
    for (learning, noise, key), shares in cv.TEXT_LEVEL_SHARES.items():
        for level, want in shares.items():
            ck.add(f"Text % at {level}-back {key} {learning}/{noise}",
                   study.share((learning, noise), key, level), want, 1)
    ck.add("Text predicted % correct at 6-back", 100.0 * nb.logistic(nb.BETA["low"] * (5.0 - 6.0)),
           cv.TEXT_PUSH_EXPECTED_ACCURACY["p_correct_6back"], 1)
    ck.add("Text expected accuracy of the Push HMM", study.expected_accuracy(("none", "low"), "push_hmm"),
           cv.TEXT_PUSH_EXPECTED_ACCURACY["expected"], 1)
    for cond, (entropy, push) in cv.TEXT_ENTROPY_PUSH_ALL_TRIALS.items():
        ck.add(f"Text mean entropy, all trials {cond_label(cond)}", m(cond, "push_hmm", "entropy_all"), entropy, 3)
        ck.add(f"Text mean push, all trials {cond_label(cond)}", m(cond, "push_hmm", "push_all"), push, 2)
    ck.add("Text zone cost of lambda = 0.50",
           overall(0.0, "zone", table="lam") - overall(0.50, "zone", table="lam"),
           cv.TEXT_LAMBDA_050_ZONE_COST, 2)
    for measure, nd in (("zone", 2), ("mae", 3)):
        for key, want in cv.TEXT_MEAN_SD[measure].items():
            ck.add(f"Text mean SD {measure} {key}", mean_sd(study, key, measure), want, nd)

    rt = cv.TEXT_RESPONSE_TYPES
    kinds = ("correct_fast", "correct_slow", "error_fast", "error_slow")
    corr = [study.rtype[c]["corr_speed_accuracy"] for c in CONDITIONS]
    share = [study.rtype[c]["error_fast"]["share"] for c in CONDITIONS]
    calm = [study.rtype[c]["rt_signal_not_overloaded"] for c in CONDITIONS]
    d_mu = [abs(study.rtype[c][kind]["d_mu"]) for c in CONDITIONS for kind in kinds]
    term = [abs(study.rtype[c][kind]["rt_term"]) for c in CONDITIONS for kind in kinds]
    up_strong = [study.rtype[c]["correct_slow"]["target_up"] for c in CONDITIONS if c[0] == "strong"]
    up_other = [study.rtype[c]["correct_slow"]["target_up"] for c in CONDITIONS if c[0] != "strong"]
    down = [study.rtype[c]["error_fast"]["target_down"] for c in CONDITIONS]
    ck.add("Text corr(r_t, accuracy) minimum", min(corr), rt["corr_min"], 2)
    ck.add("Text corr(r_t, accuracy) maximum", max(corr), rt["corr_max"], 2)
    ck.add("Text fast errors (%) minimum", min(share), rt["fast_error_share_min"], 1)
    ck.add("Text fast errors (%) maximum", max(share), rt["fast_error_share_max"], 1)
    ck.add("Text mean r_t when d <= z minimum", min(calm), rt["rt_signal_not_overloaded_min"], 2)
    ck.add("Text mean r_t when d <= z maximum", max(calm), rt["rt_signal_not_overloaded_max"], 2)
    ck.add("Text |change of posterior mean| minimum", min(d_mu), rt["abs_d_mu_min"], 2)
    ck.add("Text |change of posterior mean| maximum", max(d_mu), rt["abs_d_mu_max"], 2)
    ck.add("Text |RT term| minimum", min(term), rt["abs_rt_term_min"], 2)
    ck.add("Text |RT term| maximum", max(term), rt["abs_rt_term_max"], 2)
    ck.add("Text slow correct, target up, strong minimum", min(up_strong), rt["slow_correct_up_strong_min"], 1)
    ck.add("Text slow correct, target up, strong maximum", max(up_strong), rt["slow_correct_up_strong_max"], 1)
    ck.add("Text slow correct, target up, none/weak", min(up_other), rt["slow_correct_up_other"], 1)
    ck.at_least("Text fast error, target down", min(down), rt["fast_error_down_min"], 1)
    return ck


# ---------------------------------------------------------------------------
# 4. Output
# ---------------------------------------------------------------------------
def display(df: pd.DataFrame, decimals) -> str:
    """Render a table with the rounding used in the chapter."""
    default = df.attrs.get("default_decimals", 3)
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            nd = decimals if isinstance(decimals, int) else decimals.get(col, default)
            out[col] = [fmt(v, nd) for v in out[col]]
    return out.to_string(index=False)


def participant_table(study: Study) -> pd.DataFrame:
    """One row per participant x condition x controller, all measures."""
    frames = []
    for (learning, noise, key), measures in study.per.items():
        frames.append(pd.DataFrame({"participant": np.arange(study.n), "learning": learning,
                                    "noise": noise, "controller": key, **measures}))
    return pd.concat(frames, ignore_index=True)


def figure_data(study: Study):
    """Mean presented level and mean push per trial (the data behind Figures 2 and 3)."""
    trials = np.arange(1, nb.N_TRIALS + 1)
    levels = []
    for (learning, noise, key), series in study.mean_level.items():
        levels.append(pd.DataFrame({"learning": learning, "noise": noise, "controller": key,
                                    "trial": trials, "ability": nb.latent_ability(learning),
                                    "mean_level": series}))
    push = [pd.DataFrame({"learning": learning, "noise": noise, "trial": trials, "mean_push": series})
            for (learning, noise), series in study.mean_push.items()]
    return pd.concat(levels, ignore_index=True), pd.concat(push, ignore_index=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the n-back controller simulation study.")
    parser.add_argument("--outdir", default="results", help="output folder (default: results)")
    parser.add_argument("--participants", type=int, default=nb.N_PARTICIPANTS,
                        help=f"simulated participants per condition (default {nb.N_PARTICIPANTS}; "
                             "a smaller number gives a quick trial run without the self-check)")
    parser.add_argument("--quiet", action="store_true", help="do not print the tables")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    print(f"N-back controller simulation: {args.participants} participants x {nb.N_TRIALS} trials "
          f"x {len(CONDITIONS)} conditions")
    study = run_study(args.participants)

    tables = build_tables(study)
    text = text_statistics(study)
    lines = []
    for name, (df, decimals, title) in tables.items():
        df.to_csv(outdir / f"{name}.csv", index=False)
        lines += ["", title, display(df, decimals)]
    text.to_csv(outdir / "text_statistics.csv", index=False)
    level_distribution_table(study).to_csv(outdir / "level_distribution.csv", index=False)
    participant_table(study).to_csv(outdir / "participant_level_results.csv", index=False)
    levels, push = figure_data(study)
    levels.to_csv(outdir / "figure_data_mean_level.csv", index=False)
    push.to_csv(outdir / "figure_data_mean_push.csv", index=False)

    report = "\n".join(lines).lstrip("\n")
    (outdir / "report.txt").write_text(report + "\n", encoding="utf-8")
    if not args.quiet:
        print("\n" + report)

    ok = True
    if args.participants == nb.N_PARTICIPANTS:
        ck = self_check(study)
        ok = not ck.failed
        print(f"\nSelf-check against the chapter: {ck.total - len(ck.failed)} of {ck.total} values match.")
        for label, got, want, nd in ck.failed:
            print(f"  MISMATCH  {label}: simulated {fmt(got, nd + 2)}, chapter {want}")
        if not ok:
            print("  If only a few values differ in the last digit, check the NumPy version "
                  "(see README.md, 'Reproducibility').")
    else:
        print("\nSelf-check skipped: it applies only to the full run with "
              f"{nb.N_PARTICIPANTS} participants.")
    print(f"Files written to {outdir.resolve()}  ({time.time() - start:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
