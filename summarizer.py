import random
from typing import Dict, Sequence, Any


def _best_layer(layer_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any] | None:
    """Return the layer entry with highest weighted F1."""
    if not layer_metrics:
        return None
    return max(layer_metrics, key=lambda m: m.get("f1_weighted", 0.0))


def _span(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return max(values) - min(values)


# ---------------------------------------------------------------------------
# 1. Per-run summary (Results page, Run detail)
# ---------------------------------------------------------------------------


def generate_run_summary(run: Dict[str, Any]) -> str:
    """
    Rich, non-hardcoded summary for a single probing run.

    It looks at:
      * best layer index / F1 / accuracy / ECE
      * shape of the F1 curve across layers
      * how concentrated vs flat performance is
    and then picks from several phrasings so that
    summaries don't feel copy-pasted.
    """
    layer_metrics = run.get("layer_metrics") or []
    best = _best_layer(layer_metrics)
    if not best:
        return "No layerwise metrics are available for this run yet."

    task_label = run.get("task_display_name") or run.get("task_name", "this task")
    model_name = run.get("model_name", "the model")

    best_layer = int(best.get("layer_index", run.get("best_layer", 0)))
    best_f1 = float(best.get("f1_weighted", 0.0))
    best_acc = float(best.get("accuracy", 0.0))
    best_ece = float(best.get("ece", 0.0))

    num_layers = int(run.get("num_layers", len(layer_metrics)))
    num_samples = int(run.get("num_samples", run.get("max_samples", 0)))

    # --- Shape of the F1 curve ------------------------------------------------
    f1_values = [float(m.get("f1_weighted", 0.0)) for m in layer_metrics]
    f1_span = _span(f1_values)

    if num_layers >= 3:
        first = f1_values[0]
        middle = f1_values[num_layers // 2]
        last = f1_values[-1]
    else:
        first = middle = last = best_f1

    if best_layer <= 1:
        depth_sentence = (
            "Most task-relevant signal is already present in the very first layers, "
            "near the input embeddings."
        )
    elif best_layer >= num_layers - 2:
        depth_sentence = (
            "The model needs its deeper layers to tease apart the classes, "
            "suggesting more abstract features are doing the heavy lifting."
        )
    else:
        depth_sentence = (
            "The best probe sits in the middle of the stack, hinting that "
            "intermediate layers strike the best balance between surface form "
            "and abstract semantics."
        )

    if f1_span < 0.04:
        curve_sentence = (
            "Performance is almost flat across depth, so the probe is fairly "
            "robust to which layer we tap into."
        )
    elif f1_span < 0.12:
        curve_sentence = (
            "F1 varies moderately across layers, giving a gentle peak rather than "
            "a sharp spike."
        )
    else:
        curve_sentence = (
            "There is a pronounced peak in the F1 curve – picking the right layer "
            "matters a lot for this configuration."
        )

    if best_ece < 0.03:
        calib_sentence = (
            f"The best layer is very well calibrated (ECE ≈ **{best_ece:.3f}**), "
            "so predicted probabilities closely track empirical frequencies."
        )
    elif best_ece < 0.08:
        calib_sentence = (
            f"Calibration is reasonable (ECE ≈ **{best_ece:.3f}**), meaning "
            "probabilities are usable but not perfect."
        )
    else:
        calib_sentence = (
            f"Calibration is relatively weak (ECE ≈ **{best_ece:.3f}**), "
            "so scores should be interpreted with some caution."
        )

    openings = [
        "Here is the story this run is telling:",
        "Looking at the layerwise profile, we can reconstruct how the probe behaves:",
        "From the metrics we can see how the model internalises the task:",
    ]
    closings = [
        "Altogether, these metrics give a compact fingerprint of how the model encodes the task.",
        "Taken together, this makes a strong, interpretable baseline for the benchmark.",
        "Overall, the run is both easy to explain and easy to compare against future probes.",
    ]

    return (
        f"{random.choice(openings)} For **{model_name}** on **{task_label}**, the best linear "
        f"probe appears at layer **{best_layer}** with weighted F1 ≈ **{best_f1:.3f}** "
        f"and accuracy ≈ **{best_acc:.3f}** over about **{num_samples}** examples. "
        f"{curve_sentence} {depth_sentence} {calib_sentence} "
        f"{random.choice(closings)}"
    )


# ---------------------------------------------------------------------------
# 2. Model comparison summary (Compare page)
# ---------------------------------------------------------------------------


def generate_comparison_summary(
    task_label: str,
    model_a: str,
    metrics_a: Sequence[Dict[str, Any]],
    model_b: str,
    metrics_b: Sequence[Dict[str, Any]],
) -> str:
    """Explain which model wins, where, and by how much."""
    best_a = _best_layer(metrics_a)
    best_b = _best_layer(metrics_b)
    if not best_a or not best_b:
        return (
            "Not enough layerwise metrics are available for a meaningful comparison yet."
        )

    layer_a = int(best_a.get("layer_index", 0))
    layer_b = int(best_b.get("layer_index", 0))
    f1_a = float(best_a.get("f1_weighted", 0.0))
    f1_b = float(best_b.get("f1_weighted", 0.0))
    ece_a = float(best_a.get("ece", 0.0))
    ece_b = float(best_b.get("ece", 0.0))

    diff = f1_a - f1_b
    if abs(diff) < 0.01:
        winner_sentence = (
            f"Both **{model_a}** and **{model_b}** land on almost identical best-layer F1 "
            f"({f1_a:.3f} vs {f1_b:.3f}), so this benchmark does not clearly separate them."
        )
    elif diff > 0:
        winner_sentence = (
            f"Overall, **{model_a}** has a modest edge with best-layer F1 ≈ **{f1_a:.3f}**, "
            f"beating **{model_b}** (≈ **{f1_b:.3f}**) by about **{abs(diff):.3f}**."
        )
    else:
        winner_sentence = (
            f"Overall, **{model_b}** comes out ahead with best-layer F1 ≈ **{f1_b:.3f}**, "
            f"surpassing **{model_a}** (≈ **{f1_a:.3f}**) by roughly **{abs(diff):.3f}**."
        )

    depth_comment = []
    if layer_a != layer_b:
        if layer_a < layer_b:
            depth_comment.append(
                f"**{model_a}** peaks earlier (layer {layer_a}) while **{model_b}** needs a "
                f"deeper layer (layer {layer_b}) to reach its best performance."
            )
        else:
            depth_comment.append(
                f"**{model_b}** finds its best probe earlier (layer {layer_b}), whereas "
                f"**{model_a}** only peaks at layer {layer_a}."
            )

    if ece_a < ece_b - 0.01:
        depth_comment.append(
            f"Calibration is better for **{model_a}** (ECE ≈ {ece_a:.3f} vs {ece_b:.3f}), "
            "so its confidence scores are slightly more trustworthy."
        )
    elif ece_b < ece_a - 0.01:
        depth_comment.append(
            f"Calibration favours **{model_b}** (ECE ≈ {ece_b:.3f} vs {ece_a:.3f}), "
            "even if raw F1 is close."
        )

    flavour = random.choice(
        [
            "Taken together, this comparison highlights architectural differences rather than just raw scores.",
            "So this page effectively serves as an x-ray of how each model allocates capacity across depth.",
            "In other words, the benchmark is sensitive enough to expose where each model stores task-specific information.",
        ]
    )

    details = " ".join(depth_comment) if depth_comment else ""
    return (
        f"Both runs evaluate **{task_label}**, so the comparison purely reflects differences in "
        f"model architecture and representation depth. {winner_sentence} {details} {flavour}"
    )


# ---------------------------------------------------------------------------
# 3. Benchmarks & task-level summaries
# ---------------------------------------------------------------------------


def summarize_benchmarks(rows: Sequence[Dict[str, Any]]) -> str:
    """
    Summarise the global benchmark table.

    `rows` contains entries with keys:
        task_label, model_name, best_f1, best_acc, best_layer, mean_ece
    """
    if not rows:
        return "No benchmark runs have been recorded yet."

    best = max(rows, key=lambda r: r.get("best_f1", 0.0))
    worst = min(rows, key=lambda r: r.get("best_f1", 0.0))

    tasks = {r["task_label"] for r in rows}
    models = {r["model_name"] for r in rows}

    eces = [r.get("mean_ece", 0.0) for r in rows if r.get("mean_ece") is not None]
    avg_ece = sum(eces) / len(eces) if eces else 0.0

    opening = random.choice(
        [
            "So far, the benchmark table paints the following picture:",
            "Looking across all completed runs, the scoreboard currently says:",
            "Aggregating every configuration that has been probed so far:",
        ]
    )

    body = (
        f"The strongest recorded configuration is **{best['model_name']}** on "
        f"**{best['task_label']}**, reaching best-layer F1 ≈ **{best['best_f1']:.3f}**. "
        f"At the lower end, **{worst['model_name']}** on **{worst['task_label']}** achieves "
        f"a best-layer F1 of about **{worst['best_f1']:.3f}**, highlighting either a harder "
        f"task or a less well-matched architecture. "
        f"The table currently covers **{len(tasks)}** distinct tasks and **{len(models)}** "
        f"distinct model architectures. "
        f"Across all entries, the average calibration error (ECE) is around "
        f"**{avg_ece:.3f}**, which gives a rough sense of how trustworthy the probe "
        f"probabilities are on this dashboard."
    )

    closing = random.choice(
        [
            "You can treat this page as a living leaderboard as you iterate on new models and tasks.",
            "As you add more runs, this board will evolve into a compact research log for your probing experiments.",
            "In practice, this makes it very easy to spot which combinations are worth a deeper dive.",
        ]
    )

    return f"{opening} {body} {closing}"


def summarize_task_difficulty(task_label: str, f1_values: Sequence[float]) -> str:
    """Explain whether a task looks easy or hard based on its F1 distribution."""
    if not f1_values:
        return f"No runs have been logged yet for **{task_label}**."

    mean_f1 = sum(f1_values) / len(f1_values)
    spread = _span(f1_values)

    if mean_f1 >= 0.9:
        difficulty = "very easy"
        explanation = (
            "even simple probes on top of frozen encoders already reach high F1."
        )
    elif mean_f1 >= 0.8:
        difficulty = "fairly forgiving"
        explanation = (
            "most model+probe combinations cross the 0.8 F1 mark without much tuning."
        )
    elif mean_f1 >= 0.7:
        difficulty = "moderately challenging"
        explanation = (
            "only the better configurations crack 0.8 F1, so architecture choices matter."
        )
    else:
        difficulty = "clearly hard"
        explanation = (
            "none of the current configurations get close to 0.8 F1, which usually "
            "signals label noise, subtle distinctions, or a mismatch between model and task."
        )

    if spread < 0.05:
        spread_sentence = (
            "Results are tightly clustered, so the task difficulty is intrinsic rather than "
            "driven by model choice."
        )
    elif spread < 0.15:
        spread_sentence = (
            "There is a healthy spread across models, giving room to improve with better architectures."
        )
    else:
        spread_sentence = (
            "Scores are spread very widely, suggesting that some model families are a much better fit than others."
        )

    return (
        f"For **{task_label}**, the current benchmark suggests a **{difficulty}** probing task: "
        f"the average best-layer F1 is about **{mean_f1:.3f}**, and {explanation} "
        f"{spread_sentence}"
    )
