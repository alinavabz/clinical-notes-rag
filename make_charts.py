"""Charts for the README, saved to docs/.

  python make_charts.py redaction    # docs/redaction.png, from data/redaction_eval.json
  python make_charts.py results      # docs/extraction_accuracy.png and docs/rag_chunk_size.png,
                                     # from eval/results.json (run eval.py first)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path("docs")
SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: fixed order
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
})


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=TEXT)


def save(fig, name):
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / name, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Wrote {DOCS / name}")


def redaction_chart():
    data = json.loads(Path("data/redaction_eval.json").read_text())
    settings = [
        ("before_keyword_filters_only", "Before:\nspaCy + filters"),
        ("scispacy_drug_protection", "+ scispaCy\ndrug protection"),
        ("scispacy_and_care_site_orgs_only", "+ care-site\norgs only (final)"),
    ]
    labels = [label for _, label in settings]
    survival = [data[key]["med_survival_pct"] for key, _ in settings]
    redacted = [data[key]["entities_redacted"] for key, _ in settings]
    leaked = [data[key]["identifiers_leaked"] for key, _ in settings]

    # Two measures on different scales get two panels, never a second y-axis.
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    bars = left.bar(labels, survival, color=SERIES[0], width=0.55)
    label_bars(left, bars, lambda v: f"{v:.0f}%")
    left.set_ylim(0, 112)
    left.set_title("Drug mentions surviving redaction\n(10 reference notes)", loc="left", fontsize=10)
    left.set_yticks([0, 25, 50, 75, 100])
    left.set_yticklabels([f"{t}%" for t in [0, 25, 50, 75, 100]])

    bars = right.bar(labels, redacted, color=SERIES[0], width=0.55)
    label_bars(right, bars, lambda v: f"{v:.0f}")
    right.set_ylim(0, max(redacted) * 1.15)
    right.set_title("Entities redacted\n(200 notes)", loc="left", fontsize=10)

    for ax in (left, right):
        ax.tick_params(axis="x", length=0)
    leaks = ", ".join(f"{n}" for n in leaked)
    fig.text(0.01, -0.04, f"Identifiers leaked on the reference notes, per setting: {leaks}. "
             "The final setting keeps one employer name.", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    save(fig, "redaction.png")


def grouped_bars(ax, groups, series, values, fmt):
    """values[s][g]: one bar per series inside each group."""
    width = 0.8 / len(series)
    for s, name in enumerate(series):
        xs = [g + (s - (len(series) - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, values[s], width * 0.92, color=SERIES[s], label=name)
        label_bars(ax, bars, fmt)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))


def results_charts(path="eval/results.json", out_prefix=""):
    r = json.loads(Path(path).read_text())
    pct = lambda v: f"{v:.0%}"  # noqa: E731
    if "extraction" in r:
        extraction_chart(r["extraction"], pct, out_prefix)
    else:
        print("No extraction results yet; skipping extraction_accuracy.png")
    if "rag" in r:
        rag_chart(r["rag"], pct, out_prefix)
    else:
        print("No RAG results yet; skipping rag_chunk_size.png")


def labeled_count(path="eval/labels.csv"):
    lines = [l for l in open(path) if l.strip() and not l.startswith("#")]
    return sum(1 for l in lines[1:] if not l.upper().startswith("EXAMPLE"))


def extraction_chart(ext, pct, out_prefix=""):
    methods = [("rules_llm", "Rules + LLM"), ("llm_only", "LLM only"), ("spacy", "spaCy baseline")]
    fields = [("diagnosis", "Diagnosis"), ("procedure", "Procedure"),
              ("medications", "Medications\n(F1)"), ("body_part", "Body part"), ("overall", "Overall")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    grouped_bars(ax, [f for _, f in fields], [m for _, m in methods],
                 [[ext[m][f] for f, _ in fields] for m, _ in methods], pct)
    ax.set_title(f"Extraction accuracy on {labeled_count()} hand-labeled notes", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, out_prefix + "extraction_accuracy.png")


def rag_chart(rag, pct, out_prefix=""):
    sizes = sorted(rag, key=int)
    metrics = [("hit_rate_at_5", "Hit rate@5"), ("judge_accuracy", "LLM-judge accuracy")]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    grouped_bars(ax, [m for _, m in metrics], [f"{s} tokens" for s in sizes],
                 [[rag[s][k] for k, _ in metrics] for s in sizes], pct)
    first = rag[sizes[0]]
    ax.set_title(f"RAG by chunk size ({first['questions']:.0f} questions; hit rate over the "
                 f"{first['answerable_questions']:.0f} answerable)", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, out_prefix + "rag_chunk_size.png")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "redaction"
    {"redaction": redaction_chart, "results": results_charts}[which]()
