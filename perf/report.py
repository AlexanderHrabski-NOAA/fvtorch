"""Turn ``results.json`` into scaling plots and a markdown summary.

uv run python perf/report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
IMPLS = ["cpp", "torch", "torch-compiled"]
COLORS = {"cpp": "#1b6ca8", "torch": "#d95f02", "torch-compiled": "#1b9e77"}
REGIONS = ["tendency", "halo post", "halo wait", "dt reduction", "other"]


def select(results: list[dict], kind: str, impl: str, n: int | None = None) -> list[dict]:
    rows = [r for r in results if r["kind"] == kind and r["impl"] == impl]
    rows = [r for r in rows if n is None or r["n"] == n]
    return sorted(rows, key=lambda r: r["ranks"])


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    lines = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for col, n in enumerate((256, 1024)):
        ax = axes[0, col]
        for impl in IMPLS:
            rows = select(results, "strong", impl, n)
            if not rows:
                continue
            t1 = rows[0]["best"]["ms_step"]
            p = [r["ranks"] for r in rows]
            ax.plot(p, [t1 / r["best"]["ms_step"] for r in rows], "o-", c=COLORS[impl], label=impl)
            lines += (
                [
                    f"\n### Strong scaling, {n}x{n}\n",
                    "| impl | ranks | ms/step | speedup | efficiency |",
                    "|---|---|---|---|---|",
                ]
                if impl == IMPLS[0]
                else []
            )
            for r in rows:
                speedup = t1 / r["best"]["ms_step"]
                lines.append(
                    f"| {impl} | {r['ranks']} | {r['best']['ms_step']:.2f} | {speedup:.2f} | "
                    f"{100 * speedup / r['ranks']:.0f}% |"
                )
        ax.plot([1, 8], [1, 8], "k--", lw=0.8, label="ideal")
        ax.set(
            title=f"Strong scaling, {n}x{n}",
            xlabel="ranks",
            ylabel="speedup",
            xscale="log",
            yscale="log",
        )
        ax.set_xticks([1, 2, 4, 8], [1, 2, 4, 8])
        ax.legend()

    ax = axes[0, 2]
    lines += [
        "\n### Weak scaling, 256x256 cells per rank\n",
        "| impl | ranks | grid | ms/step | efficiency |",
        "|---|---|---|---|---|",
    ]
    for impl in IMPLS:
        rows = select(results, "weak", impl)
        t1 = rows[0]["best"]["ms_step"]
        ax.plot(
            [r["ranks"] for r in rows],
            [t1 / r["best"]["ms_step"] for r in rows],
            "o-",
            c=COLORS[impl],
            label=impl,
        )
        lines += [
            f"| {impl} | {r['ranks']} | {r['n']}² | {r['best']['ms_step']:.2f} | "
            f"{100 * t1 / r['best']['ms_step']:.0f}% |"
            for r in rows
        ]
    ax.axhline(1, c="k", ls="--", lw=0.8)
    ax.set(
        title="Weak efficiency, 256² cells/rank",
        xlabel="ranks",
        ylabel="t(1) / t(P)",
        xscale="log",
        ylim=(0, 1.1),
    )
    ax.set_xticks([1, 2, 4, 8], [1, 2, 4, 8])
    ax.legend()

    # Stacked per-region time (mean over ranks) for the weak runs and the 1024² strong runs.
    for ax, kind, n, title in (
        (axes[1, 0], "weak", None, "Weak"),
        (axes[1, 1], "strong", 1024, "Strong 1024²"),
    ):
        labels = []
        for i, impl in enumerate(IMPLS):
            rows = select(results, kind, impl, n)
            for j, r in enumerate(rows):
                x = j * (len(IMPLS) + 1) + i
                labels.append((x, f"{r['ranks']}"))
                bottom = 0.0
                for reg in REGIONS:
                    v = r["best"]["regions"][reg][0]
                    ax.bar(
                        x,
                        v,
                        bottom=bottom,
                        color=plt.cm.tab10(REGIONS.index(reg)),
                        label=reg if (i == 0 and j == 0) else None,
                    )
                    bottom += v
        ax.set_xticks([x for x, _ in labels], [t for _, t in labels])
        ax.set(
            title=f"{title}: ms/step by region",
            xlabel="ranks (bars: cpp, torch, compiled)",
            ylabel="ms (mean over ranks)",
        )
        ax.legend(fontsize=7)
    axes[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "scaling.png", dpi=130)

    # Region tables.
    for kind, n in (("strong", 1024), ("strong", 256), ("weak", None)):
        title = f"{kind} {n}x{n}" if n else "weak 256² per rank"
        lines += [
            f"\n### Regions (ms/step, mean over ranks / slowest rank): {title}\n",
            "| impl | ranks | step | " + " | ".join(REGIONS) + " |",
            "|---|---|---|" + "---|" * len(REGIONS),
        ]
        for impl in IMPLS:
            for r in select(results, kind, impl, n):
                reg = r["best"]["regions"]
                cells = " | ".join(f"{reg[k][0]:.2f} / {reg[k][1]:.2f}" for k in REGIONS)
                lines.append(f"| {impl} | {r['ranks']} | {reg['step'][0]:.2f} | {cells} |")
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
