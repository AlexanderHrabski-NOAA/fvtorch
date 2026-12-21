"""Turn ``results.json`` (and ``ceiling.json``) into scaling plots and ``report.md``.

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
COMMS = ["halo post", "halo wait", "dt reduction"]


def select(results: list[dict], kind: str, impl: str, n: int | None = None) -> list[dict]:
    rows = [r for r in results if r["kind"] == kind and r["impl"] == impl]
    rows = [r for r in rows if n is None or r["n"] == n]
    return sorted(rows, key=lambda r: r["ranks"])


def scaling(rows: list[dict]) -> list[tuple[dict, float, float]]:
    """Rows with speedup and efficiency relative to the smallest rank count."""
    base = rows[0]
    out = []
    for r in rows:
        speedup = base["best"]["ms_step"] / r["best"]["ms_step"]
        out.append((r, speedup, speedup / (r["ranks"] / base["ranks"])))
    return out


def plot_strong(ax, results: list[dict], n: int) -> list[str]:
    lines = [
        f"\n### Strong scaling, {n}x{n}\n",
        "| impl | ranks | ms/step | speedup | efficiency |",
    ]
    lines.append("|---|---|---|---|---|")
    ranks = set()
    for impl in IMPLS:
        rows = select(results, "strong", impl, n)
        if not rows:
            continue
        data = scaling(rows)
        ranks |= {r["ranks"] for r, _, _ in data}
        x, y = [r["ranks"] for r, _, _ in data], [s for _, s, _ in data]
        ax.plot(x, y, "o-", c=COLORS[impl], label=impl)
        lines += [
            f"| {impl} | {r['ranks']} | {r['best']['ms_step']:.2f} | {s:.2f} | {100 * e:.0f}% |"
            for r, s, e in data
        ]
    if ranks:
        lo, hi = min(ranks), max(ranks)
        ax.plot([lo, hi], [1, hi / lo], "k--", lw=0.8, label="ideal")
        ax.set_xticks(sorted(ranks), sorted(ranks), fontsize=7)
    ax.set(title=f"Strong scaling, {n}x{n}", xlabel="ranks", ylabel="speedup")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    return lines


def plot_weak(ax, results: list[dict]) -> list[str]:
    lines = ["\n### Weak scaling\n", "| impl | ranks | grid | ms/step | efficiency |"]
    lines.append("|---|---|---|---|---|")
    ranks = set()
    for impl in IMPLS:
        rows = select(results, "weak", impl)
        if not rows:
            continue
        base = rows[0]["best"]["ms_step"]
        ranks |= {r["ranks"] for r in rows}
        x, y = [r["ranks"] for r in rows], [base / r["best"]["ms_step"] for r in rows]
        ax.plot(x, y, "o-", c=COLORS[impl], label=impl)
        lines += [
            f"| {impl} | {r['ranks']} | {r['n']}² | {r['best']['ms_step']:.2f} | "
            f"{100 * base / r['best']['ms_step']:.0f}% |"
            for r in rows
        ]
    ax.axhline(1, c="k", ls="--", lw=0.8)
    ax.set(title="Weak scaling efficiency", xlabel="ranks", ylabel="t(first) / t(P)", ylim=(0, 1.1))
    ax.set_xscale("log")
    if ranks:
        ax.set_xticks(sorted(ranks), sorted(ranks), fontsize=7)
    ax.legend()
    return lines


def plot_regions(ax, results: list[dict], kind: str, n: int | None, title: str) -> None:
    ticks = []
    for i, impl in enumerate(IMPLS):
        for j, r in enumerate(select(results, kind, impl, n)):
            x = j * (len(IMPLS) + 1) + i
            ticks.append((x, str(r["ranks"])))
            bottom = 0.0
            for reg in REGIONS:
                v = r["best"]["regions"][reg][0]
                color = plt.cm.tab10(REGIONS.index(reg))
                ax.bar(x, v, bottom=bottom, color=color, label=reg if x == 0 else None)
                bottom += v
    ax.set_xticks([x for x, _ in ticks], [t for _, t in ticks], fontsize=6)
    ax.set(title=f"{title}: ms/step by region", xlabel="ranks (bars: cpp, torch, compiled)")
    ax.legend(fontsize=7)


def region_tables(results: list[dict], kind: str, n: int | None) -> list[str]:
    title = f"{kind} {n}x{n}" if n else kind
    header = "| impl | ranks | step | " + " | ".join(REGIONS) + " | comms share |"
    lines = [f"\n### Regions (ms/step, mean over ranks / slowest rank): {title}\n", header]
    lines.append("|---|---|---|" + "---|" * (len(REGIONS) + 1))
    for impl in IMPLS:
        for r in select(results, kind, impl, n):
            reg = r["best"]["regions"]
            cells = " | ".join(f"{reg[k][0]:.2f} / {reg[k][1]:.2f}" for k in REGIONS)
            share = 100 * sum(reg[k][0] for k in COMMS) / reg["step"][0]
            lines.append(
                f"| {impl} | {r['ranks']} | {reg['step'][0]:.2f} | {cells} | {share:.0f}% |"
            )
    return lines


def ceiling_table() -> list[str]:
    path = HERE / "ceiling.json"
    if not path.exists():
        return []
    lines = ["\n### Hardware ceiling: independent serial C++ copies, no communication\n"]
    lines += ["ms/step per copy (mean); the best case for any scaling run on this node.\n"]
    lines += ["| n | copies | ms/step | slowdown |", "|---|---|---|---|"]
    rows = json.loads(path.read_text())
    for n in sorted({r["n"] for r in rows}):
        mine = [r for r in rows if r["n"] == n]
        base = sum(mine[0]["ms_step"]) / len(mine[0]["ms_step"])
        for r in mine:
            t = sum(r["ms_step"]) / len(r["ms_step"])
            lines.append(f"| {n}² | {r['copies']} | {t:.2f} | {t / base:.2f}x |")
    return lines


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    strong_n = sorted({r["n"] for r in results if r["kind"] == "strong"})
    fig, axes = plt.subplots(2, len(strong_n) + 1, figsize=(5 * (len(strong_n) + 1), 8))
    axes = axes.reshape(2, -1)
    lines = []
    for col, n in enumerate(strong_n):
        lines += plot_strong(axes[0, col], results, n)
    lines += plot_weak(axes[0, -1], results)
    plot_regions(axes[1, 0], results, "weak", None, "Weak")
    plot_regions(axes[1, 1], results, "strong", strong_n[-1], f"Strong {strong_n[-1]}²")
    for ax in axes[1, 2:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "scaling.png", dpi=130)

    for n in [*reversed(strong_n), None]:
        lines += region_tables(results, "weak" if n is None else "strong", n)
    lines += ceiling_table()
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
