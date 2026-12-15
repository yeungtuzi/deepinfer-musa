"""Render upstream-style Prefill & Decode Pareto PNG charts from 8-GPU MUSA sweep JSON(s)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

LINE_COLOR = "#2a6fd6"
SUBTITLE_COLOR = "#666666"

_PREFILL_OFFSETS: dict[int, tuple[tuple[int, int], str]] = {
    8: ((9, -6), "left"),
    16: ((9, -4), "left"),
    32: ((9, -3), "left"),
    64: ((0, 10), "center"),
    128: ((0, 10), "center"),
    192: ((-10, 10), "right"),
    256: ((0, -14), "center"),
}

_DECODE_BASE_OFFSETS: dict[int, tuple[tuple[int, int], str]] = {
    256: ((-8, -14), "right"),
    192: ((6, -12), "left"),
    128: ((6, -12), "left"),
    64: ((6, -12), "left"),
    32: ((6, -12), "left"),
    16: ((6, -11), "left"),
    8: ((6, -11), "left"),
    1: ((0, 8), "center"),
}

_DECODE_N3_OFFSETS: dict[int, tuple[tuple[int, int], str]] = {
    256: ((-10, 8), "right"),
    192: ((0, -14), "center"),
    128: ((-8, -13), "right"),
    64: ((7, 6), "left"),
    32: ((7, 7), "left"),
    16: ((7, 6), "left"),
    8: ((-6, -13), "right"),
    1: ((-4, 9), "right"),
}


def _render_multi_pareto_chart(
    series: list[dict[str, Any]],
    *,
    title: str,
    subtitle: str,
    xlabel: str,
    ylabel: str,
    model_line: str,
    label_note: str,
    out_path: Path,
    legend_loc: str = "upper right",
) -> None:
    """Draw one or more throughput-vs-latency Pareto curves in DeepInfer style."""
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    max_x = 0.0
    max_y = 0.0

    for s in series:
        xs: list[float] = s["xs"]
        ys: list[float] = s["ys"]
        labels: list[str] = s["labels"]
        offsets: list[tuple[tuple[int, int], str]] = s["offsets"]
        color: str = s["color"]
        marker: str = s.get("marker", "o")
        linestyle: str = s.get("linestyle", "-")
        linewidth: float = float(s.get("linewidth", 2.0))
        markersize: float = float(s.get("markersize", 6.5))
        alpha: float = float(s.get("alpha", 1.0))
        zorder: int = int(s.get("zorder", 3))
        annotate_mask: list[bool] = s.get("annotate_mask", [True] * len(xs))

        max_x = max(max_x, max(xs))
        max_y = max(max_y, max(ys))
        ax.plot(
            xs,
            ys,
            marker=marker,
            markersize=markersize,
            linestyle=linestyle,
            linewidth=linewidth,
            color=color,
            alpha=alpha,
            label=s["name"],
            zorder=zorder,
        )
        for x, y, label, (xytext, ha), show in zip(xs, ys, labels, offsets, annotate_mask, strict=True):
            if not show or not label:
                continue
            ax.annotate(
                label,
                (x, y),
                textcoords="offset points",
                xytext=xytext,
                ha=ha,
                fontsize=9.2,
                fontweight="bold" if s.get("bold_labels") else "normal",
                color=color,
                zorder=zorder + 1,
            )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(subtitle, fontsize=10.5, color=SUBTITLE_COLOR, loc="left", pad=12)
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.055, ha="left")
    ax.set_xlim(left=0, right=max_x * 1.12)
    ax.set_ylim(bottom=0, top=max_y * 1.16)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if len(series) > 1 or series[0].get("show_legend", False):
        ax.legend(loc=legend_loc, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#dddddd", fontsize=9.8)
    fig.text(0.5, 0.044, model_line, ha="center", fontsize=10.8, color=SUBTITLE_COLOR)
    fig.text(0.5, 0.012, label_note, ha="center", fontsize=9.6, color=SUBTITLE_COLOR)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path.resolve()}")
    for s in series:
        print(f"  [{s['name']}] ({len(s['xs'])} points)")
        for x, y, label in zip(s["xs"], s["ys"], s["labels"], strict=True):
            print(f"    {label:>10}  x={x:10.2f}  y={y:12.2f}")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["rows"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=None, type=Path, help="Single sweep JSON (legacy compatible)")
    parser.add_argument("--baseline", default=Path("notes/sweep_mm_n0.json"), type=Path, help="No-DSpark baseline JSON")
    parser.add_argument("--n3", default=Path("notes/sweep_mm_n3.json"), type=Path, help="DSpark nextn=3 JSON")
    parser.add_argument("--n3_varlen", default=Path("notes/sweep_mm_n3_varlen.json"), type=Path, help="DSpark nextn=3 varlen JSON")
    parser.add_argument("--n5_varlen", default=Path("notes/sweep_mm_n5_varlen.json"), type=Path, help="DSpark nextn=5 varlen JSON")
    parser.add_argument("--out_dir", default=Path("doc/images"), type=Path)
    args = parser.parse_args()

    if args.json is not None:
        base_rows = _load_rows(args.json)
        n3_rows = _load_rows(args.n3) if args.n3.exists() else None
        n3v_rows = _load_rows(args.n3_varlen) if args.n3_varlen.exists() else None
        n5v_rows = _load_rows(args.n5_varlen) if args.n5_varlen.exists() else None
    else:
        base_path = args.baseline if args.baseline.exists() else Path("notes/bench_bs_sweep.json")
        base_rows = _load_rows(base_path)
        n3_rows = _load_rows(args.n3) if args.n3.exists() else None
        n3v_rows = _load_rows(args.n3_varlen) if args.n3_varlen.exists() else None
        n5v_rows = _load_rows(args.n5_varlen) if args.n5_varlen.exists() else None

    # 1. Prefill Pareto chart (shows baseline + DSpark n=3 parity)
    prefill_series: list[dict[str, Any]] = []
    pb = sorted((r for r in base_rows if int(r["bs_total"]) >= 8), key=lambda r: int(r["bs_total"]))
    has_dspark = n3_rows is not None
    prefill_series.append(
        {
            "name": "No DSpark (nextn=0, MegaMoE)" if has_dspark else "MUSA MegaMoE",
            "xs": [float(r["prefill_ms"]) for r in pb],
            "ys": [float(r["prefill_agg_tok_s"]) for r in pb],
            "labels": [f"{int(r['prefill_tokens_total']):,}" for r in pb],
            "offsets": [_PREFILL_OFFSETS.get(int(r["bs_total"]), ((0, 10), "center")) for r in pb],
            "color": "#64748b" if has_dspark else LINE_COLOR,
            "marker": "s" if has_dspark else "o",
            "linestyle": "--" if has_dspark else "-",
            "linewidth": 1.8 if has_dspark else 2.2,
            "annotate_mask": [not has_dspark or int(r["bs_total"]) in (8, 32, 128, 256) for r in pb],
        }
    )
    if n3_rows is not None:
        pn3 = sorted((r for r in n3_rows if int(r["bs_total"]) >= 8), key=lambda r: int(r["bs_total"]))
        prefill_series.append(
            {
                "name": "DSpark (nextn=3 + DFlash MegaMoE)",
                "xs": [float(r["prefill_ms"]) for r in pn3],
                "ys": [float(r["prefill_agg_tok_s"]) for r in pn3],
                "labels": [f"{int(r['prefill_tokens_total']):,}" for r in pn3],
                "offsets": [
                    ((-9, 7), "right")
                    if int(r["bs_total"]) == 16
                    else ((0, -15), "center")
                    if int(r["bs_total"]) in (64, 192)
                    else ((-6, 9), "right")
                    for r in pn3
                ],
                "color": LINE_COLOR,
                "marker": "o",
                "linestyle": "-",
                "linewidth": 2.2,
                "bold_labels": True,
                "annotate_mask": [int(r["bs_total"]) in (16, 64, 192, 256) for r in pn3],
            }
        )

    _render_multi_pareto_chart(
        prefill_series,
        title="Prefill: Non-cached Input Throughput vs. Latency (MUSA)",
        subtitle="8× MTT S5000 (mp_31) | DP8 EP8 | 384+32 experts | input_len 1,024 | realistic prompts",
        xlabel="Latency (ms / prefill batch)",
        ylabel="Non-cached Input Throughput (tokens/s, 8-GPU agg)",
        model_line="DeepSeek V4.1 Flash (MUSA Round 13 MegaMoE + DSpark)",
        label_note="Point labels: total prefill tokens across 8 GPUs (BS = 8..256 × 1,024); BS=1 8K prefill ~3.31K–3.34K tok/s",
        out_path=args.out_dir / "musa_prefill_pareto.png",
        legend_loc="lower right",
    )

    # 2. Decode Pareto chart (Baseline vs DSpark curves)
    decode_series: list[dict[str, Any]] = []
    db = sorted(base_rows, key=lambda r: int(r["bs_total"]), reverse=True)
    decode_series.append(
        {
            "name": "No DSpark Baseline (nextn=0, R12 MegaMoE)",
            "xs": [float(r["per_req_tok_s"]) for r in db],
            "ys": [float(r["decode_agg_tok_s"]) for r in db],
            "labels": [f"BS={int(r['bs_total'])}" for r in db],
            "offsets": [_DECODE_BASE_OFFSETS.get(int(r["bs_total"]), ((0, -12), "center")) for r in db],
            "color": "#64748b",
            "marker": "s",
            "linestyle": "--",
            "linewidth": 1.8,
            "markersize": 5.5,
            "zorder": 2,
            "annotate_mask": [int(r["bs_total"]) in (256, 128, 32, 1) for r in db],
        }
    )

    if n3_rows is not None:
        dn3 = sorted(n3_rows, key=lambda r: int(r["bs_total"]), reverse=True)
        decode_series.append(
            {
                "name": "DSpark nextn=3 (varlen=0, DFlash MegaMoE)",
                "xs": [float(r["per_req_tok_s"]) for r in dn3],
                "ys": [float(r["decode_agg_tok_s"]) for r in dn3],
                "labels": [f"BS={int(r['bs_total'])}" for r in dn3],
                "offsets": [_DECODE_N3_OFFSETS.get(int(r["bs_total"]), ((6, 6), "left")) for r in dn3],
                "color": LINE_COLOR,
                "marker": "o",
                "linestyle": "-",
                "linewidth": 2.3,
                "markersize": 6.5,
                "bold_labels": True,
                "zorder": 4,
                "annotate_mask": [int(r["bs_total"]) in (1, 16, 32, 64) for r in dn3],
            }
        )

    if n3v_rows is not None:
        dn3v = sorted(n3v_rows, key=lambda r: int(r["bs_total"]), reverse=True)
        decode_series.append(
            {
                "name": "DSpark nextn=3 + MTP_VARLEN=1 (peak BS=256: 1,389 tok/s)",
                "xs": [float(r["per_req_tok_s"]) for r in dn3v],
                "ys": [float(r["decode_agg_tok_s"]) for r in dn3v],
                "labels": [f"BS={int(r['bs_total'])}" for r in dn3v],
                "offsets": [
                    ((4, 10), "left") if int(r["bs_total"]) == 256 else ((6, 8), "left")
                    for r in dn3v
                ],
                "color": "#0d9488",
                "marker": "^",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 6.5,
                "bold_labels": True,
                "zorder": 5,
                "annotate_mask": [int(r["bs_total"]) in (256, 8) for r in dn3v],
            }
        )

    if n5v_rows is not None:
        dn5v = sorted(n5v_rows, key=lambda r: int(r["bs_total"]), reverse=True)
        decode_series.append(
            {
                "name": "DSpark nextn=5 + MTP_VARLEN=1 (peak BS=128/192: +38%/+24%)",
                "xs": [float(r["per_req_tok_s"]) for r in dn5v],
                "ys": [float(r["decode_agg_tok_s"]) for r in dn5v],
                "labels": [f"BS={int(r['bs_total'])}" for r in dn5v],
                "offsets": [
                    ((8, 7), "left") if int(r["bs_total"]) in (128, 192) else ((-6, -12), "right")
                    for r in dn5v
                ],
                "color": "#d95f02",
                "marker": "D",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 6.0,
                "bold_labels": True,
                "zorder": 6,
                "annotate_mask": [int(r["bs_total"]) in (128, 192) for r in dn5v],
            }
        )

    _render_multi_pareto_chart(
        decode_series,
        title="Decode: Output Throughput vs. Interactivity (MUSA — No DSpark vs. DSpark)",
        subtitle="8× MTT S5000 (mp_31) | DP8 EP8 | Main + DFlash MXFP4 MegaMoE + MUSA Graph | realistic prompts",
        xlabel="Per-User Speed (tokens/s/user)",
        ylabel="Output Throughput (tokens/s, 8-GPU agg)",
        model_line="DeepSeek V4.1 Flash (MUSA Round 13 MegaMoE + DSpark + MTP_VARLEN)",
        label_note="Point labels: total concurrent requests across 8 GPUs (BS = 1..256); DSpark gains +55.8% at BS=1 and +10.3%..+37.9% at peak",
        out_path=args.out_dir / "musa_decode_pareto.png",
    )


if __name__ == "__main__":
    main()
