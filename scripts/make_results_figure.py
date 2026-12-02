"""Generate docs/assets/results.svg from the frozen result JSONs.

Two panels: grouped bars (FT-main vs B1 vs B0) and FT-minus-B1 deltas
with paper-cluster bootstrap 95% CIs. Pure standard library; the SVG
is deterministic, so CI can verify it with `git diff --exit-code`.
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "evaluation" / "results"
OUT = REPO / "docs" / "assets" / "results.svg"

FT, B1, B0 = "#1d4ed8", "#64748b", "#cbd5e1"
INK, GRID, ZERO = "#0f172a", "#e2e8f0", "#334155"


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def f3(v):
    return str(Decimal(repr(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def f3s(v):  # signed
    q = Decimal(repr(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"+{q}" if q >= 0 else str(q)


def main() -> None:
    tm = load("test_metrics.json")
    hy = load("hypotheses.json")
    corr = load("abstention_correction.json")
    pms = tm["per_model_split"]
    comp = tm["comparisons"]

    def cvs(model):  # corrected citation_valid_share
        return corr["per_model_split"][f"{model}_qtest"]["rules"]["primary"]["citation_valid_share"]

    def abst(model):
        return corr["per_model_split"][f"{model}_qtest"]["rules"]["primary"]["abstain_acc"]

    kf = comp["ft_main_vs_b1_hold"]["keyfact_cov"]
    kf_ci = [kf["ci_low"], kf["ci_high"]]
    abst_ci = [
        corr["hy3_by_halves"]["primary"]["ci_low"],
        corr["hy3_by_halves"]["primary"]["ci_high"],
    ]
    metrics = [
        (
            "format_valid",
            pms["ft_main_qtest"]["format_valid"],
            pms["b1_qtest"]["format_valid"],
            pms["b0_qtest"]["format_valid"],
            hy["HY1"]["format_valid_improvement_ci"],
            None,
        ),
        ("citation_valid_share †", cvs("ft_main"), cvs("b1"), cvs("b0"), None, None),
        ("abstain_acc †", abst("ft_main"), abst("b1"), abst("b0"), abst_ci, None),
        (
            "answer_f1",
            pms["ft_main_qtest"]["answer"]["answer_f1"],
            pms["b1_qtest"]["answer"]["answer_f1"],
            pms["b0_qtest"]["answer"]["answer_f1"],
            hy["HY2"]["answer_f1_delta_ci"],
            None,
        ),
        (
            "keyfact_cov (HOLD)",
            pms["ft_main_hold"]["keyfacts"]["keyfact_cov"],
            pms["b1_hold"]["keyfacts"]["keyfact_cov"],
            pms["b0_hold"]["keyfacts"]["keyfact_cov"],
            kf_ci,
            kf["point"],
        ),
    ]

    W, H = 920, 470
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">'
    ]
    s.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    s.append(
        f'<text x="24" y="30" font-size="16" font-weight="bold" fill="{INK}">'
        "DocMind-FT vs prompting baseline (B1) and raw base model (B0)</text>"
    )
    s.append(
        f'<text x="24" y="50" font-size="11.5" fill="{INK}">'
        "Q-TEST unless noted; † = corrected abstention scorer (post-hoc). "
        "CIs: paper-cluster bootstrap, 95%.</text>"
    )

    # left panel: grouped bars
    x0, y0, pw, ph = 50, 80, 500, 300
    for gy in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y0 + ph * (1 - gy)
        s.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        s.append(
            f'<text x="{x0 - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="{INK}">{gy:.2f}</text>'
        )
    gw = pw / len(metrics)
    bw = 22
    for i, (name, ft, b1, b0, _ci, _d) in enumerate(metrics):
        cx = x0 + gw * i + gw / 2
        for j, (v, color) in enumerate(((ft, FT), (b1, B1), (b0, B0))):
            bx = cx + (j - 1) * (bw + 3) - bw / 2
            bh = ph * v
            s.append(
                f'<rect x="{bx:.1f}" y="{y0 + ph - bh:.1f}" width="{bw}" '
                f'height="{bh:.1f}" fill="{color}"/>'
            )
            s.append(
                f'<text x="{bx + bw / 2:.1f}" y="{y0 + ph - bh - 4:.1f}" font-size="9.5" '
                f'text-anchor="middle" fill="{INK}">{f3(v)}</text>'
            )
        s.append(
            f'<text x="{cx:.1f}" y="{y0 + ph + 18}" font-size="11" text-anchor="middle" '
            f'fill="{INK}">{name}</text>'
        )
    for j, (label, color) in enumerate((("FT-main", FT), ("B1", B1), ("B0", B0))):
        lx = x0 + j * 90
        s.append(f'<rect x="{lx}" y="{y0 + ph + 34}" width="12" height="12" fill="{color}"/>')
        s.append(
            f'<text x="{lx + 17}" y="{y0 + ph + 45}" font-size="11" fill="{INK}">{label}</text>'
        )

    # right panel: deltas vs B1 with CIs
    dx0, dw = 610, 280
    lo, hi = -0.2, 0.9
    s.append(
        f'<text x="{dx0}" y="{y0 - 8}" font-size="12" font-weight="bold" fill="{INK}">'
        "FT - B1 (95% CI)</text>"
    )

    def dx(v):
        return dx0 + dw * (v - lo) / (hi - lo)

    for gv in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8):
        s.append(
            f'<line x1="{dx(gv):.1f}" y1="{y0}" x2="{dx(gv):.1f}" y2="{y0 + ph}" stroke="{GRID}"/>'
        )
        s.append(
            f'<text x="{dx(gv):.1f}" y="{y0 + ph + 18}" font-size="10" text-anchor="middle" '
            f'fill="{INK}">{gv:+.1f}</text>'
        )
    s.append(
        f'<line x1="{dx(0):.1f}" y1="{y0}" x2="{dx(0):.1f}" y2="{y0 + ph}" '
        f'stroke="{ZERO}" stroke-width="1.4"/>'
    )
    s.append(
        f'<line x1="{dx(0.05):.1f}" y1="{y0}" x2="{dx(0.05):.1f}" y2="{y0 + ph}" '
        f'stroke="#dc2626" stroke-dasharray="4 3"/>'
    )
    s.append(
        f'<text x="{dx(0.05) + 4:.1f}" y="{y0 + 12}" font-size="9.5" '
        f'fill="#dc2626">HY2 bar +0.05</text>'
    )
    short = ["format", "citation †", "abstain †", "answer_f1", "keyfact"]
    for i, (_name, ft, b1, _b0, ci, d_override) in enumerate(metrics):
        cy = y0 + ph * (i + 0.5) / len(metrics)
        d = d_override if d_override is not None else ft - b1
        s.append(
            f'<text x="{dx0 - 8}" y="{cy + 4:.1f}" font-size="10.5" text-anchor="end" '
            f'fill="{INK}">{short[i]}</text>'
        )
        if ci:
            s.append(
                f'<line x1="{dx(ci[0]):.1f}" y1="{cy:.1f}" x2="{dx(ci[1]):.1f}" '
                f'y2="{cy:.1f}" stroke="{FT}" stroke-width="2"/>'
            )
            for e in ci:
                s.append(
                    f'<line x1="{dx(e):.1f}" y1="{cy - 5:.1f}" x2="{dx(e):.1f}" '
                    f'y2="{cy + 5:.1f}" stroke="{FT}" stroke-width="2"/>'
                )
            label_x = dx(ci[1]) + 7
        else:
            label_x = dx(d) + 8
        s.append(f'<circle cx="{dx(d):.1f}" cy="{cy:.1f}" r="4" fill="{FT}"/>')
        s.append(
            f'<text x="{label_x:.1f}" y="{cy + 4:.1f}" font-size="10" fill="{INK}">{f3s(d)}</text>'
        )

    s.append(
        f'<text x="24" y="{H - 14}" font-size="10.5" fill="{INK}">'
        "Generated by scripts/make_results_figure.py from evaluation/results/*.json. "
        "HY2, HY3 (over-refusal), HY4 and HY6 were refuted as pre-registered; see README.</text>"
    )
    s.append("</svg>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(s) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
