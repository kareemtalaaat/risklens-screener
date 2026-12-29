import hashlib
import io
import re
from html import escape
from pathlib import Path
from string import Template

from src.config import ROOT
from src import report_tables as tables


def values():
    m = tables.read_json("test_metrics.json")
    refs = tables.read_json("test_reference_costs.json")
    n = sum(m[k] for k in ("tp", "fp", "fn", "tn"))
    defaults = m["tp"] + m["fn"]
    model = {"random_forest_tuned": "tuned random forest",
             "lightgbm_tuned": "tuned LightGBM", "logistic": "logistic regression"}[m["selected_model"]]
    p = tables.pct
    money = tables.money
    cost = m["expected_cost_units"]
    nobody = m["reference_cost_review_nobody_units"]
    everybody = m["reference_cost_review_everybody_units"]
    headline = (
        f"**Decision.** The {model} uses a threshold of **{m['threshold']:.2f}**. "
        f"Test PR-AUC is **{m['pr_auc']:.4f}** and ROC-AUC is **{m['roc_auc']:.4f}**."
    )
    calibration = ("Isotonic calibration was applied." if m["calibration_used"] else
                   "Isotonic calibration was not applied after the held-out validation check.")
    policy = (
        f"On {n:,} test accounts the default rate is {p(m['base_rate'])} ({defaults:,} defaults). "
        f"The policy reviews {m['n_reviewed']:,} accounts ({p(m['share_reviewed'])}), "
        f"catches {m['tp']:,} defaults (recall {m['recall']:.3f}) and has precision {m['precision']:.3f}. "
        f"Expected cost is {money(cost)} units ({m['cost_per_account']:.3f} per account). "
        f"Reviewing nobody costs {money(nobody)}, reviewing everybody costs {money(everybody)}, "
        f"and a threshold of 0.50 costs {money(m['cost_at_threshold_0_50_units'])} units "
        f"on the same accounts. {calibration}"
    )
    summary = (
        f"**Test results:** PR-AUC {m['pr_auc']:.4f}, ROC-AUC {m['roc_auc']:.4f}, "
        f"precision {m['precision']:.3f}, recall {m['recall']:.3f}. "
        f"TP {m['tp']:,} / FP {m['fp']:,} / FN {m['fn']:,} / TN {m['tn']:,}. "
        f"Expected cost: {money(cost)} units."
    )
    test_table = (
        "| Metric | Value |\n| --- | --- |\n"
        f"| PR-AUC | {m['pr_auc']:.4f} |\n| ROC-AUC | {m['roc_auc']:.4f} |\n"
        f"| Precision / recall at {m['threshold']:.2f} | {m['precision']:.3f} / {m['recall']:.3f} |\n"
        f"| Confusion matrix | TP {m['tp']:,}, FP {m['fp']:,}, FN {m['fn']:,}, TN {m['tn']:,} |\n"
        f"| Expected cost | {money(cost)} units ({m['cost_per_account']:.3f} per account) |\n"
        f"| Accounts reviewed | {m['n_reviewed']:,} of {n:,} ({p(m['share_reviewed'])}) |"
    )
    cv = m["cv_pr_auc_random_forest"] if m["selected_model"] == "random_forest_tuned" else m["cv_pr_auc_lightgbm"]
    return {
        "headline": headline, "policy": policy, "test_summary": summary, "test_table": test_table,
        "cost_summary": (f"On the same test accounts, the policy saves {money(everybody - cost)} units "
                         f"against reviewing everybody and {money(nobody - cost)} against reviewing nobody."),
        "test_comparison": (f"The selected model's training CV PR-AUC is {cv:.4f}; "
                            f"its test PR-AUC is {m['pr_auc']:.4f}. These estimates use different data."),
        "cv_comparison": (f"The selected model's CV PR-AUC is {cv:.4f} and its test PR-AUC is "
                          f"{m['pr_auc']:.4f}. Tuning can make CV estimates optimistic."),
        "pr_auc": f"{m['pr_auc']:.4f}",
        "sensitivity": tables.sensitivity(), "fairness": tables.fairness(),
        "fairness_groups": tables.fairness_groups(),
        "results_table": tables.results(), "treatment_table": tables.treatment(),
        "selection_paragraph": tables.selection(), "shap": tables.shap(),
        "selection_summary": tables.selection_summary(),
        "segment_table": tables.segment(),
        "segment_finding": tables.segment_finding(),
        "permutation_table": tables.permutation(),
        "permutation_reading": tables.permutation_reading(),
        "paired_table": tables.paired(), "tuning_paragraph": tables.tuning(),
        "search_ranges": tables.search_ranges(), "rule_short": tables.rule_short(),
        "calibration_paragraph": tables.calibration(),
        "data_summary": tables.data_summary(), "data_bullets": tables.data_bullets(),
        "fairness_recommendation": tables.fairness_recommendation(),
        "four_fifths": tables.four_fifths(), "age_reading": tables.age_reading(),
    }


def markdown_documents():
    data = values()
    docs = {}
    for name in ("README.md", "model_selection_report.md"):
        template = (ROOT / "src" / "templates" / name).read_text(encoding="utf-8")
        docs[name] = Template(template).substitute(data)
    return docs


def pdf_bytes(markdown):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.pdfgen import canvas
    from matplotlib import get_data_path

    fonts = Path(get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuBold", str(fonts / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVuBold")
    body = ParagraphStyle("body", fontName="DejaVu", fontSize=9, leading=13, spaceAfter=7, alignment=TA_LEFT)
    title = ParagraphStyle("title", parent=body, fontName="DejaVuBold", fontSize=17, leading=22, spaceAfter=12)
    heading = ParagraphStyle("heading", parent=body, fontName="DejaVuBold", fontSize=12, leading=16, spaceBefore=10)
    cell = ParagraphStyle("cell", parent=body, fontSize=7, leading=10, spaceAfter=0)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)
    code = ParagraphStyle("code", parent=body, fontName="DejaVu", fontSize=7.5, leading=11,
                          leftIndent=10, textColor=colors.HexColor("#333333"))

    def inline(text):
        text = escape(text)
        text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
        return text.replace("`", "")

    story = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("<!--") or line == "---":
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                parts = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+", x) for x in parts):
                    rows.append([Paragraph(inline(x), cell) for x in parts])
                i += 1
            if rows:
                count = len(rows[0])
                widths = ([95, 410] if count == 2 else [505 / count] * count)
                table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5edf4")),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c4cf")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                story.extend([table, Spacer(1, 9)])
            continue
        if line.startswith("```"):
            # A fenced block is its own paragraph. Joining it to the prose around it is what made
            # the limitations and the code block run together in the round-9 PDF.
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(escape(lines[i]))
                i += 1
            i += 1
            story.extend([Paragraph("<br/>".join(block) if block else " ", code), Spacer(1, 7)])
            continue
        if line.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if match:
                target = (ROOT / "report" / match.group(2)).resolve()
                if target.exists():
                    from PIL import Image as PILImage
                    with PILImage.open(target) as img:
                        w, h = img.size
                    width = 505.0
                    story.extend([Image(str(target), width=width, height=width * h / w), Spacer(1, 9)])
            i += 1
            continue
        if line.startswith(("- ", "* ")):
            story.append(Paragraph("&bull; " + inline(line[2:]), bullet))
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            story.append(Paragraph(inline(line.lstrip("# ").strip()), title if level == 1 else heading))
            i += 1
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(
                ("#", "|", "<!--", "```", "![", "- ", "* ")):
            if lines[i].strip() == "---":
                break
            paragraph.append(lines[i].strip())
            i += 1
        story.append(Paragraph(inline(" ".join(paragraph)), body))
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=44, rightMargin=44, topMargin=40, bottomMargin=40, invariant=1,
                            subject="source-sha256:" + hashlib.sha256(markdown.encode("utf-8")).hexdigest())
    doc.build(story, canvasmaker=canvas.Canvas)
    return buffer.getvalue()


def main(args=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(args)
    docs = markdown_documents()
    report = docs["model_selection_report.md"]
    files = {ROOT / name: text.encode("utf-8") for name, text in docs.items()}
    files[ROOT / "report/model_selection_report.md"] = report.encode("utf-8")
    files[ROOT / "report/model_selection_report.pdf"] = pdf_bytes(report)
    stale = []
    for path, content in files.items():
        current = path.read_bytes() if path.exists() else None
        if path.suffix == ".pdf":
            expected = "source-sha256:" + hashlib.sha256(report.encode("utf-8")).hexdigest()
            if current is None or expected.encode() not in current:
                stale.append(str(path.relative_to(ROOT)))
                if not options.check:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
            continue
        if current is not None:
            current = current.replace(b"\r\n", b"\n")
        if current != content:
            stale.append(str(path.relative_to(ROOT)))
            if not options.check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
    if options.check and stale:
        print("Stale documents:", ", ".join(stale))
        raise SystemExit(1)
    print("Documents match outputs." if options.check else "Documents generated from outputs.")


if __name__ == "__main__":
    main()
