"""Static review report and machine-readable release-to-release comparison."""
from collections import Counter
from html import escape
from typing import Any

from .pipeline import verify_with_audit
from .reviews import template


def html_report(release_id, rows, totals):
    pending = [row for row in rows if row["status"] == "review"]
    pending.sort(key=lambda row: (row["score"], row["sample_id"]))
    tiles = "".join(f"<li><strong>{escape(key)}</strong><span>{count}</span></li>"
                    for key, count in totals["statuses"].items())
    table_rows = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in (
            row["sample_id"], f'{row["score"]:.6f}', row["caption"], row["reason"]
        )) + "</tr>" for row in pending[:200]
    )
    reason_rows = "".join(f"<tr><td>{escape(reason)}</td><td>{value}</td></tr>"
                          for reason, value in sorted(totals["reasons"].items()))
    evaluation = totals["evaluation_readiness"]
    split_rows = "".join(
        f"<tr><td>{escape(split)}</td><td>{samples}</td>"
        f"<td>{totals['groups_per_split'][split]}</td>"
        f"<td>{evaluation['visual_families_per_split'][split]}</td></tr>"
        for split, samples in totals["splits"].items()
    )
    warnings = "".join(f"<li>{escape(message)}</li>" for message in totals["split_warnings"])
    isolation = totals["split_isolation"]
    return f"""<!doctype html>
<html lang="en"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PairForge release report</title>
<style>
body{{margin:0 auto;padding:2rem;max-width:65rem;font:16px/1.55 system-ui;color:#112539;background:#f5f8fb}}
h1{{font-size:clamp(2rem, 5vw, 3.4rem);line-height:1.08;margin:.25em 0}}
section{{background:white;padding:1.3rem;margin-top:1rem;border:1px solid #d6e0e9;border-radius:.5rem}}
code{{overflow-wrap:anywhere}} .totals{{list-style:none;padding:0;display:flex;flex-wrap:wrap;gap:1rem}}
.totals li{{display:grid;padding:.75rem 1rem;border-left:3px solid #087e7c;background:#e6f5f4}}
.totals span{{font-size:1.7rem}} table{{border-collapse:collapse;width:100%;text-align:left}}
th,td{{padding:.55rem;border-bottom:1px solid #d6e0e9;overflow-wrap:anywhere}}
a{{color:#065654}} .scroll{{overflow-x:auto}} .eyebrow{{color:#065654;font-weight:bold}}
</style>
<main><p class="eyebrow">PAIRFORGE / DATASET RELEASE</p><h1>Data quality report</h1>
<p>Release <code>{release_id}</code></p>
<section aria-label="Evaluation readiness"><h2>Evaluation readiness</h2>
<p><strong>{escape(evaluation["summary"])}</strong></p></section>
<ul class="totals">{tiles}</ul>
<section><h2>Split coverage</h2>
<p>Visual isolation: {isolation["isolated_rows"]} / {isolation["eligible_rows"]}
({isolation["rate"]:.1%}); initially {isolation["initial_rate"]:.1%} before
reassignment. {isolation["moved_rows"]} eligible rows changed split.</p>
<ul>{warnings}</ul>
<table><thead><tr><th>Split</th><th>Accepted rows</th><th>Visual groups</th><th>Visual families</th></tr></thead>
<tbody>{split_rows}</tbody></table></section>
<section><h2>Review queue</h2>
<p>{len(pending)} pending. Showing up to 200. Scores rank candidates for review.</p>
<p><a href="review-template.csv">Download decision template</a> · <a href="audit.jsonl">Full audit</a></p>
<div class="scroll"><table><thead><tr><th>Sample</th><th>Score</th><th>Caption</th><th>Reason</th></tr></thead>
<tbody>{table_rows}</tbody></table></div></section>
<section><h2>Decision counts</h2><table><thead><tr><th>Reason</th><th>Rows</th></tr></thead>
<tbody>{reason_rows}</tbody></table></section></main></html>
""".encode("utf-8")


def diff_releases(before, after):
    def priority(row):
        return (row["status"] == "accepted", row["status"] == "review", bool(row.get("sample_fingerprint")))

    def by_sample(rows):
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = row["sample_id"]
            if key and (key not in result or priority(row) > priority(result[key])):
                result[key] = row
        return result

    old_info, old_rows = verify_with_audit(before)
    new_info, new_rows = verify_with_audit(after)
    left, right = by_sample(old_rows), by_sample(new_rows)
    fields = ("status", "reason", "caption", "split", "score", "image_sha256", "image_group_id")
    changes = []
    for key in sorted(left.keys() & right.keys()):
        delta = {field: [left[key].get(field), right[key].get(field)]
                 for field in fields if left[key].get(field) != right[key].get(field)}
        if delta:
            changes.append({"sample_id": key, "changes": delta})
    transitions = Counter(
        " → ".join(item["changes"]["status"]) for item in changes
        if "status" in item["changes"]
    )
    return {
        "before": old_info["release_id"], "after": new_info["release_id"],
        "audit_row_count": {"before": old_info["audit_rows"], "after": new_info["audit_rows"]},
        "added": sorted(right.keys() - left.keys()), "removed": sorted(left.keys() - right.keys()),
        "changed_count": len(changes), "status_transitions": dict(transitions), "changed": changes,
    }


def export_review_release(release, sample_ids):
    _, rows = verify_with_audit(release)
    eligible = {row["sample_id"]: row for row in rows if row["status"] in ("accepted", "review")}
    selected = set(sample_ids) if sample_ids else eligible.keys()
    if selected - eligible.keys():
        raise ValueError(f"Samples not available for review: {sorted(selected - eligible.keys())}")
    selected_rows = [row for sample_id, row in eligible.items() if sample_id in selected]
    if any(not row.get("sample_fingerprint") for row in selected_rows):
        raise ValueError("This release does not include sample fingerprints required for review export.")
    return template(selected_rows)
