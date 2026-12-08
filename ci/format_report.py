#!/usr/bin/env python3

import argparse
import json
import re
import sys
from pathlib import Path

DRIVER_ORDER = ("pocl", "rusticl", "clvk")
MAX_FULL_TABLE_ROWS = 500
MAX_COMMENT_CHARS = 60000

JOB_NAME_RE = re.compile(r"^Run Tests \(([^)]+)\)$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
REPO_URL_FROM_RUN_RE = re.compile(r"^(https?://[^/]+/[^/]+/[^/]+)/actions/runs/\d+")


def md_code(text):
    cleaned = str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    if "`" in cleaned:
        return f"`` {cleaned} ``"
    return f"`{cleaned}`"


def md_text(text):
    return (
        str(text)
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "\\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def extract_repo_url(repo_url=None, run_url=None):
    if repo_url:
        return repo_url.rstrip("/")
    if run_url:
        match = REPO_URL_FROM_RUN_RE.match(run_url)
        if match:
            return match.group(1)
    return None


def format_commit_link(sha, repo_url):
    code = md_code(sha)
    if repo_url and SHA_RE.fullmatch(str(sha)):
        return f"[{code}]({repo_url}/commit/{sha})"
    return code


def format_status(status, colored=False, emphasized=False, crashed=False, is_error=False):
    if status == "pass":
        if emphasized:
            return "✅ **PASS**"
        return "🟢 pass" if colored else "pass"
    if status == "fail":
        if emphasized:
            return "❌ **FAIL**"
        return "🔴 fail" if colored else "fail"
    if status == "skip":
        if emphasized:
            return "🟡 **SKIP**"
        return "⚪ skip" if colored else "skip"
    if status == "new":
        return "🆕 _new_"
    if status == "removed":
        return "➖ **REMOVED**"
    if status == "ok":
        return "🟢 ok" if colored else "ok"
    if status in ("n/a", "not_run"):
        return "_n/a_"
    if status in ("binary_not_in_base", "tests_not_in_base"):
        return "🆕 _not in base_"
    if status == "base error":
        return "⚠️ _base error_"
    text = md_text(status)
    if crashed or str(status).startswith("crash ("):
        return f"💥 **{text}**" if emphasized else f"💥 {text}"
    if is_error:
        return f"❌ **{text}**" if emphasized else f"⚠️ {text}"
    return f"**{text}**" if emphasized else text


def format_subtest(subtest, changed=False, removed=False):
    cell = md_code(subtest)
    if removed:
        return f"~~{cell}~~"
    if changed:
        return f"**{cell}**"
    return cell


def sort_reports(reports):
    order_map = {name: idx for idx, name in enumerate(DRIVER_ORDER)}
    return sorted(
        reports,
        key=lambda r: (
            order_map.get(r.get("driver", ""), len(DRIVER_ORDER)),
            r.get("driver", ""),
        ),
    )


def find_run_step_number(job):
    for step in job.get("steps") or []:
        if isinstance(step, dict) and step.get("name") == "Run and Compare OpenCL-CTS":
            return step.get("number")
    return None


def parse_jobs_metadata(jobs_json_path):
    path = Path(jobs_json_path)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    jobs = raw.get("jobs", []) if isinstance(raw, dict) else raw
    if not isinstance(jobs, list):
        return {}

    driver_jobs = {}
    for job in jobs:
        if not isinstance(job, dict):
            continue
        match = JOB_NAME_RE.match(job.get("name", ""))
        if not match:
            continue
        driver = match.group(1)
        driver_jobs[driver] = {
            "job_name": job["name"],
            "job_url": job.get("html_url"),
            "step_number": find_run_step_number(job),
        }
    return driver_jobs


def get_job_step_url(driver_info):
    if not driver_info or not driver_info.get("job_url"):
        return None
    step_num = driver_info.get("step_number")
    if step_num is not None:
        return f"{driver_info['job_url']}#step:{step_num}:1"
    return driver_info["job_url"]


def render_table(headers, alignments, rows, max_rows=None):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    visible_rows = rows if max_rows is None else rows[:max_rows]
    for row in visible_rows:
        lines.append("| " + " | ".join(row) + " |")
    omitted = len(rows) - len(visible_rows)
    if omitted > 0:
        lines.append("")
        lines.append(
            f"_... and {omitted} more item(s) omitted. Check the workflow run logs for the full output._"
        )
    return "\n".join(lines)


def build_header_lines(ordered, head_sha_override, run_url, repo_url, workflow_conclusion):
    lines = ["### OpenCL-CTS CI Test Results", ""]
    base_sha = next((r.get("base_sha") for r in ordered if r.get("base_sha")), None)
    head_sha = head_sha_override or next(
        (r.get("head_sha") for r in ordered if r.get("head_sha")), None
    )
    effective_run_url = run_url or next(
        (r.get("run_url") for r in ordered if r.get("run_url")), None
    )
    effective_repo_url = extract_repo_url(repo_url=repo_url, run_url=effective_run_url)

    meta_parts = []
    if head_sha:
        meta_parts.append(f"PR: {format_commit_link(head_sha, effective_repo_url)}")
    if base_sha:
        meta_parts.append(f"Base: {format_commit_link(base_sha, effective_repo_url)}")
    if meta_parts:
        lines.extend(["  \n".join(meta_parts), ""])

    if workflow_conclusion and workflow_conclusion != "success":
        logs_ref = (
            f"[workflow run logs]({effective_run_url})"
            if effective_run_url
            else "workflow run logs"
        )
        lines.extend(
            [
                "> [!WARNING]",
                f"> The Tests workflow finished with conclusion {md_code(workflow_conclusion)} "
                "(some platforms or results may be missing due to build, setup, timeout, or cancellation). "
                f"Check the {logs_ref} for details.",
                "",
            ]
        )
    return lines


def build_summary_row(report, driver_info):
    driver_name = report.get("driver", "unknown")
    step_url = get_job_step_url(driver_info)
    platform_cell = f"[{md_code(driver_name)}]({step_url})" if step_url else md_code(driver_name)

    s = report.get("summary", {})
    reg = s.get("regressions", 0)
    fix = s.get("fixes", 0)
    new_p, new_f, new_s = s.get("new_pass", 0), s.get("new_fail", 0), s.get("new_skip", 0)
    err = s.get("errors", 0)
    added_str = f"{new_p} / **{new_f}** / {new_s}" if new_f > 0 else f"{new_p} / {new_f} / {new_s}"

    return [
        platform_cell,
        f"**{reg}**" if reg > 0 else "0",
        f"**{fix}**" if fix > 0 else "0",
        added_str,
        f"**{err}**" if err > 0 else "0",
        str(s.get("total_run", 0)),
    ]


def build_summary_table_lines(ordered, driver_jobs):
    headers = [
        "Platform",
        "Regressions",
        "Fixes",
        "Added (Pass/Fail/Skip)",
        "Crashes / Errors",
        "Total Run",
    ]
    alignments = [":---", ":---:", ":---:", ":---:", ":---:", ":---:"]
    rows = [build_summary_row(r, driver_jobs.get(r.get("driver", ""))) for r in ordered]
    return [render_table(headers, alignments, rows), ""]


def resolve_head_error_base_label(entry):
    base_status = entry.get("base_status")
    if base_status == "ok":
        return "ok"
    if base_status in ("error", "crash") and entry.get("base_error"):
        return entry["base_error"]
    return base_status or "n/a"


def build_head_error_row(driver, cmd, entry):
    base_label = resolve_head_error_base_label(entry)
    base_failed = entry.get("base_status") in ("error", "crash")
    base_crashed = bool(entry.get("base_crashed"))
    head_crashed = bool(entry.get("head_crashed"))
    return [
        driver,
        cmd,
        "**_command_**",
        format_status(
            base_label,
            colored=True,
            emphasized=False,
            crashed=base_crashed and base_failed,
            is_error=base_failed,
        ),
        format_status(
            entry["head_error"],
            colored=True,
            emphasized=True,
            crashed=head_crashed,
            is_error=True,
        ),
    ]


def collect_full_result_rows(ordered):
    rows = []
    platforms = set()

    for report in ordered:
        driver_name = report.get("driver", "unknown")
        driver = md_code(driver_name)

        for entry in report.get("commands", []):
            cmd = md_code(entry.get("command", ""))
            if entry.get("head_error"):
                rows.append(build_head_error_row(driver, cmd, entry))
                platforms.add(driver_name)
                continue

            base_failed = entry.get("base_status") in ("error", "crash")
            base_crashed = bool(entry.get("base_crashed"))
            for item in entry.get("all_results", []):
                base_st = item["base"]
                head_st = item["head"]
                is_removed = head_st == "removed"
                if base_failed:
                    changed = (base_crashed and head_st == "pass") or head_st == "fail"
                else:
                    changed = base_st != head_st

                rows.append(
                    [
                        driver,
                        cmd,
                        format_subtest(item["subtest"], changed=changed, removed=is_removed),
                        format_status(
                            base_st,
                            colored=changed or base_failed,
                            emphasized=False,
                            crashed=base_crashed and base_failed,
                            is_error=base_failed,
                        ),
                        format_status(
                            head_st,
                            colored=changed,
                            emphasized=changed,
                        ),
                    ]
                )
                platforms.add(driver_name)

    return rows, len(platforms)


def render_body_with_details(
    base_lines, detail_rows, platform_count, max_rows=MAX_FULL_TABLE_ROWS
):
    out_lines = list(base_lines)
    if detail_rows:
        headers = ["Platform", "Test", "Subtest", "Base", "PR"]
        alignments = [":---", ":---", ":---", ":---:", ":---:"]
        out_lines.extend(
            [
                "<details>",
                f"<summary>Full test results ({len(detail_rows)} entries across {platform_count} platform(s))</summary>",
                "",
                render_table(headers, alignments, detail_rows, max_rows=max_rows),
                "",
                "</details>",
                "",
            ]
        )
    return "\n".join(out_lines).rstrip() + "\n"


def fit_body_with_details(base_lines, detail_rows, platform_count):
    body = render_body_with_details(base_lines, detail_rows, platform_count)
    if len(body) <= MAX_COMMENT_CHARS or not detail_rows:
        return body

    lo, hi = 1, min(len(detail_rows), MAX_FULL_TABLE_ROWS)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = render_body_with_details(
            base_lines, detail_rows, platform_count, max_rows=mid
        )
        if len(candidate) <= MAX_COMMENT_CHARS:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best is not None:
        return best
    omitted_note = (
        "_Full test results omitted to fit GitHub comment size limits. "
        "Check the workflow run summary and artifacts for the complete report._"
    )
    return "\n".join(list(base_lines) + [omitted_note]).rstrip() + "\n"


def truncate_comment(body):
    if len(body) <= MAX_COMMENT_CHARS:
        return body
    suffix = (
        "\n\n_Report truncated to fit GitHub comment size limits. "
        "Check the workflow run summary and artifacts for the complete report._\n"
    )
    limit = MAX_COMMENT_CHARS - len(suffix)
    head = body[:limit]
    if "\n" in head:
        head = head.rsplit("\n", 1)[0]
    if head.count("<details>") > head.count("</details>"):
        close_tag = "\n\n</details>"
        head = body[: max(0, limit - len(close_tag))]
        if "\n" in head:
            head = head.rsplit("\n", 1)[0]
        if head.count("<details>") > head.count("</details>"):
            head += close_tag
    return head.rstrip() + suffix


def format_markdown_report(
    reports,
    workflow_conclusion=None,
    run_url=None,
    repo_url=None,
    head_sha_override=None,
    driver_jobs=None,
):
    ordered = sort_reports(reports)
    driver_jobs = driver_jobs or {}

    lines = build_header_lines(
        ordered, head_sha_override, run_url, repo_url, workflow_conclusion
    )
    lines.extend(build_summary_table_lines(ordered, driver_jobs))

    detail_rows, platform_count = collect_full_result_rows(ordered)
    body = fit_body_with_details(lines, detail_rows, platform_count)
    return truncate_comment(body)


def load_reports_from_dir(reports_dir):
    reports = []
    for path in sorted(Path(reports_dir).rglob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("schema_version") == 1 and "driver" in data:
            reports.append(data)
    return reports


def extract_pr_number(reports):
    pr_numbers = set()
    for report in reports:
        pr = report.get("pr_number")
        if isinstance(pr, bool) or not isinstance(pr, int) or pr <= 0:
            raise ValueError(f"Invalid pr_number in report: {pr!r}")
        pr_numbers.add(pr)
    if len(pr_numbers) != 1:
        raise ValueError(f"Expected exactly one PR number across reports, got: {sorted(pr_numbers)}")
    return next(iter(pr_numbers))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Format OpenCL-CTS A/B test report JSON files into Markdown."
    )
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pr-number-output", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--workflow-conclusion", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--repo-url")
    parser.add_argument("--jobs-json", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    reports = load_reports_from_dir(args.reports_dir)
    if not reports:
        print(f"No valid test reports found in '{args.reports_dir}'.", file=sys.stderr)
        sys.exit(2)

    pr_number = extract_pr_number(reports)
    Path(args.pr_number_output).write_text(f"{pr_number}\n", encoding="utf-8")

    driver_jobs = parse_jobs_metadata(args.jobs_json)

    markdown = format_markdown_report(
        reports,
        workflow_conclusion=args.workflow_conclusion,
        run_url=args.run_url,
        repo_url=args.repo_url,
        head_sha_override=args.head_sha,
        driver_jobs=driver_jobs,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
