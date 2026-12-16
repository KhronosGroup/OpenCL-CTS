RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RESET = "\033[0m"


def classify_status_transition(base_status, head_status):
    if base_status == head_status:
        return "unchanged"
    if head_status == "fail":
        return "regression"
    if base_status == "fail" and head_status == "pass":
        return "fix"
    return "other_change"


def compare_against_failed_base(head_results, base_crashed, base_error):
    base_label = base_error if base_crashed and base_error else "base error"
    fixes = []
    uncompared = []
    all_results = []

    for subtest in sorted(head_results):
        head_st = head_results[subtest]
        all_results.append({"subtest": subtest, "base": base_label, "head": head_st})
        if base_crashed and head_st == "pass":
            fixes.append({"subtest": subtest, "base": base_label, "head": head_st})
        else:
            uncompared.append({"subtest": subtest, "status": head_st})

    return fixes, uncompared, all_results


def collect_new_only_results(head_results):
    new_tests = []
    all_results = []
    for subtest in sorted(head_results):
        head_st = head_results[subtest]
        new_tests.append({"subtest": subtest, "status": head_st})
        all_results.append({"subtest": subtest, "base": "new", "head": head_st})
    return new_tests, all_results


def record_subtest_diff(subtest, base_st, head_st, buckets):
    buckets["all_results"].append({"subtest": subtest, "base": base_st, "head": head_st})
    transition = classify_status_transition(base_st, head_st)
    if transition == "unchanged":
        key = head_st if head_st in buckets["unchanged"] else "other"
        buckets["unchanged"][key] += 1
        return
    if transition == "regression":
        buckets["regressions"].append({"subtest": subtest, "base": base_st, "head": head_st})
    elif transition == "fix":
        buckets["fixes"].append({"subtest": subtest, "base": base_st, "head": head_st})
    else:
        buckets["other_changes"].append({"subtest": subtest, "base": base_st, "head": head_st})


def diff_subtest_maps(head_results, base_results):
    buckets = {
        "regressions": [],
        "fixes": [],
        "other_changes": [],
        "new_tests": [],
        "removed_tests": [],
        "all_results": [],
        "unchanged": {"pass": 0, "fail": 0, "skip": 0, "other": 0},
    }

    for subtest in sorted(head_results):
        head_st = head_results[subtest]
        if subtest not in base_results:
            buckets["new_tests"].append({"subtest": subtest, "status": head_st})
            buckets["all_results"].append({"subtest": subtest, "base": "new", "head": head_st})
            continue
        record_subtest_diff(subtest, base_results[subtest], head_st, buckets)

    for subtest in sorted(base_results):
        if subtest in head_results:
            continue
        base_st = base_results[subtest]
        buckets["removed_tests"].append({"subtest": subtest, "status": base_st})
        buckets["all_results"].append({"subtest": subtest, "base": base_st, "head": "removed"})

    return buckets


def compare_command_results(
    command,
    binary,
    head_results,
    base_results,
    base_status="ok",
    base_command=None,
    base_exit_code=None,
    base_error=None,
    head_exit_code=None,
    head_error=None,
    head_crashed=False,
    base_crashed=False,
    cmd_index=None,
):
    buckets = {
        "regressions": [],
        "fixes": [],
        "other_changes": [],
        "new_tests": [],
        "uncompared_tests": [],
        "removed_tests": [],
        "all_results": [],
        "unchanged": {"pass": 0, "fail": 0, "skip": 0, "other": 0},
    }

    if head_error is None:
        head_map = head_results or {}
        base_map = base_results or {}
        if base_status in ("error", "crash"):
            fixes, uncompared, all_results = compare_against_failed_base(
                head_map, base_crashed, base_error
            )
            buckets["fixes"] = fixes
            buckets["uncompared_tests"] = uncompared
            buckets["all_results"] = all_results
        elif base_status in ("binary_not_in_base", "tests_not_in_base"):
            new_tests, all_results = collect_new_only_results(head_map)
            buckets["new_tests"] = new_tests
            buckets["all_results"] = all_results
        else:
            buckets.update(diff_subtest_maps(head_map, base_map))

    return {
        "cmd_index": cmd_index,
        "command": command,
        "binary": binary,
        "base_command": base_command,
        "base_status": base_status,
        "base_exit_code": base_exit_code,
        "base_error": base_error,
        "base_crashed": base_crashed,
        "head_exit_code": head_exit_code,
        "head_error": head_error,
        "head_crashed": head_crashed,
        **buckets,
    }


def empty_summary():
    return {
        "regressions": 0,
        "fixes": 0,
        "other_changes": 0,
        "new_pass": 0,
        "new_fail": 0,
        "new_skip": 0,
        "uncompared_pass": 0,
        "uncompared_fail": 0,
        "uncompared_skip": 0,
        "removed": 0,
        "unchanged_pass": 0,
        "unchanged_fail": 0,
        "unchanged_skip": 0,
        "total_run": 0,
        "errors": 0,
        "crashes": 0,
    }


def accumulate_command_into_summary(summary, entry):
    summary["regressions"] += len(entry["regressions"])
    summary["fixes"] += len(entry["fixes"])
    summary["other_changes"] += len(entry["other_changes"])
    summary["removed"] += len(entry["removed_tests"])
    summary["unchanged_pass"] += entry["unchanged"].get("pass", 0)
    summary["unchanged_fail"] += entry["unchanged"].get("fail", 0)
    summary["unchanged_skip"] += entry["unchanged"].get("skip", 0)
    summary["total_run"] += sum(1 for r in entry["all_results"] if r["head"] != "removed")

    for item in entry["new_tests"]:
        if item["status"] in ("pass", "fail", "skip"):
            summary[f"new_{item['status']}"] += 1

    for item in entry["uncompared_tests"]:
        if item["status"] in ("pass", "fail", "skip"):
            summary[f"uncompared_{item['status']}"] += 1

    if entry["head_error"]:
        summary["errors"] += 1
        if entry.get("head_crashed"):
            summary["crashes"] += 1


def build_driver_report(
    driver,
    command_reports,
    pr_number,
    base_sha,
    head_sha,
    run_url,
    base_from_cache=False,
):
    summary = empty_summary()
    for entry in command_reports:
        accumulate_command_into_summary(summary, entry)

    return {
        "schema_version": 1,
        "driver": driver,
        "pr_number": pr_number,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "run_url": run_url,
        "base_from_cache": base_from_cache,
        "summary": summary,
        "commands": command_reports,
    }


def print_command_report(entry):
    print(f"\nCommand: {entry['command']}")
    if entry["head_error"]:
        tag = "CRASH (PR)" if entry.get("head_crashed") else "ERROR (PR)"
        print(f"  {RED}{tag}: {entry['head_error']}{RESET}")
    if entry["base_status"] == "binary_not_in_base":
        print(f"  {CYAN}Base: binary not present in base commit{RESET}")
    elif entry["base_status"] == "tests_not_in_base":
        print(f"  {CYAN}Base: requested subtest(s) not present in base commit{RESET}")
    elif entry["base_status"] in ("error", "crash"):
        print(f"  {YELLOW}Base note: {entry['base_error']}{RESET}")

    for item in entry["regressions"]:
        print(f"  {RED}REGRESSION: '{item['subtest']}' ({item['base']} -> {item['head']}){RESET}")
    for item in entry["fixes"]:
        print(f"  {GREEN}FIX: '{item['subtest']}' ({item['base']} -> {item['head']}){RESET}")
    for item in entry["other_changes"]:
        print(f"  {YELLOW}CHANGED: '{item['subtest']}' ({item['base']} -> {item['head']}){RESET}")
    for item in entry["new_tests"]:
        color = RED if item["status"] == "fail" else CYAN
        print(f"  {color}ADDED: '{item['subtest']}' ({item['status']}){RESET}")
    for item in entry["uncompared_tests"]:
        color = RED if item["status"] == "fail" else YELLOW
        print(f"  {color}UNCOMPARED: '{item['subtest']}' ({item['status']}){RESET}")
    for item in entry["removed_tests"]:
        print(f"  {YELLOW}REMOVED: '{item['subtest']}' (was {item['status']}){RESET}")

    unch = entry["unchanged"]
    unch_total = unch["pass"] + unch["fail"] + unch["skip"] + unch.get("other", 0)
    if unch_total > 0:
        print(
            f"  Unchanged: {unch_total} "
            f"(pass: {unch['pass']}, fail: {unch['fail']}, skip: {unch['skip']})"
        )


def print_terminal_report(report):
    cache_note = " [base from cache]" if report.get("base_from_cache") else ""
    print(f"\n================ OpenCL-CTS A/B Report ({report['driver']}){cache_note} ================")
    for entry in report["commands"]:
        print_command_report(entry)

    s = report["summary"]
    print("\n--- Summary ---")
    print(
        f"Regressions: {s['regressions']}, "
        f"Fixes: {s['fixes']}, "
        f"Added: {s['new_pass']} pass / {s['new_fail']} fail / {s['new_skip']} skip, "
        f"Other changes: {s['other_changes']}, "
        f"Removed: {s['removed']}, "
        f"Total run: {s['total_run']}, "
        f"Errors/Crashes: {s['errors']} ({s['crashes']} crash)"
    )
