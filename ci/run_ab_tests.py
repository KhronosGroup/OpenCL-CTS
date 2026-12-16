#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_results import (
    build_driver_report,
    compare_command_results,
    print_terminal_report,
)
from format_report import format_markdown_report


def signal_name_or_none(sig_num):
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return None


def describe_exit_status(returncode):
    if returncode < 0:
        sig_num = -returncode
        sig_name = signal_name_or_none(sig_num)
        if sig_name:
            return True, f"crash ({sig_name}, signal {sig_num})"
        return True, f"crash (signal {sig_num})"
    return False, f"exited with code {returncode}"


def is_safe_binary_name(binary_name):
    return bool(
        binary_name
        and "/" not in binary_name
        and "\\" not in binary_name
        and binary_name not in (".", "..")
    )


def find_test_binary(install_dir, binary_name):
    if not is_safe_binary_name(binary_name):
        return None
    candidate = Path(install_dir) / "bin" / "Release" / binary_name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return None


def list_binary_subtests(exe_path):
    try:
        proc = subprocess.run(
            [str(exe_path), "--list"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except OSError:
        return None

    if proc.returncode != 0:
        return None

    tab_tests = {
        line.strip()
        for line in proc.stdout.splitlines()
        if line.startswith("\t") and line.strip()
    }
    return tab_tests or None


def token_matches_subtests(token, subtests):
    if token == "*":
        return bool(subtests)
    if token.endswith("*") and len(token) > 1:
        prefix = token[:-1]
        return any(name.startswith(prefix) for name in subtests)
    return token in subtests


def filter_base_arguments(cmd_args, head_subtests, base_subtests):
    if not head_subtests or base_subtests is None:
        return list(cmd_args), "ok"

    had_selectors = False
    kept_selectors = False
    base_args = []

    for token in cmd_args:
        if token.startswith("-") or not token_matches_subtests(token, head_subtests):
            base_args.append(token)
            continue
        had_selectors = True
        if token_matches_subtests(token, base_subtests):
            kept_selectors = True
            base_args.append(token)

    if had_selectors and not kept_selectors:
        return None, "tests_not_in_base"
    return base_args, "ok"


def read_results_json(result_file, status_desc):
    if not result_file.is_file():
        return None, f"test {status_desc} without producing JSON results"
    try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"test {status_desc} and wrote invalid JSON: {exc}"

    results = data.get("results")
    if not isinstance(results, dict):
        return None, f"test {status_desc} and JSON output is missing a 'results' object"
    return results, None


def run_cts_binary(exe_path, cmd_args, result_file, label, cmd_index):
    env = os.environ.copy()
    env["CL_CONFORMANCE_RESULTS_FILENAME"] = str(result_file)

    display_cmd = " ".join([exe_path.name, *cmd_args])
    print("=" * 60, flush=True)
    print(f"[CTS-LOG-START] {label} cmd_{cmd_index:03d}: {display_cmd}", flush=True)
    print(f"[{label}] Binary: {exe_path}", flush=True)
    print("=" * 60, flush=True)

    try:
        proc = subprocess.run([str(exe_path), *cmd_args], env=env, check=False)
    except OSError as exc:
        print(f"[CTS-LOG-END] {label} cmd_{cmd_index:03d}", flush=True)
        return None, None, False, f"failed to execute '{exe_path.name}': {exc}"

    print(f"[CTS-LOG-END] {label} cmd_{cmd_index:03d}", flush=True)
    is_crash, status_desc = describe_exit_status(proc.returncode)
    if is_crash:
        return None, proc.returncode, True, status_desc

    results, error = read_results_json(result_file, status_desc)
    return results, proc.returncode, False, error


def make_base_entry(status, command=None, exit_code=None, crashed=False, error=None, results=None):
    return {
        "base_status": status,
        "base_command": command,
        "base_exit_code": exit_code,
        "base_crashed": crashed,
        "base_error": error,
        "results": results or {},
    }


def run_base_command(binary, cmd_args, head_exe, base_install_dir, work_dir, cmd_index):
    if not Path(base_install_dir).is_dir():
        error = f"Base install directory '{base_install_dir}' does not exist."
        print(f"[BASE] {error}", flush=True)
        return make_base_entry("error", error=error)

    base_exe = find_test_binary(base_install_dir, binary)
    if base_exe is None:
        print(f"[BASE] Binary '{binary}' does not exist in base build; treating PR tests as added.", flush=True)
        return make_base_entry("binary_not_in_base")

    head_subtests = list_binary_subtests(head_exe)
    base_subtests = list_binary_subtests(base_exe)
    base_args, filter_status = filter_base_arguments(cmd_args, head_subtests, base_subtests)
    if filter_status == "tests_not_in_base":
        print(f"[BASE] Requested subtest(s) for '{binary}' do not exist in base; skipping base run.", flush=True)
        return make_base_entry("tests_not_in_base")

    base_command = " ".join([binary, *base_args])
    base_json = Path(work_dir) / f"base_{cmd_index:03d}.json"
    results, rc, crashed, error = run_cts_binary(
        base_exe, base_args, base_json, label="BASE", cmd_index=cmd_index
    )
    if error is not None:
        return make_base_entry(
            "crash" if crashed else "error",
            command=base_command,
            exit_code=rc,
            crashed=crashed,
            error=error,
        )
    return make_base_entry("ok", command=base_command, exit_code=rc, results=results)


def make_head_error_comparison(command, binary, error, cmd_index):
    return compare_command_results(
        command=command,
        binary=binary,
        head_results={},
        base_results={},
        base_status="not_run",
        head_error=error,
        cmd_index=cmd_index,
    )


def parse_command_tokens(command):
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        return None, f"Invalid command syntax: {exc}"
    if not tokens:
        return None, "Empty test command."
    return tokens, None


def run_single_ab_command(
    command,
    head_install_dir,
    base_install_dir,
    work_dir,
    cmd_index,
    cached_base_entry,
):
    tokens, parse_error = parse_command_tokens(command)
    if parse_error:
        return make_head_error_comparison(command, "", parse_error, cmd_index), None

    binary, cmd_args = tokens[0], tokens[1:]
    head_exe = find_test_binary(head_install_dir, binary)
    if head_exe is None:
        error = f"Test binary '{binary}' was not found in PR build."
        return make_head_error_comparison(command, binary, error, cmd_index), None

    head_json = Path(work_dir) / f"head_{cmd_index:03d}.json"
    head_results, head_rc, head_crashed, head_error = run_cts_binary(
        head_exe, cmd_args, head_json, label="PR", cmd_index=cmd_index
    )

    if cached_base_entry is not None:
        print(f"[BASE] Reusing cached baseline for: {command}", flush=True)
        base_entry = cached_base_entry
    else:
        base_entry = run_base_command(
            binary, cmd_args, head_exe, base_install_dir, work_dir, cmd_index
        )

    comparison = compare_command_results(
        command=command,
        binary=binary,
        head_results=head_results or {},
        base_results=base_entry.get("results", {}),
        base_status=base_entry.get("base_status", "ok"),
        base_command=base_entry.get("base_command"),
        base_exit_code=base_entry.get("base_exit_code"),
        base_error=base_entry.get("base_error"),
        base_crashed=base_entry.get("base_crashed", False),
        head_exit_code=head_rc,
        head_error=head_error,
        head_crashed=head_crashed,
        cmd_index=cmd_index,
    )
    return comparison, base_entry


def load_commands_file(commands_file):
    commands = []
    seen = set()
    for line in Path(commands_file).read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            commands.append(cleaned)
    return commands


def load_base_cache(cache_file):
    path = Path(cache_file)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and data.get("schema_version") == 1 and isinstance(data.get("commands"), dict):
        return data["commands"]
    return None


def save_base_cache(cache_file, driver, base_sha, base_entries):
    cache_path = Path(cache_file)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "driver": driver,
        "base_sha": base_sha,
        "commands": base_entries,
    }
    cache_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_outputs(report, output_json, summary_file):
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with open(summary_file, "a", encoding="utf-8") as f:
        f.write(format_markdown_report([report]))
        f.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run OpenCL-CTS commands against PR head and base builds and report differences."
    )
    parser.add_argument("--driver", required=True)
    parser.add_argument("--head-install-dir", required=True)
    parser.add_argument("--base-install-dir", required=True)
    parser.add_argument("--base-cache-file", required=True)
    parser.add_argument("--commands-file", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--run-url", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    commands = load_commands_file(args.commands_file)
    if not commands:
        print("Error: No test commands provided.", file=sys.stderr)
        sys.exit(1)

    cached_commands = load_base_cache(args.base_cache_file)
    base_from_cache = cached_commands is not None and all(cmd in cached_commands for cmd in commands)

    command_reports = []
    fresh_base_entries = {}
    cacheable = True

    with tempfile.TemporaryDirectory(prefix="cts_ab_") as work_dir:
        for idx, cmd in enumerate(commands):
            cached_entry = cached_commands.get(cmd) if cached_commands else None
            comparison, base_entry = run_single_ab_command(
                cmd,
                args.head_install_dir,
                args.base_install_dir,
                work_dir,
                idx,
                cached_entry,
            )
            command_reports.append(comparison)
            if base_entry is None or base_entry.get("base_status") == "error":
                cacheable = False
            else:
                fresh_base_entries[cmd] = base_entry

    if not base_from_cache and cacheable and fresh_base_entries:
        save_base_cache(args.base_cache_file, args.driver, args.base_sha, fresh_base_entries)

    report = build_driver_report(
        driver=args.driver,
        command_reports=command_reports,
        pr_number=args.pr_number,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        run_url=args.run_url,
        base_from_cache=base_from_cache,
    )
    write_outputs(report, args.output_json, args.summary_file)
    print_terminal_report(report)


if __name__ == "__main__":
    main()
