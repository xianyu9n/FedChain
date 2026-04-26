import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np


EXPERIMENT = ("cifar10", "main.py", "config/cloud-repro-cifar10.json")
DEFAULT_SEEDS = [42, 33, 666]
GRAPH_DATASETS = {"cora", "citeseer"}


def script_for_dataset(dataset_name: str):
    return "main_for_graph.py" if dataset_name in GRAPH_DATASETS else "main.py"


def parse_args():
    parser = argparse.ArgumentParser(description="Run CIFAR10 cloud repro with multi-seed summary.")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when one run fails.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch training scripts.",
    )
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=DEFAULT_SEEDS,
        help="Seeds to run repeatedly, e.g. --seeds 42 33 666",
    )
    return parser.parse_args()


def load_conf(conf_path: Path):
    with conf_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_conf(conf_path: Path, conf_obj):
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    with conf_path.open("w", encoding="utf-8") as f:
        json.dump(conf_obj, f, indent=2)
        f.write("\n")


def infer_result_dir_name(conf):
    save_name = (
        conf["dataset"]
        + "_result_"
        + ("iid" if conf["iid"] else ("niid" + str(conf["niid_beta"])))
        + "_"
        + ("exchange" if conf["exchange"] else "base")
        + ("_cluster" if conf["cluster"] else "")
        + ("_prox" if conf.get("prox", False) else "")
    )
    if "seed" in conf:
        save_name += "_seed{}".format(int(conf["seed"]))
    suffix = "" if conf.get("ablation", "full") == "full" else ("_without_" + conf["ablation"])
    return save_name + suffix


def read_metrics(result_dir: Path):
    npy_files = sorted(result_dir.glob("*.npy"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not npy_files:
        return None

    data = np.load(npy_files[0], allow_pickle=True)
    if data.shape[0] < 3:
        return None

    epochs = np.array(data[0]).astype(float)
    acc = np.array(data[1]).astype(float)
    loss = np.array(data[2]).astype(float)

    best_idx = int(np.argmax(acc))
    return {
        "npy": str(npy_files[0]),
        "best_acc": float(acc[best_idx]),
        "best_epoch": int(epochs[best_idx]),
        "last_acc": float(acc[-1]),
        "last_loss": float(loss[-1]),
        "num_points": int(len(acc)),
    }


def stderr_tail(stderr_text: str, max_lines: int = 8):
    if not stderr_text:
        return ""
    lines = [ln.rstrip() for ln in stderr_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    return " | ".join(lines[-max_lines:])


def _looks_like_tqdm(line: str):
    if not line:
        return False
    text = line.strip()
    if not text:
        return False
    # Common tqdm frame: "100%|...| 157/157 [00:08<00:00, 17.85it/s]"
    return bool(re.search(r"\d+%\|.*\|\s*\d+/\d+\s*\[.*\]", text))


def _stream_reader(stream, console_stream, buf, filter_tqdm_for_log=False):
    for raw_line in iter(stream.readline, ""):
        console_stream.write(raw_line)
        console_stream.flush()

        line_for_log = raw_line
        if "\r" in line_for_log:
            line_for_log = line_for_log.split("\r")[-1]

        if filter_tqdm_for_log and _looks_like_tqdm(line_for_log):
            continue

        if line_for_log:
            buf.append(line_for_log)

    stream.close()


def run_and_stream(cmd, cwd: Path):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )

    stdout_buf = []
    stderr_buf = []

    t_out = threading.Thread(
        target=_stream_reader,
        args=(proc.stdout, sys.stdout, stdout_buf, True),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_stream_reader,
        args=(proc.stderr, sys.stderr, stderr_buf, False),
        daemon=True,
    )

    t_out.start()
    t_err.start()

    rc = proc.wait()
    t_out.join()
    t_err.join()

    return rc, "".join(stdout_buf), "".join(stderr_buf)


def create_seeded_config(root: Path, base_conf_rel: str, seed: int, generated_conf_dir: Path):
    base_conf_path = root / base_conf_rel
    conf = load_conf(base_conf_path)

    # Enforce the requested run mode.
    conf["dataset"] = "cifar10"
    conf["model_name"] = "vgg16"
    conf["seed"] = int(seed)
    conf["early_stop_patience"] = 0

    out_path = generated_conf_dir / "cloud-repro-cifar10-seed{}.json".format(int(seed))
    save_conf(out_path, conf)

    return str(out_path.relative_to(root)), conf


def run_one(exp_name: str, script_name: str, conf_rel: str, conf_obj, root: Path, python_exec: str, log_dir: Path, seed: int):
    conf_path = root / conf_rel

    conf_dataset = conf_obj.get("dataset", "")
    expected_script = script_for_dataset(conf_dataset)
    selected_script = expected_script
    warnings = []

    if script_name != expected_script:
        warnings.append(
            "script mismatch: suite has {}, but config dataset '{}' requires {}. auto-corrected.".format(
                script_name, conf_dataset, expected_script
            )
        )

    result_name = infer_result_dir_name(conf_obj)
    result_dir = root / "results" / result_name

    cmd = [python_exec, selected_script, "-c", conf_rel]
    print("\n=== Running {} seed={} ===".format(exp_name, int(seed)))
    print("Command: {}".format(" ".join(cmd)))
    print("Config: {}".format(conf_path))
    for w in warnings:
        print("Warning: {}".format(w))

    started_at = time.time()
    rc, stdout_text, stderr_text = run_and_stream(cmd, root)
    elapsed = time.time() - started_at

    log_path = log_dir / ("{}-seed{}-{}.log".format(exp_name, int(seed), datetime.now().strftime("%Y%m%d-%H%M%S")))
    with log_path.open("w", encoding="utf-8") as f:
        f.write("$ {}\n\n".format(" ".join(cmd)))
        f.write("[CONFIG]\n")
        f.write("{}\n\n".format(conf_path))
        if warnings:
            f.write("[WARNINGS]\n")
            for w in warnings:
                f.write("- {}\n".format(w))
            f.write("\n")
        f.write("[STDOUT_NO_TQDM]\n")
        f.write(stdout_text)
        f.write("\n[STDERR]\n")
        f.write(stderr_text)

    metrics = read_metrics(result_dir) if result_dir.exists() else None

    return {
        "name": exp_name,
        "seed": int(seed),
        "script": selected_script,
        "config": conf_rel,
        "conf_dataset": conf_dataset,
        "returncode": int(rc),
        "elapsed_sec": float(elapsed),
        "log": str(log_path.relative_to(root)),
        "result_dir": str(result_dir.relative_to(root)) if result_dir.exists() else None,
        "metrics": metrics,
        "stderr_tail": stderr_tail(stderr_text),
        "warnings": warnings,
    }


def _agg_mean_std(values):
    if not values:
        return None, None
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def write_summary(root: Path, run_results, summary_path: Path):
    lines = []
    lines.append("# Cloud Reproduction Suite Summary (CIFAR10)")
    lines.append("")
    lines.append("Generated at: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    lines.append("")
    lines.append("| Experiment | Seed | Config Dataset | Script | Exit | Time(s) | Best Acc | Best Epoch | Last Acc | Last Loss | Result Dir | Log | Error Snippet |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|")

    for r in run_results:
        m = r["metrics"] or {}
        lines.append(
            "| {name} | {seed} | {conf_dataset} | {script} | {exit_code} | {elapsed:.1f} | {best_acc} | {best_epoch} | {last_acc} | {last_loss} | {result_dir} | {log} | {err} |".format(
                name=r["name"],
                seed=r.get("seed", -1),
                conf_dataset=r.get("conf_dataset", ""),
                script=r.get("script", ""),
                exit_code=r["returncode"],
                elapsed=r["elapsed_sec"],
                best_acc=("{:.6f}".format(m["best_acc"]) if "best_acc" in m else "N/A"),
                best_epoch=(str(m["best_epoch"]) if "best_epoch" in m else "N/A"),
                last_acc=("{:.6f}".format(m["last_acc"]) if "last_acc" in m else "N/A"),
                last_loss=("{:.6f}".format(m["last_loss"]) if "last_loss" in m else "N/A"),
                result_dir=(r["result_dir"] or "N/A"),
                log=r["log"],
                err=(r.get("stderr_tail", "").replace("|", "\\|")[:220] if r.get("stderr_tail") else ""),
            )
        )

    ok = [r for r in run_results if r["returncode"] == 0 and r["metrics"] is not None]
    best_acc_values = [r["metrics"]["best_acc"] for r in ok]
    last_acc_values = [r["metrics"]["last_acc"] for r in ok]
    best_acc_mean, best_acc_std = _agg_mean_std(best_acc_values)
    last_acc_mean, last_acc_std = _agg_mean_std(last_acc_values)

    lines.append("")
    lines.append("## Multi-Seed Aggregate")
    lines.append("")
    lines.append("- Requested seeds: {}".format(", ".join(str(r.get("seed", "?")) for r in run_results)))
    lines.append("- Successful runs: {}/{}".format(len(ok), len(run_results)))
    if best_acc_mean is not None:
        lines.append("- Best Acc mean/std: {:.6f} / {:.6f}".format(best_acc_mean, best_acc_std))
    else:
        lines.append("- Best Acc mean/std: N/A")
    if last_acc_mean is not None:
        lines.append("- Last Acc mean/std: {:.6f} / {:.6f}".format(last_acc_mean, last_acc_std))
    else:
        lines.append("- Last Acc mean/std: N/A")

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- This runner is intentionally restricted to CIFAR10.")
    lines.append("- For each seed, a generated config sets seed=<seed> and early_stop_patience=0.")
    lines.append("- tqdm progress bars are shown in terminal and filtered out from [STDOUT_NO_TQDM] logs.")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent

    exp_name, script_name, conf_rel = EXPERIMENT
    seeds = [int(s) for s in args.seeds] if args.seeds else list(DEFAULT_SEEDS)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = root / "results" / "cloud_repro_logs" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    generated_conf_dir = log_dir / "generated_confs"
    generated_conf_dir.mkdir(parents=True, exist_ok=True)

    run_results = []
    for seed in seeds:
        seeded_conf_rel, seeded_conf_obj = create_seeded_config(root, conf_rel, seed, generated_conf_dir)
        result = run_one(exp_name, script_name, seeded_conf_rel, seeded_conf_obj, root, args.python, log_dir, seed)
        run_results.append(result)

        print("Exit code: {} | Time: {:.1f}s | Log: {}".format(result["returncode"], result["elapsed_sec"], result["log"]))
        if result["metrics"] is not None:
            print(
                "Metrics(seed={}): best_acc={:.6f}, best_epoch={}, last_acc={:.6f}, last_loss={:.6f}".format(
                    seed,
                    result["metrics"]["best_acc"],
                    result["metrics"]["best_epoch"],
                    result["metrics"]["last_acc"],
                    result["metrics"]["last_loss"],
                )
            )

        if result["returncode"] != 0 and args.fail_fast:
            print("Stopping due to --fail-fast.")
            break

    summary_path = log_dir / "summary.md"
    write_summary(root, run_results, summary_path)
    print("\nSummary written to: {}".format(summary_path.relative_to(root)))

    any_failed = any(r["returncode"] != 0 for r in run_results)
    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()
