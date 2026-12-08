"""Read-only probes run on the data host by panthera-lab."""
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

JOBS = Path.home() / "Dual_Arm_Data_Collection/viewer/.viewer/jobs"


def read_json(path):
    return json.loads(path.read_text())


def gpu():
    fields = "index,memory.used,memory.total,utilization.gpu"
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], text=True)
    return [dict(zip(("index", "used_MiB", "total_MiB", "util_pct"), map(int, row)))
            for row in csv.reader(raw.splitlines())]


def last_step(path):
    if not path.is_file():
        return None
    with path.open("rb") as f:
        f.seek(0, 2)
        while f.tell():
            end = f.tell()
            start = max(0, end - 65536)
            f.seek(start)
            block = f.read(end - start)
            if start:
                block = block.partition(b"\n")[2]
            found = list(re.finditer(rb"(?m)^step=(\d+)/(\d+) loss=([\d.eE+-]+)", block))
            if found:
                step, total, loss = found[-1].groups()
                return dict(step=int(step), total=int(total), loss=float(loss))
            # Overlap the block boundary so split log lines are considered.
            f.seek(max(0, start + 256) if start else 0)
    return None


def live_train_pids(root, trainer, selector):
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    pids = []
    for cwd in proc.glob("[0-9]*/cwd"):
        try:
            if cwd.readlink() == root:
                args = (cwd.parent / "cmdline").read_bytes().decode(errors="replace").split("\0")
                matches = any(Path(a).name == trainer for a in args)
                if matches and (not selector or any(args[i:i+2] == selector for i in range(len(args)))):
                    pids.append(int(cwd.parent.name))
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    return pids


def run_info(name):
    path = Path(name).expanduser().resolve(strict=True)
    if path.name in ("clean", "noisy") and (path.parent / "reports/preflight.json").exists():
        root, arm = path.parent, path.name
    else:
        root, arm = path, ""
        if (root / "noisy").is_dir():
            if (root / "clean").is_dir():
                raise ValueError("请指定实验的 /noisy 或 /clean 子目录")
            arm = "noisy"
    side = root / arm
    is_v5 = (root / "run_config.json").is_file()
    if is_v5:
        cfg = read_json(root / "run_config.json")
        logs = sorted(root.glob("*.log"), key=lambda p: p.stat().st_mtime_ns)
        log = logs[-1] if logs else root / "train.log"
        receipt = log.with_suffix(".exit_code")
        weights = sorted(root.glob("step_[0-9][0-9][0-9][0-9][0-9][0-9]/checkpoint.pt"))
        trainer = "v5_pi05_train_20k.py"
    else:
        manifest = root / "reports/preflight.json"
        if not manifest.is_file() and not (root / "reports").is_dir():
            raise ValueError(f"未识别训练目录 {root}")
        cfg = read_json(manifest) if manifest.exists() else {}
        log = root / "logs" / ((arm or "train") + ".log")
        receipt = side / "reports/exit.txt"
        weights = sorted((side / "checkpoints").glob(
            "[0-9][0-9][0-9][0-9][0-9][0-9]/pretrained_model/model.safetensors"))
        trainer = "train_noisy_rtc.py" if arm else "train_direct.py"
    if is_v5:
        pids = live_train_pids(root.parent.parent, trainer, ["--out", str(root)])
    else:
        pids = live_train_pids(root, trainer, ["--run", arm] if arm else [])
    rc = int(receipt.read_text().split()[-1]) if receipt.is_file() and receipt.stat().st_size else None
    phase = "running" if pids else "unverified"
    if rc is not None and not pids:
        phase = "completed" if rc == 0 else "exited_nonzero"
        if rc and (side / "reports/stop_reason.json").exists():
            phase = "stopped"
    start = side / "reports/start.txt"
    devices = re.search(r"\bGPUs?\s+(\d+(?:,\d+)*)", start.read_text()) if start.exists() else None
    world = cfg.get("cards_per_arm", cfg.get("world_size"))
    if world is None and devices:
        world = len(devices[1].split(","))
    batch = cfg.get("global_batch")
    local_batch = cfg.get("microbatch_per_card")
    # These experiment entry points take one optimizer step per global batch.
    if local_batch is None and world and batch and batch % world == 0:
        local_batch = batch // world
    keys = ("steps", "global_batch", "lr", "seed", "prefix", "supervised_steps",
            "sample_rule", "initial_weights_sha256", "target_sha256", "normalized_actions_sha256",
            "dataset", "train_expert_only", "source_commit")
    recipe = {k: cfg.get(k) for k in keys}
    recipe.update(world_size=world, microbatch=local_batch)
    inputs = cfg.get("inputs", {})
    receipt_path = root / "reports/residual_input_verification.json"
    if receipt_path.is_file():
        inputs = read_json(receipt_path).get("sha256_target_4a100", {})
    for file, key in (("pi05_v5_requests.npz", "requests"), ("round_split.json", "split"),
                      ("pi05_v5_pixels.npy", "pixels"), ("pi05_v5_language.npz", "tokens")):
        recipe[key + "_sha256"] = inputs.get(file)
    rates = root / "reports/capture_rate_verification.json"
    if rates.is_file():
        recipe["recorded_hz"] = read_json(rates).get("archive_control_rates_hz")
    if is_v5:
        recipe.update(dataset=cfg.get("data"), initial_weights_sha256=cfg.get("base_sha256"),
                      sample_rule=cfg.get("sampling"), target=cfg.get("target"))
    else:
        recipe["target"] = cfg.get("training_description")
        sigma = cfg.get("normalized_prefix_std", {})
        recipe["prefix_sigma"] = sigma.get(arm) if arm else None
        source = root / trainer
        # Only read literal constants from the script identified by the preflight digest.
        if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == cfg.get("script_sha256"):
            constants = {n.targets[0].id: n.value.value for n in ast.parse(source.read_text()).body
                         if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                         and isinstance(n.value, ast.Constant)}
            recipe["seed"] = constants.get("SEED", recipe["seed"])
    weights = [p for p in weights if p.is_file() and p.stat().st_size > 0]
    return dict(root=str(side), phase=phase, exit_code=rc, last=last_step(log),
                log=str(log), trainer_pids=pids, gpu_indices=devices[1] if devices else None,
                latest_weight=str(weights[-1]) if weights else None, recipe=recipe)


def job_path(selector):
    if "/" in selector:
        p = Path(selector).expanduser()
        return p / "inference_trace.jsonl" if p.is_dir() else p
    prefix = selector.removeprefix("job_")
    if not re.fullmatch("[0-9a-f]{1,32}", prefix):
        raise ValueError("请给出 job ID 前缀或带 / 的 trace 路径")
    matches = list(JOBS.glob("job_" + prefix + "*/inference_trace.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"{selector} 匹配到 {len(matches)} 个 trace")
    return matches[0]


def fingerprint(path):
    s = path.stat()
    return [str(path.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def trace_info(selector):
    path = job_path(selector)
    meta = path.with_name("job.json")
    terminal = meta.exists() and read_json(meta).get("record", {}).get("finished_at") is not None
    return dict(file=fingerprint(path), terminal=terminal)


def jobs(limit):
    if not JOBS.is_dir():
        raise ValueError(f"找不到 {JOBS}")
    files = sorted(JOBS.glob("job_*/inference_trace.jsonl"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    result = []
    for p in files:
        with p.open() as f:
            line = f.readline()
        if not line.strip():
            continue
        r = json.loads(line)
        result.append(dict(job=p.parent.name, checkpoint=r.get("checkpoint_id"),
                           hz=r.get("rate_hz"), start_utc=r.get("wall_time_utc")))
        if len(result) == limit:
            break
    return result


def trace(selector):
    path = job_path(selector)
    before = fingerprint(path)
    delays, reasons, joints, offsets = Counter(), Counter(), Counter(), Counter()
    requests, previous, starts, moving = {}, {}, set(), set()
    intervals, prefix_errors = [], []
    merged = {}
    applied = bad_merge = rejects = partial = 0
    session = {}
    with path.open("rb") as f:
        for lineno, line in enumerate(f, 1):
            if not line.endswith(b"\n"):
                # A running writer may not have flushed the last record yet.
                try:
                    r = json.loads(line)
                except ValueError:
                    partial += 1
                    break
            else:
                try:
                    r = json.loads(line)
                except ValueError as e:
                    raise ValueError(f"{path}:{lineno}: {e}") from e
            event, g = r.get("event"), r.get("generation")
            if event == "inference_trace_session":
                session = {k: r.get(k) for k in ("checkpoint_id", "rate_hz", "prefix_length")}
            elif event == "inference_trace_request":
                requests[r["request_id"]] = (r["launch_action_index"], r["action_prefix_absolute"])
            elif event == "inference_trace_response_raw" and r["request_id"] in requests:
                _, prefix = requests[r["request_id"]]
                raw = r["action_chunk_absolute_raw"]
                if len(raw) < len(prefix) or any(len(p) != len(a) for p, a in zip(prefix, raw)):
                    raise ValueError(f"前缀形状不一致 {r['request_id']}")
                prefix_errors.append(max((abs(x-y) for p,a in zip(prefix,raw) for x,y in zip(p,a)), default=0))
            elif event == "inference_trace_queue_merge":
                request = requests.pop(r["request_id"], None)
                if not r["accepted"]:
                    reasons[r["reason"]] += 1
                    continue
                if request is None:
                    raise ValueError(f"合并事件缺少请求 {r['request_id']}")
                launch, prefix = request
                start = r["replace_start_index"]
                bad_merge += start != launch + max(len(prefix), r["actual_delay"])
                # Earlier rows may still execute before this merge takes effect.
                plan = merged.setdefault(g, {})
                for i in range(start, start + r["replaced_actions"]):
                    plan[i] = i - launch
                delays[r["actual_delay"]] += 1
                applied += 1
            elif event == "inference_trace_cycle" and r.get("queue_state") == "running":
                starts.add(g)
                if any(abs(v) > 1e-6 for v in r["command_delta"][7:13]):
                    moving.add(g)
                i, t = r["action_index"], r["command_finished_monotonic_ns"]
                if g in previous and previous[g][0] + 1 == i:
                    intervals.append((t - previous[g][1]) / 1e6)
                previous[g] = (i, t)
                if g in merged:
                    merged[g].pop(i, None)
            elif event == "inference_trace_command_validation_error":
                starts.add(g)
                joints[r["feature"]] += 1
                offsets[merged.get(g, {}).get(r["action_index"], "unknown")] += 1
                rejects += 1
    if not session:
        raise ValueError(f"缺少 inference_trace_session: {path}")
    return dict(path=str(path), fingerprint=before, **session, running_generations=len(starts), moving_right_arm=len(moving),
                tick_ms=round(median(intervals), 3) if intervals else None,
                prefix_pairs=len(prefix_errors), max_prefix_error=max(prefix_errors, default=None),
                accepted=applied, delays=dict(delays), merge_rejections=dict(reasons),
                merge_index_errors=bad_merge, command_rejections=rejects, joints=dict(joints),
                rejected_chunk_offsets=dict(offsets), partial_last_line=partial, stable=before == fingerprint(path))


def labels(archive, jobs_root):
    import numpy as np
    with np.load(Path(archive).expanduser(), allow_pickle=False) as src:
        required = ("job_id", "generation", "request_id", "full_window", "split",
                    "prefix_length", "action_index", "queued_chunk", "exec_mask")
        d = {k: src[k] for k in required}
        if "full_execution" in src:
            d["full_execution"] = src["full_execution"]
    keys = list(zip(d["job_id"], d["generation"], d["request_id"]))
    rows = {key: i for i, key in enumerate(keys)}
    if len(rows) != len(keys):
        raise ValueError("归档含重复请求")
    n, ticks = d["action_index"].shape
    dim = d["queued_chunk"].shape[-1]
    if dim != 14:
        raise ValueError("此核对入口需要 Panthera 14 维动作")
    commands = np.full((n, ticks, dim), np.nan, dtype=np.float32)
    counts = Counter()
    error = 0.0
    for job in sorted(set(d["job_id"])):
        if not re.fullmatch(r"job_[0-9a-f]{32}", str(job)):
            raise ValueError(f"无效来源 job {job}")
        with (Path(jobs_root).expanduser() / job / "inference_trace.jsonl").open("rb") as f:
            for line in f:
                if b'"inference_trace_cycle"' not in line:
                    continue
                e = json.loads(line)
                residual = e.get("residual") or {}
                if e.get("queue_state") != "running" or not residual:
                    continue
                q, sent = np.asarray([e["queued_command"], e["command_sent"]], dtype=np.float32)
                effective = residual["gamepad"]["enabled"] and not np.array_equal(q, sent)
                i = rows.get((job, e["generation"], residual.get("request_id")))
                k = residual.get("chunk_index")
                if not residual.get("request_id"):
                    group = "no_source_request_id"
                elif i is None:
                    group = "request_not_in_export"
                elif k is None or not 0 <= k - d["prefix_length"][i] < ticks:
                    group = "outside_postfix"
                elif not d["full_window"][i]:
                    group = "incomplete_window"
                    if "full_execution" in d:
                        group = "invalid_request" if d["full_execution"][i] else "partial_execution"
                else:
                    j = k - d["prefix_length"][i]
                    if (np.isfinite(commands[i,j]).any() or not np.isfinite(sent).all()
                            or not d["exec_mask"][i,j] or e["action_index"] != d["action_index"][i,j]
                            or not np.array_equal(q, d["queued_chunk"][i,k])):
                        raise ValueError(f"标签对齐失败: {job} row={i} tick={k}")
                    applied = residual["sent"]
                    delta = np.r_[np.zeros(7), applied["applied_delta_q"], applied["applied_gripper_rad"]]
                    if delta.shape != (dim,) or not np.isfinite(delta).all():
                        raise ValueError(f"无效人工修正: {job} row={i} tick={k}")
                    error = max(error, float(np.abs(q + delta - sent).max()))
                    commands[i,j] = sent
                    group = str(d["split"][i])
                if effective:
                    counts[group] += 1
    keep = d["full_window"].astype(bool)
    if not np.isfinite(commands[keep]).all() or not keep.any():
        raise ValueError("归档有效窗口缺少实际下发记录")
    return dict(windows=int(keep.sum()), ticks=int(keep.sum()) * ticks,
                effective_human_ticks=dict(counts), max_base_plus_residual_error=error,
                command_sha256=hashlib.sha256(commands[keep].tobytes()).hexdigest())


def target_hash(root):
    import numpy as np
    folder = Path(root).expanduser()
    if folder.name in ("clean", "noisy") and not (folder / "dispatched_actions.npz").exists():
        folder = folder.parent
    with np.load(folder / "dispatched_actions.npz", allow_pickle=False) as src:
        commands = src["command_sent"][src["sent_valid"].all(axis=1)]
    return hashlib.sha256(commands.tobytes()).hexdigest()


if __name__ == "__main__":
    try:
        action, args = json.loads(sys.argv[1])
        probes = dict(gpu=gpu, run=run_info, jobs=jobs, trace=trace, trace_info=trace_info,
                      labels=labels, target_hash=target_hash)
        print(json.dumps(probes[action](*args), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
