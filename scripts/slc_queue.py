#!/usr/bin/env python3
"""Lock-free atomic-rename work-stealing queue on shared PFS for Selective Real2Sim."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_BASELINES = ("always_rigid", "always_l1", "no_cavity", "no_refiner")
_SHOWCASE_CASES = frozenset(
    {
        "0005_brick_fall_2",
        "0010_peel_pear_1",
        "0014_press_ball_1",
        "0016_press_toy_1",
        "0017_press_toy_2",
        "0019_press_plastic_bag_1",
        "0023_shuffle_5",
        "0029_cups_uncover_object",
        "0031_cups_change_position",
    }
)


def _ensure_dirs(queue_dir: Path) -> tuple[Path, Path, Path, Path]:
    todo = queue_dir / "todo"
    claimed = queue_dir / "claimed"
    done = queue_dir / "done"
    failed = queue_dir / "failed"
    for directory in (todo, claimed, done, failed):
        directory.mkdir(parents=True, exist_ok=True)
    return todo, claimed, done, failed


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _reclaim_stale(todo: Path, claimed: Path, stale_s: float) -> int:
    reclaimed = 0
    now = time.time()
    for item in claimed.iterdir():
        if not item.is_file():
            continue
        try:
            age = now - item.stat().st_mtime
        except FileNotFoundError:
            continue
        if age < stale_s:
            continue
        orig_name = item.name.split("@", 1)[0]
        target = todo / orig_name
        try:
            os.rename(item, target)
            os.utime(target, None)
            reclaimed += 1
        except FileNotFoundError:
            continue
    return reclaimed


def _validate_g2(task: dict[str, Any]) -> tuple[bool, str]:
    out_dir = Path(str(task["out_dir"]))
    report_path = out_dir / "report.json"
    if not report_path.is_file():
        return False, "missing report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"invalid report.json: {exc}"
    if not report.get("committed_modes"):
        return False, "empty committed_modes"
    if task.get("mode") == "none":
        proposal_path = out_dir / "03_factorized_ir" / "ir_proposal.json"
        if not proposal_path.is_file():
            return False, "missing 03_factorized_ir/ir_proposal.json"
    if not task.get("no_render", False):
        mp4s = list(out_dir.rglob("*.mp4"))
        valid_mp4 = any(p.stat().st_size > 4096 for p in mp4s if p.is_file())
        if not valid_mp4:
            return False, "no non-empty mp4 rendered"
    return True, "ok"


def _enqueue_baselines_for_main(todo: Path, done: Path, task: dict[str, Any]) -> int:
    if task.get("mode") != "none" or not task.get("auto_enqueue_baselines", False):
        return 0
    out_dir = Path(str(task["out_dir"]))
    proposal_path = out_dir / "03_factorized_ir" / "ir_proposal.json"
    if not proposal_path.is_file():
        return 0
    lane = str(task["lane"])
    case_id = str(task["case_id"])
    base_prio = int(task.get("priority", 50)) + 5
    lanes_root = out_dir.parent.parent
    count = 0
    for mode in _BASELINES:
        task_id = f"{base_prio:02d}_{lane}_{mode}_{case_id}"
        done_path = done / f"{task_id}.json"
        todo_path = todo / f"{task_id}.json"
        if done_path.exists() or todo_path.exists():
            continue
        child = {
            **task,
            "task_id": task_id,
            "priority": base_prio,
            "mode": mode,
            "out_dir": str(lanes_root / mode / case_id),
            "cache_only": True,
            "is_cold": False,
            "reuse_proposal": str(proposal_path),
            "auto_enqueue_baselines": False,
            "attempts": 0,
        }
        _atomic_write_json(todo_path, child)
        count += 1
    return count


def _acquire_cold_slot(gpu_id: str, max_cold_per_gpu: int) -> Any:
    while True:
        for slot in range(max_cold_per_gpu):
            lock_path = Path(f"/tmp/slc_cold_gpu{gpu_id}_slot{slot}.lock")
            handle = lock_path.open("a+")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                handle.close()
        time.sleep(2.0)


def _run_task(
    task: dict[str, Any],
    *,
    python_bin: str,
    vlm_url: str,
    gpu_id: str,
    egl_id: str,
    omp_threads: int,
    timeout_s: int,
    max_cold_per_gpu: int,
) -> tuple[bool, str]:
    code_dir = Path(str(task["code_dir"]))
    src_dir = code_dir / "src"
    profile_path = code_dir / str(task["profile"])
    out_dir = Path(str(task["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_bin,
        "-m",
        "real2sim_layered.cli",
        "reconstruct-case",
        "--profile",
        str(profile_path),
        "--dataset-root",
        str(task["dataset_root"]),
        "--out-dir",
        str(out_dir.parent),
        "--case",
        str(task["case_id"]),
        "--num-steps",
        str(task.get("num_steps", 60)),
        "--max-frames",
        str(task.get("max_frames", 12)),
        "--render-frames",
        str(task.get("render_frames", 0)),
        "--vlm-url",
        vlm_url,
        "--asset-cache-dir",
        str(task["asset_cache_dir"]),
        "--baseline-mode",
        str(task["mode"]),
    ]
    if task.get("cache_only", False):
        cmd.append("--cache-only")
    if task.get("no_render", False):
        cmd.append("--no-render")
    if task.get("reuse_proposal"):
        cmd.extend(["--reuse-proposal", str(task["reuse_proposal"])])

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu_id,
            "MUJOCO_GL": "egl",
            "MUJOCO_EGL_DEVICE_ID": egl_id,
            "OMP_NUM_THREADS": str(omp_threads),
            "MKL_NUM_THREADS": str(omp_threads),
            "OPENBLAS_NUM_THREADS": str(omp_threads),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(src_dir),
            "SLC_CODE_SHA": code_dir.name,
            "SLC_LANE": str(task["lane"]),
        }
    )

    cold_handle = None
    if task.get("is_cold", False):
        cold_handle = _acquire_cold_slot(gpu_id, max_cold_per_gpu)
    log_path = out_dir / "slc_worker.log"
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
        if proc.returncode != 0:
            return False, f"exit_code={proc.returncode} (see {log_path})"
        return _validate_g2(task)
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout_s}s"
    finally:
        if cold_handle is not None:
            try:
                fcntl.flock(cold_handle.fileno(), fcntl.LOCK_UN)
            finally:
                cold_handle.close()


def _cmd_enqueue(args: argparse.Namespace) -> None:
    todo, _, done, _ = _ensure_dirs(args.queue_dir)
    dataset_root = Path(args.dataset_root)
    if args.cases:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        input_dir = dataset_root / "with_gt" / "input"
        scan_root = input_dir if input_dir.is_dir() else dataset_root
        cases = sorted(p.name for p in scan_root.iterdir() if p.is_dir())
    # Showcase / hard cases first within the lane.
    ordered = sorted(cases, key=lambda cid: (0 if cid in _SHOWCASE_CASES else 1, cid))
    enqueued = 0
    for idx, case_id in enumerate(ordered):
        prio = args.priority if case_id in _SHOWCASE_CASES else args.priority + 2
        task_id = f"{prio:02d}_{args.lane}_{args.mode}_{idx:02d}_{case_id}"
        done_path = done / f"{task_id}.json"
        todo_path = todo / f"{task_id}.json"
        if done_path.exists() or todo_path.exists():
            continue
        payload = {
            "task_id": task_id,
            "priority": prio,
            "lane": args.lane,
            "mode": args.mode,
            "case_id": case_id,
            "code_dir": str(args.code_dir),
            "dataset_root": str(dataset_root),
            "profile": args.profile,
            "asset_cache_dir": str(args.asset_cache_dir),
            "cache_only": args.cache_only,
            "is_cold": not args.cache_only,
            "out_dir": str(Path(args.out_root) / "lanes" / args.lane / args.mode / case_id),
            "max_frames": args.max_frames,
            "render_frames": args.render_frames,
            "num_steps": args.num_steps,
            "no_render": args.no_render,
            "auto_enqueue_baselines": args.auto_baselines,
            "attempts": 0,
        }
        _atomic_write_json(todo_path, payload)
        enqueued += 1
    print(f"Enqueued {enqueued} tasks into {todo} (lane={args.lane}, mode={args.mode})")


def _claim_next_task(todo: Path, claimed: Path, worker_id: str) -> Path | None:
    candidates = sorted(p for p in todo.iterdir() if p.is_file() and p.suffix == ".json")
    for cand in candidates:
        target = claimed / f"{cand.name}@{worker_id}"
        try:
            os.rename(cand, target)
            os.utime(target, None)
            return target
        except FileNotFoundError:
            continue
    return None


def _process_claimed_task(
    claim_path: Path,
    *,
    todo: Path,
    done: Path,
    failed: Path,
    args: argparse.Namespace,
) -> None:
    task = json.loads(claim_path.read_text(encoding="utf-8"))
    orig_name = claim_path.name.split("@", 1)[0]
    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(45.0):
            try:
                os.utime(claim_path, None)
            except FileNotFoundError:
                return

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    t0 = time.monotonic()
    try:
        ok, msg = _run_task(
            task,
            python_bin=args.python_bin,
            vlm_url=args.vlm_url,
            gpu_id=args.gpu_id,
            egl_id=args.egl_id,
            omp_threads=args.omp_threads,
            timeout_s=args.timeout_s,
            max_cold_per_gpu=args.max_cold_per_gpu,
        )
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)

    elapsed = round(time.monotonic() - t0, 1)
    task["elapsed_s"] = elapsed
    task["worker_id"] = args.worker_id
    task["result_msg"] = msg
    if ok:
        added = _enqueue_baselines_for_main(todo, done, task)
        _atomic_write_json(done / orig_name, task)
        print(
            f"[{args.worker_id}] DONE {task['task_id']} in {elapsed}s (+{added} baselines)",
            flush=True,
        )
    else:
        attempts = int(task.get("attempts", 0)) + 1
        task["attempts"] = attempts
        dest = todo if attempts < args.max_attempts else failed
        label = f"RETRY({attempts})" if attempts < args.max_attempts else "FAILED"
        _atomic_write_json(dest / orig_name, task)
        print(f"[{args.worker_id}] {label} {task['task_id']}: {msg}", flush=True)
    claim_path.unlink(missing_ok=True)


def _cmd_worker(args: argparse.Namespace) -> None:
    todo, claimed, done, failed = _ensure_dirs(args.queue_dir)
    stop_file = args.queue_dir / "STOP"
    idle_since: float | None = None
    while not stop_file.exists():
        _reclaim_stale(todo, claimed, stale_s=args.stale_s)
        claim_path = _claim_next_task(todo, claimed, args.worker_id)
        if claim_path is None:
            active_claims = any(p.is_file() for p in claimed.iterdir())
            if active_claims:
                idle_since = None
            else:
                idle_since = idle_since or time.time()
                if time.time() - idle_since >= args.idle_exit_s:
                    print(f"[{args.worker_id}] queue idle for {args.idle_exit_s}s; exiting.")
                    return
            time.sleep(3.0)
            continue
        idle_since = None
        _process_claimed_task(claim_path, todo=todo, done=done, failed=failed, args=args)
    print(f"[{args.worker_id}] STOP sentinel detected; exiting.")


def _cmd_status(args: argparse.Namespace) -> None:
    todo, claimed, done, failed = _ensure_dirs(args.queue_dir)
    counts = {
        "todo": sum(1 for p in todo.iterdir() if p.is_file()),
        "claimed": sum(1 for p in claimed.iterdir() if p.is_file()),
        "done": sum(1 for p in done.iterdir() if p.is_file()),
        "failed": sum(1 for p in failed.iterdir() if p.is_file()),
    }
    by_lane: dict[str, dict[str, int]] = {}
    for state, directory in (
        ("todo", todo),
        ("claimed", claimed),
        ("done", done),
        ("failed", failed),
    ):
        for item in directory.iterdir():
            if not item.is_file():
                continue
            parts = item.name.split("_")
            lane = parts[1] if len(parts) > 2 else "?"
            mode = parts[2] if len(parts) > 3 else "?"
            key = f"{lane}/{mode}"
            by_lane.setdefault(key, {"todo": 0, "claimed": 0, "done": 0, "failed": 0})
            by_lane[key][state] += 1
    print(json.dumps({"totals": counts, "by_lane_mode": by_lane}, indent=2, sort_keys=True))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Lock-free PFS work-stealing queue.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    enq = sub.add_parser("enqueue", help="Enqueue cases for a lane/mode.")
    enq.add_argument("--queue-dir", type=Path, required=True)
    enq.add_argument("--lane", required=True)
    enq.add_argument("--mode", default="none")
    enq.add_argument("--priority", type=int, default=30)
    enq.add_argument("--code-dir", type=Path, required=True)
    enq.add_argument("--dataset-root", type=Path, required=True)
    enq.add_argument("--out-root", type=Path, required=True)
    enq.add_argument("--asset-cache-dir", type=Path, required=True)
    enq.add_argument(
        "--profile", default="configs/profiles/sota_sam2_moge2_hy3d2_qwen27b_mujoco.yaml"
    )
    enq.add_argument("--cases", default="")
    enq.add_argument("--max-frames", type=int, default=12)
    enq.add_argument("--render-frames", type=int, default=0)
    enq.add_argument("--num-steps", type=int, default=60)
    enq.add_argument("--cache-only", action="store_true")
    enq.add_argument("--no-render", action="store_true")
    enq.add_argument("--auto-baselines", action="store_true")

    wrk = sub.add_parser("worker", help="Run a work-stealing queue worker slot.")
    wrk.add_argument("--queue-dir", type=Path, required=True)
    wrk.add_argument("--worker-id", required=True)
    wrk.add_argument("--python-bin", required=True)
    wrk.add_argument("--vlm-url", required=True)
    wrk.add_argument("--gpu-id", required=True)
    wrk.add_argument("--egl-id", required=True)
    wrk.add_argument("--omp-threads", type=int, default=8)
    wrk.add_argument("--timeout-s", type=int, default=2400)
    wrk.add_argument("--stale-s", type=float, default=600.0)
    wrk.add_argument("--idle-exit-s", type=float, default=1800.0)
    wrk.add_argument("--max-attempts", type=int, default=2)
    wrk.add_argument("--max-cold-per-gpu", type=int, default=2)

    st = sub.add_parser("status", help="Inspect queue progress.")
    st.add_argument("--queue-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "enqueue":
        _cmd_enqueue(args)
    elif args.cmd == "worker":
        _cmd_worker(args)
    else:
        _cmd_status(args)


if __name__ == "__main__":
    main(sys.argv[1:])
