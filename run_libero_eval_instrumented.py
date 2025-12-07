#!/usr/bin/env python3
"""
run_libero_eval_instrumented.py

OpenVLA LIBERO evaluation with comprehensive instrumentation.
Built directly on the original OpenVLA eval script, preserving:
- tqdm progress bars
- success-rate logging and W&B hooks
- rollout video saving

Adds:
- per-step timings (preprocess/model/env/total), memory (alloc/res/peak)
- prompt length & KV-cache estimate
- summary.json with P50/P90/P99
- mem_snapshot.pkl (PyTorch memory-viz)
- time_breakdown.png, mem_breakdown.png
- optional top-ops plots (short profiler window)
"""

import os
import sys
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import draccus
import numpy as np
import torch
import tqdm
from torch.profiler import profile, ProfilerActivity
from libero.libero import benchmark
import wandb

# Append current directory so that interpreter can find experiments.robot
sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)

# ----------------- helpers -----------------

def _bytes_per_dtype(dtype: torch.dtype) -> float:
    return {
        torch.float32: 4.0,
        torch.float16: 2.0,
        torch.bfloat16: 2.0,
        torch.int8: 1.0,
    }.get(dtype, 4.0)

def _estimate_weights_bytes(model: torch.nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += int(p.numel() * _bytes_per_dtype(p.dtype))
    return total

def _estimate_kv_bytes(hf_cfg, seq_len: int, dtype: torch.dtype) -> int:
    """Upper-bound KV-cache size: 2 * L * S * H * bytes/elem."""
    if hf_cfg is None:
        return 0
    L = getattr(hf_cfg, "num_hidden_layers", None)
    H = getattr(hf_cfg, "hidden_size", None)
    if L is None or H is None or seq_len <= 0:
        return 0
    return int(2 * int(L) * int(seq_len) * int(H) * _bytes_per_dtype(dtype))

def _torch_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]

# ----------------- config -----------------

@dataclass
class GenerateConfig:
    # ==================== Original (kept) ====================
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = ""
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    center_crop: bool = True

    task_suite_name: str = "libero_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 50

    run_id_note: Optional[str] = None
    local_log_dir: str = "./experiments/logs"

    use_wandb: bool = False
    wandb_project: str = "YOUR_WANDB_PROJECT"
    wandb_entity: str = "YOUR_WANDB_ENTITY"

    seed: int = 7

    # ==================== Additions ====================
    dtype: str = "bf16"                 # bf16 | fp16 | fp32
    attn_impl: str = "flash_attention_2"  # flash_attention_2 | sdpa | eager
    profile_ops: bool = False           # short profiler window (plots)
    profile_steps: int = 3              # steps to profile at start
    num_tasks: int = -1
@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> None:
    # ---------- validation ----------
    assert cfg.pretrained_checkpoint is not None, "cfg.pretrained_checkpoint must not be None!"
    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"
    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Set --center_crop True for image_aug checkpoints!"

    # ---------- setup ----------
    torch.set_grad_enabled(False)
    set_seed_everywhere(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # (important for OpenVLA loaders that read this hint)
    os.environ["OPENVLA_ATTN_IMPL"] = cfg.attn_impl

    # [OpenVLA] Set action un-normalization key (required downstream)
    cfg.unnorm_key = cfg.task_suite_name

    # ---------- load model ----------
    print("[*] Instantiating Pretrained VLA model")
    model = get_model(cfg)   # honors dtype/quant/attn via repo helpers
    model.eval()
    torch.cuda.synchronize()

    # Validate unnorm key (original behavior with _no_noops fallback)
    if cfg.model_family == "openvla" and hasattr(model, "norm_stats"):
        ns = model.norm_stats
        if cfg.unnorm_key not in ns and f"{cfg.unnorm_key}_no_noops" in ns:
            cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
        assert cfg.unnorm_key in ns, (
            f"Action un-norm key '{cfg.unnorm_key}' not found in VLA norm_stats!"
        )

    # HF config for KV estimate (best-effort)
    hf_cfg = getattr(getattr(model, "config", None), "text_config", None) or getattr(model, "config", None)

    # Processor (for prompt length tokenization)
    print("[*] Preparing processor")
    processor = None
    if cfg.model_family == "openvla":
        try:
            processor = get_processor(cfg)
        except Exception as e:
            print(f"[warn] processor load failed (continuing): {e}")

    # ---------- logging / outputs ----------
    run_id = f"EVAL-{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"
    if cfg.run_id_note:
        run_id += f"--{cfg.run_id_note}"

    os.makedirs(cfg.local_log_dir, exist_ok=True)
    # Original text log
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    print(f"Logging to local log file: {local_log_filepath}")

    # Instrumentation dir
    out_dir = Path(cfg.local_log_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_csv = out_dir / "steps.csv"
    summary_json = out_dir / "summary.json"
    mem_snapshot = out_dir / "mem_snapshot.pkl"

    # WandB (same semantics as original)
    if cfg.use_wandb:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=run_id)

    # ---------- LIBERO suite ----------
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    print(f"Task suite: {cfg.task_suite_name}")
    log_file.write(f"Task suite: {cfg.task_suite_name}\n")

    # Image size expected by model
    resize_size = get_image_resize_size(cfg)

    # Memory tracking (private APIs guarded)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.memory._record_memory_history(max_entries=200000)
    except Exception:
        pass

    run_dtype = _torch_dtype(cfg.dtype)

    # Accumulators for summary (no pandas required)
    all_pre_ms, all_model_ms, all_env_ms, all_total_ms = [], [], [], []
    global_peak_mb = 0.0

    # Optional short profiler window (first N model calls)
    remaining_profile_steps = cfg.profile_steps if cfg.profile_ops else 0
    def maybe_profile(fn):
        nonlocal remaining_profile_steps
        if remaining_profile_steps <= 0:
            return fn()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True, profile_memory=True
        ) as prof:
            out = fn()
        remaining_profile_steps -= 1
        if remaining_profile_steps == 0:
            # dump top-ops plots
            try:
                import matplotlib.pyplot as plt
                ka = prof.key_averages()
                top_t = sorted(ka, key=lambda k: k.self_cuda_time_total, reverse=True)[:20]
                names_t = [o.key for o in top_t]
                times_s = [o.self_cuda_time_total/1e6 for o in top_t]  # us->s
                
                # Time breakdown plot with wider figure and adjusted margins
                fig, ax = plt.subplots(figsize=(10, 8))  # Wider figure
                ax.barh(names_t, times_s)
                ax.invert_yaxis()
                ax.set_xlabel("Self CUDA time (s)")
                ax.set_title("Top 20 Ops by Self CUDA Time")
                plt.subplots_adjust(left=0.35)  # More space for labels on left
                plt.savefig(out_dir/"top_ops_time.png", bbox_inches='tight', dpi=100)
                plt.close()

                top_m = sorted(ka, key=lambda k: getattr(k, "self_cuda_memory_usage", 0), reverse=True)[:20]
                names_m = [o.key for o in top_m]
                mem_mb = [getattr(o, "self_cuda_memory_usage", 0)/(1024**2) for o in top_m]
                # Memory breakdown plot with wider figure and adjusted margins  
                fig, ax = plt.subplots(figsize=(10, 8))  # Wider figure
                ax.barh(names_m, mem_mb)
                ax.invert_yaxis()
                ax.set_xlabel("Self CUDA memory (MiB)")
                ax.set_title("Top 20 Ops by Self CUDA Memory")
                plt.subplots_adjust(left=0.35)  # More space for labels
                plt.savefig(out_dir/"top_ops_memory.png", bbox_inches='tight', dpi=100)
                plt.close()
            except Exception as e:
                print(f"[warn] profiler plotting failed: {e}")
        return out

    # -------- evaluation loop (preserve tqdm & logs) --------
    total_episodes, total_successes = 0, 0
    with open(steps_csv, "w", newline="") as fcsv, torch.inference_mode():
        writer = csv.DictWriter(
            fcsv,
            fieldnames=[
                "episode","task_id","step",
                "t_pre_ms","t_model_ms","t_env_ms","t_total_ms",
                "mem_alloc_mb","mem_reserved_mb","peak_alloc_mb",
                "prompt_len","kv_est_mb","success"
            ],
        )
        writer.writeheader()
        # Determine how many tasks to run
        tasks_to_run = num_tasks_in_suite if cfg.num_tasks == -1 else min(cfg.num_tasks, num_tasks_in_suite)
        print(f"Running {tasks_to_run} out of {num_tasks_in_suite} available tasks")

        for task_id in tqdm.tqdm(range(tasks_to_run), desc="Tasks"):
            task = task_suite.get_task(task_id)
            # default init states + env
            initial_states = task_suite.get_task_init_states(task_id)
            env, task_description = get_libero_env(task, cfg.model_family, resolution=256)

            # Per-suite max steps (same as original)
            if cfg.task_suite_name == "libero_spatial":
                max_steps = 220
            elif cfg.task_suite_name == "libero_object":
                max_steps = 280
            elif cfg.task_suite_name == "libero_goal":
                max_steps = 300
            elif cfg.task_suite_name == "libero_10":
                max_steps = 520
            elif cfg.task_suite_name == "libero_90":
                max_steps = 400
            else:
                max_steps = 400

            task_episodes, task_successes = 0, 0
            for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task), desc=f"Task {task_id} episodes", leave=False):
                print(f"\nTask: {task_description}")
                log_file.write(f"\nTask: {task_description}\n")

                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])

                t = 0
                replay_images = []
                done = False

                print(f"Starting episode {task_episodes+1}...")
                log_file.write(f"Starting episode {task_episodes+1}...\n")

                while t < max_steps + cfg.num_steps_wait:
                    try:
                        # wait steps
                        if t < cfg.num_steps_wait:
                            obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                            t += 1
                            continue

                        step_t0 = time.perf_counter()
                        torch.cuda.synchronize()

                        # preprocess
                        pre_t0 = time.perf_counter()
                        img = get_libero_image(obs, resize_size)
                        replay_images.append(img)
                        pre_ms = (time.perf_counter() - pre_t0) * 1000.0

                        # prompt length (best-effort)
                        prompt_len = 0
                        if processor is not None:
                            try:
                                batch = processor(text=task_description, images=img, return_tensors="pt")
                                prompt_len = int(batch["input_ids"].shape[-1])
                            except Exception:
                                pass

                        # build observation dict
                        observation = {
                            "full_image": img,
                            "state": np.concatenate(
                                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                            ),
                        }

                        # model forward (CUDA events)
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)

                        def model_call():
                            return get_action(cfg, model, observation, task_description, processor=processor)

                        ev0.record()
                        action = maybe_profile(model_call)
                        ev1.record(); torch.cuda.synchronize()
                        model_ms = ev0.elapsed_time(ev1)

                        # action post-process (original)
                        action = normalize_gripper_action(action, binarize=True)
                        if cfg.model_family == "openvla":
                            action = invert_gripper_action(action)

                        # env.step
                        env_t0 = time.perf_counter()
                        obs, reward, done, info = env.step(action.tolist())
                        env_ms = (time.perf_counter() - env_t0) * 1000.0

                        # memory stats
                        alloc_mb = torch.cuda.memory_allocated() / (1024**2)
                        reserved_mb = torch.cuda.memory_reserved() / (1024**2)
                        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
                        global_peak_mb = max(global_peak_mb, peak_mb)

                        # KV estimate
                        kv_mb = _estimate_kv_bytes(hf_cfg, max(prompt_len, 1), _torch_dtype(cfg.dtype)) / (1024**2)

                        total_ms = (time.perf_counter() - step_t0) * 1000.0

                        # write row
                        writer.writerow({
                            "episode": total_episodes + 1,
                            "task_id": task_id,
                            "step": t - cfg.num_steps_wait + 1,
                            "t_pre_ms": round(pre_ms,3),
                            "t_model_ms": round(model_ms,3),
                            "t_env_ms": round(env_ms,3),
                            "t_total_ms": round(total_ms,3),
                            "mem_alloc_mb": round(alloc_mb,2),
                            "mem_reserved_mb": round(reserved_mb,2),
                            "peak_alloc_mb": round(peak_mb,2),
                            "prompt_len": int(prompt_len),
                            "kv_est_mb": round(kv_mb,2),
                            "success": bool(done),
                        })
                        fcsv.flush()

                        # accumulate for summary
                        all_pre_ms.append(pre_ms)
                        all_model_ms.append(model_ms)
                        all_env_ms.append(env_ms)
                        all_total_ms.append(total_ms)

                        if done:
                            task_successes += 1
                            total_successes += 1
                            break
                        t += 1

                    except Exception as e:
                        print(f"Caught exception: {e}")
                        log_file.write(f"Caught exception: {e}\n")
                        break

                task_episodes += 1
                total_episodes += 1

                # Save replay video (original behavior)
                try:
                    save_rollout_video(
                        replay_images, total_episodes, success=done,
                        task_description=task_description, log_file=log_file
                    )
                except Exception as e:
                    print(f"[warn] failed to save replay: {e}")

                # Per-episode status (original style)
                print(f"Success: {done}")
                print(f"# episodes completed so far: {total_episodes}")
                print(f"# successes: {total_successes} ({(total_successes / max(total_episodes,1)) * 100:.1f}%)")
                log_file.write(f"Success: {done}\n")
                log_file.write(f"# episodes completed so far: {total_episodes}\n")
                log_file.write(f"# successes: {total_successes} ({(total_successes / max(total_episodes,1)) * 100:.1f}%)\n")
                log_file.flush()

            # Task summaries (original)
            print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
            print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
            log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
            log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
            log_file.flush()
            if cfg.use_wandb:
                wandb.log(
                    {
                        f"success_rate/{task_description}": float(task_successes) / float(task_episodes),
                        f"num_episodes/{task_description}": task_episodes,
                    }
                )

    # Close text log
    log_file.close()

    # Dump memory snapshot (best-effort)
    try:
        torch.cuda.memory._dump_snapshot(str(mem_snapshot))
    finally:
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:
            pass

    # ---------- summary.json ----------
    def _q(arr, p):
        a = np.asarray(arr, dtype=np.float64)
        return float(np.quantile(a, p)) if a.size else float("nan")

    summary = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "flash_attn": (cfg.attn_impl == "flash_attention_2"),
        "dtype": cfg.dtype,
        "quantization": ("8bit" if cfg.load_in_8bit else ("4bit" if cfg.load_in_4bit else "none")),
        "suite": cfg.task_suite_name,
        "episodes": int(total_episodes),
        "successes_total": int(total_successes),
        "success_rate": (float(total_successes) / float(total_episodes)) if total_episodes > 0 else 0.0,
        "p50_model_ms": _q(all_model_ms, 0.50),
        "p90_model_ms": _q(all_model_ms, 0.90),
        "p99_model_ms": _q(all_model_ms, 0.99),
        "p50_total_ms": _q(all_total_ms, 0.50),
        "p90_total_ms": _q(all_total_ms, 0.90),
        "p99_total_ms": _q(all_total_ms, 0.99),
        "peak_alloc_mb": float(global_peak_mb),
    }
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    # ---------- plots ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        med_pre  = _q(all_pre_ms, 0.50)
        med_model = _q(all_model_ms, 0.50)
        med_env   = _q(all_env_ms, 0.50)

        # time breakdown
        plt.figure(figsize=(9, 2.6))
        plt.bar(["Preprocess", "Model", "Env.step"], [med_pre, med_model, med_env])
        plt.ylabel("Median time (ms)")
        plt.title("Execution-Time Breakdown (median)")
        plt.tight_layout(); plt.savefig(out_dir/"time_breakdown.png"); plt.close()

        # memory breakdown
        w_bytes = _estimate_weights_bytes(model)
        peak_bytes = int(global_peak_mb * (1024**2))
        act_bytes = max(peak_bytes - w_bytes, 0)
        plt.figure(figsize=(9, 2.6))
        plt.bar(["Weights", "Activations (peak est)"], [w_bytes/(1024**3), act_bytes/(1024**3)])
        plt.ylabel("GiB"); plt.title("GPU Memory Usage (peak)")
        plt.tight_layout(); plt.savefig(out_dir/"mem_breakdown.png"); plt.close()
    except Exception as e:
        print(f"[warn] plotting failed: {e}")

    # ---------- W&B totals (original semantics) ----------
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": summary["success_rate"],
                "num_episodes/total": total_episodes,
                **{k: v for k, v in summary.items() if k not in ("gpu_name",)}
            }
        )
        wandb.save(str(steps_csv))
        wandb.save(str(summary_json))
        wandb.save(str(local_log_filepath))

    print(f"[✓] Wrote artifacts to: {out_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    eval_libero()
