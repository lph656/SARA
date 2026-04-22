import os
import sys
import json
import math
import shutil
import argparse
import subprocess
from pathlib import Path


def load_full_edit_data(data_dir: str, data_type: str):
    if data_type == 'ZsRE':
        edit_path = os.path.join(data_dir, data_type, 'zsre_mend_edit.json')
    elif data_type == 'medversa_500set':
        edit_path = os.path.join(data_dir, data_type, 'medversa_edit.json')
    elif data_type == 'medcf++_500set':
        edit_path = os.path.join(data_dir, data_type, 'medcf++_edit.json')
    elif data_type == 'hallucination':
        edit_path = os.path.join(data_dir, data_type, 'hallucination-edit.json')
    elif data_type == 'temporal':
        edit_path = os.path.join(data_dir, data_type, 'temporal-edit.json')
    else:
        raise NotImplementedError(f'Unsupported data_type: {data_type}')

    with open(edit_path, 'r', encoding='utf-8') as f:
        edit_data = json.load(f)
    return edit_data


def decide_num_runs(total_cases: int, ds_size: int):
    """
    按你的需求：
    - 单次编辑（ds_size=1）：100 次
    - 连续10次编辑：10 次
    - 连续50次编辑：2 次
    - 连续100次编辑：1 次
    """
    if ds_size == 1:
        return total_cases
    elif ds_size == 10:
        return 10
    elif ds_size == 50:
        return 2
    elif ds_size == 100:
        return 1
    else:
        # 兜底：尽量均匀覆盖整个数据集
        return max(1, total_cases // ds_size)


def build_run_slices(total_cases: int, ds_size: int, num_runs: int):
    """
    构造每次实验所用的数据切片。
    规则：
    - ds_size=1：第 i 次跑第 i 条
    - ds_size=10：跑 10 个不重叠块
    - ds_size=50：跑 2 个不重叠块
    - ds_size=100：跑全部
    """
    slices = []

    if ds_size * num_runs <= total_cases:
        for i in range(num_runs):
            start = i * ds_size
            end = start + ds_size
            slices.append((start, end))
    else:
        # 如果用户传了别的 ds_size，做一个尽量均匀分块
        for i in range(num_runs):
            start = min(i * ds_size, max(0, total_cases - ds_size))
            end = min(start + ds_size, total_cases)
            slices.append((start, end))

    return slices


def flatten_number(x):
    """
    把 [0.8] / 0.8 / np-like number 统一成 float
    """
    if isinstance(x, list):
        if len(x) == 0:
            return None
        return flatten_number(x[0])
    if isinstance(x, (int, float)):
        return float(x)
    return None


def summarize_single_run(metrics):
    """
    从单次 run 的 metrics.json 中提取平均结果
    """
    result = {
        "rewrite_acc": [],
        "rephrase_acc": [],
        "locality_acc": [],
        "avg": None,
    }

    for item in metrics:
        post = item.get("post", {})

        if "rewrite_acc" in post:
            val = flatten_number(post["rewrite_acc"])
            if val is not None:
                result["rewrite_acc"].append(val)

        if "rephrase_acc" in post:
            val = flatten_number(post["rephrase_acc"])
            if val is not None:
                result["rephrase_acc"].append(val)

        locality = post.get("locality", {})
        if "neighborhood_acc" in locality:
            loc_val = locality["neighborhood_acc"]
            if isinstance(loc_val, list) and len(loc_val) > 0:
                vals = [flatten_number(v) for v in loc_val]
                vals = [v for v in vals if v is not None]
                if len(vals) > 0:
                    result["locality_acc"].append(sum(vals) / len(vals))
            else:
                val = flatten_number(loc_val)
                if val is not None:
                    result["locality_acc"].append(val)

    rewrite_mean = (
        sum(result["rewrite_acc"]) / len(result["rewrite_acc"])
        if len(result["rewrite_acc"]) > 0 else None
    )
    rephrase_mean = (
        sum(result["rephrase_acc"]) / len(result["rephrase_acc"])
        if len(result["rephrase_acc"]) > 0 else None
    )
    locality_mean = (
        sum(result["locality_acc"]) / len(result["locality_acc"])
        if len(result["locality_acc"]) > 0 else None
    )

    avg_items = [x for x in [rewrite_mean, rephrase_mean, locality_mean] if x is not None]
    avg_mean = sum(avg_items) / len(avg_items) if len(avg_items) > 0 else None

    return {
        "Eff.": rewrite_mean,
        "Gen.": rephrase_mean,
        "Loc.": locality_mean,
        "Avg.": avg_mean,
    }


def mean_of_key(run_summaries, key):
    vals = [r[key] for r in run_summaries if r[key] is not None]
    if len(vals) == 0:
        return None
    return sum(vals) / len(vals)


def write_summary_txt(path, header_info, run_summaries, final_summary):
    with open(path, "w", encoding="utf-8") as f:
        f.write("=== Experiment Summary ===\n")
        for k, v in header_info.items():
            f.write(f"{k}: {v}\n")

        f.write("\n=== Per-run Summary ===\n")
        for i, item in enumerate(run_summaries, start=1):
            f.write(
                f"Run {i:03d}: "
                f"Eff.={item['Eff.']}, "
                f"Gen.={item['Gen.']}, "
                f"Loc.={item['Loc.']}, "
                f"Avg.={item['Avg.']}\n"
            )

        f.write("\n=== Final Mean Summary ===\n")
        f.write(f"Eff.={final_summary['Eff.']}\n")
        f.write(f"Gen.={final_summary['Gen.']}\n")
        f.write(f"Loc.={final_summary['Loc.']}\n")
        f.write(f"Avg.={final_summary['Avg.']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--editing_method', required=True, type=str)
    parser.add_argument('--hparams_dir', required=True, type=str)
    parser.add_argument('--data_dir', required=True, type=str)
    parser.add_argument('--data_type', required=True, type=str,
                        choices=['ZsRE', 'temporal', 'hallucination', 'medversa_500set', 'medcf++_500set'])
    parser.add_argument('--output_root', required=True, type=str)
    parser.add_argument('--ds_size', required=True, type=int)
    parser.add_argument('--sequential_edit', action="store_true")
    args = parser.parse_args()

    full_edit_data = load_full_edit_data(args.data_dir, args.data_type)
    total_cases = len(full_edit_data)

    num_runs = decide_num_runs(total_cases=total_cases, ds_size=args.ds_size)
    run_slices = build_run_slices(total_cases=total_cases, ds_size=args.ds_size, num_runs=num_runs)

    exp_dir = os.path.join(
        args.output_root,
        f"{args.data_type}_{args.editing_method}_chunk{args.ds_size}_Sequential={args.sequential_edit}"
    )
    os.makedirs(exp_dir, exist_ok=True)

    print(f"Total cases      : {total_cases}")
    print(f"Chunk size       : {args.ds_size}")
    print(f"Number of runs   : {num_runs}")
    print(f"Experiment dir   : {exp_dir}")

    # 原始脚本路径
    base_dir = Path(__file__).resolve().parent
    original_runner = base_dir.parent / "examples" / "run_wise_editing.py"

    run_summaries = []

    for run_idx, (start, end) in enumerate(run_slices, start=1):
        print("\n" + "=" * 80)
        print(f"Run {run_idx}/{num_runs}")
        print("=" * 80)

        run_output_dir = os.path.join(exp_dir, f"run_{run_idx:03d}")
        os.makedirs(run_output_dir, exist_ok=True)

        # 每一轮单独子进程执行，避免显存残留
        cmd = [
            sys.executable, str(original_runner),
            "--editing_method", args.editing_method,
            "--hparams_dir", args.hparams_dir,
            "--data_dir", args.data_dir,
            "--data_type", args.data_type,
            "--ds_size", str(end),   # 先取前 end 条
            "--output_dir", run_output_dir,
        ]

        if args.sequential_edit:
            cmd.append("--sequential_edit")

        # 这里通过环境变量把当前 run 只取 [start:end] 这段数据
        env = os.environ.copy()
        env["WISE_REPEAT_START"] = str(start)
        env["WISE_REPEAT_END"] = str(end)

        proc = subprocess.run(cmd, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Run {run_idx} failed with return code {proc.returncode}")

        # 原始输出文件名规则
        output_json = None
        for fname in os.listdir(run_output_dir):
            if fname.endswith(".json"):
                output_json = os.path.join(run_output_dir, fname)
                break

        if output_json is None:
            raise FileNotFoundError(f"No metrics json found in {run_output_dir}")

        with open(output_json, 'r', encoding='utf-8') as f:
            metrics = json.load(f)

        run_summary = summarize_single_run(metrics)
        run_summaries.append(run_summary)

        summary_txt_path = os.path.join(exp_dir, f"run_{run_idx:03d}_summary.txt")
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            f.write(f"run_id: {run_idx}\n")
            f.write(f"data_range: [{start}, {end})\n")
            f.write(f"Eff.: {run_summary['Eff.']}\n")
            f.write(f"Gen.: {run_summary['Gen.']}\n")
            f.write(f"Loc.: {run_summary['Loc.']}\n")
            f.write(f"Avg.: {run_summary['Avg.']}\n")

        final_metrics_path = os.path.join(exp_dir, f"run_{run_idx:03d}_metrics.json")
        shutil.copy(output_json, final_metrics_path)

        print(f"Saved run metrics : {final_metrics_path}")
        print(f"Saved run summary : {summary_txt_path}")

    final_summary = {
        "Eff.": mean_of_key(run_summaries, "Eff."),
        "Gen.": mean_of_key(run_summaries, "Gen."),
        "Loc.": mean_of_key(run_summaries, "Loc."),
        "Avg.": mean_of_key(run_summaries, "Avg."),
    }

    final_summary_json = os.path.join(exp_dir, "final_summary.json")
    with open(final_summary_json, "w", encoding="utf-8") as f:
        json.dump({
            "total_cases": total_cases,
            "chunk_size": args.ds_size,
            "num_runs": num_runs,
            "run_summaries": run_summaries,
            "final_mean": final_summary,
        }, f, indent=4, ensure_ascii=False)

    final_summary_txt = os.path.join(exp_dir, "final_summary.txt")
    write_summary_txt(
        path=final_summary_txt,
        header_info={
            "editing_method": args.editing_method,
            "data_type": args.data_type,
            "total_cases": total_cases,
            "chunk_size": args.ds_size,
            "num_runs": num_runs,
            "sequential_edit": args.sequential_edit,
        },
        run_summaries=run_summaries,
        final_summary=final_summary
    )

    print("\n" + "=" * 80)
    print("Final Mean Summary")
    print("=" * 80)
    print(final_summary)
    print(f"Saved final summary json: {final_summary_json}")
    print(f"Saved final summary txt : {final_summary_txt}")
