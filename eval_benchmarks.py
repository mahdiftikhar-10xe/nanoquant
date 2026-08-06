#!/usr/bin/env python
"""
Eval-only harness: load an already-quantized NanoQuant checkpoint and score it on
extra lm-eval-harness benchmarks (e.g. humaneval, math500).

Does NOT re-quantize. `from_pretrained_quantize` loads the .pt when it exists
(the calibration path only fires on a missing checkpoint), so no calib dataset is
downloaded and the model is scored exactly as saved by the quantize run.

Calls `simple_evaluate` directly rather than going through
`nanoquant.utils.eval_utils.evaluate_model`, because HumanEval executes generated
code and needs `confirm_run_unsafe_code=True` + `HF_ALLOW_CODE_EVAL=1`, which that
wrapper does not expose.

Example:
    HF_ALLOW_CODE_EVAL=1 python eval_benchmarks.py \\
        --model_id Qwen/Qwen3-1.7B \\
        --quant_layers "0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19,20,21,22,23,24,25,26,27" \\
        --bits 1.0 \\
        --qmodel_path checkpoints/Qwen3-1.7B__keep12_15_metamathqa__1p0bit.pt \\
        --tasks humaneval,math500 \\
        --limit 250 \\
        --output_dir results/Qwen3-1.7B__keep12_15_metamathqa__1p0bit
"""
import argparse
import json
import os
from pathlib import Path

import torch

from nanoquant.modules.hub import NanoQuantConfigDataclass, NanoQuantModel
from nanoquant.utils.load_utils import load_tokenizer
from nanoquant.utils.utils import cleanup_memory


def parse_args():
    p = argparse.ArgumentParser(description="Eval a quantized checkpoint on extra benchmarks")
    p.add_argument("--model_id", default="Qwen/Qwen3-1.7B")
    p.add_argument("--quant_layers", default=None,
                   help="Unused on the checkpoint-load path (structure comes from the .pt); "
                        "accepted only for parity with the quantize scripts.")
    p.add_argument("--quant_modules", default="all", choices=["all", "attn", "mlp"])
    p.add_argument("--int4_layers", default="",
                   help="Unused on the checkpoint-load path: INT4 layers and their group "
                        "size are recovered from the .pt (group_size = in_features // "
                        "scales.shape[1]). Accepted only for parity with the quantize scripts.")
    p.add_argument("--int4_group_size", type=int, default=128,
                   help="Unused on the checkpoint-load path; see --int4_layers.")
    p.add_argument("--bits", type=float, default=1.0)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--calib_dataset", default="metamathqa",
                   help="Unused on the checkpoint-load path; kept so the config matches the quantize run.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--qmodel_path", default=None,
                   help="Existing quantized checkpoint (.pt) to load and evaluate. "
                        "Required unless --fp_baseline is passed.")
    p.add_argument("--fp_baseline", action="store_true",
                   help="Skip quantization entirely and score the unmodified bf16 model from "
                        "the Hub. Gives the reference number the quantized run is compared "
                        "against. Ignores --qmodel_path / --bits / --quant_layers.")
    p.add_argument("--tasks", default="humaneval,math500",
                   help="Comma-separated lm-eval task names.")
    p.add_argument("--num_fewshot", type=int, default=-1,
                   help="-1 => harness default per task (humaneval=0-shot, math500=4-shot).")
    p.add_argument("--limit", type=int, default=250, help="Per-task sample limit.")
    p.add_argument("--log_samples", action="store_true",
                   help="Dump every per-sample generation to "
                        "<output_dir>/<prefix>_<task>_samples.jsonl and print the first few. "
                        "A score of exactly 0.0 is uninterpretable without this: it does not "
                        "distinguish 'model emits prose / loops' from 'right logic, wrong "
                        "indentation or stop token', which need different fixes.")
    p.add_argument("--print_samples", type=int, default=5,
                   help="How many logged generations to print into the run log (0 = none).")
    p.add_argument("--batch_size", default="auto",
                   help='Integer batch size, or "auto" to let the harness pick.')
    p.add_argument("--output_dir", default="results/eval_benchmarks")
    return p.parse_args()


def dump_samples(samples_by_task, out_dir, prefix, n_print):
    """
    Write per-sample generations to JSONL and echo the first few into the run log.

    Only the fields needed to read a failure are printed: the prompt tail (so the log
    stays readable), the model's raw continuation, the post-filter answer the metric
    actually scored, and that sample's score. On a code task the raw-vs-filtered pair is
    what separates a capability failure from a formatting one — the same distinction the
    GSM8K strict-vs-flexible gap measures.
    """
    for task, samples in samples_by_task.items():
        out_file = out_dir / f"{prefix}_{task}_samples.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s, default=str) + "\n")
        print(f"[samples] {task}: {len(samples)} generations -> {out_file}")

        for s in samples[:n_print]:
            doc = s.get("doc", {})
            prompt = doc.get("prompt") or doc.get("text") or doc.get("question") or ""
            # Metric key varies by task (pass@1, exact_match, …); report whatever is scalar.
            scores = {k: v for k, v in s.items()
                      if isinstance(v, (int, float, bool)) and k not in ("doc_id",)}
            print("\n" + "=" * 70)
            print(f"[{task}] doc_id={s.get('doc_id')}  scores={scores}")
            print(f"--- prompt (last 400 chars) ---\n{str(prompt)[-400:]}")
            print(f"--- raw generation ---\n{str(s.get('resps'))[:1200]}")
            print(f"--- filtered (what was scored) ---\n{str(s.get('filtered_resps'))[:1200]}")
        print("=" * 70)


def run_tasks(args, q_model, out_dir):
    """Score an already-loaded model (quantized or fp baseline) on args.tasks."""
    tokenizer = load_tokenizer(args.model_id)

    # Direct simple_evaluate call so we can pass confirm_run_unsafe_code (HumanEval
    # runs generated code). HF_ALLOW_CODE_EVAL=1 must also be set in the environment.
    from lm_eval.evaluator import simple_evaluate

    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    device = str(next(q_model.parameters()).device)
    # simple_evaluate wants an int batch size or the literal "auto".
    batch_size = args.batch_size if args.batch_size == "auto" else int(args.batch_size)
    needs_code = any("humaneval" in t or "mbpp" in t for t in task_names)
    if needs_code and os.environ.get("HF_ALLOW_CODE_EVAL") != "1":
        print("[WARN] HF_ALLOW_CODE_EVAL != 1; HumanEval will refuse to execute generated code.")

    prefix = "fp_baseline" if args.fp_baseline else "extra_benchmarks"

    results = {}
    # Run each task separately so one failure (e.g. an unknown task name) doesn't
    # sink the others, and so partial results still get written.
    for task in task_names:
        print(f"\n[eval] {task} (limit={args.limit})\n")
        try:
            harness = simple_evaluate(
                model="hf",
                model_args={"pretrained": q_model, "tokenizer": tokenizer},
                tasks=[task],
                num_fewshot=None if args.num_fewshot < 0 else args.num_fewshot,
                batch_size=batch_size,
                device=device,
                limit=None if args.limit == -1 else args.limit,
                confirm_run_unsafe_code=True,
                log_samples=args.log_samples,
            )
            results.update(harness["results"])
            print(json.dumps(harness["results"], indent=2))
            if args.log_samples:
                dump_samples(harness.get("samples", {}), out_dir, prefix, args.print_samples)
        except Exception as e:  # noqa: BLE001 - want partial results on any task failure
            print(f"[ERROR] task '{task}' failed: {e}")
            results[task] = {"error": str(e)}

    # Name the file by task set so successive runs (humaneval, minerva_math, …)
    # don't clobber each other's results in the same output_dir. The fp baseline
    # gets its own prefix so it never overwrites a quantized run's numbers.
    tasks_slug = "_".join(task_names)
    out_file = out_dir / f"{prefix}_{tasks_slug}_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone. Results written to {out_file}")
    return results


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.fp_baseline:
        if not args.qmodel_path:
            raise SystemExit("--qmodel_path is required unless --fp_baseline is passed.")
        if not os.path.exists(args.qmodel_path):
            raise FileNotFoundError(
                f"Checkpoint {args.qmodel_path} not found. Run the quantize script first; "
                f"this harness only loads and evaluates, it does not quantize."
            )

    print("===============================================================")
    print(f" Eval-only: {'fp16 baseline (no quantization)' if args.fp_baseline else args.qmodel_path}")
    print(f"   model_id : {args.model_id}")
    print(f"   tasks    : {args.tasks}")
    print(f"   limit    : {args.limit}")
    print("===============================================================")

    if args.fp_baseline:
        # Reference run: the stock bf16 model, straight from the Hub. No wrapper, no
        # .pt, no calibration — every quantized number is read against this.
        from nanoquant.utils.load_utils import load_model

        q_model = load_model(args.model_id, seqlen=args.seqlen, device_map="cuda")
        cleanup_memory()
        q_model.eval().cuda()
        return run_tasks(args, q_model, out_dir)

    # Rebuild the config so from_pretrained_quantize can reconstruct the wrapper,
    # then load the saved weights (calibration does not run when the .pt exists).
    quant_config = NanoQuantConfigDataclass(
        model_id=args.model_id,
        bits=args.bits,
        seed=args.seed,
        calib_dataset=args.calib_dataset,
        seqlen=args.seqlen,
        device_map="cpu",
        quant_layers=args.quant_layers,
        quant_modules=args.quant_modules,
        int4_layers=args.int4_layers,
        int4_group_size=args.int4_group_size,
        tune_model=True,
    )

    nanoquant_model = NanoQuantModel.from_pretrained_quantize(
        model_id=args.model_id,
        qmodel_path=args.qmodel_path,
        quant_config=quant_config,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    q_model = nanoquant_model.model
    while isinstance(q_model, NanoQuantModel):
        q_model = q_model.model
    cleanup_memory()
    q_model.eval().cuda()

    run_tasks(args, q_model, out_dir)


if __name__ == "__main__":
    main()
