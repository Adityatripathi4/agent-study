"""Driver: setups x tasks x runs -> one JSONL line per sample.

Each line is written and flushed the moment the sample finishes, and a rerun
skips samples already in the file. A killed SLURM job therefore resumes
instead of starting over.

    python run_experiment.py --mock --setups A --limit 5          # smoke test
    python run_experiment.py --setups A --limit 5                 # week 1
    python run_experiment.py --setups A B C --runs 3              # week 3
"""
import argparse, json, os, time
import backends, config, mbpp_data, sandbox
from setups import SETUPS, repair


def load_done(path):
    """{(setup, task_id, run)} already recorded."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done.add((r["setup"], int(r["task_id"]), int(r["run"])))
            except Exception:                       # noqa: BLE001
                continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="+", default=["A"], choices=list(SETUPS))
    ap.add_argument("--runs", type=int, default=1,
                    help="repeats per task (3 for the real experiment)")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N frozen tasks")
    ap.add_argument("--variant", default=config.MBPP_VARIANT,
                    choices=sorted(config.MBPP_SOURCES),
                    help="which MBPP version; each gets its own results file")
    ap.add_argument("--retries", type=int, default=config.RETRIES,
                    help="repair attempts after a failed test run (0 or 1). "
                         "Recorded as a separate condition, e.g. C-r1")
    ap.add_argument("--out", default=None,
                    help="default: results/raw_<variant>_<model>.jsonl")
    ap.add_argument("--model", default=None, help="HF repo id override")
    ap.add_argument("--device", default=None,
                    choices=["cuda", "mps", "cpu"],
                    help="default: cuda, else mps (Apple Silicon), else cpu")
    ap.add_argument("--dtype", default=None,
                    choices=["float16", "float32", "bfloat16"],
                    help="use float32 if local output comes back empty")
    ap.add_argument("--mock", action="store_true",
                    help="canned answers instead of a model (pipeline test)")
    ap.add_argument("--fresh", action="store_true", help="ignore existing results")
    args = ap.parse_args()

    repo = args.model or ("mock" if args.mock else config.MODEL_REPO)
    args.out = args.out or config.results_path(args.variant, repo)
    # the condition label keeps setup and retry budget together, so every
    # downstream grouping (report, analyse) works unchanged
    label = {s: f"{s}-r{args.retries}" if args.retries else s
             for s in args.setups}
    tasks = mbpp_data.load_tasks(limit=args.limit, variant=args.variant)
    print(f"[run] MBPP variant: {args.variant}  model: {repo}  "
          f"retries: {args.retries}")
    print(f"[run] conditions: {[label[s] for s in args.setups]}  "
          f"tasks: {[t['task_id'] for t in tasks]}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.fresh and os.path.exists(args.out):
        os.rename(args.out, args.out + ".bak")
        print(f"[run] moved old results to {args.out}.bak")
    done = load_done(args.out)

    todo = [(s, t, r) for s in args.setups for t in tasks
            for r in range(args.runs)
            if (label[s], int(t["task_id"]), r) not in done]
    print(f"[run] {len(args.setups)} setup(s) x {len(tasks)} tasks x "
          f"{args.runs} run(s) = {len(args.setups) * len(tasks) * args.runs} "
          f"samples; {len(todo)} to do, {len(done)} already in {args.out}")
    if not todo:
        return

    llm = backends.make_backend(mock=args.mock, repo=args.model,
                                device=args.device, dtype=args.dtype)

    with open(args.out, "a", encoding="utf-8") as fh:
        for i, (setup, task, run) in enumerate(todo, 1):
            tid = int(task["task_id"])
            llm.set_seed(config.SEED_BASE + run)
            llm.set_task(task)

            t0 = time.perf_counter()
            gen = SETUPS[setup](llm, task)
            verdict = sandbox.run_tests(gen["code"], task)

            # --- repair attempts -------------------------------------
            attempts = 1
            first_pass = verdict["passed"]
            for _ in range(args.retries):
                if verdict["passed"]:
                    break
                code, call = repair(llm, gen["repair_prefix"],
                                    gen["code"], verdict)
                attempts += 1
                gen["code"] = code
                gen["n_calls"] += 1
                gen["prompt_tokens"] += call["prompt_tokens"]
                gen["completion_tokens"] += call["completion_tokens"]
                gen["model_seconds"] += call["seconds"]
                gen["max_completion_tokens"] = max(
                    gen["max_completion_tokens"], call["completion_tokens"])
                gen["raw_outputs"].append(call["text"])
                verdict = sandbox.run_tests(code, task)
            gen_s = time.perf_counter() - t0

            rec = {
                "setup": label[setup], "base_setup": setup,
                "task_id": tid, "run": run,
                "variant": args.variant,
                "retries": args.retries,
                "attempts": attempts,
                "passed_first_attempt": first_pass,
                "passed": verdict["passed"], "status": verdict["status"],
                "n_passed": verdict["n_passed"], "n_total": verdict["n_total"],
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "total_tokens": gen["prompt_tokens"] + gen["completion_tokens"],
                "n_calls": gen["n_calls"],
                # a call that stopped because it ran out of budget, not
                # because the model finished -- the usual cause of code that
                # will not parse
                "truncated": gen["max_completion_tokens"] >= config.MAX_NEW_TOKENS,
                "max_new_tokens": config.MAX_NEW_TOKENS,
                "wall_seconds": round(gen_s, 3),
                "model_seconds": round(gen["model_seconds"], 3),
                "model": llm.repo, "model_slug": config.model_slug(llm.repo),
                "device": llm.device, "dtype": llm.dtype,
                "temperature": config.TEMPERATURE, "seed": config.SEED_BASE + run,
                "code": gen["code"],
                "raw_outputs": gen["raw_outputs"],
                "plan": gen.get("plan"),
                "failures": verdict["failures"][:5],
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

            why = ("tests_failed" if rec["status"] == "ok"
                   else rec["status"])
            mark = ("PASS" if rec["passed"]
                    else f"fail: {why} ({rec['n_passed']}/{rec['n_total']})")
            if rec["truncated"]:
                mark += " [TRUNC]"
            if rec["attempts"] > 1:
                mark += f" [{rec['attempts']}x]"
            print(f"[{i:>4}/{len(todo)}] {label[setup]:<5} task {tid} run {run}  "
                  f"{mark:<22} {rec['total_tokens']:>6} tok  "
                  f"{rec['wall_seconds']:>7.2f}s")

    print(f"[run] done -> {args.out}")


if __name__ == "__main__":
    main()
