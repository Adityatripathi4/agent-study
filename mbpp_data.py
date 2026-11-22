"""Load MBPP (full or sanitized) and hand back a frozen 20-task subset.

The two variants store different fields. Everything downstream sees one
normalised shape:

    task_id, text, code, test_list, test_setup_code, variant

full      -> text, test_setup_code
sanitized -> prompt (-> text), test_imports (-> test_setup_code)
"""
import json, os, urllib.request
import config


def _fetch(variant: str) -> str:
    src = config.MBPP_SOURCES[variant]
    path = src["cache"]
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"[mbpp] downloading {variant} from {src['url']}")
        urllib.request.urlretrieve(src["url"], path)
    return path


def _normalise(rec: dict, variant: str) -> dict:
    if variant == "full":
        return {
            "task_id": int(rec["task_id"]),
            "text": rec["text"],
            "code": rec["code"],
            "test_list": list(rec["test_list"]),
            "test_setup_code": rec.get("test_setup_code", "") or "",
            "variant": "full",
        }
    return {
        "task_id": int(rec["task_id"]),
        "text": rec["prompt"],
        "code": rec["code"],
        "test_list": list(rec["test_list"]),
        # sanitized ships imports as a list; the harness execs this before the
        # asserts, which is exactly what test_setup_code is for.
        "test_setup_code": "\n".join(rec.get("test_imports", []) or []),
        "variant": "sanitized",
    }


def load_all(variant: str = None) -> dict:
    """task_id -> normalised record. Cached on disk, so no internet needed
    on a compute node once it has been fetched from a login node."""
    variant = variant or config.MBPP_VARIANT
    if variant not in config.MBPP_SOURCES:
        raise ValueError(f"unknown variant {variant!r}")
    path = _fetch(variant)
    fmt = config.MBPP_SOURCES[variant]["format"]

    with open(path, encoding="utf-8") as fh:
        if fmt == "json":
            raw = json.load(fh)
        else:
            raw = [json.loads(l) for l in fh if l.strip()]

    return {int(r["task_id"]): _normalise(r, variant) for r in raw}


def load_tasks(task_ids=None, limit: int = None, variant: str = None) -> list:
    variant = variant or config.MBPP_VARIANT
    ids = list(task_ids or config.task_ids(variant))
    all_tasks = load_all(variant)
    missing = [t for t in ids if t not in all_tasks]
    if missing:
        raise KeyError(
            f"task_ids not present in MBPP {variant}: {missing}. "
            f"(the sanitized subset drops many task_ids -- check config)")
    tasks = [all_tasks[t] for t in ids]
    return tasks[:limit] if limit else tasks


if __name__ == "__main__":
    import sys
    variant = sys.argv[1] if len(sys.argv) > 1 else config.MBPP_VARIANT
    ts = load_tasks(variant=variant)
    print(f"[{variant}] {len(ts)} tasks: "
          f"{[t['task_id'] for t in ts]}")
    t = ts[0]
    print("\n--- example ---")
    print("text:", t["text"])
    print("tests:", *t["test_list"], sep="\n  ")
    print("setup code:", repr(t["test_setup_code"]))
