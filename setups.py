"""The three conditions.

A -- single agent:     task -> code
B -- plan, then code:  task -> (plan + code in one call) -> code   [the control]
C -- planner + coder:  task -> plan -> code                        [the team]

B exists so that, if C beats A, we can tell whether the gain came from having
two agents or merely from planning first.

Every setup returns the same dict shape so the driver and the report don't
care which one ran.
"""
import sandbox
import config

SYSTEM = "You are an expert Python programmer."


def _task_block(task: dict) -> str:
    tests = "\n".join(task["test_list"])
    return (f"{task['text']}\n\n"
            f"Your function must pass these tests exactly as written, so use "
            f"the same function name and argument order:\n{tests}")


def _result(code, calls):
    return {
        "code": code,
        "n_calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "model_seconds": sum(c["seconds"] for c in calls),
        "max_completion_tokens": max(c["completion_tokens"] for c in calls),
        "raw_outputs": [c["text"] for c in calls],
    }


def setup_a(llm, task):
    """Baseline: one call, code straight out."""
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _task_block(task)
         + "\n\nReply with one ```python code block and nothing else."},
    ]
    call = llm.generate(msgs)
    return _result(sandbox.extract_code(call["text"]), [call])


def setup_b(llm, task):
    """Control: same single agent, but told to plan before it writes."""
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _task_block(task) + (
            "\n\nFirst write a short plan as a numbered list of steps. "
            "Then write the implementation in one ```python code block. "
            "The code block must be the last thing in your reply.")},
    ]
    call = llm.generate(msgs)
    return _result(sandbox.extract_code(call["text"]), [call])


def setup_c(llm, task):
    """Team: a planner agent, then a separate coder agent."""
    plan_msgs = [
        {"role": "system", "content":
            "You are a software architect. You never write code."},
        {"role": "user", "content": _task_block(task) + (
            "\n\nWrite a short implementation plan as a numbered list of "
            "steps. Describe the algorithm, the function signature and the "
            "edge cases. Do not write any code.")},
    ]
    plan_call = llm.generate(plan_msgs)
    plan = plan_call["text"].strip()

    code_user = (f"Implement this plan:\n\n{plan}\n\n"
                 "Reply with one ```python code block and nothing else.")
    if config.CODER_SEES_TASK:
        code_user = (f"{_task_block(task)}\n\nA software architect wrote "
                     f"this plan for you:\n\n{plan}\n\n"
                     "Implement it. Reply with one ```python code block "
                     "and nothing else.")

    code_msgs = [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": code_user}]
    code_call = llm.generate(code_msgs)

    out = _result(sandbox.extract_code(code_call["text"]),
                  [plan_call, code_call])
    out["plan"] = plan
    return out


SETUPS = {"A": setup_a, "B": setup_b, "C": setup_c}
