"""The experimental conditions.

A  -- single agent:          task -> code                        [baseline]
B  -- plan, then code:       task -> (plan + code, one call)     [the control]
C  -- planner + coder:       task -> plan -> code                [the team]
Ct -- C, coder also sees the task                                [contrast]

B exists so that, if C beats A, we can tell whether the gain came from having
two agents or merely from planning first.

C vs Ct isolates the information bottleneck. In C the coder works from the
plan ALONE -- if the planner paraphrases the task badly or invents a function
name, the coder has no way to notice. In Ct the coder sees the original task
as well. Any gap between them is information lost in the handoff.

Each setup also exposes `repair_prefix`: what its repairing agent is allowed
to see when `--retries` is on. For C that is the plan, not the task, so the
bottleneck survives the retry.

Every setup returns the same dict shape, so the driver, report and analysis
do not care which one ran.
"""
import sandbox

SYSTEM = "You are an expert Python programmer."
ARCHITECT = "You are a software architect. You never write code."
CODE_ONLY = "Reply with one ```python code block and nothing else."


def _task_block(task: dict) -> str:
    tests = "\n".join(task["test_list"])
    return (f"{task['text']}\n\n"
            f"Your function must pass these tests exactly as written, so use "
            f"the same function name and argument order:\n{tests}")


def _result(code, calls, plan=None, repair_prefix=None):
    return {
        "code": code,
        "n_calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "model_seconds": sum(c["seconds"] for c in calls),
        "max_completion_tokens": max(c["completion_tokens"] for c in calls),
        "raw_outputs": [c["text"] for c in calls],
        "plan": plan,
        "repair_prefix": repair_prefix,
    }


def setup_a(llm, task):
    """Baseline: one call, code straight out."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": _task_block(task) + "\n\n" + CODE_ONLY}]
    call = llm.generate(msgs)
    return _result(sandbox.extract_code(call["text"]), [call],
                   repair_prefix=_task_block(task))


def setup_b(llm, task):
    """Control: one agent, told to plan before it writes."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": _task_block(task) + (
                "\n\nFirst write a short plan as a numbered list of steps. "
                "Then write the implementation in one ```python code block. "
                "The code block must be the last thing in your reply.")}]
    call = llm.generate(msgs)
    return _result(sandbox.extract_code(call["text"]), [call],
                   repair_prefix=_task_block(task))


def _plan(llm, task):
    msgs = [{"role": "system", "content": ARCHITECT},
            {"role": "user", "content": _task_block(task) + (
                "\n\nWrite a short implementation plan as a numbered list of "
                "steps. Describe the algorithm, the function signature and "
                "the edge cases. Do not write any code.")}]
    call = llm.generate(msgs)
    return call, call["text"].strip()


def setup_c(llm, task):
    """The team, strict handoff: the coder sees the plan and nothing else."""
    plan_call, plan = _plan(llm, task)
    prefix = f"A software architect wrote this implementation plan:\n\n{plan}"
    code_msgs = [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content":
                     f"{prefix}\n\nImplement it. {CODE_ONLY}"}]
    code_call = llm.generate(code_msgs)
    return _result(sandbox.extract_code(code_call["text"]),
                   [plan_call, code_call], plan=plan, repair_prefix=prefix)


def setup_ct(llm, task):
    """The team, leaky handoff: the coder sees the plan AND the task."""
    plan_call, plan = _plan(llm, task)
    prefix = (f"{_task_block(task)}\n\nA software architect wrote this plan "
              f"for you:\n\n{plan}")
    code_msgs = [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content":
                     f"{prefix}\n\nImplement it. {CODE_ONLY}"}]
    code_call = llm.generate(code_msgs)
    return _result(sandbox.extract_code(code_call["text"]),
                   [plan_call, code_call], plan=plan, repair_prefix=prefix)


def repair(llm, prefix: str, code: str, verdict: dict):
    """One repair attempt: show the agent its code and what the tests said.

    NOTE for the report: the failure text contains the assert lines, which
    name the required function. So in setup C the retry condition leaks the
    signature the strict handoff withheld. That is deliberate -- it makes the
    retry a direct test of whether the handoff's losses are recoverable --
    but it must be stated, because C-with-retry is no longer a pure
    bottleneck condition.
    """
    if verdict["failures"]:
        report = "\n".join(verdict["failures"][:5])
    else:
        report = f"The tests did not run: {verdict['status']}."

    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content":
                f"{prefix}\n\nYou wrote this implementation:\n\n"
                f"```python\n{code}\n```\n\n"
                f"Running the tests gave:\n{report}\n\n"
                f"Fix the code. {CODE_ONLY}"}]
    call = llm.generate(msgs)
    return sandbox.extract_code(call["text"]), call


SETUPS = {"A": setup_a, "B": setup_b, "C": setup_c, "Ct": setup_ct}
