"""Prompts shared by every experimental arm.

The raw baseline and the DocCGen arms receive exactly the same chat message. The assistant
turn then starts with the task-name line (paper appendix A.1.5, Listing 6), so the only
difference between arms is retrieval and constrained decoding.

Prompt variants (config key "prompt"; PRE_REG_PROMPT_AB.md). The variant changes only what comes
before the answer; the answer starts with the same task-name line in all three.

    "current"     chat message with instruction and worked example (default).
    "no_example"  the same message without the worked example.
    "bare"        the paper's prompt, appendix A.1.5 (Listing 6), dictionary form: no chat template
                  and no instruction, the model continues the text "name: <query>".
"""
from pipeline.templates import layout

INSTRUCTION = """Write one Ansible task for the request below.
Answer with the task as YAML only: no explanation and no code fences. Write the task name first, \
then the module key with its arguments, for example:

name: Install the nginx package
ansible.builtin.package:
  name: nginx
  state: present

Request: {query}"""

INSTRUCTION_NO_EXAMPLE = """Write one Ansible task for the request below.
Answer with the task as YAML only: no explanation and no code fences. Write the task name first, \
then the module key with its arguments.

Request: {query}"""

PROMPT_VERSION = 1
PROMPTS = ("current", "no_example", "bare")
_MESSAGES = {"current": INSTRUCTION, "no_example": INSTRUCTION_NO_EXAMPLE}


def user_message(query, prompt="current"):
    return _MESSAGES[prompt].format(query=" ".join(query.split()))


def model_context(adapter, query, prompt="current"):
    """Text placed before the task-name line. The bare prompt has none (appendix A.1.5)."""
    if prompt == "bare":
        return ""
    return adapter.chat_prefix(user_message(query, prompt))


def task_layout(query):
    """Name line the assistant turn starts with, and the columns the task uses."""
    return layout(query)


def strip_fences(text):
    """Drop a code fence and anything after it, which chat models sometimes append."""
    lines = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if lines:
                break
            continue
        lines.append(line)
    return "\n".join(lines).strip("\n") + "\n"
