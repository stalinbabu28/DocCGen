"""Prompts shared by every experimental arm.

The raw baseline and the DocCGen arms receive exactly the same chat message. The assistant
turn then starts with the task-name line (paper appendix A.1.5, Listing 6), so the only
difference between arms is retrieval and constrained decoding.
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

PROMPT_VERSION = 1


def user_message(query):
    return INSTRUCTION.format(query=" ".join(query.split()))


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
