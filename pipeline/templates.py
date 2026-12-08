"""Initial templates for retrieved modules (paper sections 3.1 and 3.4, appendix A.1.5).

A template is the static module line the decoder chooses between, bound to the
schema that governs everything after it. Offering both the fully qualified and the
short spelling is an engineering decision: the paper allows "the library name or
its variation used in actual code".
"""
import json
from dataclasses import dataclass

from pipeline.ansible_schema import ModuleSchema

INDENT = 2


@dataclass(frozen=True)
class Layout:
    """Prompt plus the columns the generated text must use."""
    prompt: str
    task_indent: int  # column of the module line and of task keywords

    @property
    def argument_indent(self):
        return self.task_indent + INDENT


@dataclass(frozen=True)
class Template:
    module: str  # stable identity
    spelling: str  # what is written in the output
    schema: ModuleSchema
    rank: int  # retrieval rank, for traces only; it never forces the choice

    def static_text(self, layout):
        return " " * layout.task_indent + self.spelling + ":"


def _scalar(text):
    """Quote a task name only when YAML would otherwise read it differently."""
    import yaml
    try:
        plain = yaml.safe_load(f"k: {text}") == {"k": text}
    except yaml.YAMLError:
        plain = False
    return text if plain else json.dumps(text, ensure_ascii=False)


def layout(query, as_list=False):
    """The two prompt forms of Listing 6: a mapping, or a list holding one mapping."""
    query = " ".join(query.split())
    if not query:
        raise ValueError("Empty task name")
    prefix = "- " if as_list else ""
    return Layout(f"{prefix}name: {_scalar(query)}\n", len(prefix))


def short_name_counts(modules):
    counts = {}
    for module in modules:
        short = module.rsplit(".", 1)[-1]
        counts[short] = counts.get(short, 0) + 1
    return counts


def build_templates(schemas, shorts=None):
    """Templates for ranked schemas.

    shorts is short_name_counts over the whole documented corpus. A short spelling is
    offered when it identifies the module: ansible.builtin, or no other module shares it.
    Without shorts only the retrieved candidates are compared.
    """
    modules = [s.module for s in schemas]
    if len(set(modules)) != len(modules):
        raise ValueError("Candidate modules must be distinct")
    shorts = shorts or short_name_counts(modules)
    result, used = [], set(modules)
    for rank, schema in enumerate(schemas, 1):
        result.append(Template(schema.module, schema.module, schema, rank))
        short = schema.module.rsplit(".", 1)[-1]
        builtin = schema.module.startswith("ansible.builtin.")
        if short not in used and (builtin or shorts.get(short, 0) == 1):
            used.add(short)
            result.append(Template(schema.module, short, schema, rank))
    return result
