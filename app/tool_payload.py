"""Shape checks for a forced tool_use block's `input` before a parser reads its fields.

Every VLM/LLM parser here (judge, scope, traits, trait_sources, completeness, semantic,
input_grade, reference_qa) forces one tool and then reads `block.input` as if it were the
tool's JSON schema made flesh. The API makes that likely, not certain: a truncated or
malformed call, or a replayed batch result, can hand back any JSON value, and the old
`block.input or {}` let a truthy non-dict (True, 3, "x", [..]) through to `.get()`, where it
crashed with a bare AttributeError. These helpers turn that into a ValueError that names the
tool and the field, which is what every caller already treats as a bad response.
"""

from __future__ import annotations


def tool_input(block, tool: str) -> dict:
    """`block.input` as a dict. A missing/None input is an empty call ({}); anything else
    that is not a JSON object raises ValueError."""
    data = getattr(block, "input", None)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{tool}: tool input is {type(data).__name__}, not an object")
    return data


def list_field(data: dict, field: str, tool: str) -> list:
    """`data[field]` as a list. Absent/None is an empty list; any other non-list value raises
    ValueError (the old `data.get(field) or []` iterated a string's characters and crashed on
    an int)."""
    value = data.get(field)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{tool}: {field!r} is {type(value).__name__}, not an array")
    return value


def forced_tool_input(response, tool: str) -> dict:
    """The input of `response`'s tool_use block for `tool`, as `tool_input` reads it.

    Matched by type AND name, like every parser here that loops over `response.content`. A
    response with no such block (a refusal, a `max_tokens` stop before the call) raises
    ValueError; a bare `next()` over the blocks raised StopIteration with no message, and took
    another tool's block for this one."""
    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", "") == tool:
            return tool_input(block, tool)
    raise ValueError(f"no {tool} tool_use block in response")
