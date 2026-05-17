from __future__ import annotations

from typing import Any

from data_agent_baseline.tools.registry import (
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    create_default_tool_registry,
)

from experiments.shared.data_study import study_data


def _study_data(task, action_input: dict[str, Any]) -> ToolExecutionResult:
    paths = action_input.get("paths")
    if paths is not None and not isinstance(paths, list):
        raise ValueError("study_data.paths must be a list of context-relative file names.")
    max_tables = int(action_input.get("max_tables", 8))
    sample_rows = int(action_input.get("sample_rows", 1000))
    max_pairs = int(action_input.get("max_pairs", 12))
    content = study_data(
        task.context_dir,
        paths=[str(p) for p in paths] if isinstance(paths, list) else None,
        max_tables=max_tables,
        sample_rows=sample_rows,
        max_pairs=max_pairs,
    )
    return ToolExecutionResult(ok=True, content=content)


def build_framework_a_tool_registry() -> ToolRegistry:
    registry = create_default_tool_registry()
    specs = dict(registry.specs)
    handlers = dict(registry.handlers)
    specs["study_data"] = ToolSpec(
        name="study_data",
        description=(
            "Study multiple tabular files together. Returns likely table grain, key columns, "
            "and candidate joins based on schema names plus sampled value overlap. Use this "
            "before complex multi-table queries when the join path is unclear."
        ),
        input_schema={
            "paths": ["optional/context/file.csv", "optional/context/db.sqlite::table_name"],
            "max_tables": 8,
            "sample_rows": 1000,
            "max_pairs": 12,
        },
    )
    handlers["study_data"] = _study_data
    return ToolRegistry(specs=specs, handlers=handlers)
