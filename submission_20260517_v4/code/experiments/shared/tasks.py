"""Clean solvable tasks (excluding divergent/ambiguous from the audit).

task_200 re-included 2026-04-21: the enhanced agent solves it cleanly (MATCH, 17 steps, 147s) per
IMPROVEMENTS.md. Original exclusion reason wasn't related to ambiguity.
"""

CLEAN_40 = [
    # Easy (12): excluded task_25 (3-way-tie), task_75, task_89
    "task_11", "task_19", "task_22", "task_24", "task_26", "task_27",
    "task_38", "task_64", "task_67", "task_74", "task_80", "task_86",
    # Medium (19): excluded task_163, 169, 180, 199 (task_200 re-included)
    "task_145", "task_173", "task_194", "task_196", "task_200", "task_214",
    "task_218", "task_243", "task_249", "task_250", "task_257", "task_259",
    "task_261", "task_269", "task_283", "task_287", "task_292", "task_303",
    "task_305",
    # Hard (8): excluded task_344, 379
    "task_330", "task_349", "task_350", "task_352", "task_355", "task_396",
    "task_408", "task_415",
    # Extreme (2)
    "task_418", "task_420",
]

assert len(CLEAN_40) == 41, f"expected 41, got {len(CLEAN_40)}"
