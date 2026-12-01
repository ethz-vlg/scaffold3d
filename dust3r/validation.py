"""Dataset labels and minibatch statistics for training-time validation."""
import ast
from collections import defaultdict
from pathlib import Path


def validation_datasets(expression):
    """Split only top-level additions, not plus signs inside paths or arguments."""
    if not expression.strip():
        return

    def terms(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            yield from terms(node.left)
            yield from terms(node.right)
        else:
            yield node

    for node in terms(ast.parse(expression.strip(), mode="eval").body):
        expr = ast.unparse(node)
        if expr in ("None", "[None]", "'[None]'", "[]", "''"):
            continue
        name = expr.split("(", 1)[0]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PrecomputedDataset":
            root = next((kw.value for kw in node.keywords if kw.arg == "ROOT"), None)
            if not isinstance(root, ast.Constant) or not isinstance(root.value, str) or not Path(root.value).name:
                raise ValueError(f"Expected a named ROOT path in {expr}")
            name = f"{name}::{Path(root.value).name}"
        yield name, expr


def validation_statistics(local):
    """Summarize all evaluated minibatches, including when workers log different keys."""
    import torch
    import torch.distributed as dist

    workers = [local]
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        workers = [None] * dist.get_world_size()
        dist.all_gather_object(workers, local)
    values = defaultdict(list)
    for worker in workers:
        for key, batches in worker.items():
            values[key].extend(batches)
    stats = {}
    for key, batches in values.items():
        stats[f"{key}_avg"] = sum(batches) / len(batches)
        stats[f"{key}_med"] = torch.tensor(batches).median().item()
    return stats
