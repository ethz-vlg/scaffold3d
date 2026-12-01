"""Load compatible weights into the Scaffold3D predictor."""
from argparse import Namespace
import ast
import json
from pathlib import Path

SCORE_VARIANT = "cache_default"


def parse_constructor(expr):
    call = ast.parse(expr, mode="eval").body
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or
            call.func.id != "AsymmetricMASt3RWithPointsInputV4" or call.args or any(k.arg is None for k in call.keywords)):
        raise ValueError("Unexpected constructor in the final-stage recipe")

    def literal(node):
        if isinstance(node, ast.Tuple):
            return tuple(map(literal, node.elts))
        if isinstance(node, ast.Name) and node.id == "inf":
            return float("inf")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -literal(node.operand)
        return ast.literal_eval(node)

    return {kw.arg: literal(kw.value) for kw in call.keywords}


def architecture():
    # Inference never reads or executes a model expression from a weight file.
    path = Path(__file__).resolve().parents[2] / "configs/scaffold3d/final-stage.json"
    expr, = (r[1] for r in json.loads(path.read_text()) if r[0] == "--model")
    return parse_constructor(expr)


def load_scaffold_weights(model, checkpoint):
    import torch
    from safetensors.torch import load_file

    path = Path(checkpoint)
    if path.suffix.lower() == ".safetensors":
        state = load_file(str(path), device="cpu")
    elif path.suffix.lower() == ".pth":
        # The trainer saves its argparse namespace alongside the model weights.
        with torch.serialization.safe_globals([Namespace]):
            state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    else:
        raise ValueError("Use a Scaffold3D .safetensors file or a .pth checkpoint from training")
    # A complete state dict must include both decoders, without backbone initialization fallbacks.
    torch.nn.Module.load_state_dict(model, state, strict=True)


def load_scaffold_model(checkpoint, device):
    from mast3r.model import AsymmetricMASt3RWithPointsInputV4

    model = AsymmetricMASt3RWithPointsInputV4(**architecture())
    load_scaffold_weights(model, checkpoint)
    model._checkpoint_path = str(checkpoint)
    model._checkpoint_scaffold_score_variant_ckpt = str(checkpoint)
    model._checkpoint_scaffold_score_variant = SCORE_VARIANT
    model._is_scaffold3d_release = True
    return model.to(device).eval()
