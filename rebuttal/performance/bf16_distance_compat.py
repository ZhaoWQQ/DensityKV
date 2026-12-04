"""BF16 arithmetic from the measured B3 experiment, without capture tools."""

import ast
import inspect
import textwrap

import torch


def squared_l2_bf16(query_gnd, key_gmd, *, query_norm=None, key_norm=None):
    if query_gnd.dtype != torch.bfloat16 or key_gmd.dtype != torch.bfloat16:
        raise TypeError("The measured B3 distance requires native BF16 keys")
    dot = torch.bmm(query_gnd, key_gmd.transpose(1, 2))
    if query_norm is None:
        query_norm = query_gnd.float().square().sum(dim=-1, keepdim=True)
    if key_norm is None:
        key_norm = key_gmd.float().square().sum(dim=-1).unsqueeze(1)
    query_norm = query_norm.to(torch.bfloat16)
    key_norm = key_norm.to(torch.bfloat16)
    return (query_norm + key_norm - 2.0 * dot).clamp_min_(0.0)


def bf16_update(original, module):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))

    class CastNorms(ast.NodeTransformer):
        def visit_Assign(self, node):
            node = self.generic_visit(node)
            if isinstance(node.targets[0], ast.Name) and node.targets[0].id in (
                "kept_key_norm", "evicted_key_norm",
            ):
                node.value = ast.Call(
                    ast.Attribute(node.value, "to", ast.Load()),
                    [ast.Attribute(ast.Name("torch", ast.Load()), "bfloat16", ast.Load())],
                    [],
                )
            return node

    tree = CastNorms().visit(tree)
    fn = tree.body[0]
    fn.decorator_list = []
    namespace = dict(vars(module))
    exec(compile(ast.fix_missing_locations(tree), "<b3_bf16_distance>", "exec"), namespace)
    return namespace[fn.name]
