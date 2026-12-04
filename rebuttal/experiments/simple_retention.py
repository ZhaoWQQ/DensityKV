"""Five-way matched-attention-capacity overlays for the 2026-10-26 run."""
from __future__ import annotations

import ast
import inspect
import textwrap

import torch
import torch.nn.functional as F

from kv_cache.density_bank import DensityKVBankStats, DensityLimitedKVBank


def source_order_method():
    source = textwrap.dedent(inspect.getsource(
        DensityLimitedKVBank._candidate_order_and_prefix))
    tree = ast.parse(source)

    class ReplaceOrder(ast.NodeTransformer):
        changes = 0

        def visit_Assign(self, node):
            if (any(isinstance(t, ast.Name) and t.id == "candidate_order"
                    for t in node.targets)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "argsort"):
                node.value = ast.parse(
                    "torch.arange(num_candidates, device=self.device)"
                    ".unsqueeze(0).expand(groups, -1)", mode="eval").body
                self.changes += 1
            return node

    transform = ReplaceOrder()
    tree = ast.fix_missing_locations(transform.visit(tree))
    if transform.changes != 1:
        raise RuntimeError(f"Expected exactly one candidate argsort, got {transform.changes}")
    namespace = {}
    exec(compile(tree, __file__ + ":source-order", "exec"),
         {"torch": torch}, namespace)
    return namespace["_candidate_order_and_prefix"]


class SourceOrderBank(DensityLimitedKVBank):
    _candidate_order_and_prefix = source_order_method()


def uniform_indices(total: int, retained: int) -> torch.Tensor:
    if not 0 < retained <= total:
        raise ValueError((total, retained))
    if retained == 1:
        return torch.zeros(1, dtype=torch.long)
    return torch.arange(retained, dtype=torch.long) * (total - 1) // (retained - 1)


class SimpleHistoryBank(DensityLimitedKVBank):
    policy = "reservoir"
    max_stream_tokens = 480 * 1560
    sampling_seed = 20261026

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("priorities", torch.zeros_like(self.density, dtype=torch.float64))
        self.register_buffer("stream_ids", torch.full_like(self.source_index, -1))
        self.seen = 0
        self.rng = torch.Generator(device=self.device)
        self.archive_keys = None
        self.archive_values = None

    def clear(self):
        super().clear()
        self.priorities.zero_()
        self.stream_ids.fill_(-1)
        self.seen = 0
        self.archive_keys = None
        self.archive_values = None

    @torch.no_grad()
    def update(self, keys, values):
        keys, values = self._prepare_inputs(keys, values)
        old = int(self.counts[0].item())
        if not bool((self.counts == old).all()):
            raise RuntimeError("Simple baseline occupancy must be shared across heads")
        count = keys.shape[0]
        total = self.seen + count
        kept = min(total, self.config.max_entries)
        if self.seen == 0:
            layer = int(getattr(self, "lineage_layer_index", 0))
            self.rng.manual_seed(self.sampling_seed + 1009 * layer)

        if self.policy == "uniform":
            # Exact equispacing over the complete historical token stream needs
            # a CPU archive. It is not a bounded-total-storage baseline.
            if self.archive_keys is None:
                shape_k = (self.max_stream_tokens, self.groups, self.key_dim)
                shape_v = (self.max_stream_tokens, self.groups, self.value_dim)
                self.archive_keys = torch.empty(shape_k, dtype=keys.dtype, device="cpu")
                self.archive_values = torch.empty(shape_v, dtype=values.dtype, device="cpu")
            if total > self.max_stream_tokens:
                raise RuntimeError("Uniform archive exceeds configured trajectory length")
            self.archive_keys[self.seen:total].copy_(keys)
            self.archive_values[self.seen:total].copy_(values)
            indices = uniform_indices(total, kept)
            retained_k = self.archive_keys.index_select(0, indices).permute(1, 0, 2).to(self.device)
            retained_v = self.archive_values.index_select(0, indices).permute(1, 0, 2).to(self.device)
            retained_ids = indices.to(self.device).expand(self.groups, -1)
            retained_priority = torch.zeros(self.groups, kept, device=self.device, dtype=torch.float64)
            retained_source = retained_ids.clone()
            retained_insert = torch.full_like(retained_ids, -1)
        else:
            union_k = torch.cat((self.keys[:, :old], keys.permute(1, 0, 2)), dim=1)
            union_v = torch.cat((self.values[:, :old], values.permute(1, 0, 2)), dim=1)
            new_ids = torch.arange(self.seen, total, device=self.device).expand(self.groups, -1)
            union_ids = torch.cat((self.stream_ids[:, :old], new_ids), dim=1)
            if self.policy == "reservoir":
                new_priority = torch.rand(self.groups, count, generator=self.rng,
                                          device=self.device, dtype=torch.float64)
                priorities = torch.cat((self.priorities[:, :old], new_priority), dim=1)
                selected = priorities.topk(kept, dim=1).indices.sort(dim=1).values
            elif self.policy == "fifo":
                selected = torch.arange(union_k.shape[1] - kept, union_k.shape[1],
                                        device=self.device).expand(self.groups, -1)
                priorities = torch.zeros_like(union_ids, dtype=torch.float64)
            elif self.policy == "keydiff":
                normalized = F.normalize(union_k.float(), dim=-1)
                scores = (normalized * normalized.mean(dim=1, keepdim=True)).sum(-1)
                selected = scores.argsort(dim=1, stable=True)[:, :kept].sort(dim=1).values
                priorities = torch.zeros_like(union_ids, dtype=torch.float64)
            else:
                raise ValueError(self.policy)
            retained_k = self._gather_rows(union_k, selected)
            retained_v = self._gather_rows(union_v, selected)
            retained_ids = torch.gather(union_ids, 1, selected)
            retained_priority = torch.gather(priorities, 1, selected)
            metadata = torch.full((self.groups, count), -1, device=self.device, dtype=torch.long)
            retained_source = torch.gather(torch.cat((self.source_index[:, :old], metadata), 1), 1, selected)
            retained_insert = torch.gather(torch.cat((self.insert_query_frame[:, :old], metadata), 1), 1, selected)

        target = torch.full((self.groups, count), -1, device=self.device, dtype=torch.long)
        is_new = retained_ids >= self.seen
        groups = torch.arange(self.groups, device=self.device).unsqueeze(1).expand_as(retained_ids)
        slots = torch.arange(kept, device=self.device).unsqueeze(0).expand_as(retained_ids)
        target[groups[is_new], retained_ids[is_new] - self.seen] = slots[is_new]
        accepted = target >= 0
        accepted_count = accepted.sum(dim=1, dtype=torch.int32)
        added = kept - old

        self.keys.zero_()
        self.values.zero_()
        self.source_index.fill_(-1)
        self.insert_query_frame.fill_(-1)
        self.keys[:, :kept].copy_(retained_k)
        self.values[:, :kept].copy_(retained_v)
        self.source_index[:, :kept].copy_(retained_source)
        self.insert_query_frame[:, :kept].copy_(retained_insert)
        self.stream_ids[:, :kept].copy_(retained_ids)
        self.priorities[:, :kept].copy_(retained_priority)
        self.counts.fill_(kept)
        self.density.zero_()
        self.density_baseline.zero_()
        self.seen = total
        zeros = torch.zeros(self.groups, count, device=self.device)
        return DensityKVBankStats(
            accepted=accepted_count > 0,
            added=torch.full_like(accepted_count, added) > 0,
            replaced=accepted_count > added,
            rejected_full=accepted_count < count,
            candidate_index=torch.arange(count, device=self.device).expand(self.groups, -1),
            target_slot=target, candidate_density=zeros, replacement_density=zeros,
            evicted_density=zeros, energy_delta=zeros, accepted_count=accepted_count,
            accepted_entry_mask=accepted,
        )


def simple_bank_type(policy: str, max_stream_tokens: int):
    if policy == "source_order":
        return SourceOrderBank
    if policy not in {"fifo", "reservoir", "uniform", "keydiff"}:
        raise ValueError(policy)

    class SelectedBank(SimpleHistoryBank):
        pass

    SelectedBank.policy = policy
    SelectedBank.max_stream_tokens = max_stream_tokens
    return SelectedBank
