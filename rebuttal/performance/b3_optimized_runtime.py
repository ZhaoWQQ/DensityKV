"""Selected experimental B3 runtime; does not modify the published defaults."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import textwrap
import types

from .bf16_distance_compat import bf16_update, squared_l2_bf16
from .fused_distance_score_probe import fused_squared_l2_bf16, fused_normalized_max
from .fused_riesz_probe import fused_riesz_out


def selected_profile():
    return json.loads(Path(__file__).with_name('selected_b3_profile.json').read_text())


def _build_order(original, module, normalized_max, candidate_tile, int32_counts,
                 prefix_tile=None, extra_checkpoints=False, scoring_chunk_size=None, skip_free_prefix=False,
                 skip_infeasible_prefix=False, checkpoint_tiles=4, initial_certificate=False,
                 dynamic_prefix=False, fuse_violation_count=False, stage_factory=None,
                 certificate_chain=False, skip_unused_ordered_keys=False):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = tree.body[0]
    fn.decorator_list = []
    for node in fn.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('old_key_norm', 'candidate_key_norm'):
            node.value = ast.Call(func=ast.Attribute(value=node.value, attr='to', ctx=ast.Load()),
                                  args=[ast.Attribute(value=ast.Name(id='torch', ctx=ast.Load()), attr='bfloat16', ctx=ast.Load())], keywords=[])
        if isinstance(node, ast.For):
            if scoring_chunk_size is not None:
                node.iter = ast.parse(f'range(0, num_candidates, {scoring_chunk_size})', mode='eval').body
            if candidate_tile is not None:
                node.body = ast.parse("""
end = min(start + work_chunk_size, num_candidates)
contribution, score = _candidate_tile(
    candidate_keys_gnd[:, start:end], old_keys,
    candidate_key_norm[:, start:end], old_key_norm,
    old_baseline, cached_contribution[:, start:end])
candidate_external[:, start:end] = contribution.sum(dim=-1)
candidate_score[:, start:end] = score
del contribution
""").body
                if scoring_chunk_size is not None:
                    node.body[0].value = ast.parse(f'min(start + {scoring_chunk_size}, num_candidates)', mode='eval').body
            else:
                body = []
                for child in node.body:
                    if isinstance(child, ast.Expr) and isinstance(child.value, ast.Call) and ast.unparse(child.value.func) == 'torch.div':
                        if normalized_max is not None:
                            continue
                        body.extend(ast.parse('normalization_buffer = torch.empty_like(contribution)').body)
                        for keyword in child.value.keywords:
                            if keyword.arg == 'out': keyword.value = ast.Name(id='normalization_buffer', ctx=ast.Load())
                    elif isinstance(child, ast.Assign) and isinstance(child.targets[0], ast.Name) and child.targets[0].id == 'normalized_contribution':
                        if normalized_max is not None:
                            continue
                        child.value = ast.Name(id='normalization_buffer', ctx=ast.Load())
                    elif isinstance(child, ast.If) and 'b3_candidate_order' in ast.unparse(child.test) and normalized_max is not None:
                        child = ast.parse('score = _normalized_max(contribution, old_baseline)').body[0]
                    body.append(child)
                node.body = body
        elif isinstance(node, ast.While):
            if prefix_tile is not None:
                first = next(i for i, child in enumerate(node.body)
                             if isinstance(child, ast.If) and 'cached_contribution is None' in ast.unparse(child.test))
                last = next(i for i, child in enumerate(node.body)
                            if isinstance(child, ast.Assign) and ast.unparse(child.targets[0]) == 'prefix_count')
                node.body[first:last] = ast.parse('''
cumulative, feasible = _prefix_tile(cached_contribution, candidate_order, processed, end,
                                    old_increment, old_density, old_baseline, growth_limit)
''').body
                for child in node.body:
                    if isinstance(child, ast.Delete):
                        child.targets = [target for target in child.targets if ast.unparse(target) != 'contribution']
            node.body.extend(ast.parse("""
if processed < max_accepted and processed in (4 * work_chunk_size, 8 * work_chunk_size, 16 * work_chunk_size):
    final_eviction_budget = max(active_count + max_accepted - self.config.max_entries, 0)
    end_violators = ((old_density + old_increment) / old_baseline >= growth_limit).sum(dim=-1)
    if bool((end_violators > final_eviction_budget).any()):
        break
""").body)
            if extra_checkpoints:
                check = node.body[-1]
                check.test = ast.parse(f'processed < max_accepted and processed % ({checkpoint_tiles} * work_chunk_size) == 0', mode='eval').body
            if skip_free_prefix:
                node.body[-1].body.extend(ast.parse('''
free_prefix_end = min(max_accepted, max(self.config.max_entries-active_count,0))
jump_end = (free_prefix_end//work_chunk_size)*work_chunk_size
if jump_end > processed and bool((end_violators > 0).any()):
    old_increment = _skip_carry(cached_contribution, candidate_order, processed, jump_end,
                                old_increment, work_chunk_size)
    processed = jump_end
    end_violators = ((old_density+old_increment)/old_baseline >= growth_limit).sum(-1,dtype=torch.int32)
    if bool((end_violators > final_eviction_budget).any()):
        break
''').body)
            if skip_infeasible_prefix:
                # A positive v(p) cannot decrease; r < M-m+max_h v_h(p) cannot recover.
                node.body[-1].body = ast.parse('''
final_eviction_budget = max(active_count+max_accepted-self.config.max_entries,0)
end_violators = ((old_density+old_increment)/old_baseline >= growth_limit).sum(-1,dtype=torch.int32)
max_violators = int(end_violators.max().item())
if max_violators > final_eviction_budget:
    break
skip_end = min(max_accepted, self.config.max_entries-active_count+max_violators-1)
jump_end = (skip_end//work_chunk_size)*work_chunk_size
if max_violators > 0 and jump_end > processed:
    old_increment = _skip_carry(cached_contribution,candidate_order,processed,jump_end,
                                old_increment,work_chunk_size)
    processed = jump_end
    end_violators = ((old_density+old_increment)/old_baseline >= growth_limit).sum(-1,dtype=torch.int32)
    if int(end_violators.max().item()) > final_eviction_budget:
        break
''').body
            if int32_counts:
                class CountType(ast.NodeTransformer):
                    def visit_Assign(self, statement):
                        statement = self.generic_visit(statement)
                        targets = statement.targets
                        value = statement.value
                        if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id in ('feasible', 'end_violators'):
                            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == 'sum':
                                if not any(keyword.arg == 'dtype' for keyword in value.keywords):
                                    value.keywords.append(ast.keyword(arg='dtype', value=ast.Attribute(value=ast.Name(id='torch', ctx=ast.Load()), attr='int32', ctx=ast.Load())))
                        return statement
                node.body = [CountType().visit(child) for child in node.body]
    namespace = dict(vars(module), _normalized_max=normalized_max, _candidate_tile=candidate_tile,
                     _prefix_tile=prefix_tile)
    if skip_free_prefix or skip_infeasible_prefix:
        from .fused_prefix_probe import skip_infeasible_free_prefix
        namespace['_skip_carry'] = skip_infeasible_free_prefix
    if dynamic_prefix:
        from .fused_prefix_dynamic_probe import skip_infeasible_free_prefix
        namespace['_skip_carry'] = skip_infeasible_free_prefix
    if initial_certificate or fuse_violation_count:
        from .fused_prefix_dynamic_probe import first_violators, max_violators
        namespace.update(_first_violators=first_violators,_max_violators=max_violators)
    if fuse_violation_count:
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='end_violators':
                node.value = ast.parse('_max_violators(old_increment,old_density,old_baseline,growth_limit)',mode='eval').body
    if initial_certificate:
        insertion = next(i for i,node in enumerate(fn.body) if isinstance(node,ast.While))
        precheck = ast.parse('''
first_violator_count = int(_first_violators(cached_contribution,candidate_order,old_density,old_baseline,growth_limit).item())
final_eviction_budget = max(active_count+max_accepted-self.config.max_entries,0)
if first_violator_count > final_eviction_budget:
    return candidate_order,candidate_external,candidate_score,0,best_increment
if first_violator_count > 0:
    skip_end = min(max_accepted,self.config.max_entries-active_count+first_violator_count-1)
    jump_end = (skip_end//work_chunk_size)*work_chunk_size
    if jump_end > 0:
        old_increment = _skip_carry(cached_contribution,candidate_order,0,jump_end,old_increment,work_chunk_size)
        processed = jump_end
        if int(_max_violators(old_increment,old_density,old_baseline,growth_limit).item()) > final_eviction_budget:
            return candidate_order,candidate_external,candidate_score,0,best_increment
''').body
        if certificate_chain:
            precheck=ast.parse('''
first_violator_count = int(_first_violators(cached_contribution,candidate_order,old_density,old_baseline,growth_limit).item())
final_eviction_budget = max(active_count+max_accepted-self.config.max_entries,0)
while first_violator_count > 0:
    if first_violator_count > final_eviction_budget:
        return candidate_order,candidate_external,candidate_score,0,best_increment
    skip_end = min(max_accepted,self.config.max_entries-active_count+first_violator_count-1)
    jump_end = (skip_end//work_chunk_size)*work_chunk_size
    if jump_end <= processed:
        break
    old_increment = _skip_carry(cached_contribution,candidate_order,processed,jump_end,old_increment,work_chunk_size)
    processed = jump_end
    first_violator_count = int(_max_violators(old_increment,old_density,old_baseline,growth_limit).item())
''').body
        if stage_factory is not None:
            precheck = [ast.With(items=[ast.withitem(context_expr=ast.Call(ast.Name('_stage',ast.Load()),[ast.Constant('initial_certificate')],[]))],body=precheck)]
        fn.body[insertion:insertion] = precheck
    if skip_unused_ordered_keys:
        fn.body=[node for node in fn.body if not (isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='ordered_keys')]
    if stage_factory is not None:
        namespace['_stage']=stage_factory
        body=[]
        for node in fn.body:
            name=None
            if isinstance(node,ast.For):name='candidate_scoring'
            elif isinstance(node,ast.While):name='prefix_scan'
            elif isinstance(node,ast.If) and 'b3_candidate_order' in ast.unparse(node.test):name='candidate_sort'
            elif isinstance(node,ast.Assign) and ast.unparse(node.targets[0]) in ('old_key_norm','candidate_key_norm'):name='norms'
            if name:
                node=ast.With(items=[ast.withitem(context_expr=ast.Call(ast.Name('_stage',ast.Load()),[ast.Constant(name)],[]))],body=[node])
            body.append(node)
        fn.body=body
    exec(compile(ast.fix_missing_locations(tree), '<selected_b3_runtime>', 'exec'), namespace)
    return namespace[fn.name]


def install_selected_b3(bank, *, fuse_distance=True, fuse_score=True,
                         int32_counts=False, candidate_pipeline=None,
                         prefix_options=None, extra_checkpoints=False, scoring_chunk_size=None,
                         skip_free_prefix=False, skip_infeasible_prefix=False, checkpoint_tiles=4,
                         initial_certificate=False, dynamic_prefix=False, fuse_violation_count=False,
                         stage_factory=None, gemm_padding=0, certificate_chain=False,
                         skip_unused_ordered_keys=False):
    import torch
    from .archived_bank import density_bank as module
    config = bank.config
    if config.b3_candidate_order != 'max_normalized' or config.b3_contribution_cache_dtype != 'float32':
        raise ValueError('Selected runtime requires B3 max and the FP32 contribution cache')
    if config.b3_headwise_admission_count or config.b3_baseline_mode != 'frozen':
        raise ValueError('Selected runtime requires shared admission count and frozen baselines')
    if int32_counts and config.max_entries >= 2 ** 31:
        raise ValueError('int32 violator counts require capacity below 2**31')
    if candidate_pipeline is not None and not (fuse_distance and fuse_score):
        raise ValueError('Candidate pipeline already includes distance and score fusion')
    if scoring_chunk_size is not None and (candidate_pipeline is None or scoring_chunk_size <= 0):
        raise ValueError('Scoring tile override requires a positive size and fused candidate pipeline')
    if checkpoint_tiles < 1:
        raise ValueError('Checkpoint interval must be positive')
    if (initial_certificate or fuse_violation_count) and not skip_infeasible_prefix:
        raise ValueError('Certificate kernels require the validated general infeasible-prefix bound')
    if certificate_chain and not initial_certificate:
        raise ValueError('Certificate chaining requires an initial certificate')
    if gemm_padding < 0:
        raise ValueError('GEMM padding must be nonnegative')
    profile = selected_profile()

    def distance(query, key, **norms):
        return fused_squared_l2_bf16(query, key, **norms, **profile['distance_fusion'])

    def normalized_max(contribution, baseline):
        return fused_normalized_max(contribution, baseline, **profile['normalized_max_fusion'])

    def contribution(self, distances, output):
        return fused_riesz_out(distances, output, density_scale=config.density_scale,
                               epsilon=config.riesz_eps, power=config.riesz_power,
                               **profile['riesz_fusion'])

    tile = None
    if candidate_pipeline is not None:
        from .fused_candidate_pipeline_probe import fused_candidate_pipeline
        def tile(query, key, query_norm, key_norm, baseline, output):
            if candidate_pipeline.get('backend')=='fused_gemm':
                from .fused_gemm_candidate_probe import fused_gemm_candidate
                options={name:value for name,value in candidate_pipeline.items() if name!='backend'}
                def fused():
                    return fused_gemm_candidate(query,key,query_norm,key_norm,baseline,output,
                                                density_scale=config.density_scale,epsilon=config.riesz_eps,
                                                power=config.riesz_power,**options)
                if stage_factory is None:return fused()
                with stage_factory('gemm_density_score_fusion'):
                    return fused()
            def gemm():
                if gemm_padding and key.shape[1]%gemm_padding:
                    count = key.shape[1]
                    padded = torch.zeros((key.shape[0],((count+gemm_padding-1)//gemm_padding)*gemm_padding,key.shape[2]),
                                          device=key.device,dtype=key.dtype)
                    padded[:,:count].copy_(key)
                    return torch.bmm(query,padded.transpose(1,2))[:,:,:count]
                return torch.bmm(query,key.transpose(1,2))
            if stage_factory is None:
                dot = gemm()
            else:
                with stage_factory('candidate_gemm'):
                    dot = gemm()
            options=dict(candidate_pipeline,allow_strided_dot=bool(gemm_padding))
            def score():
                return fused_candidate_pipeline(dot, query_norm, key_norm, baseline, output,
                                                 density_scale=config.density_scale,
                                                 epsilon=config.riesz_eps, power=config.riesz_power,**options)
            if stage_factory is None:
                return score()
            with stage_factory('density_score_fusion'):
                return score()
    original_order = type(bank)._bootstrap3_all_anchor_candidate_order
    prefix = None
    if prefix_options is not None:
        if dynamic_prefix:
            from .fused_prefix_dynamic_probe import fused_prefix
        else:
            from .fused_prefix_probe import fused_prefix
        def prefix(*args):
            return fused_prefix(*args, **prefix_options)
    order = _build_order(original_order, module, normalized_max if fuse_score else None,
                         tile, int32_counts, prefix, extra_checkpoints, scoring_chunk_size, skip_free_prefix,
                         skip_infeasible_prefix, checkpoint_tiles, initial_certificate,dynamic_prefix,
                         fuse_violation_count,stage_factory,certificate_chain,skip_unused_ordered_keys)
    bank._bootstrap3_all_anchor_candidate_order = types.MethodType(order, bank)
    bank._update_legacy_all_anchor_growth_bootstrap = types.MethodType(
        bf16_update(type(bank)._update_legacy_all_anchor_growth_bootstrap, module), bank)
    bank._squared_l2_with_norms = distance if fuse_distance else squared_l2_bf16
    bank._squared_l2 = bank._squared_l2_with_norms
    bank._density_contribution_out = types.MethodType(contribution, bank)
    bank._b3_optimization_profile = dict(profile, int32_counts=int32_counts, candidate_pipeline=candidate_pipeline,
                                        prefix_options=prefix_options, extra_checkpoints=extra_checkpoints,
                                        scoring_chunk_size=scoring_chunk_size, skip_free_prefix=skip_free_prefix,
                                        skip_infeasible_prefix=skip_infeasible_prefix, checkpoint_tiles=checkpoint_tiles,
                                        initial_certificate=initial_certificate,dynamic_prefix=dynamic_prefix,
                                        fuse_violation_count=fuse_violation_count,gemm_padding=gemm_padding,
                                        certificate_chain=certificate_chain,skip_unused_ordered_keys=skip_unused_ordered_keys)
    return bank
