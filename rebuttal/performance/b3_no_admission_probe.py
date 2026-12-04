"""Avoid identity sorting and K/V copying when the selected prefix is empty."""

import ast
import copy
import inspect
import textwrap


def build_no_admission_update(original, module, *, lazy_values=False, fuse_stats=False):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = tree.body[0]
    fn.decorator_list = []
    stats_start = next(i for i, node in enumerate(fn.body)
                       if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'ordered_density')
    insertion = next(i+1 for i, node in enumerate(fn.body)
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple)
                     and 'num_accepted' in ast.unparse(node.targets[0]))
    branch = ast.parse('''
if num_accepted == 0 and active_count > 0:
    self.density[:, :active_count].clamp_min_(0.0)
    self.density_baseline[:, :active_count].clamp_min_(floor)
    final_density = self.density[:, :active_count]
    kept_baseline = self.density_baseline[:, :active_count]
    if self.config.b3_victim_policy != 'densest_only':
        old_growth = final_density / kept_baseline
        tolerance = 2.0e-4 * max(growth_limit, 1.0)
        if bool((old_growth >= growth_limit + tolerance).any()):
            raise RuntimeError('No-admission bank violated the retained density bound')
    self.keys[:, active_count:].zero_()
    self.values[:, active_count:].zero_()
    self.density[:, active_count:].zero_()
    self.density_baseline[:, active_count:].zero_()
    self.source_index[:, active_count:].fill_(-1)
    self.insert_query_frame[:, active_count:].fill_(-1)
    self._legacy_baseline_initialized = active_count >= capacity
    final_count = active_count
    evict_count = added_count = 0
    evicted_density = torch.empty(groups, 0, device=self.device, dtype=torch.float32)
    candidate_target = torch.full((groups, num_candidates), -1, device=self.device, dtype=torch.long)
''').body[0]
    if fuse_stats:
        branch.body.extend(ast.parse('return _zero_stats(DensityKVBankStats,candidate_order,candidate_external,candidate_score,growth_limit,active_count>=capacity)').body)
    else:
        branch.body.extend(copy.deepcopy(fn.body[stats_start:]))
    fn.body.insert(insertion, branch)
    if lazy_values:
        value_assignment=next(node for node in fn.body if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='values_gnd')
        fn.body.remove(value_assignment)
        position=next(i for i,node in enumerate(fn.body) if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='selected_values')
        fn.body.insert(position,value_assignment)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('kept_key_norm', 'evicted_key_norm'):
                node.value = ast.Call(ast.Attribute(node.value, 'to', ast.Load()),
                                      [ast.Attribute(ast.Name('torch', ast.Load()), 'bfloat16', ast.Load())], [])
    namespace = dict(vars(module))
    if fuse_stats:
        from .fused_zero_stats_probe import zero_admission_stats
        namespace['_zero_stats']=zero_admission_stats
    exec(compile(ast.fix_missing_locations(tree), '<no_admission_update>', 'exec'), namespace)
    return namespace[fn.name]
