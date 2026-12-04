"""Construct exactly the empty-admission diagnostics in one CUDA kernel."""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _zero_stats(Order,External,Score,Floats,Longs,Bools,I32,I8,Energy,
                G:tl.constexpr,N:tl.constexpr,OS:tl.constexpr,
                LIMIT:tl.constexpr,FULL:tl.constexpr,BLOCK:tl.constexpr):
    index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    size=G*N
    valid=index<size
    group=index//N
    row=index%N
    candidate=tl.load(Order+group*OS+row,valid,0)
    density=tl.load(External+group*N+candidate,valid,0)
    score=tl.load(Score+group*N+candidate,valid,0)
    tl.store(Floats+index,density,valid)
    tl.store(Floats+size+index,score,valid)
    tl.store(Floats+2*size+index,score-LIMIT,valid)
    tl.store(Floats+3*size+index,0.0,valid)
    tl.store(Floats+4*size+index,0.0,valid)
    tl.store(Floats+5*size+index,1.0,valid)
    tl.store(Floats+6*size+index,LIMIT,valid)
    tl.store(Longs+index,-1,valid)
    tl.store(Longs+size+index,-1,valid)
    tl.store(Bools+index,False,valid)
    tl.store(I32+index,0,valid)
    tl.store(I8+index,9,valid)
    head=index<G
    tl.store(Bools+size+index,False,head)
    tl.store(Bools+size+G+index,False,head)
    tl.store(Bools+size+2*G+index,False,head)
    tl.store(Bools+size+3*G+index,FULL,head)
    tl.store(I32+size+index,0,head)
    tl.store(I32+size+G+index,N,head)
    tl.store(I8+size+index,9,head)
    tl.store(Energy+index,0.0,head)
    tl.store(Energy+G+index,0.0,head)


def zero_admission_stats(stats_type,order,external,score,limit,full):
    groups,n=order.shape
    size=groups*n
    floats=torch.empty((7,groups,n),device=order.device,dtype=torch.float32)
    longs=torch.empty((2,groups,n),device=order.device,dtype=torch.int64)
    bools=torch.empty(size+4*groups,device=order.device,dtype=torch.bool)
    i32=torch.empty(size+2*groups,device=order.device,dtype=torch.int32)
    i8=torch.empty(size+groups,device=order.device,dtype=torch.int8)
    energy=torch.empty((2,groups),device=order.device,dtype=torch.float32)
    _zero_stats[(tr.cdiv(size,256),)](order,external,score,floats,longs,bools,i32,i8,energy,
                                    groups,n,order.stride(0),float(limit),bool(full),256,
                                    num_warps=4,enable_fp_fusion=False)
    flags=bools[size:].view(4,groups)
    mask=bools[:size].view(groups,n)
    accepted_count=i32[size:size+groups]
    stats=stats_type(accepted=flags[0],added=flags[1],replaced=flags[2],rejected_full=flags[3],
                     candidate_index=order,target_slot=longs[0],candidate_density=floats[0],
                     replacement_density=floats[3],evicted_density=floats[4],energy_delta=floats[2],
                     accepted_count=accepted_count,accepted_entry_mask=mask)
    stats.trace_decision_group=i32[:size].view(groups,n)
    stats.trace_entry_reason=i8[:size].view(groups,n)
    stats.trace_anchor_slot=longs[1]
    stats.trace_reference_density=floats[5]
    stats.trace_group_reason=i8[size:].view(groups,1)
    stats.trace_group_accepted=flags[0].unsqueeze(1)
    stats.trace_group_candidate_count=i32[size+groups:].view(groups,1)
    stats.trace_group_added_energy=energy[0].unsqueeze(1)
    stats.trace_group_removed_energy=energy[1].unsqueeze(1)
    stats.trace_candidate_energy_share=floats[1]
    stats.trace_victim_energy_share=floats[6]
    stats.trace_gate_accepted=mask
    stats.trace_saturation_ratio=floats[1]
    stats.bootstrap_admitted_count=accepted_count
    stats.bootstrap_gate_mode='all_anchor_growth_ratio'
    stats.bootstrap_gate_limit=limit
    return stats
