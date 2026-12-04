"""Exact prefix kernels with runtime sizes and a first-candidate certificate."""

import torch
import triton as tr
import triton.language as tl


@tr.jit(do_not_specialize=['M', 'N', 'START', 'OS', 'DS', 'BS', 'TILES'])
def _prefix(Cache, Order, Carry, Density, Baseline, Cumulative, Partial,
            M, N, START, OS, DS, BS, TILES,
            ROWS: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    group, tile = tl.program_id(0), tl.program_id(1)
    col = tile*BLOCK+tl.arange(0,BLOCK)
    valid = col<M
    carry = tl.load(Carry+group*M+col,valid,0)
    density = tl.load(Density+group*DS+col,valid,0)
    baseline = tl.load(Baseline+group*BS+col,valid,1)
    acc = tl.full((BLOCK,),0,tl.float32)
    for row in range(ROWS):
        index = tl.load(Order+group*OS+START+row).to(tl.int32)
        acc = acc+tl.load(Cache+group*N*M+index*M+col,valid,0)
        total = acc+carry
        ratio = tl.div_rn(density+total,baseline)
        violations = tl.sum(((ratio>=LIMIT)&valid).to(tl.int32),0)
        tl.store(Partial+(group*ROWS+row)*TILES+tile,violations)
        tl.store(Cumulative+(group*ROWS+row)*M+col,total,valid)


@tr.jit(do_not_specialize=['M', 'N', 'START', 'CHUNKS', 'OS'])
def _carry_sums(Cache, Order, Sums, M, N, START, CHUNKS, OS,
                ROWS: tl.constexpr, BLOCK: tl.constexpr):
    group,chunk,tile = tl.program_id(0),tl.program_id(1),tl.program_id(2)
    col = tile*BLOCK+tl.arange(0,BLOCK)
    acc = tl.full((BLOCK,),0,tl.float32)
    for row in range(ROWS):
        index = tl.load(Order+group*OS+START+chunk*ROWS+row).to(tl.int32)
        acc = acc+tl.load(Cache+group*N*M+index*M+col,col<M,0)
    tl.store(Sums+(group*CHUNKS+chunk)*M+col,acc,col<M)


@tr.jit(do_not_specialize=['M','CHUNKS'])
def _carry_combine(Sums, Carry, Output, M, CHUNKS, BLOCK: tl.constexpr):
    group,tile = tl.program_id(0),tl.program_id(1)
    col = tile*BLOCK+tl.arange(0,BLOCK)
    acc = tl.load(Carry+group*M+col,col<M,0)
    for chunk in range(CHUNKS):
        acc = tl.load(Sums+(group*CHUNKS+chunk)*M+col,col<M,0)+acc
    tl.store(Output+group*M+col,acc,col<M)


@tr.jit(do_not_specialize=['M','N','OS','DS','BS','TILES'])
def _violations(Cache, Order, Increment, Density, Baseline, Partial,
                M, N, OS, DS, BS, TILES,
                FIRST: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    group,tile = tl.program_id(0),tl.program_id(1)
    col = tile*BLOCK+tl.arange(0,BLOCK)
    valid = col<M
    if FIRST:
        index = tl.load(Order+group*OS).to(tl.int32)
        increment = tl.load(Cache+group*N*M+index*M+col,valid,0)
    else:
        increment = tl.load(Increment+group*M+col,valid,0)
    density = tl.load(Density+group*DS+col,valid,0)
    baseline = tl.load(Baseline+group*BS+col,valid,1)
    ratio = tl.div_rn(density+increment,baseline)
    count = tl.sum(((ratio>=LIMIT)&valid).to(tl.int32),0)
    tl.store(Partial+group*TILES+tile,count)


@tr.jit(do_not_specialize=['TILES'])
def _max_count(Partial, Output, TILES, GROUPS: tl.constexpr,
                BG: tl.constexpr, BT: tl.constexpr):
    group = tl.arange(0,BG)
    tile = tl.arange(0,BT)
    count = tl.load(Partial+group[:,None]*TILES+tile[None,:],
                    (group[:,None]<GROUPS)&(tile[None,:]<TILES),0)
    value = tl.max(tl.sum(count,1),0)
    tl.store(Output,value)


def fused_prefix(cache,order,start,end,carry,density,baseline,limit,*,block=128,num_warps=4):
    groups,n,m = cache.shape
    rows,tiles = end-start,tr.cdiv(m,block)
    cumulative = torch.empty((groups,rows,m),device=cache.device,dtype=torch.float32)
    partial = torch.empty((groups,rows,tiles),device=cache.device,dtype=torch.int32)
    _prefix[(groups,tiles)](cache,order,carry,density,baseline,cumulative,partial,
                            m,n,start,order.stride(0),density.stride(0),baseline.stride(0),tiles,
                            rows,limit,block,num_warps=num_warps,enable_fp_fusion=False)
    return cumulative,partial.sum(-1,dtype=torch.int32)


def skip_infeasible_free_prefix(cache,order,start,end,carry,rows):
    groups,n,m = cache.shape
    if (end-start)%rows:
        raise ValueError('Carry-only skip must preserve original tile boundaries')
    chunks = (end-start)//rows
    sums = torch.empty((groups,chunks,m),device=cache.device,dtype=torch.float32)
    output = torch.empty_like(carry)
    _carry_sums[(groups,chunks,tr.cdiv(m,128))](cache,order,sums,m,n,start,chunks,order.stride(0),rows,128,
                                              num_warps=4,enable_fp_fusion=False)
    _carry_combine[(groups,tr.cdiv(m,256))](sums,carry,output,m,chunks,256,
                                          num_warps=4,enable_fp_fusion=False)
    return output


def _count(density,baseline,limit,*,cache=None,order=None,increment=None):
    groups,m = density.shape
    tiles = tr.cdiv(m,256)
    partial = torch.empty((groups,tiles),device=density.device,dtype=torch.int32)
    output = torch.empty((),device=density.device,dtype=torch.int32)
    first = cache is not None
    # Unused pointer arguments stay valid without allocating dummy workspaces.
    _violations[(groups,tiles)](cache if first else density,order if first else density,
                               increment if not first else density,density,baseline,partial,
                               m,cache.shape[1] if first else 0,order.stride(0) if first else 0,
                               density.stride(0),baseline.stride(0),tiles,first,limit,256,
                               num_warps=4,enable_fp_fusion=False)
    _max_count[(1,)](partial,output,tiles,groups,tr.next_power_of_2(groups),tr.next_power_of_2(tiles),
                     num_warps=4)
    return output


def first_violators(cache,order,density,baseline,limit):
    return _count(density,baseline,limit,cache=cache,order=order)


def max_violators(increment,density,baseline,limit):
    return _count(density,baseline,limit,increment=increment)
