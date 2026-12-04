"""Experimental tensor-core GEMM plus exact BF16 distance and density epilogue."""

import torch
import triton as tr
import triton.language as tl
from .fused_distance_score_probe import _max_finish


@tr.jit
def _gemm_candidate(Q,K,QN,KN,B,C,Max,
                    QS:tl.constexpr,KS:tl.constexpr,KROW:tl.constexpr,
                    QNS:tl.constexpr,KNS:tl.constexpr,BS:tl.constexpr,
                    CS:tl.constexpr,CR:tl.constexpr,
                    N:tl.constexpr,M:tl.constexpr,D:tl.constexpr,
                    TILES:tl.constexpr,SCALE:tl.constexpr,EPS:tl.constexpr,
                    BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
                    BF16_ROUND_NORMS:tl.constexpr):
    rowblock,colblock,group=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    row=rowblock*BM+tl.arange(0,BM)
    col=colblock*BN+tl.arange(0,BN)
    dim=tl.arange(0,BK)
    q=tl.load(Q+group*QS+row[:,None]*D+dim[None,:],(row[:,None]<N)&(dim[None,:]<D),0)
    k=tl.load(K+group*KS+col[None,:]*KROW+dim[:,None],(col[None,:]<M)&(dim[:,None]<D),0)
    product=tl.dot(q,k,out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    qnorm=tl.load(QN+group*QNS+row,row<N,0).to(tl.float32)
    knorm=tl.load(KN+group*KNS+col,col<M,0).to(tl.float32)
    norm_sum=qnorm[:,None]+knorm[None,:]
    scaled_dot=2.0*product
    if BF16_ROUND_NORMS:
        norm_sum=norm_sum.to(tl.bfloat16).to(tl.float32)
        scaled_dot=scaled_dot.to(tl.bfloat16).to(tl.float32)
    distance=norm_sum-scaled_dot
    if BF16_ROUND_NORMS:
        distance=distance.to(tl.bfloat16).to(tl.float32)
    distance=tl.where(distance<0.0,0.0,distance)
    base=tl.div_rn(distance,SCALE)+EPS
    value=tl.div_rn(1.0,base*base)
    tl.store(C+group*CS+row[:,None]*CR+col[None,:],value,(row[:,None]<N)&(col[None,:]<M))
    reference=tl.load(B+group*BS+col,col<M,1)
    normalized=tl.div_rn(value,reference[None,:])
    maximum=tl.max(tl.where(col[None,:]<M,normalized,-float('inf')),1)
    tl.store(Max+(group*N+row)*TILES+colblock,maximum,row<N)


def fused_gemm_candidate(query,key,query_norm,key_norm,baseline,output,*,
                         density_scale=8.0,epsilon=1.0,power=2.0,
                         block_m=16,block_n=128,num_warps=4,bf16_round_norms=True):
    if query.dtype!=torch.bfloat16 or key.dtype!=query.dtype or power!=2:
        raise ValueError('This probe requires BF16 inputs and the selected p=2 kernel')
    groups,n,d=query.shape
    m=key.shape[1]
    if query.stride(2)!=1 or query.stride(1)!=d or key.stride(2)!=1:
        raise ValueError('Input descriptor dimensions must remain contiguous')
    tiles=tr.cdiv(m,block_n)
    maxima=torch.empty((groups*n,tiles),device=query.device,dtype=torch.float32)
    scores=torch.empty((groups,n),device=query.device,dtype=torch.float32)
    _gemm_candidate[(tr.cdiv(n,block_m),tiles,groups)](
        query,key,query_norm,key_norm,baseline,output,maxima,
        query.stride(0),key.stride(0),key.stride(1),query_norm.stride(0),key_norm.stride(0),baseline.stride(0),
        output.stride(0),output.stride(1),n,m,d,tiles,float(density_scale)**2,float(epsilon),
        block_m,block_n,tr.next_power_of_2(d),bf16_round_norms,
        num_warps=num_warps,enable_fp_fusion=False)
    _max_finish[(groups*n,)](maxima,scores,tiles=tiles,block=tr.next_power_of_2(tiles),num_warps=4)
    return output,scores
