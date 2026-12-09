#include <hip/hip_runtime.h>

// Exact small row-major batched FP32 products. Two independent left operands
// may share a single right tile, not their accumulation or result storage.
template<unsigned M,unsigned N,unsigned K,bool TL,bool TR,unsigned BM,unsigned BN,unsigned BK,unsigned RM,unsigned RN,bool Pair>
__device__ __forceinline__ void small_dense(
    const float* a0,const float* a1,const float* b,float* c0,float* c1) {
    constexpr unsigned Threads=(BM/RM)*(BN/RN);
    constexpr unsigned P=Pair?2:1;
    __shared__ float aa[P][BK][BM+1];
    __shared__ float bb[BK][BN+1];
    const unsigned batch=blockIdx.y;
    const unsigned bm=blockIdx.x/(N/BN)*BM, bn=blockIdx.x%(N/BN)*BN;
    const unsigned tid=threadIdx.x, row=tid/(BN/RN), col=tid%(BN/RN);
    a0+=batch*M*K;
    if constexpr(Pair) a1+=batch*M*K;
    b+=batch*N*K; c0+=batch*M*N;
    if constexpr(Pair)c1+=batch*M*N;
    float acc[P][RM][RN]={};
    // Stock SGEMM DepthU8, StaggerUStride256 bytes, mapping0.
    // The original output-column macro tile owns the cyclic K start.
    const unsigned start=((bn/32)&(K/64-1))*64;
    for(unsigned offset=0;offset<K;offset+=BK){
        const unsigned base=(start+offset)&(K-1);
        #pragma unroll
        for(unsigned id=tid;id<BM*BK;id+=Threads){
            unsigned r=TL?id%BM:id/BK;
            unsigned k=TL?id/BM:id%BK;
            unsigned at=TL?(base+k)*M+bm+r:(bm+r)*K+base+k;
            aa[0][k][r]=a0[at];
            if constexpr(Pair) aa[1][k][r]=a1[at];
        }
        #pragma unroll
        for(unsigned id=tid;id<BN*BK;id+=Threads){
            unsigned c=TR?id/BK:id%BN;
            unsigned k=TR?id%BK:id/BN;
            bb[k][c]=b[TR?(bn+c)*K+base+k:(base+k)*N+bn+c];
        }
        __syncthreads();
        #pragma unroll
        for(unsigned k=0;k<BK;++k){
            float right[RN];
            #pragma unroll
            for(unsigned j=0;j<RN;++j) right[j]=bb[k][col+j*(BN/RN)];
            #pragma unroll
            for(unsigned p=0;p<P;++p){
                #pragma unroll
                for(unsigned i=0;i<RM;++i){
                    float left=aa[p][k][row+i*(BM/RM)];
                    #pragma unroll
                    for(unsigned j=0;j<RN;++j)acc[p][i][j]=__builtin_fmaf(left,right[j],acc[p][i][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(unsigned p=0;p<P;++p){
        float* out=p==0?c0:c1;
        #pragma unroll
        for(unsigned i=0;i<RM;++i){
            #pragma unroll
            for(unsigned j=0;j<RN;++j){
                float v=acc[p][i][j];
                // SGEMM beta-zero epilogue normalizes -0 to +0.
                out[(bm+row+i*(BM/RM))*N+bn+col+j*(BN/RN)]=__float_as_uint(v)==0x80000000u?0.0f:v;
            }
        }
    }
}

// Each kernel retains the logical padded M/N/K, not a per-request shape.
extern "C" __global__ __launch_bounds__(64)
void zg_f32_nt_pair(const float* a0,const float* a1,const float* b,
    float* c0,float* c1,const unsigned long long*) {
    small_dense<64,64,128,false,true,16,32,16,2,4,true>(a0,a1,b,c0,c1);
}
extern "C" __global__ __launch_bounds__(128)
void zg_f32_nn_pair(const float* a0,const float* a1,const float* b,
    float* c0,float* c1,const unsigned long long*) {
    small_dense<64,128,128,false,false,32,32,16,2,4,true>(a0,a1,b,c0,c1);
}
extern "C" __global__ __launch_bounds__(64)
void zg_f32_nn(const float* a,const float* b,float* c,const unsigned long long*) {
    small_dense<64,128,64,false,false,32,32,8,4,4,false>(a,nullptr,b,c,nullptr);
}
extern "C" __global__ __launch_bounds__(64)
void zg_f32_tn(const float* a,const float* b,float* c,const unsigned long long*) {
    small_dense<128,128,64,true,false,32,32,8,4,4,false>(a,nullptr,b,c,nullptr);
}

// Original single-panel packed inverse. One group owns every row for its
// disjoint RHS column tile, so two original RHS planes can update in place.
template<unsigned BN,unsigned BK,unsigned RM,unsigned RN>
__device__ __forceinline__ void paired_panel_apply(const float* factor,float* b0,float* b1) {
    constexpr unsigned M=64,N=128,K=64,LD=128,Threads=(M/RM)*(BN/RN);
    __shared__ float aa[BK][M+1];
    __shared__ float bb[2][BK][BN+1];
    const unsigned batch=blockIdx.y,bn=blockIdx.x*BN;
    const unsigned tid=threadIdx.x,r=tid/(BN/RN),c=tid%(BN/RN);
    factor+=batch*M*LD;
    b0+=batch*M*N;
    b1+=batch*M*N;
    float acc[2][RM][RN]={};
    for(unsigned base=0;base<K;base+=BK) {
        #pragma unroll
        for(unsigned id=tid;id<M*BK;id+=Threads) {
            const unsigned row=id/BK,k=id%BK;
            aa[k][row]=factor[row*LD+base+k];
        }
        #pragma unroll
        for(unsigned id=tid;id<BK*BN;id+=Threads) {
            const unsigned k=id/BN,col=id%BN;
            const unsigned at=(base+k)*N+bn+col;
            bb[0][k][col]=b0[at];bb[1][k][col]=b1[at];
        }
        __syncthreads();
        #pragma unroll
        for(unsigned k=0;k<BK;++k) {
            float right[2][RN];
            #pragma unroll
            for(unsigned p=0;p<2;++p)
                #pragma unroll
                for(unsigned j=0;j<RN;++j)right[p][j]=bb[p][k][c+j*(BN/RN)];
            #pragma unroll
            for(unsigned i=0;i<RM;++i) {
                float left=aa[k][r+i*(M/RM)];
                #pragma unroll
                for(unsigned p=0;p<2;++p)
                    #pragma unroll
                    for(unsigned j=0;j<RN;++j)acc[p][i][j]=__builtin_fmaf(left,right[p][j],acc[p][i][j]);
            }
        }
        __syncthreads();
    }
    // All reads from these columns are complete; no other CTA reads them.
    #pragma unroll
    for(unsigned p=0;p<2;++p) {
        float* dst=p==0?b0:b1;
        #pragma unroll
        for(unsigned i=0;i<RM;++i)
            #pragma unroll
            for(unsigned j=0;j<RN;++j) {
                float v=acc[p][i][j];
                dst[(r+i*(M/RM))*N+bn+c+j*(BN/RN)]=__float_as_uint(v)==0x80000000u?0.0f:v;
            }
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_panel_pair(const float* factor,float* b0,float* b1,const unsigned long long*) {
    paired_panel_apply<32,16,4,4>(factor,b0,b1);
}
