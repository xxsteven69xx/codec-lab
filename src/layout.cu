// CUDA does the format conversion, NVENC performs the absolute-value
// reduction and the Walsh transform of the residual of each paired block.
// No tensor is copied back to the CPU by these kernels.
using u8 = unsigned char;
using i8 = signed char;

extern "C" __global__ void prepare(const u8 *x, const i8 *w, i8 *prepared,
                                   int *offset, int b, int k, int q, int bits, int refresh,
                                   int *errors) {
    int id=blockIdx.x, lane=threadIdx.x;
    int rows=b*bits;
    bool isweight=id>=rows;
    if (isweight && !refresh) return;
    int v;
    if (isweight) {
        v=w[(id-rows)*256+lane];
        if (v < -q || v > q) { atomicAdd(errors,1); v=0; }
        int s=v;
        for (int j=16;j;j>>=1) s+=__shfl_down_sync(0xffffffff,s,j);
        __shared__ int sums[8];
        if (!(lane%32)) sums[lane/32]=s;
        __syncthreads();
        if (!lane) {
            int a=0;
            for (int i=0;i<8;i++) a+=sums[i];
            offset[id-rows]=a;
        }
    } else {
        int a=x[(id/bits)*256+lane];
        if (a >= (1<<bits) && id%bits==0) atomicAdd(errors,1);
        v=(a>>(id%bits))&1;
        v=(2*v-1)*q;
    }
    #pragma unroll
    for (int j=1;j<16;j*=2) {
        int other=__shfl_xor_sync(0xffffffff,v,j);
        v=(lane&j)?other-v:v+other;
    }
    // Reorder the 16 groups of coefficients into a 4x4 grid of 4x4 blocks.
    int pos=(lane&0xc0)|((lane&0x0c)<<2)|((lane&0x30)>>2)|(lane&3);
    prepared[id*256+pos]=(i8)v;
}

__device__ unsigned mix(unsigned v) {
    v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; v^=v>>16;
    return v;
}
__device__ __forceinline__ void pack_blocks(const i8 *prepared, u8 *xframe, u8 *wframe,
                                            int rows, int k, int q, int refresh, int group_rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows*k*64) return;
    int y=i/(k*4), col=(i/4)%k;
    int pos=(y%16)*16+(i%4)*4;
    unsigned random=mix(i+1411);
    int guard=127-16*q;
    const char4 x=*(const char4*)(prepared+(y/16)*256+pos);
    const int weight=col+(group_rows ? (y/16/group_rows)*k : 0);
    const char4 w=refresh?*(const char4*)(prepared+(rows+weight)*256+pos):make_char4(0,0,0,0);
    int a=128+((random&1)?guard:-guard), b=128+((random&2)?guard:-guard);
    int c=128+((random&4)?guard:-guard), d=128+((random&8)?guard:-guard);
    ((uchar4*)xframe)[i]=make_uchar4(a+x.x,b+x.y,c+x.z,d+x.w);
    if (refresh) ((uchar4*)wframe)[i]=make_uchar4(a+w.x,b+w.y,c+w.z,d+w.w);
}
extern "C" __global__ void layout(const i8 *prepared, u8 *xframe, u8 *wframe,
                                  int rows, int k, int q, int refresh) {
    pack_blocks(prepared,xframe,wframe,rows,k,q,refresh,0);
}
// Stack unrelated small products vertically in one pair of NV12 pictures.
// Within each section the rows still share one set of k weight blocks.
extern "C" __global__ void layout_grouped(const i8 *prepared, u8 *xframe, u8 *wframe,
                                          int rows, int k, int q, int refresh, int group_rows) {
    pack_blocks(prepared,xframe,wframe,rows,k,q,refresh,group_rows);
}

struct MVData {
    short mv[8];
    u8 type,part;
    unsigned short pad;
    unsigned cost;
};
static_assert(sizeof(MVData)==24);
__device__ __forceinline__ void fold_blocks(const MVData *mv,const int *offset,int *out,
                                            int *errors,int n,int k,int bits,int q,int group_rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int col=i%k;
    int weight=col+(group_rows ? (i/k/group_rows)*k : 0);
    int result=0;
    bool bad=false;
    for (int bit=0;bit<bits;bit++) {
        MVData v=mv[((i/k)*bits+bit)*k+col];
        bad |= v.mv[0]!=0 || v.mv[1]!=0 || v.type!=1 || v.part!=0 || v.cost%8!=0;
        int dot=256*q-int(v.cost/8)+offset[weight];
        bad |= (dot&1)!=0;
        result+=(dot/2)*(1<<bit);
    }
    if (bad) atomicAdd(errors,1);
    out[i]=result;
}
extern "C" __global__ void recover(const MVData *mv,const int *offset,int *out,
                                    int *errors,int n,int k,int bits,int q) {
    fold_blocks(mv,offset,out,errors,n,k,bits,q,0);
}
extern "C" __global__ void recover_grouped(const MVData *mv,const int *offset,int *out,
                                            int *errors,int n,int k,int bits,int q,int group_rows) {
    fold_blocks(mv,offset,out,errors,n,k,bits,q,group_rows);
}
