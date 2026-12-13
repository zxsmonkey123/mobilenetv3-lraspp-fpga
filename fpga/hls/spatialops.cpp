#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>
typedef ap_uint<64> word;
static unsigned char add_code(ap_int<39> pa,ap_int<39> pb,unsigned zo) {
#pragma HLS INLINE
    const ap_int<40> total=(ap_int<40>)pa+pb;
    const ap_uint<29> rem=total.range(28,0);
    const int floor=(int)(total>>29);
    const int code=floor+(int)zo+(rem>268435456U || (rem==268435456U && (floor&1)));
    return code<0 ? 0 : code>255 ? 255 : code;
}

static void add_read(const word *a,const word *b,unsigned count,hls::stream<word>& left,hls::stream<word>& right) {
#pragma HLS INLINE off
    for (unsigned begin=0;begin<count;begin+=256) {
        const unsigned n=count-begin<256 ? count-begin : 256;
        add_read_a:
        for (unsigned i=0;i<n;++i) {
#pragma HLS PIPELINE II=1
            left.write(a[begin+i]);
        }
        add_read_b:
        for (unsigned i=0;i<n;++i) {
#pragma HLS PIPELINE II=1
            right.write(b[begin+i]);
        }
    }
}

static void add_compute(hls::stream<word>& left,hls::stream<word>& right,hls::stream<word>& results,
                        unsigned count,unsigned za,unsigned zb,unsigned zo,unsigned ma,unsigned mb) {
#pragma HLS INLINE off
    ap_int<39> product_a[256],product_b[256];
#pragma HLS RESOURCE variable=product_a core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=product_b core=RAM_2P_BRAM
    const ap_int<30> mult_a=ma,mult_b=mb;
    // Eight shift-add steps preserve both runtime signed multipliers.
    ap_int<39> pa=0,pb=0;
    for (int k=7;k>=0;--k) {
#pragma HLS PIPELINE II=1
        pa=(pa<<1)-((za>>k)&1U ? mult_a : ap_int<30>(0));
        pb=(pb<<1)-((zb>>k)&1U ? mult_b : ap_int<30>(0));
    }
    add_build_tables:
    for (unsigned code=0;code<256;++code) {
#pragma HLS PIPELINE II=1
        product_a[code]=pa;
        product_b[code]=pb;
        pa+=mult_a;
        pb+=mult_b;
    }
    enum { LANES=2, PARTS=4, BITS=16 };
    word av=0,bv=0,result=0;
    add_parts:
    for (unsigned j=0;j<count*PARTS;++j) {
#pragma HLS PIPELINE II=1
        const unsigned part=j%PARTS;
        if (part==0) { av=left.read(); bv=right.read(); }
        const word a_part=av>>(part*BITS), b_part=bv>>(part*BITS);
        ap_uint<BITS> slice=0;
        for (unsigned lane=0;lane<LANES;++lane) {
#pragma HLS UNROLL
            const ap_uint<8> ca=a_part.range(lane*8+7,lane*8);
            const ap_uint<8> cb=b_part.range(lane*8+7,lane*8);
            slice.range(lane*8+7,lane*8)=add_code(product_a[ca],product_b[cb],zo);
        }
        result=(result>>BITS)|(word(slice)<<(64-BITS));
        if (part==PARTS-1) results.write(result);
    }
}

static void add_write(word *out,unsigned count,hls::stream<word>& results) {
#pragma HLS INLINE off
    for (unsigned i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
        out[i]=results.read();
    }
}

static void add_run(const word *a,const word *b,word *out,unsigned count,
                    unsigned za,unsigned zb,unsigned zo,unsigned ma,unsigned mb) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<word> left("left"),right("right"),results("results");
#pragma HLS STREAM variable=left depth=256
#pragma HLS STREAM variable=right depth=16
#pragma HLS STREAM variable=results depth=16
    add_read(a,b,count,left,right);
    add_compute(left,right,results,count,za,zb,zo,ma,mb);
    add_write(out,count,results);
}

void spatialops(const word *a,const word *b,word *out,unsigned resize,
                unsigned count,unsigned za,unsigned zb,unsigned zo,unsigned ma,unsigned mb) {
#pragma HLS INTERFACE m_axi port=a offset=slave bundle=gmem depth=11520
#pragma HLS INTERFACE m_axi port=b offset=slave bundle=gmem depth=8640
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem depth=46080
#pragma HLS INTERFACE s_axilite port=a bundle=control
#pragma HLS INTERFACE s_axilite port=b bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=resize bundle=control
#pragma HLS INTERFACE s_axilite port=count bundle=control
#pragma HLS INTERFACE s_axilite port=za bundle=control
#pragma HLS INTERFACE s_axilite port=zb bundle=control
#pragma HLS INTERFACE s_axilite port=zo bundle=control
#pragma HLS INTERFACE s_axilite port=ma bundle=control
#pragma HLS INTERFACE s_axilite port=mb bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (!resize) {
        add_run(a,b,out,count,za,zb,zo,ma,mb);
        return;
    }
    // Frozen LR-ASPP resize: 20x36x128 -> 40x72x128.
    enum { H=20, W=36, C=16, ROW=W*C };
    word top[ROW],bottom[ROW];
#pragma HLS RESOURCE variable=top core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=bottom core=RAM_2P_BRAM
unsigned char resize_codes[4081],resize_codes_1[4081],resize_codes_2[4081],resize_codes_3[4081];
#pragma HLS RESOURCE variable=resize_codes core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes_1 core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes_2 core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes_3 core=RAM_2P_BRAM
    word table[511];
    for (unsigned i=0;i<511;++i) {
#pragma HLS PIPELINE II=1
        table[i]=b[i];
    }
    for (unsigned i=0;i<4081;++i) {
#pragma HLS PIPELINE II=1
        const word packed=table[i>>3];
        const unsigned char value=packed.range(8*(i&7)+7,8*(i&7));
        resize_codes[i]=value;
        resize_codes_1[i]=value;
        resize_codes_2[i]=value;
        resize_codes_3[i]=value;
    }
    unsigned prev_top=H,prev_bottom=H;
    for (unsigned y=0;y<2*H;++y) {
        const unsigned ny=y ? 2*y-1 : 0;
        const unsigned lo=ny>>2, hi=lo<H-1 ? lo+1 : lo;
        const ap_uint<2> fy=ny&3;
        if (lo!=prev_top) {
            for (unsigned i=0;i<ROW;++i) {
#pragma HLS PIPELINE II=1
                top[i]=a[lo*ROW+i];
            }
            prev_top=lo;
        }
        if (hi!=prev_bottom) {
            for (unsigned i=0;i<ROW;++i) {
#pragma HLS PIPELINE II=1
                bottom[i]=a[hi*ROW+i];
            }
            prev_bottom=hi;
        }
        for (unsigned i=0;i<2*ROW;++i) {
#pragma HLS PIPELINE II=1
            const unsigned x=i>>4, c=i&15;
            const unsigned nx=x ? 2*x-1 : 0;
            const unsigned left=nx>>2, right=left<W-1 ? left+1 : left;
            const ap_uint<2> fx=nx&3;
            const word a0=top[left*C+c],a1=top[right*C+c];
            const word b0=bottom[left*C+c],b1=bottom[right*C+c];
            word result=0;
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                const ap_uint<8> x0=a0.range(lane*8+7,lane*8),x1=a1.range(lane*8+7,lane*8);
                const ap_uint<8> y0=b0.range(lane*8+7,lane*8),y1=b1.range(lane*8+7,lane*8);
                // Only fractions 0, 1 and 3 occur. Use shifts/adds for 4x and 3x.
                const ap_uint<10> p=fx==0 ? 4*(int)x0 : fx==1 ? 3*(int)x0+(int)x1 : (int)x0+3*(int)x1;
                const ap_uint<10> q=fx==0 ? 4*(int)y0 : fx==1 ? 3*(int)y0+(int)y1 : (int)y0+3*(int)y1;
                const ap_uint<12> weighted=fy==0 ? 4*(int)p : fy==1 ? 3*(int)p+(int)q : (int)p+3*(int)q;
                const unsigned bank=lane/2;
                result.range(lane*8+7,lane*8)=bank==0 ? resize_codes[weighted] :
                    bank==1 ? resize_codes_1[weighted] :
                    bank==2 ? resize_codes_2[weighted] : resize_codes_3[weighted];
            }
            out[y*(2*ROW)+i]=result;
        }
    }
}
