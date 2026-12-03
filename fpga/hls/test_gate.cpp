#include <algorithm>
#include <ap_int.h>
#include "inference.h"
#include "program.h"
#include "fixed.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

typedef ap_uint<64> word;
void channelgate(const word *,const word *,word *,unsigned,unsigned,unsigned,
                 unsigned,unsigned,unsigned,unsigned,unsigned);

static std::vector<word> words(const unsigned char *bytes,unsigned size) {
    std::vector<word> out(size/8);
    for (unsigned i=0;i<out.size();++i)
        for (unsigned lane=0;lane<8;++lane)
            out[i].range(8*lane+7,8*lane)=bytes[8*i+lane];
    return out;
}

int main() {
    const char *path=std::getenv("GATE_TRACE");
    if (!path) return 1;
    std::ifstream stream(path,std::ios::binary);
    std::vector<unsigned char> trace((std::istreambuf_iterator<char>(stream)),
                                     std::istreambuf_iterator<char>());
    unsigned offsets[OP_COUNT+1]={};
    for (unsigned i=0;i<OP_COUNT;++i) offsets[i+1]=offsets[i]+tensor_bytes(&ops[i]);
    if (trace.size()!=offsets[OP_COUNT]) return 2;
    unsigned tested=0;
    for (unsigned i=0;i<OP_COUNT;++i) {
        const Op &op=ops[i];
        if (op.kind!=POOL && op.kind!=MUL) continue;
        const Op &a=ops[op.a];
        const Op *b=op.b<0 ? NULL : &ops[op.b];
        auto x=words(&trace[offsets[op.a]],tensor_bytes(&a));
        auto g=b ? words(&trace[offsets[op.b]],tensor_bytes(b)) : std::vector<word>(pad8(a.c)/8,0);
        const auto expected=words(&trace[offsets[i]],tensor_bytes(&op));
        x.resize(30000); g.resize(36);
        std::vector<word> output(30000,0);
        channelgate(x.data(),g.data(),output.data(),a.h*a.w,pad8(a.c)/8,b==NULL,
                    a.zero,b ? b->zero : 0,op.zero,op.mult,op.shift);
        if (!std::equal(expected.begin(),expected.end(),output.begin())) {
            std::fprintf(stderr,"Gate trace mismatch at op %u\n",i);
            return 3;
        }
        std::printf("PASS op %u %s %u bytes\n",i,b ? "MUL" : "POOL",tensor_bytes(&op));
        ++tested;
    }
    std::printf("GATE_TRACE_PASS %u\n",tested);
    if (tested!=20) return 4;

    // One 64-bit word per pixel revisits each bank in the shortest interval.
    std::vector<word> input(30000), gate(36), output(30000);
    for (const unsigned pixels : {13U, 5U}) {
        int sums[8]={};
        for (unsigned i=0;i<pixels;++i)
            for (unsigned lane=0;lane<8;++lane) {
                const unsigned value=((5+2*lane)*i+13+lane)%29;
                input[i].range(8*lane+7,8*lane)=value;
                sums[lane]+=value;
            }
        channelgate(input.data(),gate.data(),output.data(),pixels,1,1,14,0,9,1U<<30,34);
        for (unsigned lane=0;lane<8;++lane) {
            const auto expected=requant_u8(sums[lane]-14*(int)pixels,1U<<30,34,9,0);
            if (output[0].range(8*lane+7,8*lane)!=expected) return 5;
        }
    }
    std::puts("GATE_RTL_PASS one-word bank revisit and repeated calls");
    return 0;
}
