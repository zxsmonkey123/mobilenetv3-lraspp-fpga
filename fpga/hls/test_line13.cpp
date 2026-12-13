#include "fastconv.h"
#include "inference.h"
#include "line13_test_program.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static std::vector<unsigned char> read_file(const char *path) {
    std::ifstream stream(path,std::ios::binary);
    return {std::istreambuf_iterator<char>(stream),std::istreambuf_iterator<char>()};
}

static std::vector<word64> transfer(const unsigned char *bytes,unsigned count,unsigned capacity) {
    std::vector<word64> data(capacity,0);
    for (unsigned i=0;i<count/8;++i) {
        uint64_t beat;
        std::memcpy(&beat,bytes+8*i,8);
        data[i]=beat;
    }
    return data;
}

static bool verify(const word64 *actual,const unsigned char *expected,unsigned bytes,unsigned op) {
    for (unsigned i=0;i<bytes/8;++i) {
        uint64_t beat=actual[i].to_uint64();
        if (std::memcmp(&beat,expected+8*i,8)) {
            uint64_t want;
            std::memcpy(&want,expected+8*i,8);
            std::fprintf(stderr,"First mismatch op %u word %u %llx vs %llx\n",op,i,(unsigned long long)beat,(unsigned long long)want);
            return false;
        }
    }
    return true;
}

int main() {
    const auto weights=read_file(std::getenv("MOBILENET_FROZEN_WEIGHTS"));
    const auto trace=read_file(std::getenv("MOBILENET_FROZEN_TRACE"));
    unsigned offsets[OP_COUNT+1]={};
    for (unsigned i=0;i<OP_COUNT;++i) offsets[i+1]=offsets[i]+tensor_bytes(&ops[i]);
    if (trace.size()!=offsets[OP_COUNT] || weights.size()!=WEIGHT_BYTES) return 1;
    const Op &a=ops[12], &b=ops[13], &c=ops[14];
    auto x=transfer(trace.data()+offsets[12],tensor_bytes(&a),200000);
    auto w=transfer(weights.data()+b.data,(c.quant-b.data),16384);
    auto q=transfer(weights.data()+b.quant,c.quant-b.quant+16*88,1152);
    const unsigned mirror_words=tensor_bytes(&c)/8;
    std::vector<word64> out(200000,0), image(200000,0), writer(200000,0);
    hls::stream<word64> gate_projection;
    for (unsigned index=0;index<2;++index) {
        const unsigned debug=1-index;
        std::fill(writer.begin(),writer.end(),0);
        fastconv(x.data(),w.data(),q.data(),out.data(),
                 a.h,a.w,3,b.h,b.w,11,1,1,debug ? mirror_words*8 : 0,
                 0x48001U | (debug ? 0x10000U : 0),0,a.zero,b.zero,
                 b.clip | (c.clip<<8) | (c.zero<<16),0,writer.data(),image.data(),0,gate_projection);
        if (debug && !verify(writer.data()+mirror_words,trace.data()+offsets[13],tensor_bytes(&b),13)) return 3;
        if (!verify(writer.data(),trace.data()+offsets[14],tensor_bytes(&c),14)) return 2;
        if (!debug) for (unsigned i=0;i<mirror_words;++i) if (writer[mirror_words+i]!=0) return 4;
    }
    std::puts("LINE13_PASS frozen op13 mirror, op14 output, production no mirror");
    const Op &a18=ops[16], &pw=ops[17], &act=ops[18], &dw=ops[19], &post=ops[20];
    x=transfer(trace.data()+offsets[16],tensor_bytes(&a18),200000);
    w=transfer(weights.data()+pw.data,post.data+256-pw.data,16384);
    q=transfer(weights.data()+pw.quant,dw.quant-pw.quant+16*96,1152);
    const unsigned post_words=tensor_bytes(&post)/8;
    for (unsigned debug=0;debug<2;++debug) {
        std::fill(writer.begin(),writer.end(),0);
        fastconv(x.data(),w.data(),q.data(),out.data(),a18.h,a18.w,3,pw.h,pw.w,12,1,1,
                 debug ? post_words*8 : 0,0x88001U | (debug ? 0x10000U : 0),0,a18.zero,pw.zero,
                 pw.clip | (dw.clip<<8) | (dw.zero<<16) | (act.zero<<24),
                 (act.data-pw.data)/8,writer.data(),image.data(),0,gate_projection);
        if (debug && !verify(writer.data()+post_words,trace.data()+offsets[18],tensor_bytes(&act),18)) return 5;
        if (!verify(writer.data(),trace.data()+offsets[20],tensor_bytes(&post),20)) return 6;
        if (!debug) for (unsigned i=0;i<tensor_bytes(&act)/8;++i) if (writer[post_words+i]!=0) return 7;
    }
    std::puts("LINE18_PASS op18 mirror and op20 activated output");
    return 0;
}
