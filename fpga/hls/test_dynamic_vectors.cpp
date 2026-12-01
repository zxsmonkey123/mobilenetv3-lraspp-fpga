#include "fastconv.h"
#include "maskpost.h"
#include "inference.h"
#include "program.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<uint8_t> load(const std::string &file) {
    std::ifstream input(file.c_str(), std::ios::binary);
    if (!input) {
        std::fprintf(stderr,"Cannot read %s\n",file.c_str());
        std::exit(1);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(input),
                                std::istreambuf_iterator<char>());
}

static std::vector<word64> words(const uint8_t *bytes, unsigned n) {
    std::vector<word64> result(n/8);
    for (unsigned i=0;i<n/8;++i) {
        uint64_t val;
        std::memcpy(&val,bytes+8*i,8);
        result[i]=val;
    }
    return result;
}

static bool equal(const std::vector<word64> &actual,const uint8_t *expected,unsigned op) {
    for (unsigned i=0;i<actual.size();++i) {
        uint64_t word=actual[i].to_uint64();
        if (std::memcmp(&word,expected+8*i,8)) {
            std::fprintf(stderr,"Mismatch at op %u, byte offset %u\n",op,8*i);
            return false;
        }
    }
    return true;
}

int main() {
    const char *package=std::getenv("MOBILENET_VECTOR_PACKAGE");
    const char *reference=std::getenv("MOBILENET_VECTOR_REFERENCE");
    if (!package || !reference) return 1;
    std::vector<uint8_t> weight=load(std::string(package)+"/weights.bin");
    std::vector<uint8_t> trace=load(std::string(reference)+"/fixed_trace.bin");
    std::vector<uint8_t> mask=load(std::string(reference)+"/single_mask.bin");
    unsigned offset[OP_COUNT+1]={0};
    for (unsigned i=0;i<OP_COUNT;++i) offset[i+1]=offset[i]+tensor_bytes(&ops[i]);
    if (trace.size()!=offset[OP_COUNT] || mask.size()!=IMG_H*IMG_W ||
        weight.size()!=WEIGHT_BYTES) return 1;
    unsigned count=0;
#ifdef MOBILENET_FUSE_LUT
    unsigned fused_count=0;
#endif
    for (unsigned i=0;i<OP_COUNT;++i) {
        const Op &out=ops[i];
        if (out.kind!=CONV || i==1) continue; // Packed RGB stem is tested separately.
        const Op &in=ops[out.a];
        unsigned iw=pad8(in.c)/8, ow=pad8(out.c)/8;
        unsigned weight_bytes=out.kernel*out.kernel*ow*8*(out.depthwise ? 1 : iw*8);
        std::vector<word64> input=words(&trace[offset[out.a]],tensor_bytes(&in));
        std::vector<word64> coeff=words(&weight[out.data],weight_bytes);
        std::vector<word64> params=words(&weight[out.quant],ow*128);
        std::vector<word64> output(tensor_bytes(&out)/8);
        const unsigned flags=out.dilation | (out.depthwise ? 0x1000U : 0) |
            (out.depthwise && out.kernel==5 && out.stride==1 && out.dilation==2 ? 0x100U : 0);
        fastconv(input.data(), coeff.data(), params.data(), output.data(),
                 in.h,in.w,iw,out.h,out.w,ow,out.kernel,out.stride,out.padding,flags,
                 out.depthwise,in.zero,out.zero,out.clip,0,output.data());
        if (!equal(output,&trace[offset[i]],i)) return 1;
#ifdef MOBILENET_FUSE_LUT
        if (i+1<OP_COUNT && ops[i+1].kind==LUT && ops[i+1].a==(int)i) {
#ifdef MOBILENET_ROM_LUT
            const unsigned selector=fused_count+1;
#else
            unsigned byte_offset=ops[i+1].data-out.data;
            if (ops[i+1].data+256>weight.size() || byte_offset%8) return 1;
            coeff=words(&weight[out.data],byte_offset+256);
            const unsigned selector=byte_offset/8;
#endif
            fastconv(input.data(),coeff.data(),params.data(),output.data(),
                     in.h,in.w,iw,out.h,out.w,ow,out.kernel,out.stride,out.padding,flags,
                     out.depthwise,in.zero,out.zero,out.clip,selector,output.data());
            if (!equal(output,&trace[offset[i+1]],i+1)) return 1;
            ++fused_count;
        }
#endif
        ++count;
        std::printf("PASS real-frame convolution op %u (%u bytes)\n",i,tensor_bytes(&out));
    }
    std::vector<word64> logits=words(&trace[offset[OP_COUNT-1]],LOGIT_H*LOGIT_W*pad8(LOGIT_C));
    std::vector<word64> output(IMG_H*IMG_W/8);
    maskpost(logits.data(),output.data());
    if (!equal(output,mask.data(),OP_COUNT)) return 1;
#ifdef MOBILENET_FUSE_LUT
    std::printf("FUSED_LUT_PASS %u activations\n",fused_count);
#endif
    std::printf("MODEL_VECTORS_PASS %u convolutions and %u mask bytes\n",count,IMG_H*IMG_W);
    return 0;
}
