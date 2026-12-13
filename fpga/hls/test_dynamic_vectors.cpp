#include "fastconv.h"
#include "line_layout.h"
#include "maskpost.h"
#include "inference.h"
#include "../../release/mobilenetv3-ax7021b/model/program.h"
#include "rgb_lut.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
static std::vector<word64> prefetch(25920);
static hls::stream<word64> gate_projection;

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

static bool check_stem(const char *rgb_path, const std::vector<uint8_t> &weight,
                       const std::vector<uint8_t> &trace, const unsigned *offset) {
    const auto rgb=load(rgb_path);
    if (rgb.size()!=IMG_H*IMG_W*3 ||
        std::memcmp(rgb_lut,weight.data(),sizeof(rgb_lut))) return false;
    auto input=words(rgb.data(),rgb.size());
    input.resize(200000,word64(0));
    const Op &stem=ops[1];
    const unsigned table_word=64;
    std::vector<word64> coeff(16384,word64(0));
    for (unsigned group=0;group<2;++group)
        for (unsigned lane=0;lane<8;++lane)
            for (unsigned channel=0;channel<27;++channel) {
                const unsigned tap=channel/3, byte=channel%8;
                coeff[(4*group+channel/8)*8+lane].range(8*byte+7,8*byte)=
                    weight[stem.data+(9*group+tap)*64+lane*8+channel%3];
            }
    const auto lut=words(&weight[ops[2].data],256);
    for (unsigned i=0;i<lut.size();++i) coeff[table_word+i]=lut[i];
    auto quant=words(&weight[stem.quant],256);
    quant.resize(1152,word64(0));
    std::vector<word64> output, image, overlap(200000,word64(0));
    for (unsigned selector=0;selector<2;++selector) {
        output.resize(200000,word64(0));
        image.resize(200000,word64(0));
        fastconv(input.data(),coeff.data(),quant.data(),output.data(),
                 IMG_H,IMG_W,1,stem.h,stem.w,2,stem.kernel,stem.stride,stem.padding,
                 0xe00U | stem.dilation,stem.depthwise,ops[0].zero,stem.zero,stem.clip,selector ? table_word : 0,
                 overlap.data(),image.data(),prefetch.data(),gate_projection);
        output.resize(tensor_bytes(&stem)/8);
        image.resize(tensor_bytes(&ops[0])/8);
        if (!equal(image,&trace[offset[0]],0) ||
            !equal(output,&trace[offset[1+selector]],1+selector)) return false;
    }
    const auto dw=words(&weight[ops[3].data],144);
    const auto dw_quant=words(&weight[ops[3].quant],256);
    for (unsigned i=0;i<dw.size();++i) coeff[STEM_DW_WEIGHT_WORDS+i]=dw[i];
    for (unsigned i=0;i<dw_quant.size();++i) quant[STEM_DW_QUANT_WORDS+i]=dw_quant[i];
    const unsigned mirror_base=23040;
    // Exercise packed RGB through the production loader both with and without the op 2 mirror.
    const unsigned mirror_words=tensor_bytes(&ops[2])/8;
    for (unsigned mirror=0;mirror<2;++mirror) {
        output.assign(200000,0);
        overlap.assign(200000,0);
        image.resize(200000,0);
        fastconv(input.data(),coeff.data(),quant.data(),output.data(),
                 IMG_H,IMG_W,1,stem.h,stem.w,2,stem.kernel,stem.stride,stem.padding | (8*mirror_base),
                 0x28a00U | (mirror ? 0x10000U : 0) | stem.dilation,
                 stem.depthwise,ops[0].zero,stem.zero,
                 stem.clip | (ops[3].clip<<8) | (ops[3].zero<<16) | (ops[2].zero<<24),
                 table_word,overlap.data(),image.data(),prefetch.data(),gate_projection);
        const std::vector<word64> observed(overlap.begin(),overlap.begin()+mirror_base);
        const std::vector<word64> mirrored(overlap.begin()+mirror_base,overlap.begin()+mirror_base+mirror_words);
        if (!equal(observed,&trace[offset[3]],3)) return false;
        if (mirror && !equal(mirrored,&trace[offset[2]],2)) return false;
        if (!mirror) for (const auto &beat:mirrored) if (beat!=0) return false;
        for (const auto &beat:output) if (beat!=0) return false;
    }
    std::printf("STEM_LINE_FROZEN_PASS\n");
    std::printf("RGB_STEM_FROZEN_PASS\n");
    return true;
}

int main() {
    const char *package=std::getenv("MOBILENET_VECTOR_PACKAGE");
    const char *reference=std::getenv("MOBILENET_VECTOR_REFERENCE");
    if (!package || !reference) return 1;
    std::vector<uint8_t> weight=load(std::string(package)+"/weights.bin");
    std::vector<uint8_t> trace=load(std::string(reference)+"/fixed_trace.bin");
    const char *rgb=std::getenv("MOBILENET_VECTOR_RGB");
    const char *mask_file=rgb ? "/expected_mask.bin" : "/single_mask.bin";
    std::vector<uint8_t> mask=load(std::string(reference)+mask_file);
    unsigned offset[OP_COUNT+1]={0};
    for (unsigned i=0;i<OP_COUNT;++i) offset[i+1]=offset[i]+tensor_bytes(&ops[i]);
    if (trace.size()!=offset[OP_COUNT] || mask.size()!=IMG_H*IMG_W ||
        weight.size()!=WEIGHT_BYTES) return 1;
    if (rgb && !check_stem(rgb,weight,trace,offset)) return 1;
#ifdef MOBILENET_STEM_COSIM
    return rgb ? 0 : 1;
#endif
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
                 out.depthwise,in.zero,out.zero,out.clip,0,output.data(),output.data(),prefetch.data(),gate_projection);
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
                     out.depthwise,in.zero,out.zero,out.clip,selector,output.data(),output.data(),prefetch.data(),gate_projection);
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
