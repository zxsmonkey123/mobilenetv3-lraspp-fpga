#include "line_layout.h"
#include "fastconv.h"
#include "../../board/cpu_conv.c"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<unsigned char> load(const std::string& name) {
    std::ifstream stream(std::string(std::getenv("OPT15_VECTORS"))+"/"+name+".bin",std::ios::binary);
    return {std::istreambuf_iterator<char>(stream),{}};
}

static void pack(std::vector<word64>& words, unsigned offset,
                 const std::vector<unsigned char>& bytes) {
    for (unsigned i=0;i<bytes.size();++i)
        words[offset+i/8].range(8*(i%8)+7,8*(i%8))=bytes[i];
}

static bool check(const char *layer,const std::vector<word64>& words,
                  const std::vector<unsigned char>& bytes,unsigned offset=0) {
    for (unsigned i=0;i<bytes.size();++i) {
        const unsigned actual=words[offset+i/8].range(8*(i%8)+7,8*(i%8));
        if (actual!=bytes[i]) {
            std::printf("%s first mismatch at %u: %u != %u\n",layer,i,actual,bytes[i]);
            return false;
        }
    }
    return true;
}

int main() {
    const auto pw=load("pw"), pq=load("pq"), dw=load("dw"), dq=load("dq");
    if (pw.size()!=1152 || pq.size()!=1152 || dw.size()!=648 || dq.size()!=1152)
        return 1;
    std::vector<word64> input(200000), weights(16384), quant(1152), debug(200000),
                        output(200000), rgb_trace(200000);
    pack(weights,0,pw); pack(weights,LINE_DW_WEIGHT_WORDS,dw);
    pack(quant,0,pq); pack(quant,LINE_DW_QUANT_WORDS,dq);
    {
    const auto changed_input=load("frame1_op9");
    pack(input,0,changed_input);
    Op a={}, pair={};
    a.h=a.w=pair.h=pair.w=1;
    a.c=16; a.zero=109; pair.c=72; pair.zero=13;
    pair.kernel=1; pair.stride=1; pair.dilation=1; pair.clip=13;
    std::vector<unsigned char> changed_pair(72);
    std::vector<unsigned char> parameters(1152+256);
    for (unsigned i=0;i<pw.size();++i) parameters[i]=pw[i];
    for (unsigned i=0;i<256;++i) parameters[1152+i]=(unsigned char)(255-i);
    unsigned lut_word=1152/8;
    pack(weights,0,parameters);
    cpu_conv(&a,&pair,changed_input.data(),changed_pair.data(),parameters.data(),pq.data(),lut_word);
    fastconv(input.data(),weights.data(),quant.data(),debug.data(),1,1,2,1,1,9,
             1,1,0,1,0,a.zero,pair.zero,pair.clip,lut_word,output.data(),rgb_trace.data());
    if (!check("changed DDR LUT",output,changed_pair)) return 6;
    }
    for (unsigned sample=0;sample<2;++sample) {
        const char *frame=sample ? "frame3" : "frame1";
        const auto src=load(std::string(frame)+"_op9");
        const auto intermediate=load(std::string(frame)+"_op10");
        const auto final=load(std::string(frame)+"_op11");
        if (src.size()!=184320 || intermediate.size()!=829440 || final.size()!=207360)
            return 2;
        pack(input,0,src);
        for (unsigned mode=0;mode<2;++mode) {
            unsigned flags=mode ? 0x8001 : 0x18001;
            debug[0]=0x12345678U;
            output[0]=0;
            output[103680]=0;
            fastconv(input.data(),weights.data(),quant.data(),debug.data(),80,144,2,80,144,9,
                     1,1,0,flags,0,121,0,0,0,output.data(),rgb_trace.data());
            if (!check("op11",output,final,mode ? 0 : 103680)) return 3;
            if (debug[0]!=0x12345678U || (!mode && !check("op10",output,intermediate))) return 4;
        }
        std::printf("%s PASS\n",frame);
    }
    // Reuse the same RTL for a package with nonzero input, handoff and output
    // codes. The independent CPU reference consumes each tensor separately.
    const auto changed_input=load("frame1_op9");
    pack(input,0,changed_input);
    Op a={}, pair={}, depth={};
    a.h=80; a.w=144; a.c=16; a.zero=109;
    pair.h=80; pair.w=144; pair.c=72; pair.zero=13;
    pair.kernel=1; pair.stride=1; pair.dilation=1; pair.clip=13;
    depth.h=40; depth.w=72; depth.c=72; depth.zero=29;
    depth.kernel=3; depth.stride=2; depth.dilation=1; depth.padding=1;
    depth.depthwise=1; depth.clip=29;
    std::vector<unsigned char> changed_pair(829440), changed_depth(207360);
    cpu_conv(&a,&pair,changed_input.data(),changed_pair.data(),pw.data(),pq.data(),0);
    cpu_conv(&pair,&depth,changed_pair.data(),changed_depth.data(),dw.data(),dq.data(),0);
    unsigned mixed_clip=pair.clip | ((unsigned)depth.clip<<8) | ((unsigned)depth.zero<<16);
    fastconv(input.data(),weights.data(),quant.data(),debug.data(),80,144,2,80,144,9,
             1,1,0,0x18001,0,a.zero,pair.zero,mixed_clip,0,output.data(),rgb_trace.data());
    if (!check("changed op10",output,changed_pair) ||
        !check("changed op11",output,changed_depth,103680)) return 5;

    std::puts("Perturbed zero points and DDR LUT match the host reference");
    return 0;
}