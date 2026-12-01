#include "fastconv.h"
#include "rgb_lut.h"
#include "../../board/inference.h"
#include "../../board/program.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

static std::vector<unsigned char> load(const char *key) {
    const char *path=std::getenv(key);
    if (!path) return {};
    std::ifstream file(path,std::ios::binary);
    return {std::istreambuf_iterator<char>(file),{}};
}

static void pack(std::vector<word64>& dst,const unsigned char *src,unsigned size) {
    for (unsigned i=0;i<size;++i) dst[i/8].range(8*(i%8)+7,8*(i%8))=src[i];
}

int main() {
#ifdef RTL_COSIM_RGB
    const unsigned h=6,w=8;
#else
    const unsigned h=320,w=576;
#endif
    const unsigned pixels=h*w, oh=h/2, ow=w/2, output_words=oh*ow*2;
    const unsigned zp=114;
    std::vector<word64> rgb(200000), image(200000), trace(200000),
        actual(200000), overlap(200000), coeff(16384), quant(1152);
    std::vector<unsigned char> bytes(pixels*3);
#ifdef RTL_COSIM_RGB
    for (unsigned i=0;i<bytes.size();++i) bytes[i]=(i*71+9)%256;
    for (unsigned i=0;i<144;++i)
        for (unsigned lane=0;lane<3;++lane)
            coeff[i].range(8*lane+7,8*lane)=(i*17+lane*5)%47-23;
    for (unsigned i=0;i<16;++i) {
        quant[2*i].range(31,0)=(int)i*17-131;
        quant[2*i].range(63,32)=1<<27;
        quant[2*i+1]=32;
    }
#else
    const auto input=load("STEM_RGB"), weights=load("CONV_WEIGHTS");
    const auto expected=load("CONV_TRACE");
    if (input.size()<bytes.size() || weights.size()<ops[2].data+256 || expected.size()<pixels*8+2*output_words*8)
        return 1;
    for (unsigned c=0;c<3;++c)
        for (unsigned j=0;j<256;++j)
            if (rgb_lut[c][j]!=weights[c*256+j]) return 2;
    bytes.assign(input.begin(),input.begin()+pixels*3);
#ifdef OPT13_PACKED_STEM
    for (unsigned group=0;group<2;++group)
        for (unsigned lane=0;lane<8;++lane)
            for (unsigned channel=0;channel<27;++channel) {
                const unsigned tap=channel/3;
                const unsigned byte=channel%8;
                coeff[(4*group+channel/8)*8+lane].range(8*byte+7,8*byte)=
                    weights[ops[1].data+(9*group+tap)*64+lane*8+channel%3];
            }
#else
    pack(coeff,weights.data()+768,1152);
#endif
    pack(quant,weights.data()+ops[1].quant,256);
    const unsigned table_word=64;
    for (unsigned i=0;i<256;++i)
        coeff[table_word+i/8].range(8*(i%8)+7,8*(i%8))=weights[ops[2].data+i];
#endif
    pack(rgb,bytes.data(),bytes.size());
    for (unsigned i=0;i<pixels;++i) {
        image[i]=0x7272727272727272ULL;
        for (unsigned c=0;c<3;++c)
            image[i].range(8*c+7,8*c)=rgb_lut[c][bytes[i*3+c]];
    }
    // Exercise the deployed path twice with the frozen image: once
    // before activation and once with the DDR table appended by the firmware.
    for (unsigned selector=0;selector<2;++selector) {
        fastconv(rgb.data(),coeff.data(),quant.data(),actual.data(),h,w,1,oh,ow,2,
                 3,2,1,0xe01,0,zp,112,0,selector ? table_word : 0,overlap.data(),trace.data());
        for (unsigned i=0;i<pixels;++i) {
            if (trace[i]!=image[i]) return 3;
            for (unsigned byte=0;byte<8;++byte)
                if (trace[i].range(8*byte+7,8*byte)!=expected[8*i+byte]) return 4;
        }
        for (unsigned i=0;i<output_words;++i) {
            for (unsigned byte=0;byte<8;++byte)
                if (actual[i].range(8*byte+7,8*byte)!=expected[8*(pixels+selector*output_words+i)+byte]) {
                    std::printf("RGB_STEM_DIFF selector=%u word=%u lane=%u\n",selector,i,byte);
                    return 5;
                }
        }
        std::printf("RGB_STEM_FROZEN_PASS selector=%u %u input bytes %u stem bytes\n",
                    selector,pixels*8,output_words*8);
    }
    return 0;
}
