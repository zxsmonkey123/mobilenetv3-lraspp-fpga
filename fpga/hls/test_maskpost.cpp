#include "maskpost.h"
#include <cstdio>
#include <vector>

static int coord(unsigned i,unsigned source,unsigned dest,unsigned &upper,unsigned &frac) {
    int n=(int)((2*i+1)*source)-(int)dest;
    if (n<0) n=0;
    unsigned low=n/(2*dest);
    upper=(low+1<source)?low+1:low;
    frac=((n%(2*dest))*1024+dest)/(2*dest);
    return low;
}
static bool test(bool tied) {
    std::vector<MaskWord> logits(40*72),mask(320*576/8);
    std::vector<unsigned char> raw(40*72*8);
    unsigned random=271;
    for (unsigned i=0;i<raw.size();++i) {
        random=1664525U*random+1013904223U;
        raw[i]=(i%8>=4)?255:(tied?11:(random>>24));
        logits[i/8].range((i%8)*8+7,(i%8)*8)=raw[i];
    }
    maskpost(&logits[0],&mask[0]);
    for (unsigned y=0;y<320;++y) {
        unsigned by,fy;
        unsigned ty=coord(y,40,320,by,fy);
        for (unsigned x=0;x<576;++x) {
            unsigned rx,fx;
            unsigned lx=coord(x,72,576,rx,fx);
            unsigned label=0,best=0;
            for (unsigned c=0;c<4;++c) {
                unsigned a=raw[(ty*72+lx)*8+c]*(1024-fx)+raw[(ty*72+rx)*8+c]*fx;
                unsigned b=raw[(by*72+lx)*8+c]*(1024-fx)+raw[(by*72+rx)*8+c]*fx;
                unsigned score=a*(1024-fy)+b*fy;
                if (score>best) {best=score;label=c;}
            }
            unsigned p=y*576+x;
            unsigned got=(ap_uint<8>)mask[p/8].range((p%8)*8+7,(p%8)*8);
            if (got!=label) {std::fprintf(stderr,"MASK mismatch (%u,%u): %u != %u\n",y,x,got,label);return false;}
        }
    }
    std::printf("PASS %u bytes (%s), including border, ties and padded channels\n",320U*576U,tied?"all ties":"random codes");
    return true;
}
int main() {return test(false)&&test(true)?0:1;}
