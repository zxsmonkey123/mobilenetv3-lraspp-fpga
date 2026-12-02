#include <ap_int.h>
#include "fixed.h"
#include <cstdio>
#include <vector>
typedef ap_uint<64> word;
void spatialops(const word *,const word *,word *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);
int main() {
    const unsigned h=20,w=36,groups=16;
    std::vector<word> a(h*w*groups),b(8640),o(4*h*w*groups);
    auto pixel=[](unsigned y,unsigned x,unsigned c,unsigned lane) {
        return (y*43+x*17+c*31+lane*7)&255;
    };
    for(unsigned y=0;y<h;++y) for(unsigned x=0;x<w;++x)
        for(unsigned c=0;c<groups;++c) for(unsigned l=0;l<8;++l)
            a[(y*w+x)*groups+c].range(8*l+7,8*l)=pixel(y,x,c,l);
    for(unsigned trial=0;trial<2;++trial) {
        unsigned za=trial?17:0, zo=trial?29:0, shift=trial?33:34;
        int mult=trial?1000000000:1185119771;
        for(unsigned n=0;n<=4080;++n)
            b[n/8].range(8*(n%8)+7,8*(n%8))=requant_u8((int)n-16*(int)za,mult,shift,zo,0);
        spatialops(a.data(),b.data(),o.data(),1,4*h*w*groups,za,0,zo,mult,0);
        for(unsigned y=0;y<2*h;++y) for(unsigned x=0;x<2*w;++x) {
            unsigned ny=y?2*y-1:0,nx=x?2*x-1:0;
            unsigned ya=ny/4, xa=nx/4, yb=ya<h-1?ya+1:ya, xb=xa<w-1?xa+1:xa;
            unsigned fy=ny%4,fx=nx%4;
            for(unsigned c=0;c<groups;++c) for(unsigned l=0;l<8;++l) {
                unsigned n=((4-fx)*pixel(ya,xa,c,l)+fx*pixel(ya,xb,c,l))*(4-fy)+
                    ((4-fx)*pixel(yb,xa,c,l)+fx*pixel(yb,xb,c,l))*fy;
                unsigned actual=o[(y*2*w+x)*groups+c].range(8*l+7,8*l);
                if(actual!=requant_u8((int)n-16*(int)za,mult,shift,zo,0)) {
                    std::printf("First mismatch trial=%u y=%u x=%u channel=%u\n",trial,y,x,8*c+l);
                    return 1;
                }
            }
        }
        std::printf("Resize trial %u: 368640 bytes exact\n",trial);
    }
}
