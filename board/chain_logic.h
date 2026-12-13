#ifndef MOBILENET_CHAIN_LOGIC_H
#define MOBILENET_CHAIN_LOGIC_H
#include <stdint.h>

#define CHAIN_H 40
#define CHAIN_W 72
#define CHAIN_HEAD_BYTES (CHAIN_H * CHAIN_W * 8)
#define CHAIN_TOP 16

typedef struct { int x0,y0,x1,y1,score,category; } ChainBox;
typedef struct { int corridor; } ChainPlan;

static int chain_min(int a,int b) { return a<b?a:b; }
static int chain_max(int a,int b) { return a>b?a:b; }
static int chain_intersection(ChainBox a,ChainBox b) {
    return chain_max(0,chain_min(a.x1,b.x1)-chain_max(a.x0,b.x0)) *
           chain_max(0,chain_min(a.y1,b.y1)-chain_max(a.y0,b.y0));
}
static int chain_area(ChainBox a) { return (a.x1-a.x0)*(a.y1-a.y0); }

static unsigned chain_boxes(const uint8_t *map, ChainBox result[CHAIN_TOP]) {
    ChainBox candidates[CHAIN_TOP];
    unsigned n=0, kept=0;
    for(int y=0;y<CHAIN_H;++y) for(int x=0;x<CHAIN_W;++x) {
        const uint8_t *p=map+8*(y*CHAIN_W+x);
        int cls=0;
        if(p[5]>p[4]) cls=1;
        if(p[6]>p[4+cls]) cls=2;
        const int score=p[7]*p[4+cls];
        if(score<39000 || (n==CHAIN_TOP && score<=candidates[n-1].score)) continue;
        const int cx=x*8+4+((int)p[0]-128)/8, cy=y*8+4+((int)p[1]-128)/8;
        const int w=4+p[2]/8,h=4+p[3]/8;
        ChainBox b={chain_max(0,cx-w),chain_max(0,cy-h),chain_min(576,cx+w),chain_min(320,cy+h),score,cls};
        if(b.x0>=b.x1 || b.y0>=b.y1) continue;
        unsigned at=n<CHAIN_TOP?n++:CHAIN_TOP-1;
        while(at && candidates[at-1].score<score) { candidates[at]=candidates[at-1]; --at; }
        candidates[at]=b;
    }
    for(unsigned i=0;i<n;++i) {
        int suppressed=0;
        for(unsigned j=0;j<kept;++j) {
            const int a=chain_intersection(candidates[i],result[j]);
            if(candidates[i].category==result[j].category &&
               3*a>chain_area(candidates[i])+chain_area(result[j])) { suppressed=1; break; }
        }
        if(!suppressed) result[kept++]=candidates[i];
    }
    return kept;
}

static int chain_plan(ChainPlan *history,const ChainBox *boxes,unsigned count,int valid) {
    static const ChainBox corridors[3]={{104,176,248,320,0,0},{216,176,360,320,0,0},{328,176,472,320,0,0}};
    int cost[3]={16,0,16};
    if(!valid) return history->corridor=-1;
    for(unsigned c=0;c<3;++c) for(unsigned i=0;i<count;++i){
        const int overlap=chain_intersection(corridors[c],boxes[i]);
        if(overlap>=96) { cost[c]=0x100000; break; }
        cost[c]+=overlap;
    }
    int best=1;
    if(cost[0]<cost[best]) best=0;
    if(cost[2]<cost[best]) best=2;
    if(cost[best]>=0x100000) return history->corridor=-1;
    const int prev=history->corridor;
    if(prev>=0 && cost[prev]<0x100000 && cost[prev]<=cost[best]+24) best=prev;
    return history->corridor=best;
}
#endif
