#include "chain_logic.h"
#define CHAIN_MAP_BASE 0x16400000U
#define CHAIN_RECORD_BASE 0x16800000U
#define CHAIN_BOX_BASE 0x16900000U
#define CHAIN_MAX_FRAMES 16384U

typedef struct {
    uint32_t frame_id,input,head_crc,box_crc,box_count,action;
    uint32_t start_lo,start_hi,end_lo,end_hi,seg_us,detect_us,post_us,plan_us,mask_us;
} ChainRecord;
_Static_assert(sizeof(ChainRecord)==60,"chain record layout");
_Static_assert(CHAIN_RECORD_BASE+CHAIN_MAX_FRAMES*sizeof(ChainRecord)<=CHAIN_BOX_BASE,"chain records overlap boxes");
_Static_assert(CHAIN_BOX_BASE+CHAIN_MAX_FRAMES*CHAIN_TOP*sizeof(ChainBox)<=CTRL,"chain boxes overlap mailbox");

static uint8_t chain_w0[384] __attribute__((aligned(64)));
static uint8_t chain_w1[128] __attribute__((aligned(64)));
static uint64_t chain_q0[32] __attribute__((aligned(64)));
static uint64_t chain_q1[16] __attribute__((aligned(64)));
static uint8_t chain_mid[CHAIN_W*CHAIN_H*16] __attribute__((aligned(64)));
static uint8_t chain_map[2][CHAIN_HEAD_BYTES] __attribute__((aligned(64)));
static unsigned chain_slot,chain_detect_us[2],chain_seg_us[2];
static uint8_t chain_valid[2];
static int chain_enabled,chain_measuring,chain_batch;
static ChainPlan chain_history={-1};
static XTime chain_first,chain_last;
static uint32_t chain_total;

static void chain_params(uint8_t *w,uint64_t *q,unsigned ci,unsigned co,unsigned layer) {
    for(unsigned o=0;o<co;++o) {
        const int bias=layer==0?(int)(o*5U%17U)-8:((o<4)?0:64+(int)o);
        q[2*o]=(uint64_t)(uint32_t)bias | (UINT64_C(1)<<32);
        q[2*o+1]=layer==0?4:2;
        for(unsigned c=0;c<ci;++c)
            w[(((o/8U)*(ci/8U)+c/8U)*8U+o%8U)*8U+c%8U]=
                (uint8_t)((int)((o*13U+c*7U+(o*c)%11U+layer*3U)%7U)-3);
    }
}

static void chain_init(void) {
    chain_params(chain_w0,chain_q0,24,16,0);
    chain_params(chain_w1,chain_q1,16,8,1);
    Xil_DCacheFlushRange((INTPTR)chain_w0,sizeof(chain_w0));
    Xil_DCacheFlushRange((INTPTR)chain_w1,sizeof(chain_w1));
    Xil_DCacheFlushRange((INTPTR)chain_q0,sizeof(chain_q0));
    Xil_DCacheFlushRange((INTPTR)chain_q1,sizeof(chain_q1));
}

int chain_feature(const Op *op,const uint8_t *features) {
    if(!chain_enabled) return 0;
    if(op->h!=CHAIN_H || op->w!=CHAIN_W || op->c!=24) return 1;
    const Op a={.kind=CONV,.h=CHAIN_H,.w=CHAIN_W,.c=16,.zero=128,
                .kernel=1,.stride=1,.dilation=1};
    const Op b={.kind=CONV,.h=CHAIN_H,.w=CHAIN_W,.c=8,.zero=128,
                .kernel=1,.stride=1,.dilation=1};
    uint8_t *map=chain_map[chain_slot];
    const XTime start=ticks();
    if(fpga_conv(op,&a,features,chain_mid,chain_w0,(const uint8_t *)chain_q0,0) ||
       fpga_conv(&a,&b,chain_mid,map,chain_w1,(const uint8_t *)chain_q1,0)) return 1;
    Xil_DCacheInvalidateRange((INTPTR)map,CHAIN_HEAD_BYTES);
    chain_detect_us[chain_slot]=us(ticks()-start);
    chain_valid[chain_slot]=1;
    return 0;
}

static ChainBox chain_candidates[2][CHAIN_TOP];
static unsigned chain_counts[2],chain_post_us[2],chain_prepared[2];
static uint32_t chain_head_crc[2];
int chain_parallel(void) { return chain_enabled; }

static void process_boxes(void) {
    if(!chain_enabled || chain_prepared[chain_slot] || !chain_valid[chain_slot]) return;
    const unsigned slot=chain_slot;
    const XTime post=ticks();
    chain_counts[slot]=chain_boxes(chain_map[slot],chain_candidates[slot]);
    chain_post_us[slot]=us(ticks()-post);
    chain_head_crc[slot]=crc32(chain_map[slot],CHAIN_HEAD_BYTES);
    chain_prepared[slot]=1;
}

static int parallel_heads(uint8_t *arena,const uint8_t *weights) {
    const Op *feature=ops+16,*low=ops+110;
    const uint8_t *src=arena+feature->offset;
    if(segment_end!=111 && chain_feature(feature,src)) return 1;
    if(fpga_conv(feature,low,src,arena+low->offset,weights+low->data,weights+low->quant,0)) return 2;
    if(segment_end!=111) process_boxes();
    return 0;
}

static void chain_retire(const Frame *job,unsigned frame_id) {
    const unsigned slot=job->sequence%2U;
    const int valid=chain_valid[slot];
    const uint8_t *map=chain_map[slot];
    ChainBox *boxes=chain_candidates[slot];
    const XTime post=ticks();
    const unsigned count=chain_prepared[slot] ? chain_counts[slot] : valid ? chain_boxes(map,boxes) : 0;
    const XTime plan=ticks();
    const int action=chain_plan(&chain_history,boxes,count,valid);
    const XTime planned=ticks();
    if(!chain_measuring || frame_id>=CHAIN_MAX_FRAMES) return;
    if(!frame_id) { chain_first=job->start; chain_total=0; }
    ChainRecord *records=(ChainRecord *)CHAIN_RECORD_BASE;
    ChainRecord *row=records+frame_id;
    const unsigned detect=chain_detect_us[job->sequence%2U];
    const XTime start=job->start;
    *row=(ChainRecord){frame_id,job->input,chain_prepared[slot] ? chain_head_crc[slot] : valid ? crc32(map,CHAIN_HEAD_BYTES) : 0,
        crc32((const uint8_t *)boxes,count*sizeof(*boxes)),count,(uint32_t)action,
        (uint32_t)start,(uint32_t)(start>>32),0,0,
        chain_seg_us[slot],detect,chain_prepared[slot] ? chain_post_us[slot] : us(plan-post),us(planned-plan),
        us(job->mask_done-job->mask_start)};
    if(chain_batch) {
        uint8_t *capture=(uint8_t *)CHAIN_MAP_BASE+frame_id*CHAIN_HEAD_BYTES;
        if(valid) memcpy(capture,map,CHAIN_HEAD_BYTES);
        else memset(capture,0,CHAIN_HEAD_BYTES);
    }
    ChainBox *published=(ChainBox *)CHAIN_BOX_BASE+frame_id*CHAIN_TOP;
    memset(published,0,CHAIN_TOP*sizeof(*published));
    memcpy(published,boxes,count*sizeof(*boxes));
    Xil_DCacheFlushRange((INTPTR)published,CHAIN_TOP*sizeof(*published));
    Xil_DCacheFlushRange((INTPTR)row,sizeof(*row));
    const XTime done=ticks();
    row->end_lo=(uint32_t)done;
    row->end_hi=(uint32_t)(done>>32);
    chain_last=done;
    ++chain_total;
}

static void chain_finish(unsigned completed) {
    if(chain_total!=completed) {
        xil_printf("FAIL,chain_count,%d,%d\r\n",chain_total,completed);
        return;
    }
    Xil_DCacheFlushRange(CHAIN_RECORD_BASE,completed*sizeof(ChainRecord));
    if(chain_batch) Xil_DCacheFlushRange(CHAIN_MAP_BASE,completed*CHAIN_HEAD_BYTES);
    const XTime wall=chain_last-chain_first;
    xil_printf("CHAIN,%d,%d,%x,%x\r\n",completed,COUNTS_PER_SECOND,(unsigned)(wall>>32),(unsigned)wall);
}
