`timescale 1ns/1ps
// Seven paired 20x36 blocks. 40-channel PW has eight zero weight lanes. The upstream reader supplies 3844 packed
// parameter words followed by 20 input rows in raster order for dilation one, even-then-odd otherwise.
// All output beats carry logical addresses (DW even/odd streams interleaved).
module pair26_client #(parameter ALLOW_PARALLEL=1)(input clk,rst,start,parallel,input rgbdone,input rgbready,output rgbprime35,output [7:0] rgbaddr35,output rgbhi35,output rgbstart,output [1:0] rgbslot,output rgbodd,rgblow,rgbpart,output [1:0] rgbrow,input [5:0] groups_in,input five,
output wire [0:0] tabwrite,
output wire [7:0] tabbyte,
output wire [8:0] tabpos,
output wire [0:0] srcwrite,
output wire [7:0] srcindex,srcdst,
output wire srcpage,output reg dstpage,
output wire [63:0] srclo,
output wire [63:0] srchi,
output wire [0:0] paramload,
output wire [2:0] qlane,
output wire [0:0] shiftload,
output wire [6:0] qindex,
output wire [71:0] tabidx,
input wire [127:0] srcdata,
input wire [63:0] tabdata,

output wire [0:0] st_read,
output wire [0:0] st_we,
output wire [10:0] st_addr,
output wire [0:0] st_odd,
output wire [63:0] st_data,
output wire [0:0] pw_load,
output wire [2:0] pw_bank,
output wire [9:0] pw_addr,
output wire [0:0] pw_ce,
output wire [0:0] dw_ce,
output wire [63:0] rowfirst,
output wire [63:0] rowsecond,
output wire [4:0] wrow,
output wire [4:0] erow,
output wire [54:0] left_addr,
output wire [54:0] right_addr,
output wire [4:0] dw_load,
output wire [39:0] dw_addr,
input wire [63:0] staged0,
input wire [63:0] staged1,
input [31:0] zeros,
 input [63:0] din,input valid,output ready,
 output wire emit,output wire pw,output wire [14:0] addr,output wire [63:0] dout,
 input accept,output reg done, output wire issue_p,issue_d,
output wire [9:0] pad27,
output wire [14:0] tap27,
output wire [191:0] sumq,


output wire [7:0] zeroq,
output wire [0:0] en26,
output wire clearp,cleard,lastd,
input wire [191:0] racc,
input wire [167:0] evenacc,oddacc,
input wire [63:0] codeq);


 localparam IDLE=0,LOAD=1,ROW=2,RUN=3,DRAIN=4,COPY=5,TURN=6;
 reg [2:0] state;
 reg [5:0] groups;
 reg mid,a10,b17,stem;
 always @(posedge clk) if(start)begin
  groups<=groups_in;
  mid<=groups_in==11;a10<=groups_in==9;b17<=groups_in==12;stem<=groups_in==2;
 end
 reg [12:0] pos;
 reg [7:0] epoch;wire ce=!emit || accept;
 reg [2:0] phase,bank;
 reg [7:0] dx; reg [5:0] db;
 wire stride=a10 || b17 || stem;
 wire three=a10 || stem;
 reg halfrow;
 reg [1:0] rotation;
 assign rgbrow=rotation;
 assign rgbslot=halfrow ? (rotation==1 ? 0 : rotation==2 ? 1 : 2) : (rotation==2 ? 0 : rotation+1);
 assign rgbstart=stem && state==ROW;
 assign rgblow=epoch==0;
 always @(posedge clk)begin
  if(rst || state==LOAD)begin halfrow<=0;rotation<=0;end
  else if(ce && stem)begin
   if(state==ROW && rgbdone)halfrow<=!halfrow;
   if(state==TURN)rotation<=rotation==0 ? 2 : rotation-1;
  end
 end
 wire [7:0] height=stem ? 160 : a10 ? 80 : (mid || b17) ? 40 : 20;
 wire produce=epoch<height;
 wire stride_dw=b17 ? epoch[0] && epoch>=3 : !epoch[0] && epoch>=2;
 wire final_phase=b17 || stem ? phase==7 : a10 ? (stride_dw ? phase==5 : phase==3) : mid ? (produce ? phase==3 : phase==2) : (produce ? phase==5 : phase==4);

 wire wide=groups[5];
 wire [5:0] last=groups-1;
 reg [5:0] po;
 reg upper;
 reg [8:0] next_x;
 assign rgbodd=next_x[0];assign rgbpart=phase[0];
 // Prime the first window on the same edge as the second page handoff.
 assign rgbprime35=stem && state==ROW && rgbdone && halfrow && ce;
 wire advance35=phase[0] && po==last && next_x<287;
 wire [8:0] look35=next_x+advance35;
 assign rgbaddr35=rgbprime35 ? 0 : look35[8:1];
 assign rgbhi35=!rgbprime35 && look35[0];
 wire step_a=!stride_dw || (phase!=2 && phase!=4);
 wire step_p=b17 || stem ? phase[0] : a10 ? step_a : mid ? phase[0] : phase==2 || phase==5;
 always @(posedge clk) if(ce)begin
  if(state!=RUN)begin po<=0;upper<=0;next_x<=0;end
  else if(step_p)begin
   po<=po==last ? 0 : po+1;
   if(po==last)begin upper<=!upper;next_x<=next_x+1;end
  end
 end
 reg [10:0] qa[0:6]; wire [63:0] z;
 wire [10:0] copies=b17?432:wide?648:groups==30?540:groups==18?324:mid?396:270;
 wire [6:0] px={dx[6:1],upper};


 reg dwpass;
 wire prod=produce, cons=stride ? stride_dw : epoch>=3;
 wire [5:0] py=!wide ? epoch : epoch<10 ? 2*epoch : 2*(epoch-10)+1;
 wire [5:0] dy=!wide ? epoch-3 : epoch<13 ? 2*(epoch-3) : 2*(epoch-13)+1;
 wire [5:0] y=!wide ? epoch-3 : epoch<13 ? epoch-3 : epoch-13;
 wire [7:0] iz=zeros[7:0],pz=zeros[15:8],dz=zeros[23:16],oz=zeros[31:24];
 reg [2:0] octet;
 // Separate pages for PW operands and the next row. Fill only one
 // row ahead, retain it across stalls, and never fetch after the last input.
 reg [8:0] nsrc;
 reg full;
 wire ahead=parallel && ALLOW_PARALLEL && epoch<height-1 &&
            (state==RUN || state==DRAIN || state==COPY);
 wire filling=!stem && !full && (state==ROW || ahead);
 wire take=ce && filling && valid;
 wire filled=nsrc==(a10 ? 287 : five && !mid && !b17 ? 179 : 215);
 wire consume=state==ROW && (full || (take && filled));
 assign srcpage=epoch[0];
 always @(posedge clk)if(ce)begin
  if(state==LOAD)begin nsrc<=0;full<=0;dstpage<=0;end
  else if(consume)begin nsrc<=0;full<=0;dstpage<=!dstpage;end
  else if(take)begin nsrc<=nsrc+1;full<=filled;end
 end
 // synthesis translate_off
 always @(posedge clk)if(!rst && srcwrite && issue_p && dstpage==srcpage)$fatal(1,"paired page conflict");
 // synthesis translate_on
 assign ready=(state==LOAD && (pos<3780 || octet==0)) || (stem ? rgbready : (ce && filling));

 assign en26=ce;
 wire active=state==RUN;
 assign issue_p=active && prod && !dwpass && (!a10 || step_a);
 assign issue_d=active && cons && ((ALLOW_PARALLEL && parallel) || dwpass || !prod) && ((three || mid) ? phase<3 : phase<5);
 wire [1:0] g=a10 ? 0 : (mid || b17 || stem) ? {1'b0,phase[0]} : phase>=3 ? phase-3 : phase;

 reg [63:0] src_lo;
 wire [12:0] wi=pos-1728, qi0=pos-2628;
 reg [7:0] dwpos35;
 reg [4:0] dwbank35;
 always @(posedge clk)begin
  if(start)begin dwpos35<=0;dwbank35<=1;end
  else if(ce && valid && state==LOAD && pos>=1728 && pos<2628)begin
   dwpos35<=dwpos35==179?0:dwpos35+1;
   if(dwpos35==179)dwbank35<=dwbank35<<1;
  end
 end
 wire load=valid && state==LOAD;
 // synthesis translate_off
 always @(posedge clk) if(!rst && load && pos<3780 && (!ce || !ready))$fatal(1,"parameter stall");
 // synthesis translate_on
 assign tabwrite=state==LOAD && pos>=3780 && (octet!=0 || valid);
 assign tabbyte=octet==0?din[7:0]:src_lo[7:0];
 assign tabpos=(pos-3780)*8+octet;
 reg [2:0] sub;
 reg [7:0] srcptr;
 assign srcdst=srcptr;
 wire last5=(mid || b17) ? sub==2 : five && sub==4;
 assign srcwrite=take && (sub[0] || last5);
 always @(posedge clk) if(ce)begin
  if(state==LOAD || consume)begin sub<=0;srcptr<=0;end
  else if(take)begin
   sub<=last5 || sub==5 || (a10 && sub[0]) ? 0 : sub+1;
   if(srcwrite)srcptr<=srcptr+1;
  end
 end
 assign srcindex=stem ? next_x[8:1] : a10 ? next_x : b17 ? {next_x[6:0],g[0]} : mid ? {px,g[0]} : px*3+g;
 assign srclo=last5 ? din : src_lo;
 assign srchi=din;
 assign paramload=load && pos>=2628 && pos<3780;
 assign qlane=qi0[3:1];
 assign shiftload=pos[0];


 // Overwrite retired columns only. Worst left tap is dx-4. At dx=6,
 // the previous row's first two columns can no longer be referenced.
 // The staging RAM holds its output on a simultaneous new PW store.
 reg [9:0] requested,committed;
 reg [2:0] pending;
 wire early=b17 ? active && prod && dx>=4 && (phase==4 || phase==6) : !stride && active && parallel && ALLOW_PARALLEL && prod && !dwpass && dx>=6 && (mid ? phase==2 : phase==3);
 wire fetch=early || (state==COPY && requested<copies);
 wire commit=state==COPY ? pending[0] : b17 ? (bank==4 ? ((phase==6 && pending[1]) || (phase==7 && pending[0])) : pending[0]) : mid ? (bank==4 ? pending[1] : pending[0]) : (bank==4 ? pending[2] : pending[1]);
 always @(posedge clk)if(ce)begin
  if(state==IDLE || state==TURN)begin requested<=0;committed<=0;pending<=0;end
  else begin
   pending<={pending[1:0],fetch};
   if(fetch)requested<=requested+1;
   if(commit)committed<=committed+1;
  end
 end

 wire [63:0] first=staged0,second=staged1;
 always @(posedge clk) begin
  if(rst)begin octet<=0;state<=IDLE;done<=0;pos<=0;epoch<=0;bank<=0;dwpass<=0;end
  else if(ce)begin
   done<=0;
   if(take)src_lo<=din;
   case(state)
    IDLE:if(start)begin state<=LOAD;pos<=0;epoch<=0;bank<=0;dwpass<=0;end
    LOAD:if(pos>=3780 && octet!=7)begin
     if(tabwrite)begin
      octet<=octet+1;src_lo<=octet==0 ? din>>8 : src_lo>>8;
     end
    end else if(valid || octet==7)begin
     octet<=0;
     if(pos==3843)begin pos<=0;state<=ROW;end else pos<=pos+1;
    end
    ROW:if(stem ? (rgbdone && halfrow) : (full || (take && filled)))state<=RUN;
    RUN:if(dx==(stem?142:a10?70:mid?70:34) && db==last && final_phase)state<=DRAIN;
    DRAIN:if(pos==19)begin
     pos<=0;
     if(!(ALLOW_PARALLEL && parallel) && !dwpass && prod && cons)begin dwpass<=1;state<=RUN;end
     else if(prod && !three)state<=COPY;else state<=TURN;
    end else pos<=pos+1;
    COPY:begin
     if(commit && committed==copies-1)state<=TURN;
    end
    TURN:begin
     dwpass<=0;
     if(epoch==(stem?160:a10?80:b17?41:mid?42:22))begin done<=1;state<=IDLE;end
     else begin epoch<=epoch+1;bank<=bank==4?0:bank+1;state<=epoch<height-1?ROW:RUN;end
    end
   endcase
   if(!active)begin phase<=0;dx<=0;db<=0;end
   else begin
    phase<=final_phase?0:phase+1;

    if(final_phase)begin db<=db==last?0:db+1;if(db==last)dx<=dx+2;end
   end
  end
 end
 // RAM-facing operand register. Rotate tap weights, never swap the two pixels.
// Fifth tap is issued one clock later, aligned with HLS weight register.
 reg [10:0] latecol,late_right;
 // (dx + 2*phase - 4)*36 + db, modulo 2048. Padding masks the ends.
 // Five +72 steps. At phase 5 restart with db+1 or advance dx by 2.
 reg [10:0] col_l,col_r;
 wire [10:0] stride28=stem ? (!final_phase ? 2 : db==last ? -7 : -13) : b17 ? (!final_phase ? 12 : db==last ? -47 : -83) : a10 ? (!final_phase ? 9 : db==last ? -17 : -44) : !final_phase ? (wide ? 72 : groups) :
  !produce ? (db==last ? (wide ? -251 : groups==30 ? -89 : groups==18 ? -53 : mid ? -10 : -44) :
                        (wide ? -287 : groups==30 ? -119 : groups==18 ? -71 : mid ? -21 : -59)) :
  db==last ? (wide ? -323 : groups==30 ? -119 : groups==18 ? -71 : mid ? -21 : -59) :
             (wide ? -359 : groups==30 ? -149 : groups==18 ? -89 : mid ? -32 : -74);
 always @(posedge clk)if(ce)begin
  if(!active)begin col_l<=stem ? -2 : b17 ? -24 : a10 ? -9 : mid ? -{5'b0,groups} : wide ? -144 : -{groups,1'b0};col_r<=stem ? 2 : b17 ? 0 : a10 ? 9 : mid ? 0 : wide ? -108 : -groups;end
  else begin col_l<=col_l+stride28;col_r<=col_r+stride28;end
 end
 reg latevalid,latevalidr,latefire;
 wire signed [9:0] ix=stem ? $signed({1'b0,dx,1'b0})+$signed({7'b0,phase})-10'sd1 : b17 ? $signed({1'b0,dx,1'b0})+$signed({6'b0,phase})-9'sd2 : a10 ? $signed({1'b0,dx,1'b0})+$signed({6'b0,phase})-9'sd1 : $signed({2'b00,dx})+(wide ? $signed({5'b00000,phase,1'b0})-9'sd4 : $signed({6'd0,phase})-(mid ? 9'sd1 : 9'sd2));
 wire validl=ix>=0 && ix<(stem ? 288 : a10 ? 144 : (mid || b17) ? 72 : 36);
 wire validr=stem ? ix>=-2 && ix<286 : b17 ? ix>=-2 && ix<70 : a10 ? ix>=-2 && ix<142 : wide ? validl : ix>=-1 && ix<(mid ? 71 : 35);
 assign pw_load=load && pos<1728;
 assign pw_bank=pos[2:0];
 assign pw_addr=pw_load?pos>>3:(po*3+g)*2;
 assign pw_ce=ce && issue_p;
 assign dw_ce=ce && issue_d;
 reg [63:0] previous;
 always @(posedge clk)if(ce && emit && pw && !qa[6][0])previous<=z;
 wire store_pair=emit && pw && qa[6][0];
 assign rowfirst=three ? previous : first;
 assign rowsecond=three ? z : second;
 always @(posedge clk)if(ce)begin
  latecol<=col_l;late_right<=col_r;
  latefire<=issue_d;latevalid<=validl;latevalidr<=validr;
 end
 // Since the sequence of banks is cyclic, physically rotate the valid
 // mask only between rows. Saturated top and bottom comparisons.
 wire [7:0] center35 = stride ? epoch : {2'd0,y};
 wire [7:0] edge35 = stride ? (b17 ? 45 : stem ? 165 : 85) : (wide ? 12 : mid ? 42 : 22);
 reg [4:0] rows35;
 wire [4:0] enabled35;
 genvar t;
 generate for(t=0;t<5;t=t+1)begin:v35
  assign enabled35[t]=(!three || t>=2) &&
     (stride ? center35>=5-t : t>=2 || center35>=2-t) && center35<edge35-t;
 end endgenerate
 always @* begin
  case(bank)
   0:rows35=enabled35;
   1:rows35={enabled35[3:0],enabled35[4]};
   2:rows35={enabled35[2:0],enabled35[4:3]};
   3:rows35={enabled35[1:0],enabled35[4:2]};
   default:rows35={enabled35[0],enabled35[4:1]};
  endcase
 end
 genvar i;
 generate
 for(i=0;i<5;i=i+1)begin:dload
  wire [2:0] tap=bank<=i?i-bank:i+5-bank;
  wire fire=i==4 ? latefire : issue_d;
  wire inside_row=rows35[i];
  // synthesis translate_off
  wire original_row=b17 ? epoch+tap>=5 && epoch+tap<45 : three ? (tap>=2 && epoch+tap>=5 && epoch+tap<height+5) : y+tap>=2 && y+tap<(wide ? 12 : mid ? 42 : 22);
  always @(posedge clk)if(!rst && fire && original_row!==inside_row)$fatal(1,"row mask %d",i);
  // synthesis translate_on
  wire [10:0] col=i==4 ? latecol : col_l;
  wire [10:0] wr=three ? {qa[6][10:1],1'b0} : {committed,1'b0};
  wire we=ce && (three ? store_pair : commit) && bank==i;
  // synthesis translate_off
  always @(posedge clk)if(!rst && we && fire && inside_row)$fatal(1,"row conflict %d",i);
  // synthesis translate_on
  reg pad,padr;
  assign pad27[i+5]=padr;
  assign pad27[i]=pad;
  assign tap27[3*i+:3]=three ? (tap>=2 ? tap-1 : 0) : tap;
  wire [10:0] left=we?wr:col;
  wire [10:0] right=we?{wr[10:1],1'b1}:(i==4 ? late_right : col_r);
  wire en=we || (ce && fire && inside_row);
  assign wrow[i]=we;
  assign erow[i]=en;
  assign left_addr[11*i+:11]=left;
  assign right_addr[11*i+:11]=right;
  always @(posedge clk)if(ce && fire)begin
   pad<=!inside_row || !(i==4 ? latevalid : validl);
   padr<=!inside_row || !(i==4 ? latevalidr : validr);
  end
  assign dw_load[i]=load && pos>=1728 && dwbank35[i];
  // synthesis translate_off
  always @(posedge clk)if(!rst && load && ((dw_load[i] !== (wi>=180*i && wi<180*(i+1))) ||
    (dw_load[i] && dwpos35!=wi-180*i)))$fatal(1,"DW weight sequence");
  // synthesis translate_on
  assign dw_addr[8*i+:8]=dw_load[i]?dwpos35:phase*36+db+(mid || three ? 36:0);
 end endgenerate
 // One read stage, four DSP stages, partial reduction and accumulator.
 reg [6:0] pv,dv,ps,ds;
 reg [10:0] retired_p,retired_d;
 reg [5:0] chp,chd;
 reg [1:0] odd;
 always @(posedge clk)begin
  if(rst)begin pv<=0;dv<=0;odd<=0;ps<=0;ds<=0;end
  else if(ce)begin
   pv<={pv[5:0],issue_p && (a10 || ((mid || b17 || stem) ? g==1 : g==2))};dv<={dv[5:0],issue_d && ((mid || three) ? phase==2 : phase==4)};
   ps<={ps[5:0],g==0};ds<={ds[5:0],phase==0};
   odd<={odd[0],dv[6]};
   if(state==TURN || state==IDLE)begin
    retired_p<=0;retired_d<=0;chp<=0;chd<=0;
   end else begin
    if(pv[5])chp<=chp==last ? 0 : chp+1;
    if(odd[0])chd<=chd==last ? 0 : chd+1;
    if(pv[6])retired_p<=retired_p+1;
    if(odd[1])retired_d<=retired_d+(chd==0 ? groups+1 : 1);
   end
  end
 end
 assign clearp=ps[5];assign cleard=ds[5];assign lastd=dv[5];
 // synthesis translate_off
 always @(posedge clk) if(!rst && pv[6] && (dv[6] || odd[1]))$fatal(1,"quant conflict");
 // synthesis translate_on
 wire rqv=pv[6] || dv[6] || odd[1];
 // Prefetch qparam one enabled clock before the RQ input.
 assign qindex=paramload?qi0[10:4]:pv[5]?chp:36+chd;
 reg [6:0] qvalid,isp;


 generate for(i=0;i<8;i=i+1)begin:reduce
  wire signed [23:0] acc=racc[24*i+:24];
  wire signed [20:0] ac0=evenacc[21*i+:21],hold1=oddacc[21*i+:21];
  wire signed [23:0] value=pv[6]?acc:(odd[1]?hold1:ac0);
  wire [7:0] code;
  assign sumq[24*i+:24]=value;
  assign code=codeq[8*i+:8];
  reg [7:0] quantized;
  always @(posedge clk)if(ce)quantized<=code;
  assign tabidx[9*i+:9]={!isp[5],quantized};
  assign z[8*i+:8]=tabdata[8*i+:8];
 end endgenerate
 assign zeroq=pv[6]?pz:oz;
 assign st_read=ce && fetch;
 // synthesis translate_off
 always @(posedge clk)if(!rst && st_read && st_we)$fatal(1,"staging conflict");
 // synthesis translate_on
 assign st_we=!three && ce && emit && pw;
 assign st_addr=st_we ? qa[6]>>1 : requested;
 assign st_odd=qa[6][0];
 assign st_data=z;
 integer l;
 always @(posedge clk)begin
  if(rst)begin qvalid<=0;isp<=0;end
  else if(ce)begin
   qvalid<={qvalid[5:0],rqv};isp<={isp[5:0],pv[6]};
   qa[0]<=pv[6]?retired_p:retired_d+(odd[1]?groups:0);
   for(l=1;l<7;l=l+1)qa[l]<=qa[l-1];
  end
 end
 assign emit=qvalid[6];
 assign pw=isp[6];
 // Row bases are constant for the entire RUN/DRAIN window.
 (* use_dsp="no" *) reg [14:0] pbase,dbase;
 always @(posedge clk)if(ce && !emit)begin
  pbase<=py*(mid?72:36)*groups;dbase<=dy*(mid?72:36)*groups;
 end
 assign addr=stride ? qa[6] : (pw?pbase:dbase)+qa[6];
 assign dout=z;
endmodule
