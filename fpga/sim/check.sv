`timescale 1ns/1ps
module tb;
 reg clk=0,rst=1,start=0,parallel=0;
 reg [31:0] zeros={8'd121,8'd15,8'd125,8'd123};
 reg [63:0] x[0:69119],w[0:3843],p[0:92159],d[0:23039];
 wire [63:0] din;
 wire valid,accept;
 wire ready,emit,pw,done,issue_p,issue_d;
 wire [14:0] addr;
 wire [63:0] dout;
 always #4 clk=!clk;
 // AXI harness. 64-bit word addresses at the HLS front end, byte addresses
 // after the released adapter. The actual fastconv top owns both tiles.
 localparam BASE=143296;
 integer sums[0:287],lane;
 integer ra[0:25],rl[0:25],trial=0,cy=0,rd=0,wr=0,resp=0;
 integer ri=0,wi=0,i,j,off,ct,serial,fh,pc=0,dc=0,overlap=0,core_end=0;
 integer rcnt=0,wcnt=0,rbase=0,wbase=0,tile=0,rdelay=0,bdelay=0;
 reg [63:0] mem[0:149999];

 reg seen[0:23039],seenpw[0:92159],seendw[0:23039];
 wire stress=trial>=2;
 wire arv,awv,wv,wl,rr,br,iar,iaw,iw,ib;
 wire [31:0] ar,aw;
 wire [7:0] al,bl,st;
 wire [63:0] wd;
 wire arr=rcnt==0 && (!stress || cy%11!=0);
 wire awr=wcnt==0 && bdelay==0 && (!stress || cy%7!=0);
 wire wrdy=wcnt>0 && (!stress || cy%5!=0);
 wire rv=rcnt>0 && rdelay==0;
 wire bv=bdelay==1;
 wire done27;
 wire [31:0] z32=0;
 reg [7:0] ca;
 reg [31:0] value;
 reg av=0,vv=0,arv_c=0;
 wire ardy_c,rv_c; wire [31:0] sum_c;
 integer end_cycle;
 wire aa,ww,bb;
 assign ready=dut.r26_ready;
 assign emit=dut.r26_emit;
 assign pw=dut.r26_pw;
 assign dout=dut.r26_dout;
 assign addr=dut.r26_addr;
 assign issue_p=dut.r26_issue_p;
 assign issue_d=dut.r26_issue_d;
 assign done27=dut.ap_done;
 task automatic csr(input [7:0] a,input [31:0] data);
  begin
   ca=a;value=data;av=1;
   do @(posedge clk);while(!aa);
   @(negedge clk);av=0;vv=1;
   do @(posedge clk);while(!ww);
   @(negedge clk);vv=0;
   do @(posedge clk);while(!bb);
   @(negedge clk);
  end
 endtask

 fastconv dut(.ap_clk(clk),.ap_rst_n(!rst),
 .s_axi_control_AWVALID(av),.s_axi_control_AWADDR(ca),.s_axi_control_AWREADY(aa),
 .s_axi_control_WVALID(vv),.s_axi_control_WREADY(ww),.s_axi_control_WDATA(value),
 .s_axi_control_WSTRB(4'hf),.s_axi_control_BVALID(bb),.s_axi_control_BREADY(1'b1),
 .s_axi_control_ARVALID(arv_c),.s_axi_control_ARADDR(8'hc4),.s_axi_control_ARREADY(ardy_c),.s_axi_control_RVALID(rv_c),.s_axi_control_RDATA(sum_c),.s_axi_control_RREADY(1'b1),.gate_projection_V_V_TVALID(1'b0),
 .m_axi_gmemout_ARREADY(1'b0),.m_axi_gmemout_RVALID(1'b0),.m_axi_gmem_AWREADY(1'b0),
 .m_axi_gmem_WREADY(1'b0),.m_axi_gmem_BVALID(1'b0),
 .m_axi_gmem_prefetch_ARREADY(1'b0),.m_axi_gmem_prefetch_RVALID(1'b0),.m_axi_gmem_prefetch_AWREADY(1'b0),
 .m_axi_gmem_prefetch_WREADY(1'b0),.m_axi_gmem_prefetch_BVALID(1'b0),
 .m_axi_gmem_ARADDR(ar),.m_axi_gmem_ARLEN(al),.m_axi_gmem_ARVALID(arv),.m_axi_gmem_ARREADY(arr),.m_axi_gmem_RID(1'b0),.m_axi_gmem_RRESP(2'b0),.m_axi_gmem_RUSER(1'b0),
 .m_axi_gmem_RDATA(mem[rbase]),.m_axi_gmem_RVALID(rv),.m_axi_gmem_RREADY(rr),.m_axi_gmem_RLAST(rcnt==1),
 .m_axi_gmemout_AWADDR(aw),.m_axi_gmemout_AWLEN(bl),.m_axi_gmemout_AWVALID(awv),.m_axi_gmemout_AWREADY(awr),.m_axi_gmemout_WVALID(wv),.m_axi_gmemout_WREADY(wrdy),
 .m_axi_gmemout_WDATA(wd),.m_axi_gmemout_WLAST(wl),.m_axi_gmemout_WSTRB(st),.m_axi_gmemout_BVALID(bv),.m_axi_gmemout_BREADY(br),.m_axi_gmemout_BID(1'b0),.m_axi_gmemout_BUSER(1'b0),.m_axi_gmemout_BRESP(2'b0));

 assign done=dut.core_done;
 assign accept=dut.r26_accept;
 assign ib=dut.gmemout_BVALID;
 always @(posedge clk)if(!rst && ((dut.push0 && !dut.grp_conv_with_writer_fu_396.even_V_V_full_n) || (dut.push1 && !dut.grp_conv_with_writer_fu_396.odd_V_V_full_n)))$fatal(1,"FIFO full");
 always @(posedge clk)if(!rst && (dut.m_axi_gmem_AWVALID || dut.m_axi_gmemout_ARVALID || dut.m_axi_gmem_prefetch_ARVALID))$fatal(1,"other adapter active");
 always @(posedge clk)begin
  if(rst || start)begin
   rd<=0;wr<=0;resp<=0;ri<=0;wi<=0;
   rcnt<=0;wcnt<=0;rbase<=0;wbase<=0;rdelay<=0;bdelay<=0;pc<=0;dc<=0;overlap<=0;core_end<=0;cy<=0;
  end else begin
   cy<=cy+1;
   if(done)core_end<=cy;
   if(ib)resp<=resp+1;
   if(arv && arr)begin
    if(ar[2:0]!=0 || al>15 || ar[11:0]+8*(al+1)>4096)$fatal(1,"AR");
    $fdisplay(fh,"%0d,%0d,R,%0d,%0d",trial,cy,ar,al+1);
    ri<=ri+1;rcnt<=al+1;rbase<=ar>>3;rdelay<=stress?9:1;
   end else if(rdelay>0)rdelay<=rdelay-1;
   else if(rv && rr)begin
    if(^mem[rbase]===1'bx)$fatal(1,"read unmapped %d",rbase);
    rd<=rd+1;rbase<=rbase+1;rcnt<=rcnt-1;
   end
   if(awv && awr)begin
    if(aw[2:0]!=0 || bl>15 || aw[11:0]+8*(bl+1)>4096)$fatal(1,"AW");
    $fdisplay(fh,"%0d,%0d,W,%0d,%0d",trial,cy,aw,bl+1);
    wi<=wi+1;wcnt<=bl+1;wbase<=aw>>3;
   end
   if(bdelay>1 || (bv && br))bdelay<=bdelay-1;
   if(wv && wrdy)begin
    off=wbase-BASE;
    if(off<0 || off>=23040 || seen[off] || wd!==d[off] || st!==8'hff || wl!==(wcnt==1))$fatal(1,"write word %d got %h want %h",off,wd,d[off]);
    seen[off]<=1;wr<=wr+1;wbase<=wbase+1;wcnt<=wcnt-1;
    if(wl)bdelay<=stress?4:1;
   end
   if(issue_p && issue_d && (!emit || accept))overlap<=overlap+1;
   if(emit && accept)begin
    if(^addr===1'bx || addr>=23040)$fatal(1,"invalid address");
    if(pw)begin
     if(dout!==p[pc] || addr!==pc%576)$fatal(1,"PW %d addr %d got %h want %h",pc,addr,dout,p[pc]);
     pc<=pc+1;seenpw[addr]<=1;
    end else begin
     if(dout!==d[addr+dc/288*288])$fatal(1,"DW %d addr %d got %h want %h",dc,addr,dout,d[addr+dc/288*288]);
     dc<=dc+1;seendw[addr]<=1;
    end
   end
   if(cy%40000==39999)$display("trial %d t %d read %d written %d resp %d",trial,cy,rd,wr,resp);
  end
 end
 initial begin
  $readmemh("../vectors/x.hex",x);$readmemh("../vectors/w.hex",w);
  $readmemh("../vectors/pw.hex",p);$readmemh("../vectors/dw.hex",d);
  ra[0]=30664;rl[0]=1728;
ra[1]=33000;rl[1]=900;
ra[2]=32392;rl[2]=576;
ra[3]=33904;rl[3]=576;
ra[4]=32968;rl[4]=32;
ra[5]=34480;rl[5]=32;
ra[6]=69856;rl[6]=180;
ra[7]=70036;rl[7]=180;
ra[8]=70216;rl[8]=180;
ra[9]=70396;rl[9]=180;
ra[10]=70576;rl[10]=180;
ra[11]=70756;rl[11]=180;
ra[12]=70936;rl[12]=180;
ra[13]=71116;rl[13]=180;
ra[14]=71296;rl[14]=180;
ra[15]=71476;rl[15]=180;
ra[16]=71656;rl[16]=180;
ra[17]=71836;rl[17]=180;
ra[18]=72016;rl[18]=180;
ra[19]=72196;rl[19]=180;
ra[20]=72376;rl[20]=180;
ra[21]=72556;rl[21]=180;
ra[22]=72736;rl[22]=180;
ra[23]=72916;rl[23]=180;
ra[24]=73096;rl[24]=180;
ra[25]=73276;rl[25]=180;
  ct=0;
  for(i=0;i<6;i=i+1)for(j=0;j<rl[i];j=j+1)begin mem[ra[i]+j]=w[ct];ct=ct+1;end
  for(i=0;i<69120;i=i+1)mem[ra[6]+i]=x[i];
  fh=$fopen("bursts.csv","w");$fdisplay(fh,"trial,cycle,port,address,beats");
  for(lane=0;lane<16;lane=lane+1)begin
   sums[lane]=0;
   for(i=0;i<11520;i=i+1)sums[lane]=sums[lane]+d[i*2+lane/8][8*(lane%8)+:8];
  end
  serial=0;for(trial=1;trial<4;trial=trial+2)begin
   rst=(trial==1);parallel=trial[0];
   for(i=0;i<23040;i=i+1)begin seen[i]=0;seenpw[i]=0;seendw[i]=0;end
   repeat(10)@(negedge clk);rst=0;repeat(3)@(negedge clk);
   csr('h10,558848);csr('h18,245312);csr('h20,259136);csr('h28,1146368);
   csr('h30,320);csr('h38,576);csr('h40,1);csr('h48,160);csr('h50,288);csr('h58,2);
   csr('h60,3);csr('h68,2);csr('h70,1);csr('h78,'h600a01);
   csr('h80,0);csr('h88,114);csr('h90,111);csr('h98,10);csr('ha0,2304);
   csr('ha8,1146368);csr('hb0,0);csr('hb8,558848);csr('hc0,(23040<<6)|2);
   start=1;@(negedge clk);start=0;csr(0,1);
   while(!done27 && cy<380000)@(negedge clk);
   if(!done27 || !core_end || pc!=92160 || dc!=23040 || rd!=72964 || wr!=23040 || resp!=80 || overlap==0)$fatal(1,"bad counts %d %d %d %d %d %d",pc,dc,rd,wr,resp,overlap);
   if(dut.pool_status!==32'h80000000)$fatal(1,"pool incomplete");
   if(!parallel)serial=cy;
   $display("AXI_PASS trial=%0d cycles=%0d core=%0d read=%0d write=%0d AR=%0d AW=%0d overlap=%0d",trial,cy,core_end,rd,wr,ri,wi,overlap);
   for(lane=0;lane<16;lane=lane+1)begin
    arv_c=1;do @(posedge clk);while(!ardy_c);
    @(negedge clk);arv_c=0;
    do @(posedge clk);while(!rv_c);
    if(sum_c!==sums[lane])$fatal(1,"pool lane %d got %d want %d",lane,sum_c,sums[lane]);
    @(negedge clk);
   end
   $display("POOL_PASS trial=%d groups=2 lanes=16",trial);
  end
  $fclose(fh);$display("AXI_ALL_PASS");$finish;
 end
endmodule
