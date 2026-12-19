`timescale 1ns/1ps

// Dedicated V2 profile. Bus tasks and program grammar adapted from tb_prog_e2e.
// Kept outside the flat Stage 2 discovery glob; no preload into DUT memories.
module tb_v2_replay;
    localparam string PASS_TAG = "tb_v2_replay";
    localparam int POLL_LIMIT = 500000;
    `define V2_TOP dut.u_accel_top
    `define V2_ACT dut.u_accel_top.u_act

    logic aclk = 1'b0, aresetn = 1'b0;
    always #5 aclk = ~aclk;

    logic [11:0] s_axi_awaddr, s_axi_araddr;
    logic [2:0] s_axi_awprot, s_axi_arprot;
    logic s_axi_awvalid, s_axi_awready, s_axi_wvalid, s_axi_wready;
    logic [31:0] s_axi_wdata, s_axi_rdata;
    logic [3:0] s_axi_wstrb;
    logic [1:0] s_axi_bresp, s_axi_rresp;
    logic s_axi_bvalid, s_axi_bready, s_axi_arvalid, s_axi_arready;
    logic s_axi_rvalid, s_axi_rready;
    logic [63:0] s_axis_tdata, m_axis_tdata;
    logic [7:0] s_axis_tkeep, m_axis_tkeep;
    logic s_axis_tlast, s_axis_tvalid, s_axis_tready;
    logic m_axis_tlast, m_axis_tvalid, m_axis_tready;
    logic irq;

    logic [63:0] in_mem [0:863], exp_mem [0:1], got_mem [0:1];
    logic [31:0] meta_mem [0:6];
    logic [15:0] lfsr_s;
    bit s_pending, m_pending, s_active, m_active;
    int total_passes, total_beats, total_swaps, total_completions, layer_words;

    accel_axis dut (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awprot(s_axi_awprot),
        .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb),
        .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid),
        .s_axi_bready(s_axi_bready), .s_axi_araddr(s_axi_araddr),
        .s_axi_arprot(s_axi_arprot), .s_axi_arvalid(s_axi_arvalid),
        .s_axi_arready(s_axi_arready), .s_axi_rdata(s_axi_rdata),
        .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid),
        .s_axi_rready(s_axi_rready),
        .s_axis_tdata(s_axis_tdata), .s_axis_tkeep(s_axis_tkeep),
        .s_axis_tlast(s_axis_tlast), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .m_axis_tdata(m_axis_tdata), .m_axis_tkeep(m_axis_tkeep),
        .m_axis_tlast(m_axis_tlast), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .irq(irq)
    );

    function automatic logic [15:0] lfsr_next(input logic [15:0] v);
        return {v[14:0], v[15] ^ v[13] ^ v[12] ^ v[10]};
    endfunction

    always @(posedge aclk) begin
        if (!aresetn) begin
            lfsr_s <= 16'hBEEF;
        end else begin
            lfsr_s <= lfsr_next(lfsr_s);
        end
    end


    task automatic fail(input string why);
        $fatal(1,"FAIL tb_v2_replay: %s",why);
    endtask
    // Separate command, bus handshake and datapath counters.
    int aw, wd, br, ar, rr, loads, writes, starts, launches, dones, swaps;
    int tile, words, inputs, outputs, stalls, weight_selects;
    logic [7:0] bank_ref [0:65535];
    logic [63:0] layer_ref [0:5236];
    bit running, waiting_go, held_in, held_out;
    logic [72:0] prev_in, prev_out;

    // Inspect the physical RAM once, before the first start is decoded.
    // Unused addresses 6203..8191 are not written by the replay protocol.
    for (genvar bank_id = 0; bank_id < 8; bank_id++) begin : check_bank
        initial begin
            @(posedge `V2_TOP.start);
            for (int i = 0; i < 6203; i++)
                if (`V2_TOP.u_conv1.u_weights.g_bank[bank_id].bank_mem[i] !==
                    bank_ref[bank_id*8192+i])
                    fail($sformatf("RAM mismatch bank=%0d address=%0d",bank_id,i));
        end
    end

    function automatic int tiles(input int l);
        case (l)
            0: return 1;
            1,2,7: return 2;
            3: return 3;
            4: return 4;
            5: return 5;
            6: return 8;
            default: return -1;
        endcase
    endfunction
    function automatic int side(input int l);
        case (l)
            0: return 48;
            1,2: return 24;
            3: return 12;
            4: return 6;
            5: return 3;
            default: return 1;
        endcase
    endfunction
    function automatic int base_addr(input int l);
        case (l)
            0: return 0;
            1: return 27;
            2: return 171;
            3: return 459;
            4: return 891;
            5: return 1755;
            6: return 3195;
            default: return 6075;
        endcase
    endfunction

    always @(posedge aclk) if (aresetn) begin : scoreboard
        int plane;
        plane = side(swaps)*side(swaps);
        if ($isunknown({s_axi_awready,s_axi_wready,s_axi_bvalid,s_axi_arready,s_axi_rvalid,
                        s_axis_tready,m_axis_tvalid,`V2_TOP.mux_w_wr_en,`V2_TOP.start,`V2_TOP.go,
                        `V2_TOP.pass_done,`V2_TOP.layer_swap,`V2_ACT.swap_ok,`V2_ACT.wr_fire}))
            fail("unknown handshake or control");
        if (s_axi_awvalid && s_axi_awready) aw++;
        if (s_axi_wvalid && s_axi_wready) begin
            wd++;
            if (s_axi_wstrb !== 4'hf || aw != wd || $isunknown({s_axi_awaddr,s_axi_wdata}))
                fail("unexpected AXI write or strobe");
            if (s_axi_awaddr == 12'h028) begin
                if (starts || weight_selects >= 8 || loads != weight_selects*6203 ||
                    s_axi_wdata !== (weight_selects << 16)) fail("weight bank select");
                weight_selects++;
            end
            if (s_axi_awaddr == 12'h02c) begin
                if (starts || loads >= 49624 || weight_selects != loads/6203+1 ||
                    s_axi_wdata !== {24'd0,bank_ref[(loads/6203)*8192+loads%6203]})
                    fail("AXI weight payload");
                loads++;
            end
        end
        if (s_axi_bvalid && s_axi_bready) begin
            br++;
            if (br > wd || s_axi_bresp !== 2'b00) fail("AXI write response");
        end
        if (s_axi_arvalid && s_axi_arready) ar++;
        if (s_axi_rvalid && s_axi_rready) begin
            rr++;
            if (rr > ar || s_axi_rresp !== 2'b00 || $isunknown(s_axi_rdata)) fail("AXI read response");
        end
        if (`V2_TOP.mux_w_wr_en) begin
            if (starts || writes >= loads || `V2_TOP.mux_w_wr_bank !== writes/6203 ||
                `V2_TOP.mux_w_wr_addr !== writes%6203 ||
                `V2_TOP.mux_w_wr_data !== bank_ref[(writes/6203)*8192+writes%6203])
                fail($sformatf("weight port mismatch at byte %0d",writes));
            writes++;
        end
        if (`V2_ACT.buf_sel !== swaps[0] || `V2_TOP.layer_swap !== `V2_ACT.swap_ok ||
            `V2_TOP.abort_q !== 0) fail("bank transition, rejected swap or abort");
        if (`V2_TOP.start) begin
            if (running || waiting_go || starts >= 27 || tile >= tiles(swaps) ||
                writes != 49624 || loads != writes || `V2_TOP.mux_w_wr_en)
                fail("premature or extra START");
            starts++;
            waiting_go = 1;
        end
        if (`V2_TOP.go) begin
            if (!waiting_go || running || `V2_TOP.cfg_tile_idx !== tile ||
                `V2_TOP.cfg_tile_count !== tiles(swaps) || `V2_TOP.cfg_w_base_reg !== base_addr(swaps) ||
                `V2_TOP.cfg_src_sel !== (swaps != 0) || `V2_TOP.cfg_dst_sel !== (swaps == 7) ||
                `V2_TOP.cfg_pool_en !== (swaps == 1 || swaps == 3 || swaps == 4 || swaps == 5))
                fail("tile launch order or geometry");
            launches++;
            waiting_go = 0;
            running = 1;
        end
        if (`V2_ACT.wr_fire) begin
            if (!running || swaps >= 7 || words >= 5237 || layer_words/plane != tile ||
                `V2_ACT.wr_ptr !== layer_words || `V2_ACT.wr_tile_q !== tile ||
                `V2_ACT.wr_tiles_q !== tiles(swaps) || `V2_ACT.wr_h_q !== side(swaps) ||
                `V2_ACT.wr_w_q !== side(swaps)) fail("activation ordering or geometry");
            if ($isunknown(layer_ref[words]) || `V2_ACT.wr_data !== layer_ref[words])
                fail($sformatf("layer=%0d tile=%0d addr=%0d actual=%h expected=%h",
                               swaps,tile,layer_words,`V2_ACT.wr_data,layer_ref[words]));
            words++;
            layer_words++;
        end
        if (held_in && (!s_axis_tvalid || {s_axis_tlast,s_axis_tkeep,s_axis_tdata} !== prev_in))
            fail("input changed during stall");
        if (held_out && (!m_axis_tvalid || {m_axis_tlast,m_axis_tkeep,m_axis_tdata} !== prev_out))
            fail("output changed during stall");
        held_in = s_axis_tvalid && !s_axis_tready;
        held_out = m_axis_tvalid && !m_axis_tready;
        prev_in = {s_axis_tlast,s_axis_tkeep,s_axis_tdata};
        prev_out = {m_axis_tlast,m_axis_tkeep,m_axis_tdata};
        if (s_axis_tvalid && s_axis_tready) begin
            if (!running || swaps != 0 || inputs >= 864 || s_axis_tkeep !== 8'hff ||
                s_axis_tlast !== (inputs == 863) || s_axis_tdata !== in_mem[inputs])
                fail("input framing or payload");
            inputs++;
        end
        if (m_axis_tvalid) begin
            if (!m_active || !running || swaps != 7 || outputs != tile || outputs >= 2 ||
                m_axis_tkeep !== 8'hff || m_axis_tlast !== 1'b1 ||
                dut.lane_valid !== (tile == 0 ? 8'hff : 8'h03) ||
                (tile == 1 && m_axis_tdata[63:16] !== 48'b0)) fail("FC2 lanes or framing");
            if (held_out) stalls++;
            else begin
                if (stalls != (outputs+1)*3) fail("missing backpressure");
                outputs++;
            end
        end
        if (`V2_TOP.pass_done) begin
            if (!running || inputs != 864 ||
                (swaps < 7 ? layer_words != (tile+1)*plane : outputs != tile+1))
                fail("premature DONE or incomplete tile");
            running = 0;
            tile++;
            dones++;
        end
        if (`V2_ACT.swap_ok) begin
            if (swaps >= 7 || running || waiting_go || tile != tiles(swaps) ||
                layer_words != plane*tile) fail("incomplete tensor at swap");
            $display("V2_LAYER index=%0d words=%0d mismatches=0", swaps,layer_words);
            swaps++;
            layer_words = 0;
            tile = 0;
        end
    end
    task automatic init_ports;
        begin
            s_axi_awaddr = '0; s_axi_awprot = '0; s_axi_awvalid = 1'b0;
            s_axi_wdata = '0; s_axi_wstrb = 4'h0; s_axi_wvalid = 1'b0;
            s_axi_bready = 1'b0; s_axi_araddr = '0; s_axi_arprot = '0;
            s_axi_arvalid = 1'b0; s_axi_rready = 1'b0;
            s_axis_tdata = '0; s_axis_tkeep = 8'hFF;
            s_axis_tlast = 1'b0; s_axis_tvalid = 1'b0;
            m_axis_tready = 1'b0;
            s_pending = 1'b0; m_pending = 1'b0;
            s_active = 1'b0; m_active = 1'b0;
        end
    endtask

    task automatic reset_dut;
        begin
            aresetn = 1'b0;
            init_ports();
            repeat (6) @(negedge aclk);
            aresetn = 1'b1;
            repeat (2) @(negedge aclk);
        end
    endtask

    task automatic axi_write(input logic [11:0] addr, input logic [31:0] data);
        int timeout;
        begin
            @(negedge aclk);
            s_axi_awaddr = addr; s_axi_awvalid = 1'b1;
            s_axi_wdata = data; s_axi_wstrb = 4'hF; s_axi_wvalid = 1'b1;
            s_axi_bready = 1'b0; timeout = 0;
            while (!(s_axi_awready && s_axi_wready) && timeout < 1000) begin
                @(posedge aclk); timeout++;
            end
            if (timeout == 1000) fail($sformatf("AXI write address timeout at %03h", addr));
            @(negedge aclk);
            s_axi_awvalid = 1'b0; s_axi_wvalid = 1'b0; s_axi_bready = 1'b1;
            timeout = 0;
            while (!s_axi_bvalid && timeout < 1000) begin
                @(posedge aclk); timeout++;
            end
            if (timeout == 1000) fail($sformatf("AXI write response timeout at %03h", addr));
            else if (s_axi_bresp !== 2'b00)
                fail($sformatf("AXI BRESP=%0b at %03h", s_axi_bresp, addr));
            @(negedge aclk); s_axi_bready = 1'b0;
        end
    endtask

    task automatic axi_read(input logic [11:0] addr, output logic [31:0] data);
        int timeout;
        begin
            @(negedge aclk);
            s_axi_araddr = addr; s_axi_arvalid = 1'b1; s_axi_rready = 1'b0;
            timeout = 0;
            while (!s_axi_arready && timeout < 1000) begin
                @(posedge aclk); timeout++;
            end
            if (timeout == 1000) fail($sformatf("AXI read address timeout at %03h", addr));
            @(negedge aclk); s_axi_arvalid = 1'b0; s_axi_rready = 1'b1;
            timeout = 0;
            while (!s_axi_rvalid && timeout < 1000) begin
                @(posedge aclk); timeout++;
            end
            data = s_axi_rdata;
            if (timeout == 1000) fail($sformatf("AXI read response timeout at %03h", addr));
            else if (s_axi_rresp !== 2'b00)
                fail($sformatf("AXI RRESP=%0b at %03h", s_axi_rresp, addr));
            @(negedge aclk); s_axi_rready = 1'b0;
        end
    endtask

    task automatic send_transfer(input int offset, input int nbeats);
        int beat;
        bit accepted;
        begin
            s_active = 1'b1; beat = 0; accepted = 1'b0;
            while (beat < nbeats) begin
                @(negedge aclk);
                if (accepted) begin s_axis_tvalid = 1'b0; accepted = 1'b0; end
                if (!s_axis_tvalid && lfsr_s[2:0] != 3'b000) begin
                    if ($isunknown(in_mem[offset + beat]))
                        fail($sformatf("S offset %0d beat %0d unknown input", offset, beat));
                    s_axis_tvalid = 1'b1;
                    s_axis_tdata = in_mem[offset + beat];
                    s_axis_tkeep = 8'hFF;
                    s_axis_tlast = (beat == nbeats - 1);
                end
                @(posedge aclk);
                if (s_axis_tvalid && s_axis_tready) begin beat++; accepted = 1'b1; end
            end
            @(negedge aclk);
            s_axis_tvalid = 1'b0; s_axis_tlast = 1'b0;
            s_active = 1'b0; s_pending = 1'b0;
        end
    endtask

    task automatic receive_transfer(input int offset, input int nbeats);
        int beat;
        begin
            m_active = 1'b1; beat = 0;
            while (beat < nbeats) begin
                @(negedge aclk);
                m_axis_tready = (stalls == (offset+1)*3);
                @(posedge aclk);
                if (m_axis_tvalid && m_axis_tready) begin
                    if (m_axis_tkeep !== 8'hFF)
                        fail($sformatf("M offset %0d beat %0d TKEEP=%02h", offset, beat, m_axis_tkeep));
                    if (m_axis_tlast !== (beat == nbeats - 1))
                        fail($sformatf("M offset %0d beat %0d TLAST=%0b expected=%0b",
                                       offset, beat, m_axis_tlast, beat == nbeats - 1));
                    if ($isunknown(m_axis_tdata) || $isunknown(exp_mem[offset + beat]))
                        fail($sformatf("M offset %0d beat %0d unknown output or expectation", offset, beat));
                    got_mem[offset + beat] = m_axis_tdata;
                    $display("OBSERVED %s M offset=%0d beat=%0d data=%016h expected=%016h",
                             PASS_TAG, offset, beat, m_axis_tdata, exp_mem[offset + beat]);
                    if (m_axis_tdata !== exp_mem[offset + beat])
                        fail($sformatf("M offset %0d beat %0d data=%016h expected=%016h",
                                       offset, beat, m_axis_tdata, exp_mem[offset + beat]));
                    beat++; total_beats++;
                end
            end
            @(negedge aclk); m_axis_tready = 1'b0;
            m_active = 1'b0; m_pending = 1'b0;
        end
    endtask

    task automatic join_transfers;
        int timeout;
        begin
            timeout = 0;
            while ((s_pending || m_pending || s_active || m_active) && timeout < 2000000) begin
                @(negedge aclk); timeout++;
            end
            if (timeout == 2000000) fail("J transfer timeout");
            repeat (2) @(negedge aclk);
            if (s_axis_tvalid) fail("J left s_axis transfer active");
            if (m_axis_tvalid) fail("J found leftover m_axis transfer");
        end
    endtask

    function automatic int signed lane8(input logic [63:0] word, input int lane);
        logic signed [7:0] byte_value;
        begin byte_value = word[8*lane +: 8]; return int'(byte_value); end
    endfunction


    task automatic run_program(input string name);
        string base, line, op;
        integer fd, rc, fields, polls, program_commands;
        logic [31:0] a, b, c, read_value;
        begin
            base = {"../vectors/",name};
            program_commands = 0;
            $readmemh({base,"_in.mem"},in_mem);
            $readmemh({base,"_exp.mem"},exp_mem);
            $readmemh({base,"_meta.mem"},meta_mem);
            $readmemh({base,"_layers.mem"},layer_ref);
            if (meta_mem[0] !== 32'h4e504d31 || meta_mem[1] !== 1 || meta_mem[2] !== 10 ||
                meta_mem[3] !== 0 || meta_mem[4] !== 2 || meta_mem[5] !== 10 ||
                $isunknown(meta_mem[6]) || meta_mem[6] >= 10) fail("bad V2 metadata");
            fd = $fopen({base, ".prog"}, "r");
            if (fd == 0) begin
                fail({"cannot open ", base, ".prog"});
            end else begin
                while (!$feof(fd)) begin
                    line = ""; op = ""; a = '0; b = '0; c = '0;
                    rc = $fgets(line, fd);
                    fields = $sscanf(line, "%s %h %h %h", op, a, b, c);
                    if (fields > 0 && op.substr(0,0) != "#") begin
                        program_commands++;
                        case (op)
                            "W": begin
                                if (fields != 3) fail({name, " malformed W: ", line});
                                else begin
                                    axi_write(a[11:0], b);
                                    if (a[11:0] == 12'h004 && b[0]) total_passes++;
                                    if (a[11:0] == 12'h004 && b[3]) total_swaps++;
                                end
                            end
                            "R": begin
                                if (fields != 4) fail({name, " malformed R: ", line});
                                else begin
                                    axi_read(a[11:0], read_value);
                                    if ((read_value & b) !== c)
                                        fail($sformatf("%s R %03h read=%08h mask=%08h expected=%08h",
                                                       name, a[11:0], read_value, b, c));
                                end
                            end
                            "P": begin
                                if (fields != 4) fail({name, " malformed P: ", line});
                                else begin
                                    polls = 0; read_value = '0;
                                    while (((read_value & b) !== c) && polls < POLL_LIMIT) begin
                                        axi_read(a[11:0], read_value); polls++;
                                    end
                                    if (polls == POLL_LIMIT)
                                        fail($sformatf("%s P timeout addr=%03h last=%08h mask=%08h expected=%08h",
                                                       name, a[11:0], read_value, b, c));
                                    else if (a[11:0] == 12'h008 && b[2] && c[2]) begin
                                        if (read_value[3] !== 1'b0) fail({name, " status error after DONE"});
                                        total_completions++;
                                    end
                                end
                            end
                            "S": begin
                                if (fields != 3 || a !== 0 || b !== 864 ||
                                    $isunknown(in_mem[a]) || $isunknown(in_mem[a+b-1]))
                                    fail({name, " malformed or out-of-range S: ", line});
                                else if (s_pending || s_active) fail({name, " overlapping S transfer"});
                                else begin
                                    s_pending = 1'b1;
                                    fork send_transfer(int'(a), int'(b)); join_none
                                    // Let the child copy automatic arguments before
                                    // this parser reuses a/b for the next line.
                                    @(negedge aclk);
                                end
                            end
                            "M": begin
                                if (fields != 3 || a !== total_beats || a >= 2 || b !== 1 ||
                                    $isunknown(exp_mem[a]) || $isunknown(exp_mem[a+b-1]))
                                    fail({name, " malformed or out-of-range M: ", line});
                                else if (m_pending || m_active) fail({name, " overlapping M transfer"});
                                else begin
                                    m_pending = 1'b1;
                                    fork receive_transfer(int'(a), int'(b)); join_none
                                    @(negedge aclk);
                                end
                            end
                            "J": begin
                                if (fields != 1) fail({name, " malformed J: ", line});
                                join_transfers();
                            end
                            default: fail({name, " unknown operation: ", line});
                        endcase
                    end
                end
                $fclose(fd);
            end
            join_transfers();

            if (program_commands != 50590) fail("incomplete or excessive program");
        end
    endtask

    initial begin : replay
        int image_id, best, pred, value;
        string fixture, bank_path, selector;
        if (!$value$plusargs("V2_IMAGE=%s",selector)) fail("missing V2_IMAGE");
        if (selector.len() != 1 ||
            selector.getc(0) < 48 || selector.getc(0) > 57) fail("require +V2_IMAGE=0..9");
        image_id = selector.atoi();
        fixture = $sformatf("v2_real_%0d",image_id);
        for (int bank = 0; bank < 8; bank++) begin
            bank_path = $sformatf("../vectors/v2_wbank%0d.mem",bank);
            $readmemh(bank_path,bank_ref,bank*8192,bank*8192+8191);
            for (int addr = 0; addr < 8192; addr++)
                if ($isunknown(bank_ref[bank*8192+addr])) fail("missing bank reference");
        end
        reset_dut();
        run_program(fixture);
        repeat (32) @(negedge aclk);
        $display("V2_COUNTS aw=%0d w=%0d b=%0d ar=%0d r=%0d loads=%0d writes=%0d inputs=%0d starts=%0d go=%0d done=%0d swaps=%0d words=%0d outputs=%0d stalls=%0d",
                 aw,wd,br,ar,rr,loads,writes,inputs,starts,launches,dones,swaps,words,outputs,stalls);
        if (aw != 50503 || wd != aw || br != aw || ar != rr || ar < 57 ||
            s_axi_bvalid || s_axi_rvalid || weight_selects != 8 || loads != 49624 ||
            writes != loads || inputs != 864 || starts != 27 || launches != starts ||
            dones != starts || total_passes != starts || total_completions != dones ||
            swaps != 7 || total_swaps != swaps || words != 5237 || tile != 2 ||
            running || waiting_go || outputs != 2 || total_beats != outputs || stalls != 6 ||
            m_axis_tvalid || `V2_TOP.busy !== 0) fail("final coverage");
        pred = 0;
        best = lane8(got_mem[0],0);
        for (int c = 0; c < 10; c++) begin
            value = lane8(got_mem[c/8],c%8);
            $display("V2_LOGIT class=%0d signed=%0d",c,value);
            if (value > best) begin best = value; pred = c; end
        end
        if (pred !== meta_mem[6]) fail("signed argmax mismatch");
        $display("PASS tb_v2_replay image=%0d predicted=%0d logits=10 mismatches=0",image_id,pred);
        $finish;
    end

    initial begin
        repeat (500000000) @(posedge aclk);
        fail("global timeout");
    end
    `undef V2_TOP
    `undef V2_ACT
endmodule
