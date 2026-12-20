`timescale 1ns/1ps

// Contract-section-6 interpreter.  It deliberately knows only program
// operations and the compact metadata file; it has no layer or geometry table.
module prog_replay_env #(
    parameter string PRIMARY = "np_v3",
    parameter string OPTIONAL = "",
    parameter string PASS_TAG = "tb_prog_e2e",
    parameter string PASS_DETAIL = "",
    parameter int EXPECT_PASSES = 0,
    parameter int EXPECT_SWAPS = 0,
    parameter int EXPECT_BEATS = 0,
    parameter int EXPECT_LOGITS = 0,
    parameter bit CHECK_INTERMEDIATE = 0
);
    localparam int MAX_WORDS = 8192;
    localparam int MAX_IMAGES = 32;
    localparam int POLL_LIMIT = 500000;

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

    logic [63:0] in_mem [0:MAX_WORDS-1];
    logic [63:0] exp_mem [0:MAX_WORDS-1];
    logic [63:0] got_mem [0:MAX_WORDS-1];
    logic [31:0] meta_mem [0:4*MAX_IMAGES+2];
    int meta_offset [0:MAX_IMAGES-1];
    int meta_nbeats [0:MAX_IMAGES-1];
    int meta_count [0:MAX_IMAGES-1];
    int meta_pred [0:MAX_IMAGES-1];

    logic [15:0] lfsr_s, lfsr_m;
    bit s_pending, m_pending, s_active, m_active, watch_output, leftover_reported;
    int errors, total_images, total_passes, total_beats, total_swaps;
    int total_completions, total_logits, total_programs;
    string predictions;
    logic [63:0] layer_expected [0:2347];
    bit layer_seen [0:2347];
    integer layer_index, layer_words, layer_values, layer_mismatches, layer_max_abs;

    function automatic int layer_base(input int index);
        case (index)
            0: return 0;
            1: return 1152;
            2: return 1584;
            3: return 2160;
            4: return 2304;
            5: return 2340;
            default: return 2348;
        endcase
    endfunction

    function automatic int layer_word_count(input int index);
        case (index)
            0: return 1152;
            1: return 432;
            2: return 576;
            3: return 144;
            4: return 36;
            5: return 8;
            default: return 0;
        endcase
    endfunction

    function automatic int layer_value_count(input int index);
        case (index)
            0: return 9216;
            1: return 3456;
            2: return 4608;
            3: return 1152;
            4: return 288;
            5: return 64;
            default: return 0;
        endcase
    endfunction

    function automatic int layer_plane(input int index);
        case (index)
            0: return 576;
            1, 2: return 144;
            3: return 36;
            4: return 9;
            5: return 1;
            default: return 0;
        endcase
    endfunction

    function automatic int layer_height(input int index);
        case (index)
            0: return 24;
            1, 2: return 12;
            3: return 6;
            4: return 3;
            5: return 1;
            default: return 0;
        endcase
    endfunction

    function automatic int layer_width(input int index);
        return layer_height(index);
    endfunction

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
            lfsr_m <= 16'hACE1;
        end else begin
            lfsr_s <= lfsr_next(lfsr_s);
            lfsr_m <= lfsr_next(lfsr_m);
        end
    end

    task automatic fail(input string why);
        begin
            $display("FAIL %s: %s", PASS_TAG, why);
            errors++;
        end
    endtask

    // Count accepted work separately from software programming and polling.
    if (CHECK_INTERMEDIATE) begin : perf
        int ticks = 0, begin_tick, pairs, bubbles, flushes, drains, blocks, clears;
        always @(posedge aclk) begin
            ticks++;
            if (dut.u_accel_top.start) begin
                begin_tick = ticks;
                pairs = 0; bubbles = 0; flushes = 0; drains = 0; blocks = 0; clears = 0;
            end
            if (dut.u_accel_top.u_conv1.u_engine.pair_ready) pairs++;
            else if (dut.u_accel_top.u_conv1.u_engine.state == dut.u_accel_top.u_conv1.u_engine.FEED)
                bubbles++;
            if (dut.u_accel_top.u_conv1.u_engine.state == dut.u_accel_top.u_conv1.u_engine.FLUSH)
                flushes++;
            if (dut.u_accel_top.u_conv1.u_engine.array_clear) clears++;
            if (dut.u_accel_top.u_conv1.acc_valid) drains++;
            if (dut.u_accel_top.drain_stall) blocks++;
            if (dut.u_accel_top.pass_done)
                $display("PERF start=%0d end=%0d cycles=%0d pairs=%0d bubbles=%0d flush=%0d drains=%0d blocked=%0d clears=%0d",
                         begin_tick, ticks, ticks-begin_tick, pairs, bubbles,
                         flushes, drains, blocks, clears);
            if (m_axis_tvalid && m_axis_tready)
                $display("OUTPUT data=%016h keep=%02h last=%b", m_axis_tdata, m_axis_tkeep, m_axis_tlast);
        end
    end

    // Passive post-layer monitor: sample only accepted activation-buffer writes.
    // The golden file is produced from canonical CHW tensors by Python preflight.
    always @(posedge aclk) begin : monitor_layers
        int address, expected_address, difference;
        logic signed [7:0] actual_byte, expected_byte;
        if (CHECK_INTERMEDIATE && aresetn) begin
            if (dut.u_accel_top.u_act.wr_fire) begin
                if (layer_index >= 6) fail("intermediate write after FC1");
                else begin
                    address = int'(dut.u_accel_top.u_act.wr_ptr);
                    expected_address = layer_base(layer_index) + address;
                    if ($isunknown(dut.u_accel_top.u_act.wr_ptr) ||
                        $isunknown(dut.u_accel_top.u_act.wr_data) ||
                        $isunknown(dut.u_accel_top.u_act.buf_sel) ||
                        address < 0 || address >= layer_word_count(layer_index))
                        fail("unknown or out-of-range intermediate write");
                    else begin
                        if (dut.u_accel_top.u_act.buf_sel !== 1'(layer_index % 2) ||
                            int'(dut.u_accel_top.u_act.wr_tile_q) != address / layer_plane(layer_index) ||
                            int'(dut.u_accel_top.u_act.wr_h_q) != layer_height(layer_index) ||
                            int'(dut.u_accel_top.u_act.wr_w_q) != layer_width(layer_index) ||
                            int'(dut.u_accel_top.u_act.wr_tiles_q) !=
                                layer_word_count(layer_index) / layer_plane(layer_index))
                            fail("intermediate bank, tile or geometry mismatch");
                        if (layer_seen[expected_address]) fail("duplicate intermediate address");
                        layer_seen[expected_address] = 1'b1;
                        if ($isunknown(layer_expected[expected_address]))
                            fail("missing canonical intermediate word");
                        else for (int lane = 0; lane < 8; lane++) begin
                            actual_byte = dut.u_accel_top.u_act.wr_data[8*lane +: 8];
                            expected_byte = layer_expected[expected_address][8*lane +: 8];
                            difference = int'(actual_byte) - int'(expected_byte);
                            if (difference < 0) difference = -difference;
                            if (difference != 0) layer_mismatches++;
                            if (difference > layer_max_abs) layer_max_abs = difference;
                            layer_values++;
                        end
                        layer_words++;
                    end
                end
            end
            if (dut.u_accel_top.u_act.swap_ok) begin
                if (layer_index >= 6) fail("extra intermediate layer swap");
                else begin
                    for (int pos = layer_base(layer_index);
                         pos < layer_base(layer_index) + layer_word_count(layer_index); pos++)
                        if (!layer_seen[pos]) fail("missing intermediate address before swap");
                    if (layer_words != layer_word_count(layer_index) ||
                        layer_values != layer_value_count(layer_index) || layer_mismatches != 0)
                        fail("intermediate comparison coverage or value mismatch");
                    $display("LAYER %s: index=%0d compared=%0d mismatches=%0d max_abs=%0d words=%0d",
                             PASS_TAG, layer_index, layer_values, layer_mismatches,
                             layer_max_abs, layer_words);
                    layer_index++;
                    layer_words = 0; layer_values = 0;
                    layer_mismatches = 0; layer_max_abs = 0;
                end
            end
        end
    end

    always @(posedge aclk) begin
        if (aresetn && watch_output && m_axis_tvalid && !m_active && !leftover_reported) begin
            leftover_reported = 1'b1;
            fail($sformatf("unsolicited/leftover m_axis beat data=%016h last=%0b",
                           m_axis_tdata, m_axis_tlast));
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
            s_active = 1'b0; m_active = 1'b0; watch_output = 1'b0;
            leftover_reported = 1'b0;
        end
    endtask

    task automatic reset_dut;
        begin
            watch_output = 1'b0;
            aresetn = 1'b0;
            init_ports();
            repeat (6) @(negedge aclk);
            aresetn = 1'b1;
            repeat (2) @(negedge aclk);
            watch_output = 1'b1;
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
            else if (s_axi_bresp != 2'b00)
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
            else if (s_axi_rresp != 2'b00)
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
            m_active = 1'b1; leftover_reported = 1'b0; beat = 0;
            while (beat < nbeats) begin
                @(negedge aclk);
                m_axis_tready = (lfsr_m[2:0] != 3'b000);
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
        integer fd, rc, fields, image_count, class_count;
        integer i, cidx, pred, best, value, polls, program_commands;
        integer starting_passes, starting_beats, starting_completions, starting_logits;
        integer starting_swaps, expected_beats, expected_logits;
        integer plane, channel_idx, word_idx;
        integer file_check;
        logic [31:0] a, b, c, read_value;
        begin
            base = {"../vectors/", name};
            starting_passes = total_passes; starting_beats = total_beats;
            starting_completions = total_completions; starting_logits = total_logits;
            starting_swaps = total_swaps;
            program_commands = 0; expected_beats = 0; expected_logits = 0;
            file_check = $fopen({base, "_in.mem"}, "r");
            if (file_check == 0) fail({name, " missing input fixture"});
            else $fclose(file_check);
            file_check = $fopen({base, "_exp.mem"}, "r");
            if (file_check == 0) fail({name, " missing expected-output fixture"});
            else $fclose(file_check);
            file_check = $fopen({base, "_meta.mem"}, "r");
            if (file_check == 0) fail({name, " missing metadata fixture"});
            else $fclose(file_check);
            for (i = 0; i < MAX_WORDS; i++) begin
                in_mem[i] = 'x; exp_mem[i] = 'x; got_mem[i] = 'x;
            end
            for (i = 0; i < 4*MAX_IMAGES+3; i++) meta_mem[i] = 'x;
            $readmemh({base, "_in.mem"}, in_mem);
            $readmemh({base, "_exp.mem"}, exp_mem);
            $readmemh({base, "_meta.mem"}, meta_mem);
            if (meta_mem[0] !== 32'h4E504D31) begin
                fail({name, " bad metadata magic"});
                image_count = 0; class_count = 0;
            end else begin
                image_count = meta_mem[1]; class_count = meta_mem[2];
            end
            if ($isunknown({meta_mem[1], meta_mem[2]}) ||
                image_count < 1 || image_count > MAX_IMAGES ||
                class_count < 1 || class_count > MAX_WORDS*8)
                fail($sformatf("%s invalid metadata images=%0d classes=%0d",
                               name, image_count, class_count));
            if ($isunknown({meta_mem[1], meta_mem[2]}) || image_count > MAX_IMAGES ||
                class_count < 1 || class_count > MAX_WORDS*8) image_count = 0;
            for (i = 0; i < image_count; i++) begin
                meta_offset[i] = meta_mem[3 + 4*i];
                meta_nbeats[i] = meta_mem[4 + 4*i];
                meta_count[i] = meta_mem[5 + 4*i];
                meta_pred[i] = meta_mem[6 + 4*i];
                if ($isunknown(meta_mem[3 + 4*i]) || $isunknown(meta_mem[4 + 4*i]) ||
                    $isunknown(meta_mem[5 + 4*i]) || $isunknown(meta_mem[6 + 4*i]) ||
                    meta_nbeats[i] <= 0 || meta_count[i] <= 0 ||
                    meta_count[i] < class_count || meta_count[i] > MAX_WORDS*8 ||
                    meta_count[i] % class_count != 0 ||
                    meta_nbeats[i] != (meta_count[i] / class_count) * ((class_count + 7) / 8) ||
                    meta_offset[i] < 0 || meta_offset[i] >= MAX_WORDS ||
                    meta_nbeats[i] > MAX_WORDS - meta_offset[i] ||
                    meta_pred[i] < 0 || meta_pred[i] >= meta_count[i]) begin
                    fail($sformatf("%s image %0d invalid logit metadata", name, i));
                    meta_count[i] = 0;
                end else begin
                    for (cidx = 0; cidx < i; cidx++) begin
                        if (meta_offset[i] < meta_offset[cidx] + meta_nbeats[cidx] &&
                            meta_offset[cidx] < meta_offset[i] + meta_nbeats[i])
                            fail($sformatf("%s overlapping logit regions", name));
                    end
                    expected_beats += meta_nbeats[i];
                    expected_logits += meta_count[i];
                end
            end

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
                                if (fields != 3 || b == 0 || a >= MAX_WORDS || b > MAX_WORDS-a ||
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
                                if (fields != 3 || b == 0 || a >= MAX_WORDS || b > MAX_WORDS-a ||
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
            if (program_commands == 0) fail({name, " empty program"});
            if (total_passes == starting_passes || total_beats == starting_beats ||
                total_completions - starting_completions != total_passes - starting_passes ||
                total_beats - starting_beats != expected_beats)
                fail({name, " incomplete compute or output coverage"});
            if (EXPECT_PASSES != 0 && total_passes - starting_passes != EXPECT_PASSES)
                fail({name, " Stage 2 compute-pass count mismatch"});
            if (EXPECT_SWAPS != 0 && total_swaps - starting_swaps != EXPECT_SWAPS)
                fail({name, " Stage 2 layer-swap count mismatch"});
            if (EXPECT_BEATS != 0 && total_beats - starting_beats != EXPECT_BEATS)
                fail({name, " Stage 2 output-beat count mismatch"});
            if (EXPECT_LOGITS != 0 && expected_logits != EXPECT_LOGITS)
                fail({name, " Stage 2 logit-count mismatch"});

            for (i = 0; i < image_count; i++) begin
                if (meta_count[i] <= 0) begin
                    fail($sformatf("%s image %0d inconsistent logit metadata", name, i));
                end else begin
                    // Compare in logical HWC order, ignoring each tile's padding.
                    plane = meta_count[i] / class_count;
                    pred = 0; best = -129;
                    for (cidx = 0; cidx < meta_count[i]; cidx++) begin
                        channel_idx = cidx % class_count;
                        word_idx = meta_offset[i] + (channel_idx / 8) * plane + cidx / class_count;
                        value = lane8(got_mem[word_idx], channel_idx % 8);
                        if ($isunknown(got_mem[word_idx]))
                            fail({name, " unknown received logit"});
                        if (value > best) begin best = value; pred = cidx; end
                    end
                    total_logits += meta_count[i];
                    if (pred != meta_pred[i])
                        fail($sformatf("%s image %0d predicted=%0d expected=%0d",
                                       name, i, pred, meta_pred[i]));
                    predictions = {predictions, (total_images == 0 ? "" : ","),
                                   $sformatf("%0d", pred)};
                    total_images++;
                end
            end
            if (total_logits - starting_logits != expected_logits)
                fail({name, " logit comparison coverage mismatch"});
            total_programs++;
        end
    endtask

    initial begin
        integer optional_fd;
        errors = 0; total_images = 0; total_passes = 0; total_beats = 0;
        total_swaps = 0; total_completions = 0; total_logits = 0; total_programs = 0;
        predictions = "";
        layer_index = 0; layer_words = 0; layer_values = 0;
        layer_mismatches = 0; layer_max_abs = 0;
        if (CHECK_INTERMEDIATE) begin
            for (int pos = 0; pos < 2348; pos++) begin
                layer_seen[pos] = 1'b0;
                layer_expected[pos] = 'x;
            end
            $readmemh({"../vectors/", PRIMARY, "_layers.mem"}, layer_expected);
        end
        init_ports();
        reset_dut();
        run_program(PRIMARY);
        if (CHECK_INTERMEDIATE && layer_index != 6)
            fail("incomplete intermediate layer coverage");
        if (OPTIONAL != "") begin
            optional_fd = $fopen({"../vectors/", OPTIONAL, ".prog"}, "r");
            if (optional_fd != 0) begin
                $fclose(optional_fd);
                reset_dut();
                run_program(OPTIONAL);
            end
        end
        watch_output = 1'b0;
        if (total_programs == 0 || total_images == 0 || total_passes == 0 ||
            total_completions != total_passes || total_beats == 0 || total_logits == 0)
            fail("replay ended without complete numerical coverage");
        if (errors == 0)
            $display("PASS %s: images=%0d passes=%0d swaps=%0d completed=%0d beats compared=%0d logits=%0d programs=%0d predicted classes=%s%s",
                     PASS_TAG, total_images, total_passes, total_swaps, total_completions,
                     total_beats, total_logits, total_programs, predictions, PASS_DETAIL);
        else
            $display("FAIL %s: errors=%0d", PASS_TAG, errors);
        $finish;
    end

    initial begin
        #5000000000;
        $display("FAIL %s: global timeout", PASS_TAG);
        $finish;
    end
endmodule

module tb_prog_e2e;
    // np_lenet is replayed when present; the DUT is reset before that program.
    prog_replay_env #(.PRIMARY("np_v3"), .OPTIONAL("np_lenet"),
                      .PASS_TAG("tb_prog_e2e")) env();
endmodule

// Explicit one-image frozen acceptance tops.  They are selected by the runner
// only after the Python fixture/provenance preflight; generic tests stay generic.
module stage2_replay_0;
    prog_replay_env #(.PRIMARY("stage2_real_0"), .PASS_TAG("stage2_replay_0"),
                      .EXPECT_PASSES(27), .EXPECT_SWAPS(6),
                      .EXPECT_BEATS(2), .EXPECT_LOGITS(10), .CHECK_INTERMEDIATE(1)) env();
endmodule
module stage2_replay_1;
    prog_replay_env #(.PRIMARY("stage2_real_1"), .PASS_TAG("stage2_replay_1"),
                      .EXPECT_PASSES(27), .EXPECT_SWAPS(6),
                      .EXPECT_BEATS(2), .EXPECT_LOGITS(10), .CHECK_INTERMEDIATE(1)) env();
endmodule
module stage2_replay_2;
    prog_replay_env #(.PRIMARY("stage2_real_2"), .PASS_TAG("stage2_replay_2"),
                      .EXPECT_PASSES(27), .EXPECT_SWAPS(6),
                      .EXPECT_BEATS(2), .EXPECT_LOGITS(10), .CHECK_INTERMEDIATE(1)) env();
endmodule

// Focused infrastructure regressions; these are intentionally excluded from
// the default tb_* suite and must print a specific FAIL reason under XSim.
module replay_negative_empty;
    prog_replay_env #(.PRIMARY("audit_empty"), .PASS_TAG("replay_negative_empty")) env();
endmodule
module replay_negative_metadata;
    prog_replay_env #(.PRIMARY("audit_bad_meta"), .PASS_TAG("replay_negative_metadata")) env();
endmodule
module replay_negative_expected;
    prog_replay_env #(.PRIMARY("audit_bad_expected"), .PASS_TAG("replay_negative_expected")) env();
endmodule
