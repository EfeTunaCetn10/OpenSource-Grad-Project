# Source at time 0 in XSim GUI. Only scalar controls and narrow buses.
proc v2_add {scope names} {
    foreach name $names {
        set obj [get_objects $scope/$name]
        if {[llength $obj] != 1} {error "Missing or ambiguous $scope/$name"}
        log_wave $obj
        add_wave $obj
    }
}
set root /tb_v2_replay
set top $root/dut/u_accel_top
v2_add $root {
    aclk aresetn
    s_axi_awaddr s_axi_awvalid s_axi_awready
    s_axi_wdata s_axi_wstrb s_axi_wvalid s_axi_wready
    s_axi_bresp s_axi_bvalid s_axi_bready
    s_axi_araddr s_axi_arvalid s_axi_arready s_axi_rdata s_axi_rresp s_axi_rvalid s_axi_rready
}
v2_add $top {
    mux_w_wr_en mux_w_wr_bank mux_w_wr_addr mux_w_wr_data
    start go busy pass_done abort_q cfg_tile_idx cfg_tile_count layer_swap
}
v2_add $top/u_act {swap_ok buf_sel wr_fire wr_tile_q wr_ptr wr_data}
v2_add $root {swaps tile layer_words words}
v2_add $root {
    s_axis_tvalid s_axis_tready s_axis_tdata s_axis_tkeep s_axis_tlast
    m_axis_tvalid m_axis_tready m_axis_tdata m_axis_tkeep m_axis_tlast
}
v2_add $root/dut {lane_valid}
