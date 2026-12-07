set here [file dirname [file normalize [info script]]]
set build_path [file join $here build]
file mkdir $build_path

foreach top {qrs_axis cnn_axis} {
    open_project [file join $build_path $top]
    set_top $top
    add_files [file join $here stream_ip.cpp] -cflags "-std=c++14"
    add_files -tb [file join $here test_stream.cpp] -cflags "-std=c++14"
    open_solution solution
    set_part {xc7z020clg400-1}
    create_clock -period 10 -name default
    csim_design
    csynth_design
    export_design -format ip_catalog
    close_project
}
exit
