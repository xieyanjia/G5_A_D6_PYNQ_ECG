set here [file dirname [file normalize [info script]]]
cd $here
open_project build_hello
set_top hello_ip
add_files [file join $here hello_ip.cpp] -cflags "-std=c++14"
add_files -tb [file join $here test_hello_ip.cpp] -cflags "-std=c++14"
open_solution solution1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 10 -name default
puts "Week 1 stage 1 - HLS C simulation"
csim_design
puts "Week 1 stage 2 - HLS synthesis"
csynth_design
puts "Week 1 stage 3 - C/RTL co-simulation"
cosim_design -rtl verilog -tool xsim
export_design -format ip_catalog
puts "Week 1 - Hello IP packaged; also check the C/RTL co-simulation report for Pass."
exit
