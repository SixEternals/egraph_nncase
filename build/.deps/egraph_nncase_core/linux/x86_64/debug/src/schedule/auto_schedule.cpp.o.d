{
    depfiles_format = "gcc",
    files = {
        "src/schedule/auto_schedule.cpp"
    },
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-g",
            "-O0",
            "-std=c++20",
            "-I/root/llvm-project/llvm/include",
            "-I/root/llvm-project/mlir/include",
            "-Iinclude"
        }
    },
    depfiles = "auto_schedule.o: src/schedule/auto_schedule.cpp  include/egraph_nncase/schedule/auto_schedule.h\
"
}