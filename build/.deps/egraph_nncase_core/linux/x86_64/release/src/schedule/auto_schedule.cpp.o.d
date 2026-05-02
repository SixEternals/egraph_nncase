{
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-fvisibility=hidden",
            "-fvisibility-inlines-hidden",
            "-O3",
            "-std=c++20",
            "-I/root/llvm-project/llvm/include",
            "-I/root/llvm-project/mlir/include",
            "-I/root/llvm-project/build/include",
            "-Iinclude",
            "-fno-rtti",
            "-DNDEBUG"
        }
    },
    depfiles_format = "gcc",
    files = {
        "src/schedule/auto_schedule.cpp"
    },
    depfiles = "auto_schedule.o: src/schedule/auto_schedule.cpp  include/egraph_nncase/schedule/auto_schedule.h\
"
}