{
    depfiles_format = "gcc",
    files = {
        "src/common/types.cpp"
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
    depfiles = "types.o: src/common/types.cpp include/egraph_nncase/common/types.h\
"
}