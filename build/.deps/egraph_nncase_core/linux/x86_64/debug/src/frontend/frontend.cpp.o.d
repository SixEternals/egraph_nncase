{
    depfiles_format = "gcc",
    files = {
        "src/frontend/frontend.cpp"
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
    depfiles = "frontend.o: src/frontend/frontend.cpp  include/egraph_nncase/frontend/frontend.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h\
"
}