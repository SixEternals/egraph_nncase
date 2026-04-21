{
    depfiles_format = "gcc",
    files = {
        "src/main.cpp"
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
    depfiles = "main.o: src/main.cpp include/egraph_nncase/pipeline.h  include/egraph_nncase/ir/ir_validator.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h\
"
}