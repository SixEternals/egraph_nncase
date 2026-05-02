{
    depfiles = "ir_validator.o: src/ir/ir_validator.cpp  include/egraph_nncase/ir/ir_validator.h  include/egraph_nncase/ir/logical_ir.h  include/egraph_nncase/common/types.h  include/egraph_nncase/ir/shape_inference.h\
",
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-g",
            "-O0",
            "-std=c++20",
            "-I/root/llvm-project/llvm/include",
            "-I/root/llvm-project/mlir/include",
            "-I/root/llvm-project/build/include",
            "-Iinclude"
        }
    },
    files = {
        "src/ir/ir_validator.cpp"
    },
    depfiles_format = "gcc"
}