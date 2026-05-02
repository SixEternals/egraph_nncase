{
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
    depfiles = "dot_exporter.o: src/visualize/dot_exporter.cpp  include/egraph_nncase/visualize/dot_exporter.h  include/egraph_nncase/egraph/egraph_engine.h  include/egraph_nncase/common/types.h  include/egraph_nncase/ir/logical_ir.h\
",
    files = {
        "src/visualize/dot_exporter.cpp"
    },
    depfiles_format = "gcc"
}