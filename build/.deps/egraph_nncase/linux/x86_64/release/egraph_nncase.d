{
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-Lbuild/linux/x86_64/release",
            "-s",
            "-legraph_nncase_core"
        }
    },
    files = {
        "build/.objs/egraph_nncase/linux/x86_64/release/src/main.cpp.o",
        "build/linux/x86_64/release/libegraph_nncase_core.a"
    }
}