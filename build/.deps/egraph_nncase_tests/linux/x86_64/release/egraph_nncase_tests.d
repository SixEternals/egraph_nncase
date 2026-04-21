{
    files = {
        "build/.objs/egraph_nncase_tests/linux/x86_64/release/tests/test_main.cpp.o",
        "build/linux/x86_64/release/libegraph_nncase_core.a"
    },
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-Lbuild/linux/x86_64/release",
            "-s",
            "-legraph_nncase_core"
        }
    }
}