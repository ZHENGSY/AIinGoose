# The gguf package's native part. goose builds this through its CMake
# wrapper (cmake_target in gguf.build), which is what lets us add an
# Objective-C++ translation unit and link the Metal frameworks alongside the
# plain-C reader and CPU kernels.
add_library(aigoose_gguf STATIC
    src/gguf.c
)

target_compile_options(aigoose_gguf PRIVATE -O3 -ffast-math -fblocks)
target_link_libraries(aigoose_gguf PUBLIC m)

if(APPLE)
    enable_language(OBJCXX)
    target_sources(aigoose_gguf PRIVATE src/gguf-metal.mm)
    target_link_libraries(aigoose_gguf PUBLIC
        "-framework Metal"
        "-framework Foundation")
endif()
