# cvis_mnist_demo: always-built CPU example that drives the REAL
# DynamicBatcher -> Scheduler -> MnistBackend -> demux pipeline on a bundled
# digit image (design §5.1 / §7.2). Links only the dependency-free CPU layers
# (never cvis_api), matching cvis_bench's dependency rule.
find_package(Threads REQUIRED)

add_executable(cvis_mnist_demo main.cpp)

target_link_libraries(cvis_mnist_demo
    PRIVATE cvis_core cvis_backends cvis_batching cvis_scheduler cvis_metrics
            cvis_warnings cvis_sanitizers Threads::Threads)

# Locate bundled PGMs regardless of CWD without a copy step.
target_compile_definitions(cvis_mnist_demo
    PRIVATE CVIS_MNIST_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets")

set_target_properties(cvis_mnist_demo PROPERTIES OUTPUT_NAME cvis-mnist-demo)

install(TARGETS cvis_mnist_demo RUNTIME DESTINATION bin COMPONENT applications)
install(DIRECTORY assets/ DESTINATION share/cv-inference-server/mnist COMPONENT applications)
