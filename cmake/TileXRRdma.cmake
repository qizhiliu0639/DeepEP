# Build the pinned TileXR native transport only for the explicit UBX experiment.
option(DEEPEP_BUILD_TILEXR_RDMA "Build native TileXR RDMA for UBX Dispatch" OFF)
if(DEEPEP_BUILD_TILEXR_RDMA)
    include(CheckCXXSourceCompiles)
    find_path(DEEPEP_TILEXR_VERBS_INCLUDE infiniband/verbs.h REQUIRED)
    find_path(DEEPEP_TILEXR_EXTEND_INCLUDE ibv_extend.h
        HINTS "${ASCEND_DRIVER_PATH}/include" "$ENV{ASCEND_DRIVER_PATH}/include"
              /usr/local/Ascend/driver/include REQUIRED)
    set(CMAKE_REQUIRED_INCLUDES "${DEEPEP_TILEXR_VERBS_INCLUDE};${DEEPEP_TILEXR_EXTEND_INCLUDE}")
    check_cxx_source_compiles("
#include <ibv_extend.h>
#if IBV_EXTEND_VERSION_MAJOR != 4 || IBV_EXTEND_VERSION_MINOR < 2
#error unsupported extension ABI
#endif
int main() { queue_info q{}; ibv_extend_ops ops{}; (void)q; (void)ops; }
" DEEPEP_TILEXR_EXTEND_SUPPORTED)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(NOT DEEPEP_TILEXR_EXTEND_SUPPORTED)
        message(FATAL_ERROR "TileXR native RDMA requires ibv_extend ABI 4.2 or newer 4.x")
    endif()
    set(_tilexr_root "${CMAKE_SOURCE_DIR}/third-party/tilexr-rdma")
    add_library(deepep_tilexr_rdma STATIC
        ${_tilexr_root}/rdma/tilexr_rdma_config.cpp
        ${_tilexr_root}/rdma/tilexr_rdma_transport.cpp
        ${_tilexr_root}/rdma/tilexr_rdma_verbs.cpp
        ${_tilexr_root}/rdma/tilexr_rdma_nda.cpp)
    target_include_directories(deepep_tilexr_rdma PUBLIC "${_tilexr_root}"
        "${CMAKE_SOURCE_DIR}/deep_ep/include/deep_ep/comm/tilexr")
    target_include_directories(deepep_tilexr_rdma PRIVATE
        "${DEEPEP_TILEXR_VERBS_INCLUDE}" "${DEEPEP_TILEXR_EXTEND_INCLUDE}" "${ASCEND_HOME_PATH}/include")
    target_compile_definitions(deepep_tilexr_rdma PRIVATE
        TILEXR_HAVE_IBVERBS=1 TILEXR_HAVE_IBV_EXTEND=1 TILEXR_LOG_DISABLE_SPDLOG=1)
    target_link_libraries(deepep_tilexr_rdma PRIVATE ascendcl ${CMAKE_DL_LIBS})
    target_link_libraries(_C PRIVATE deepep_tilexr_rdma)
    target_compile_definitions(_C PRIVATE DEEPEP_BUILD_TILEXR_RDMA=1)
endif()
