cmake_minimum_required(VERSION 3.20)
project(deepep_shmem_probe LANGUAGES CXX)
get_filename_component(DEEPEP_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
include("${DEEPEP_SOURCE_DIR}/cmake/Dependencies.cmake")
add_library(deepep_shmem_probe SHARED host.cpp kernel.cpp)
set_target_properties(deepep_shmem_probe PROPERTIES CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
set_source_files_properties(kernel.cpp PROPERTIES COMPILE_OPTIONS
    "-xasc;--npu-arch=dav-3510;--cce-auto-infer-kernel-type=false")
target_compile_options(deepep_shmem_probe PRIVATE -O2)
target_compile_definitions(deepep_shmem_probe PRIVATE CATLASS_ARCH=3510 USE_SIMT L2_CACHE_HINT
    DEEPEP_LL_RDMA=1 ACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1
    ACLSHMEMI_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP})
target_include_directories(deepep_shmem_probe PRIVATE
    "${DEEPEP_SOURCE_DIR}/csrc" "${DEEPEP_SOURCE_DIR}/deep_ep/include"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${SHMEM_ROOT}/src/device_simt"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
    "${ASCEND_HOME_PATH}/compiler/tikcpp" "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl" "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/adv_api")
target_link_options(deepep_shmem_probe PRIVATE --cce-fatobj-link)
target_link_libraries(deepep_shmem_probe PRIVATE shmem ascendcl ascend_runtime ${CMAKE_DL_LIBS})

option(SHMEM_PROBE_DIAGNOSTICS "Enable SDK CQ timeout/syndrome diagnostics in this probe only" OFF)
if(SHMEM_PROBE_DIAGNOSTICS)
    target_compile_definitions(deepep_shmem_probe PRIVATE ASCENDC_DEBUG ASCENDC_DUMP=1 DEBUG_MODE)
    find_library(PROBE_DUMP_LIBRARY NAMES ascend_dump
        PATHS "${ASCEND_HOME_PATH}/lib64" "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64"
        NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(deepep_shmem_probe PRIVATE "${PROBE_DUMP_LIBRARY}")
endif()
