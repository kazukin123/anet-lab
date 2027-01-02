# anet-lab/CMakeLists.txt


# ---------------------------------------------------------------------
# プロジェクト定義
# ---------------------------------------------------------------------

cmake_minimum_required(VERSION 3.22)
project(anet-lab LANGUAGES CXX)
enable_testing()


# ---------------------------------------------------------------------
# 共通設定
# ---------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
#set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
#set(CMAKE_COLOR_MAKEFILE ON)
#set(CMAKE_VERBOSE_MAKEFILE ON)


# ---------------------------------------------------------------------
# ビルド定数定義
# ---------------------------------------------------------------------

option(ANET_ENABLE_PROFILE "Enable anet profiling scopes." ON)
option(ANET_ENABLE_TRACY "Enable Tracy profiling backend." ON)
option(ANET_ENABLE_NVTX "Enable NVTX profiling backend." ON)

set(ANET_ENABLE_ATARI "AUTO" CACHE STRING "Atari/ALE env module (AUTO/ON/OFF)")
set_property(CACHE ANET_ENABLE_ATARI PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${ANET_ENABLE_ATARI}" ANET_ENABLE_ATARI)
if(NOT ANET_ENABLE_ATARI STREQUAL "AUTO"
    AND NOT ANET_ENABLE_ATARI STREQUAL "ON"
    AND NOT ANET_ENABLE_ATARI STREQUAL "OFF")
    message(FATAL_ERROR
        "ANET_ENABLE_ATARI must be AUTO, ON, or OFF, but was '${ANET_ENABLE_ATARI}'.")
endif()

if(DEFINED ALE_ROOT)
    set(ANET_ALE_ROOT "${ALE_ROOT}")
elseif(DEFINED ENV{ALE_ROOT})
    set(ANET_ALE_ROOT "$ENV{ALE_ROOT}")
else()
    set(ANET_ALE_ROOT "")
endif()

if(ANET_ALE_ROOT)
    cmake_path(ABSOLUTE_PATH ANET_ALE_ROOT NORMALIZE OUTPUT_VARIABLE ANET_ALE_ROOT)
endif()
set(ANET_ALE_HEADER "${ANET_ALE_ROOT}/src/ale/ale_interface.hpp")
set(ANET_ATARI_ENABLED FALSE)
if(ANET_ENABLE_ATARI STREQUAL "ON")
    if(NOT ANET_ALE_ROOT OR NOT EXISTS "${ANET_ALE_HEADER}")
        message(FATAL_ERROR
            "ANET_ENABLE_ATARI=ON requires ALE_ROOT with src/ale/ale_interface.hpp. "
            "Resolved ALE_ROOT='${ANET_ALE_ROOT}'.")
    endif()
    set(ANET_ATARI_ENABLED TRUE)
elseif(ANET_ENABLE_ATARI STREQUAL "AUTO")
    if(ANET_ALE_ROOT AND EXISTS "${ANET_ALE_HEADER}")
        set(ANET_ATARI_ENABLED TRUE)
    endif()
endif()

if(ANET_ATARI_ENABLED)
    message(STATUS "Atari/ALE env enabled. ALE_ROOT=${ANET_ALE_ROOT}")
else()
    message(STATUS "Atari/ALE env disabled. ANET_ENABLE_ATARI=${ANET_ENABLE_ATARI}, ALE_ROOT=${ANET_ALE_ROOT}")
endif()

set(ANET_RUNTIME_DLL_MODE "AUTO" CACHE STRING
    "LibTorch/wxWidgets runtime DLLs next to the executables (AUTO: only those PATH does not provide / COPY: all)")
set_property(CACHE ANET_RUNTIME_DLL_MODE PROPERTY STRINGS AUTO COPY)
string(TOUPPER "${ANET_RUNTIME_DLL_MODE}" ANET_RUNTIME_DLL_MODE)
if(NOT ANET_RUNTIME_DLL_MODE STREQUAL "AUTO"
    AND NOT ANET_RUNTIME_DLL_MODE STREQUAL "COPY")
    message(FATAL_ERROR
        "ANET_RUNTIME_DLL_MODE must be AUTO or COPY, but was '${ANET_RUNTIME_DLL_MODE}'.")
endif()

add_compile_definitions(
    $<$<CONFIG:Debug>:_DEBUG>
    $<$<CONFIG:Debug>:DEBUG>
    $<$<CONFIG:Debug>:ANET_ENABLE_DEBUGINFO>
    $<$<CONFIG:RelWithDebInfo>:NDEBUG>
    $<$<CONFIG:RelWithDebInfo>:ANET_ENABLE_DEBUGINFO>
    $<$<CONFIG:Release>:NDEBUG>
)

if(ANET_ENABLE_PROFILE)
    add_compile_definitions(ANET_ENABLE_PROFILE)
    if(ANET_ENABLE_TRACY)
        add_compile_definitions(ANET_ENABLE_TRACY)
    endif()
    if(ANET_ENABLE_NVTX)
        add_compile_definitions(ANET_ENABLE_NVTX)
    endif()
endif()

add_compile_definitions(WXINTL_NO_GETTEXT_MACRO) # N_()マクロ競合対策


# ---------------------------------------------------------------------
# コンパイルオプション
# ---------------------------------------------------------------------
if (MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")  # mtd

    add_compile_options(/MP)
    add_compile_options(/utf-8)
    #add_compile_definitions(_HAS_CONDITIONAL_EXPLICIT=0)
    #add_compile_options(/diagnostics:color)
    add_compile_options(/wd4267)   # warning C4267を無効化
    add_compile_options(/w14996)   # warning C4996(deprecated)を有効化 

    # Release の最適化を維持し、ダンプ解析用の完全な PDB を生成する。
    add_compile_options($<$<CONFIG:Release>:/Zi>)
    add_link_options(/INCREMENTAL)
    add_link_options(
        $<$<CONFIG:Release>:/DEBUG:FULL>
        $<$<CONFIG:Release>:/OPT:REF>
        $<$<CONFIG:Release>:/OPT:ICF>
        $<$<CONFIG:Release>:/INCREMENTAL:NO>
    )

    add_definitions(-DWIN32_LEAN_AND_MEAN)
endif()


# ---------------------------------------------------------------------
# libtorch のパス検出
# ---------------------------------------------------------------------

# 現在の構成を得る
if(NOT DEFINED CMAKE_BUILD_TYPE)
    # VS では CMAKE_BUILD_TYPE は空なのでジェネレータ表現で判定
    set(_cfg "$<CONFIG>")
else()
    set(_cfg "${CMAKE_BUILD_TYPE}")
endif()

message(STATUS "Active configuration: ${_cfg}")

# Debug 構成
if(_cfg STREQUAL "Debug")
    if(DEFINED ENV{Torch_DIR_DEBUG})
        set(Torch_DIR "$ENV{Torch_DIR_DEBUG}")
        message(STATUS "Using Torch_DIR_DEBUG: ${Torch_DIR}")
    elseif(DEFINED ENV{Torch_DIR})
        set(Torch_DIR "$ENV{Torch_DIR}")
        message(STATUS "Using Torch_DIR (env) for Debug: ${Torch_DIR}")
    else()
        set(Torch_DIR "${CMAKE_SOURCE_DIR}/third_party/libtorch/debug/share/cmake/Torch")
        message(WARNING "Fallback: local libtorch debug")
    endif()

# RelWithDebInfo と Release は同じ扱い
else()
    if(DEFINED ENV{Torch_DIR_RELEASE})
        set(Torch_DIR "$ENV{Torch_DIR_RELEASE}")
        message(STATUS "Using Torch_DIR_RELEASE: ${Torch_DIR}")
    elseif(DEFINED ENV{Torch_DIR})
        set(Torch_DIR "$ENV{Torch_DIR}")
        message(STATUS "Using Torch_DIR (env) for Release: ${Torch_DIR}")
    else()
        set(Torch_DIR "${CMAKE_SOURCE_DIR}/third_party/libtorch/release/share/cmake/Torch")
        message(WARNING "Fallback: local libtorch release")
    endif()
endif()

message(STATUS "Final Torch_DIR: ${Torch_DIR}")
list(APPEND CMAKE_PREFIX_PATH "${Torch_DIR}")


# ---------------------------------------------------------------------
# 外部ライブラリ
# ---------------------------------------------------------------------
find_package(Torch REQUIRED)
find_package(wxWidgets CONFIG REQUIRED COMPONENTS core base gl aui)


# ---------------------------------------------------------------------
# wxWidgets
# ---------------------------------------------------------------------
# wx への依存は anet-wx 経由に集約する
add_library(anet-wx INTERFACE)
target_link_libraries(anet-wx INTERFACE wx::core wx::base wx::gl wx::aui)


# ---------------------------------------------------------------------
# 実行時 DLL
# ---------------------------------------------------------------------
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/runtime_dlls.cmake")

# exe が実行時に使う LibTorch と wx の DLL の一覧は、ここだけで作る。
# 写すか PATH の物を使うかを DLL ごとに判定し、結果をビルド時の配備が読む一覧ファイルに書く。
# exe の出力先はここに挙げる。出力先にある DLL は配備が消すことがあるので、PATH にあっても当てにしない。
set(ANET_RUNTIME_DLL_OUTPUT_DIRS "${CMAKE_SOURCE_DIR}/out" "${CMAKE_SOURCE_DIR}/apps/runner/bin")
if(MSVC)
    get_filename_component(ANET_TORCH_ROOT "${Torch_DIR}/../../../" ABSOLUTE)
    file(GLOB ANET_TORCH_DLLS "${ANET_TORCH_ROOT}/lib/*.dll")
    if(NOT ANET_TORCH_DLLS)
        message(WARNING "No DLLs found in ${ANET_TORCH_ROOT}/lib")
    endif()
    anet_split_runtime_dlls("LibTorch" "${ANET_TORCH_DLLS}" torch.dll
        ANET_TORCH_DLLS_TO_COPY ANET_TORCH_DLLS_ON_PATH)

    # wx は共有ライブラリ構成のときだけ配備する（静的構成ではDLLが無いため対象外）
    set(ANET_WX_DLLS "")
    get_target_property(ANET_WX_CORE_TYPE wx::core TYPE)
    if(ANET_WX_CORE_TYPE STREQUAL "SHARED_LIBRARY")
        foreach(component IN ITEMS base core gl aui)
            anet_get_imported_dll(wx::${component} dll)
            list(APPEND ANET_WX_DLLS "${dll}")
        endforeach()
        list(GET ANET_WX_DLLS 0 dll)
        get_filename_component(marker "${dll}" NAME)
        anet_split_runtime_dlls("wxWidgets" "${ANET_WX_DLLS}" "${marker}"
            ANET_WX_DLLS_TO_COPY ANET_WX_DLLS_ON_PATH)
    endif()

    set(ANET_DLLS_TO_COPY ${ANET_TORCH_DLLS_TO_COPY} ${ANET_WX_DLLS_TO_COPY})
    set(ANET_DLLS_ON_PATH ${ANET_TORCH_DLLS_ON_PATH} ${ANET_WX_DLLS_ON_PATH})
    set(ANET_RUNTIME_DLL_LIST "${CMAKE_CURRENT_BINARY_DIR}/anet_runtime_dlls_$<CONFIG>.cmake")
    file(GENERATE OUTPUT "${ANET_RUNTIME_DLL_LIST}" CONTENT
"set(ANET_DLLS_TO_COPY [==[${ANET_DLLS_TO_COPY}]==])
set(ANET_DLLS_ON_PATH [==[${ANET_DLLS_ON_PATH}]==])
")
    set(ANET_DEPLOY_RUNTIME_DLLS_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/deploy_runtime_dlls.cmake")
endif()

add_test(NAME anet-runtime-dlls-test
    COMMAND ${CMAKE_COMMAND} "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/runtime_dlls_test.cmake")

# destination へ実行時 DLL をそろえるターゲット name を作る。
# 判定が変わったときと、使用中で消せなかった DLL が残っているときは、リンクが無くてもそろえ直す必要がある。
# このため、リンクの後ではなく、ビルドのたびに動かす。中身を確かめた DLL は控えるので、変更が無ければすぐに終わる。
function(anet_add_runtime_dlls_target name destination)
    add_custom_target(${name}
        COMMAND ${CMAKE_COMMAND} "-DDLL_LIST=${ANET_RUNTIME_DLL_LIST}"
                "-DDESTINATION=${destination}"
                "-DRECORD=${CMAKE_CURRENT_BINARY_DIR}/${name}_$<CONFIG>.txt"
                -P "${ANET_DEPLOY_RUNTIME_DLLS_SCRIPT}"
        COMMENT "Deploying runtime DLLs (${name})"
        VERBATIM)
endfunction()

# テスト実行体が共有するフォルダへ、実行時 DLL を一度だけ配備する。
set(ANET_TEST_RUNTIME_DIR "${CMAKE_SOURCE_DIR}/out/test/$<CONFIG>")
if(MSVC)
    anet_add_runtime_dlls_target(anet-test-runtime "${ANET_TEST_RUNTIME_DIR}")
endif()

function(anet_set_test_runtime target)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${ANET_TEST_RUNTIME_DIR}")
    if(TARGET anet-test-runtime)
        add_dependencies(${target} anet-test-runtime)
    endif()
endfunction()


# ---------------------------------------------------------------------
# third_party
# ---------------------------------------------------------------------
include_directories("${PROJECT_SOURCE_DIR}/third_party/nvtx3/include")
include_directories("${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
#include_directories("${PROJECT_SOURCE_DIR}/third_party/tracy/include")


# ---------------------------------------------------------------------
# サブプロジェクト
# ---------------------------------------------------------------------
add_subdirectory(third_party/box2d-2.4.2)
add_subdirectory(third_party/tracy)
add_subdirectory(third_party/catch2)

add_subdirectory(src/core/base)
add_subdirectory(src/algo/dqn)
add_subdirectory(src/algo/muzero)
add_subdirectory(src/algo/imagecls)
add_subdirectory(src/algo/ppo)
add_subdirectory(src/env/lunarlander)
add_subdirectory(src/env/cartpole)
add_subdirectory(src/env/dropmerge)
add_subdirectory(src/env/gridmaze)
add_subdirectory(src/env/imagecls)
if(ANET_ATARI_ENABLED)
    add_subdirectory(src/env/atari)
endif()
add_subdirectory(src/apps/runner)


# ---------------------------------------------------------------------
# Doxygen
# ---------------------------------------------------------------------
find_package(Doxygen)

if(DOXYGEN_FOUND)
    set(DOXYGEN_IN  ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile)
    add_custom_target(doc
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_IN}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/docs
        COMMENT "Generating full documentation with Doxygen"
    )
else()
    message(STATUS "Doxygen not found. Documentation target will be skipped.")
endif()

