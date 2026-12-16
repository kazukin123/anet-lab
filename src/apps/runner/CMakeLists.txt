# anet-lab/src/apps/runner/CMakeLists.txt


# ---------------------------------------------------------------------
# プロジェクト定義
# ---------------------------------------------------------------------

cmake_minimum_required(VERSION 3.22)
project(AnetRLRunner)


# ---------------------------------------------------------------------
# ファイル収集
# ---------------------------------------------------------------------

file(GLOB_RECURSE ANET_PRIVATE_SOURCES CONFIGURE_DEPENDS "src/*.cpp" "src/*.hpp")
list(FILTER ANET_PRIVATE_SOURCES EXCLUDE REGEX "_test\\.cpp$")
set(ANET_RUNNER_RUNTIME_DIR "${CMAKE_SOURCE_DIR}/apps/runner")
file(GLOB ANET_CONFIGS CONFIGURE_DEPENDS "${ANET_RUNNER_RUNTIME_DIR}/config/*.txt")

if(WIN32)
    set(ANET_WIN_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/runner.manifest"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/runner.rc"
    )
endif()


# ---------------------------------------------------------------------
# ターゲット定義
# ---------------------------------------------------------------------
add_executable(AnetRLRunner)


# ---------------------------------------------------------------------
# ソース設定
# ---------------------------------------------------------------------

target_sources(AnetRLRunner PRIVATE
    ${ANET_CONFIGS}
    ${ANET_PRIVATE_SOURCES}
    ${ANET_WIN_SOURCES}
)

target_precompile_headers(AnetRLRunner PRIVATE "src/pch.hpp")

target_link_libraries(AnetRLRunner PRIVATE
    ${TORCH_LIBRARIES}
    anet-wx
    box2d
    tracy
    anet-core-base
    anet-algo-dqn
    anet-algo-muzero
    anet-algo-imagecls
    anet-algo-ppo
    anet-env-lunarlander
    anet-env-cartpole
    anet-env-dropmerge
    anet-env-gridmaze
    anet-env-imagecls
)

if(ANET_ATARI_ENABLED)
    target_link_libraries(AnetRLRunner PRIVATE anet-env-atari)
    target_compile_definitions(AnetRLRunner PRIVATE ANET_HAS_ATARI)
endif()

# anet-lab を add_subdirectory で取り込む外のビルドが、自分の Env・Agent を Runner に足すための口。
# 外のビルドは、取り込む前に次の 3 つを設定する。3 つとも空なら何も足さない。
#   ANET_RUNNER_EXTRA_LIBS         リンクするライブラリ（ターゲット）の並び
#   ANET_RUNNER_EXTRA_INIT_HEADER  登録の関数を宣言するヘッダ（上のライブラリの公開の include から引ける名前）
#   ANET_RUNNER_EXTRA_INIT         登録の関数の名前（引数なし。名前空間を付けてよい）
if(ANET_RUNNER_EXTRA_LIBS OR ANET_RUNNER_EXTRA_INIT_HEADER OR ANET_RUNNER_EXTRA_INIT)
    if(NOT ANET_RUNNER_EXTRA_LIBS OR NOT ANET_RUNNER_EXTRA_INIT_HEADER OR NOT ANET_RUNNER_EXTRA_INIT)
        message(FATAL_ERROR
            "ANET_RUNNER_EXTRA_LIBS, ANET_RUNNER_EXTRA_INIT_HEADER and ANET_RUNNER_EXTRA_INIT must be set together. "
            "LIBS='${ANET_RUNNER_EXTRA_LIBS}' INIT_HEADER='${ANET_RUNNER_EXTRA_INIT_HEADER}' INIT='${ANET_RUNNER_EXTRA_INIT}'")
    endif()
    target_link_libraries(AnetRLRunner PRIVATE ${ANET_RUNNER_EXTRA_LIBS})
    target_compile_definitions(AnetRLRunner PRIVATE
        ANET_RUNNER_EXTRA_INIT_HEADER="${ANET_RUNNER_EXTRA_INIT_HEADER}"
        ANET_RUNNER_EXTRA_INIT=${ANET_RUNNER_EXTRA_INIT}
    )
endif()

if (WIN32)
  set_target_properties(AnetRLRunner PROPERTIES
      WIN32_EXECUTABLE TRUE
      LINK_FLAGS "/SUBSYSTEM:WINDOWS"
  )
endif()


# ---------------------------------------------------------------------
# 出力ディレクトリ設定
# ---------------------------------------------------------------------

set_target_properties(AnetRLRunner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${ANET_RUNNER_RUNTIME_DIR}/bin/$<CONFIG>"
)

# ---------------------------------------------------------------------
#  DLLコピー
# ---------------------------------------------------------------------

if (MSVC)
  # --- Torchルート決定（上位Torch_DIRを利用） ---
  get_filename_component(TORCH_ROOT "${Torch_DIR}/../../../" ABSOLUTE)
  set(TORCH_DLL_DIR "${TORCH_ROOT}/lib")

  message(STATUS "Torch root: ${TORCH_ROOT}")
  message(STATUS "Torch DLL dir: ${TORCH_DLL_DIR}")

  # --- DLL一覧を取得（構成切替関係なく同一libフォルダ使用） ---
  file(GLOB TORCH_DLLS "${TORCH_DLL_DIR}/*.dll")

  if(TORCH_DLLS)
    add_custom_command(TARGET AnetRLRunner POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "Copying libtorch DLLs from ${TORCH_DLL_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${TORCH_DLLS}
                $<TARGET_FILE_DIR:AnetRLRunner>
        COMMENT "Copying libtorch DLLs"
    )
  else()
    message(WARNING "No DLLs found in ${TORCH_DLL_DIR}")
  endif()

  # --- wxWidgets DLLコピー ---
  anet_copy_wx_dlls(AnetRLRunner)

  # --- 汎用 runtime DLLコピー（third_party/runtime_dlls に置いた DLL を配備） ---
  # 実行時ロードされる DLL（SDL2.dll 等）の置き場。詳細は third_party/runtime_dlls/README.md。
  # DLL 追加・削除後は再 configure が必要（GLOB は configure 時評価）。
  set(ANET_RUNTIME_DLL_DIR "${CMAKE_SOURCE_DIR}/third_party/runtime_dlls")
  file(GLOB ANET_RUNTIME_DLLS "${ANET_RUNTIME_DLL_DIR}/*.dll")

  if(ANET_RUNTIME_DLLS)
    add_custom_command(TARGET AnetRLRunner POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${ANET_RUNTIME_DLLS}
                $<TARGET_FILE_DIR:AnetRLRunner>
        COMMENT "Copying runtime DLLs"
    )
  elseif(NOT IS_DIRECTORY "${ANET_RUNTIME_DLL_DIR}")
    # ディレクトリごと見つからないのは配置ミス。STATUS だと埋もれるので WARNING で出す。
    message(WARNING "Runtime DLL directory not found: ${ANET_RUNTIME_DLL_DIR}")
  else()
    message(STATUS "No runtime DLLs in ${ANET_RUNTIME_DLL_DIR} (skip)")
  endif()
endif()


# ---------------------------------------------------------------------
#  IDE用設定
# ---------------------------------------------------------------------

#source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" PREFIX "src" FILES ${ANET_PRIVATE_SOURCES})
#source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/config" PREFIX "config" FILES ${ANET_CONFIGS})
source_group("config" FILES ${ANET_CONFIGS})
source_group("src" FILES ${ANET_PRIVATE_SOURCES})
source_group("src" REGULAR_EXPRESSION "cmake_pch.*")
if(WIN32)
    source_group("src" FILES ${ANET_WIN_SOURCES})
endif()

# 実wxWidgetの公開操作を検証する。通常の全体buildには追加しない。
add_executable(AnetRLRunner-gui-test EXCLUDE_FROM_ALL ${ANET_PRIVATE_SOURCES} src/EvalTracePanel_test.cpp src/LogPanel_test.cpp src/RunnerApp_test.cpp src/RunnerFrame_test.cpp src/Panel_key_test.cpp src/EvalActionPanel_test.cpp ${ANET_WIN_SOURCES})
get_target_property(ANET_RUNNER_TEST_LIBRARIES AnetRLRunner LINK_LIBRARIES)
target_link_libraries(AnetRLRunner-gui-test PRIVATE ${ANET_RUNNER_TEST_LIBRARIES} anet-core-testing)
# コンパイルPDBを本体と分け、Releaseでも他targetのPDBに依存させない。
target_precompile_headers(AnetRLRunner-gui-test PRIVATE "src/pch.hpp")
add_dependencies(AnetRLRunner-gui-test AnetRLRunner)
if(ANET_ATARI_ENABLED)
    target_compile_definitions(AnetRLRunner-gui-test PRIVATE ANET_HAS_ATARI)
endif()

set_target_properties(AnetRLRunner-gui-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:AnetRLRunner>")
