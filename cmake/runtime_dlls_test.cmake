# anet-lab/cmake/runtime_dlls_test.cmake
#
# 実行時 DLL の判定（runtime_dlls.cmake）と配備（deploy_runtime_dlls.cmake）を、小さな代わりのファイルで確かめる。
#   cmake -DWORK_DIR=<作業フォルダ> -P runtime_dlls_test.cmake
# 作業フォルダの下の anet_runtime_dlls_test だけを使い、始めと終わりに消す。

cmake_minimum_required(VERSION 3.22)
include("${CMAKE_CURRENT_LIST_DIR}/runtime_dlls.cmake")

# 2 つの一覧が同じかを確かめ、違えば止める。一覧はファイル名で書く。
function(expect_names what actual)
    set(names "")
    foreach(path IN LISTS actual)
        get_filename_component(name "${path}" NAME)
        list(APPEND names "${name}")
    endforeach()
    if(NOT names STREQUAL "${ARGN}")
        message(FATAL_ERROR "${what}: expected '${ARGN}', but was '${names}'.")
    endif()
endfunction()

# lib（ビルドに使う一式）の a・b・c・torch を、いまの PATH で判定して確かめる。
function(expect_split what expected_copy expected_on_path)
    set(dlls "${lib}/a.dll" "${lib}/b.dll" "${lib}/c.dll" "${lib}/torch.dll")
    anet_split_runtime_dlls("${what}" "${dlls}" torch.dll copy on_path)
    expect_names("${what}: copy" "${copy}" ${expected_copy})
    expect_names("${what}: on PATH" "${on_path}" ${expected_on_path})
endfunction()

# 1 つのプロセスで同じ DLL の組を 2 回判定し、比べた回数を確かめる。ARGN は環境変数（名前=値）。
# age が NEW なら、判定の直前に更新時刻を今にする。プロセスの起動が遅くても、更新したばかりとして扱うためである。
function(expect_comparisons what age expected)
    set(touch "")
    if(age STREQUAL "NEW")
        set(touch "file(TOUCH_NOCREATE [==[${other}/c.dll]==])\n")
    endif()
    file(WRITE "${root}/twice.cmake"
        "${touch}"
        "include([==[${CMAKE_CURRENT_FUNCTION_LIST_DIR}/runtime_dlls.cmake]==])\n"
        "anet_is_same_dll([==[${lib}/c.dll]==] [==[${other}/c.dll]==] first)\n"
        "anet_is_same_dll([==[${lib}/c.dll]==] [==[${other}/c.dll]==] second)\n"
        "message(STATUS \"result: \${first} \${second}\")\n")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${ARGN} ${CMAKE_COMMAND} -P "${root}/twice.cmake"
        OUTPUT_VARIABLE output
        COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCHALL "Comparing c\\.dll" comparisons "${output}")
    list(LENGTH comparisons count)
    if(NOT count EQUAL expected OR NOT output MATCHES "result: TRUE TRUE")
        message(FATAL_ERROR "${what}: expected ${expected} comparisons and the same result twice, but was:\n${output}")
    endif()
endfunction()

# 更新から時間がたったファイルとして扱われるまで待つ。
function(wait_until_old)
    execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 3)
endfunction()

if(NOT IS_ABSOLUTE "${WORK_DIR}")
    message(FATAL_ERROR "WORK_DIR must be an absolute path, but was '${WORK_DIR}'.")
endif()
set(root "${WORK_DIR}/anet_runtime_dlls_test")
file(REMOVE_RECURSE "${root}")
set(lib "${root}/lib")
set(other "${root}/other lib")
set(toolkit "${root}/toolkit")
set(ANET_RUNTIME_DLL_MODE AUTO)
set(original_path "$ENV{PATH}")
foreach(name IN ITEMS a b c torch)
    file(WRITE "${lib}/${name}.dll" "${name} 1")
endforeach()
file(WRITE "${toolkit}/a.dll" "a 1")
file(WRITE "${toolkit}/b.dll" "b 2")

# 一式が PATH に無ければ、同じ中身の DLL が別のフォルダにあっても全部写す。
set(ENV{PATH} "${toolkit}")
expect_split("toolkit only" "a.dll;b.dll;c.dll;torch.dll" "")

# 一式そのものが PATH にあれば、写さない。末尾の \ と空の項目があっても探せる。
file(TO_NATIVE_PATH "${lib}" native_lib)
set(ENV{PATH} ";${native_lib}\\;${toolkit}")
expect_split("same folder" "" "a.dll;b.dll;c.dll;torch.dll")

# 先に見つかるフォルダの中身が違う DLL だけを写す。
set(ENV{PATH} "${toolkit};${lib}")
expect_split("toolkit first" "b.dll" "a.dll;c.dll;torch.dll")

# 最初に見つかる DLL がビルドの出力先にあれば、同じ中身でも、後ろに一式があっても写す。
set(ANET_RUNTIME_DLL_OUTPUT_DIRS "${root}/out")
file(WRITE "${root}/out/test/a.dll" "a 1")
set(ENV{PATH} "${root}/Out/test;${lib}")
expect_split("output has one" "a.dll" "b.dll;c.dll;torch.dll")
file(WRITE "${root}/out/test/torch.dll" "torch 1")
expect_split("output has marker" "a.dll;b.dll;c.dll;torch.dll" "")

# 別の構成の一式では、同じ中身の物だけ PATH の物を使い、無い物と違う物を写す。
file(WRITE "${other}/a.dll" "a 1")
file(WRITE "${other}/b.dll" "b 1 longer")
file(WRITE "${other}/torch.dll" "torch 2")
set(ENV{PATH} "${other}")
expect_split("other configuration" "b.dll;c.dll;torch.dll" "a.dll")

# 大きさと先頭 4 KB が同じで、後ろだけが違う DLL も見分ける。
# 更新したばかりの DLL は、同じ秒のうちに書き換わることがあるので、呼ぶたびに比べる。
string(REPEAT "x" 5000 body)
file(WRITE "${lib}/c.dll" "${body}1")
file(WRITE "${other}/c.dll" "${body}1")
expect_split("new file" "b.dll;torch.dll" "a.dll;c.dll")
file(WRITE "${other}/c.dll" "${body}2")
expect_split("new file replaced" "b.dll;c.dll;torch.dll" "a.dll")
file(WRITE "${other}/c.dll" "${body}1")
expect_comparisons("new file twice" NEW 2)
expect_comparisons("new file twice, future SOURCE_DATE_EPOCH" NEW 2 SOURCE_DATE_EPOCH=4000000000)

# 更新から時間がたった DLL は、一度比べたら、書き換わるまで比べ直さない。
wait_until_old()
expect_comparisons("old file twice" OLD 1)
expect_comparisons("old file twice, past SOURCE_DATE_EPOCH" OLD 1 SOURCE_DATE_EPOCH=1)
expect_split("old file" "b.dll;torch.dll" "a.dll;c.dll")
file(WRITE "${other}/c.dll" "${body}2")
wait_until_old()
expect_split("old file replaced" "b.dll;c.dll;torch.dll" "a.dll")

# COPY では、PATH に一式があっても全部写す。
set(ENV{PATH} "${lib}")
set(ANET_RUNTIME_DLL_MODE COPY)
expect_split("copy mode" "a.dll;b.dll;c.dll;torch.dll" "")
set(ANET_RUNTIME_DLL_MODE AUTO)

# 生成時に決まる DLL は、PATH に一式があっても写す側へそのまま渡す。
set(dll "$<TARGET_FILE:wx::base>")
anet_split_runtime_dlls("build-time names" "${dll}" "${dll}" copy on_path)
if(NOT copy STREQUAL dll OR on_path)
    message(FATAL_ERROR "build-time names: copy '${copy}', on PATH '${on_path}'.")
endif()

# 出力先の DLL の名前を確かめる。
function(expect_deployed what expected)
    file(GLOB deployed "${destination}/*.dll")
    expect_names("${what}" "${deployed}" ${expected})
endfunction()

# 出力先の DLL の中身が、元と同じことを確かめる。
function(expect_same_as_source what name)
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E compare_files "${lib}/${name}" "${destination}/${name}"
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${what}: deployed ${name} differs from the source.")
    endif()
endfunction()

set(ENV{PATH} "${original_path}")
set(destination "${root}/bin dir")
set(record "${root}/record.txt")
set(deploy_arguments "-DDLL_LIST=${root}/list.cmake" "-DDESTINATION=${destination}" "-DRECORD=${record}"
    -P "${CMAKE_CURRENT_LIST_DIR}/deploy_runtime_dlls.cmake")
set(deploy COMMAND ${CMAKE_COMMAND} ${deploy_arguments} COMMAND_ERROR_IS_FATAL ANY)
foreach(name IN ITEMS a b zlib1)
    file(WRITE "${destination}/${name}.dll" "old ${name}")
endforeach()
file(WRITE "${lib}/b.dll" "b 1")
file(WRITE "${root}/list.cmake"
    "set(ANET_DLLS_TO_COPY [==[${lib}/b.dll;${lib}/c.dll]==])\n"
    "set(ANET_DLLS_ON_PATH [==[${lib}/a.dll;${lib}/torch.dll]==])\n")

# 使用中で消せない物が 1 つでもあれば、何も消さない。写す物は、そのときもそろえる。
# 書き込みで開けない物の代わりに、同じ名前のフォルダを置く。
file(MAKE_DIRECTORY "${destination}/torch.dll")
execute_process(${deploy})
expect_deployed("not writable" "a.dll;b.dll;c.dll;torch.dll;zlib1.dll")
expect_same_as_source("not writable" b.dll)
file(REMOVE_RECURSE "${destination}/torch.dll")

# 書き込みは許して削除を許さずに開いているプロセスがあるときも、同じである。
if(CMAKE_HOST_WIN32)
    file(WRITE "${destination}/torch.dll" "old torch")
    list(JOIN deploy_arguments "' '" quoted_arguments)
    execute_process(
        COMMAND powershell -NoProfile -Command
            "$f = [IO.File]::Open('${destination}/torch.dll', 'Open', 'Read', 'ReadWrite'); & '${CMAKE_COMMAND}' '${quoted_arguments}'; $f.Close(); exit $LASTEXITCODE"
        COMMAND_ERROR_IS_FATAL ANY)
    expect_deployed("not removable" "a.dll;b.dll;c.dll;torch.dll;zlib1.dll")
endif()

# 使用中の物が無くなれば、PATH の物を使う DLL の残りだけを消す。一覧に無い DLL には触らない。
execute_process(${deploy})
expect_deployed("deploy" "b.dll;c.dll;zlib1.dll")

# 写したばかりの DLL は、同じ秒のうちに後ろだけが書き換わっても、元にそろえる。
file(WRITE "${destination}/c.dll" "${body}2")
execute_process(${deploy})
expect_same_as_source("new file replaced" c.dll)

# 更新から時間がたった DLL は、一度比べたら、書き換わるまで比べ直さない。SOURCE_DATE_EPOCH にも左右されない。
function(expect_compared what expected)
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env SOURCE_DATE_EPOCH=1 ${CMAKE_COMMAND} ${deploy_arguments}
        OUTPUT_VARIABLE output
        COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "Compared [0-9]+ runtime DLLs" compared "${output}")
    if(NOT compared STREQUAL expected)
        message(FATAL_ERROR "${what}: expected '${expected}', but was '${compared}'.")
    endif()
endfunction()

wait_until_old()
execute_process(${deploy})
expect_compared("old files" "")
file(WRITE "${destination}/c.dll" "${body}1")
wait_until_old()
expect_compared("old file rewritten" "Compared 1 runtime DLLs")
expect_compared("old file rewritten, again" "")
file(WRITE "${destination}/c.dll" "${body}2")
wait_until_old()
execute_process(${deploy})
expect_same_as_source("old file replaced" c.dll)

file(REMOVE_RECURSE "${root}")
message(STATUS "runtime_dlls_test passed")
