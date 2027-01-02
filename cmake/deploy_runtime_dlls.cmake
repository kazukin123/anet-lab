# anet-lab/cmake/deploy_runtime_dlls.cmake
#
# ビルド時に、構成時の判定（runtime_dlls.cmake）のとおりに、実行時 DLL を exe の隣へそろえる。
#   cmake -DDLL_LIST=<判定の一覧ファイル> -DDESTINATION=<exe のフォルダ> -DRECORD=<控えのファイル> -P deploy_runtime_dlls.cmake
# 元と隣の DLL が同じ中身だと確かめた組は RECORD に控え、次からは読み直さない。このため、ビルドのたびに呼べる。

cmake_minimum_required(VERSION 3.22)

# 下の確かめが呼ぶ子プロセス。書き込みで開けなければ失敗で終わる。中身は変えない。
if(CHECK_WRITABLE)
    file(APPEND "${CHECK_WRITABLE}" "")
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/runtime_dlls.cmake")

# 一覧ファイルは、写す DLL（ANET_DLLS_TO_COPY）と PATH の物を使う DLL（ANET_DLLS_ON_PATH）を定める。
include("${DLL_LIST}")
file(MAKE_DIRECTORY "${DESTINATION}")


# ---------------------------------------------------------------------
# PATH の物を使う DLL が残っていれば消す
# ---------------------------------------------------------------------
# exe の隣の DLL は PATH より先に読まれるためである。一部だけを消すと、実行中の exe があとから読む DLL が
# 無くなるので、消す前に全部を確かめ、1 つでも使用中なら何も消さずに、後のビルドに回す。
set(leftovers "")
foreach(dll IN LISTS ANET_DLLS_ON_PATH)
    get_filename_component(name "${dll}" NAME)
    if(EXISTS "${DESTINATION}/${name}")
        list(APPEND leftovers "${DESTINATION}/${name}")
    endif()
endforeach()

set(in_use "")
foreach(file IN LISTS leftovers)
    # exe が読み込んだ DLL は、書き込みで開けない。
    execute_process(
        COMMAND ${CMAKE_COMMAND} "-DCHECK_WRITABLE=${file}" -P "${CMAKE_CURRENT_LIST_FILE}"
        RESULT_VARIABLE result OUTPUT_QUIET ERROR_QUIET)
    if(result EQUAL 0)
        # 書き込みは許して削除を許さずに開いているプロセスがあると、同じ名前への改名に失敗する。
        file(RENAME "${file}" "${file}" RESULT result)
    endif()
    if(NOT result EQUAL 0)
        set(in_use "${file}")
        break()
    endif()
endforeach()
if(NOT in_use)
    foreach(file IN LISTS leftovers)
        file(REMOVE "${file}")
        # 確かめた後で使われ始めると、ここで残る。
        if(EXISTS "${file}")
            set(in_use "${file}")
            break()
        endif()
    endforeach()
endif()
if(in_use)
    message(WARNING
        "${in_use} is in use and cannot be removed. "
        "Runtime DLLs next to the executable will be removed by a later build.")
endif()


# ---------------------------------------------------------------------
# PATH で足りない DLL を写す
# ---------------------------------------------------------------------
set(checked "")
if(EXISTS "${RECORD}")
    file(STRINGS "${RECORD}" checked)
endif()
set(keys "")
set(compared_count 0)
foreach(dll IN LISTS ANET_DLLS_TO_COPY)
    get_filename_component(name "${dll}" NAME)
    set(key "")
    set(deployed FALSE)
    if(EXISTS "${DESTINATION}/${name}")
        set(deployed TRUE)
        anet_get_file_pair_key("${dll}" "${DESTINATION}/${name}" key)
    endif()
    if(NOT key OR NOT key IN_LIST checked)
        if(deployed)
            math(EXPR compared_count "${compared_count} + 1")
        endif()
        file(COPY_FILE "${dll}" "${DESTINATION}/${name}" ONLY_IF_DIFFERENT)
        anet_get_file_pair_key("${dll}" "${DESTINATION}/${name}" key)
    endif()
    list(APPEND keys ${key})
endforeach()
list(JOIN keys "\n" keys)
file(WRITE "${RECORD}" "${keys}\n")
if(compared_count GREATER 0)
    message(STATUS "Compared ${compared_count} runtime DLLs in ${DESTINATION} with their sources")
endif()
