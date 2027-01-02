# anet-lab/cmake/runtime_dlls.cmake
#
# 実行時 DLL（LibTorch・CUDA と wxWidgets）を exe の隣へ写すか、PATH の物を使うかを決める。
# 判定は構成時に DLL ごとに行い、結果をビルドフォルダの一覧ファイルに書く。
# 写すのと消すのは、ビルド時に deploy_runtime_dlls.cmake が行う。
# 判定のしかたは ANET_RUNTIME_DLL_MODE（AUTO / COPY）で選ぶ。

# import されたライブラリの、ビルドの構成で使う DLL のパスを返す。
# 構成時に決まらないとき（複数の構成を 1 つのビルドフォルダで扱う generator など）は、生成時に決まる式を返す。
# その DLL は PATH の物と比べられないので、必ず写す。
function(anet_get_imported_dll target out_dll)
    get_property(is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    set(dll "")
    if(NOT is_multi_config)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" config)
        get_target_property(mapped_config ${target} MAP_IMPORTED_CONFIG_${config})
        if(mapped_config)
            string(TOUPPER "${mapped_config}" config)
        endif()
        get_target_property(dll ${target} IMPORTED_LOCATION_${config})
    endif()
    if(NOT dll)
        set(dll "$<TARGET_FILE:${target}>")
    endif()
    set(${out_dll} "${dll}" PARENT_SCOPE)
endfunction()


# exe の隣に無いときに Windows が読む、同名の DLL のパスを返す。無ければ空。
# Windows は、システムのフォルダを PATH より先に探す。
# 見つかった物がビルドの出力先（ANET_RUNTIME_DLL_OUTPUT_DIRS の下）にあるときも空を返す。
# 出力先の DLL は、配備が消したり、別の構成の物に替えたりするので、当てにできない。
function(anet_find_dll_on_path name out_path)
    set(${out_path} "" PARENT_SCOPE)
    file(TO_CMAKE_PATH "$ENV{SystemRoot}\\System32;$ENV{SystemRoot};$ENV{PATH}" dirs)
    foreach(dir IN LISTS dirs)
        if(NOT IS_ABSOLUTE "${dir}" OR NOT EXISTS "${dir}/${name}")
            continue()
        endif()

        # 大文字と小文字の違いやリンクを越えて比べるため、実パスの小文字にそろえる。
        file(REAL_PATH "${dir}" real_dir)
        string(TOLOWER "${real_dir}" real_dir)
        foreach(output_dir IN LISTS ANET_RUNTIME_DLL_OUTPUT_DIRS)
            file(REAL_PATH "${output_dir}" output_dir)
            string(TOLOWER "${output_dir}" output_dir)
            cmake_path(IS_PREFIX output_dir "${real_dir}" is_output)
            if(is_output)
                return()
            endif()
        endforeach()
        set(${out_path} "${dir}/${name}" PARENT_SCOPE)
        return()
    endforeach()
endfunction()


# 中身を比べた 2 つのファイルの組を見分ける鍵を返す。どちらかが変われば鍵も変わるので、比べた結果を控えられる。
# 更新時刻は秒までしか比べないため、更新から 2 秒たっていないファイルには空を返す。控えたすぐ後に
# 同じ秒のうちに書き換わると、変わったことが分からないからである。
# 先頭 4 KB には、ビルドごとに変わる PE ヘッダ（作成時刻）が入る。更新時刻を保って別の版を写しても鍵が変わる。
function(anet_get_file_pair_key left right out_key)
    set(${out_key} "" PARENT_SCOPE)

    # 環境変数 SOURCE_DATE_EPOCH があると、string(TIMESTAMP) は今の時刻の代わりにその値を返すので、外して呼ぶ。
    set(epoch "$ENV{SOURCE_DATE_EPOCH}")
    unset(ENV{SOURCE_DATE_EPOCH})
    string(TIMESTAMP now "%s" UTC)
    if(NOT epoch STREQUAL "")
        set(ENV{SOURCE_DATE_EPOCH} "${epoch}")
    endif()

    set(key "")
    foreach(file IN ITEMS "${left}" "${right}")
        file(TIMESTAMP "${file}" time "%s" UTC)
        math(EXPR age "${now} - ${time}")
        if(age LESS 2)
            return()
        endif()
        file(SIZE "${file}" size)
        file(READ "${file}" head LIMIT 4096 HEX)
        string(APPEND key "${file}|${time}|${size}|${head}|")
    endforeach()
    string(SHA256 key "${key}")
    set(${out_key} "${key}" PARENT_SCOPE)
endfunction()


# 2 つの DLL の中身が同じかを返す。
# 全体を読むのは大きさが同じ組だけで、「同じ」と分かれば cache に控え、どちらかが変わるまで読み直さない。
function(anet_is_same_dll left right out_same)
    file(REAL_PATH "${left}" left)
    file(REAL_PATH "${right}" right)
    string(TOLOWER "${left}" left_lower)
    string(TOLOWER "${right}" right_lower)
    if(left_lower STREQUAL right_lower)
        set(${out_same} TRUE PARENT_SCOPE)
        return()
    endif()

    set(${out_same} FALSE PARENT_SCOPE)
    file(SIZE "${left}" left_size)
    file(SIZE "${right}" right_size)
    if(NOT left_size EQUAL right_size)
        return()
    endif()

    anet_get_file_pair_key("${left}" "${right}" key)
    get_filename_component(name "${left}" NAME)
    string(MAKE_C_IDENTIFIER "ANET_IDENTICAL_DLL_${name}" cache_name)
    if(key AND "${${cache_name}}" STREQUAL key)
        set(${out_same} TRUE PARENT_SCOPE)
        return()
    endif()

    # 全体を比べる。compare_files は、読めないときも「違う」と同じ値を返す。そのときは写す側になり、
    # 次の構成で読み直すように、「違う」は控えない。全部で数 GB を読むことがあるので、進みを知らせる。
    message(STATUS "Comparing ${name} with ${right}")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E compare_files "${left}" "${right}"
        RESULT_VARIABLE result OUTPUT_QUIET ERROR_QUIET)
    if(result EQUAL 0)
        set(${cache_name} "${key}" CACHE INTERNAL "")
        set(${out_same} TRUE PARENT_SCOPE)
    endif()
endfunction()


# dlls を、exe の隣へ写す物（out_copy）と、PATH の物を使う物（out_on_path）に分け、理由を知らせる。
# PATH で最初に見つかる同名の DLL が同じ中身なら写さず、違うか見つからなければ写す。
# marker は、この一式だけが持つ DLL の名前で、PATH に無ければ全部写す。CUDA Toolkit のように、
# 一部の同名の DLL だけを持つフォルダが PATH にあっても、一式の PATH の設定が無ければ今までと同じにするためである。
function(anet_split_runtime_dlls label dlls marker out_copy out_on_path)
    set(copy "")
    set(on_path "")
    set(path_dirs "")
    set(details "")
    anet_find_dll_on_path("${marker}" marker_path)

    if(ANET_RUNTIME_DLL_MODE STREQUAL "COPY")
        set(copy "${dlls}")
        set(reason " (ANET_RUNTIME_DLL_MODE=COPY)")
    elseif(dlls MATCHES "[$]<")
        # anet_get_imported_dll が、生成時に決まる式を返したとき。
        set(copy "${dlls}")
        set(reason " (DLL names depend on the configuration chosen at build time)")
    elseif(NOT marker_path)
        set(copy "${dlls}")
        set(reason " (no usable ${marker} on PATH)")
    else()
        set(reason "")
        foreach(dll IN LISTS dlls)
            get_filename_component(name "${dll}" NAME)
            anet_find_dll_on_path("${name}" found)
            if(NOT found)
                list(APPEND copy "${dll}")
                list(APPEND details "copy ${name}: no usable file on PATH")
                continue()
            endif()
            anet_is_same_dll("${dll}" "${found}" same)
            if(same)
                list(APPEND on_path "${dll}")
                get_filename_component(dir "${found}" DIRECTORY)
                list(APPEND path_dirs "${dir}")
            else()
                list(APPEND copy "${dll}")
                list(APPEND details "copy ${name}: PATH has a different file ${found}")
            endif()
        endforeach()
    endif()

    # 判定の結果と、どのフォルダの物を使うかを知らせる。
    list(LENGTH copy copy_count)
    list(LENGTH on_path on_path_count)
    message(STATUS "Runtime DLLs (${label}): copy ${copy_count}, use PATH ${on_path_count}${reason}")
    set(unique_dirs "${path_dirs}")
    list(REMOVE_DUPLICATES unique_dirs)
    foreach(dir IN LISTS unique_dirs)
        set(count 0)
        foreach(path_dir IN LISTS path_dirs)
            if(path_dir STREQUAL dir)
                math(EXPR count "${count} + 1")
            endif()
        endforeach()
        message(STATUS "  use PATH: ${count} from ${dir}")
    endforeach()
    foreach(detail IN LISTS details)
        message(STATUS "  ${detail}")
    endforeach()

    set(${out_copy} "${copy}" PARENT_SCOPE)
    set(${out_on_path} "${on_path}" PARENT_SCOPE)
endfunction()
