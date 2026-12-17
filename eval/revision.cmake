cmake_minimum_required(VERSION 3.20)

# Refresh even on an incremental build after a commit. file(CONFIGURE) only
# touches the header when the revision or the tracked dirty flag changes.
execute_process(COMMAND git describe --always --abbrev=40 --exclude "*" --dirty
    WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
    OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT revision)
    set(revision "unversioned")
endif()
file(CONFIGURE OUTPUT "revision.hpp"
    CONTENT "#pragma once\n#define LUMEN_EVAL_REVISION \"@revision@\"\n" @ONLY)
