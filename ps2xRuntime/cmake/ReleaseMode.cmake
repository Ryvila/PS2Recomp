include(CheckIPOSupported)

option(PS2X_ENABLE_LTO "Link Release targets with interprocedural optimization" ON)

check_ipo_supported(RESULT IPO_SUPPORTED OUTPUT IPO_ERROR)

function(EnableFastReleaseMode TargetName)
    message("> Enabling optimization for: ${TargetName}")
    if(MSVC)
        target_compile_options(${TargetName} PRIVATE
            $<$<CONFIG:Release>:
                /O2 # speed
                /Ob2 # inline aggressively
                /Oi # intrinsics
                /Gy # function-level linking
                /Gw # global data in COMDAT
                /GF # string pooling
                /Zc:inline # remove unreferenced inline
                # [legendia] not /fp:fast: it lets the compiler assume no NaN/Inf, while the PS2 FPU emulation must see
                # those bit patterns (on the PS2 they are ordinary numbers), and fused multiply-adds round differently.
                /fp:precise
                /DNDEBUG
                /arch:AVX2 # Advanced Vector Extensions 2
                /GS- # Disable Buffer Security Check (faster)
            >
        )
        # [legendia] No contraction into FMA either (clang's precise model allows it within an expression).
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            target_compile_options(${TargetName} PRIVATE $<$<CONFIG:Release>:/clang:-ffp-contract=off>)
        endif()
        # [legendia] clang-cl rejects /Qspectre- and handles LTO itself; keep these for real MSVC only.
        if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            target_compile_options(${TargetName} PRIVATE
                $<$<CONFIG:Release>:/GL /Qspectre->
            )
        endif()

        if(TARGET ${TargetName})
            target_link_options(${TargetName} PRIVATE
                $<$<CONFIG:Release>:
                    /LTCG # link-time code generation
                    /OPT:REF # remove unreferenced
                    /OPT:ICF # fold identical COMDATs
                >
            )
        endif()
    endif()

    # ThinLTO over thousands of generated functions needs many GB per link; iteration builds turn it off.
    if(NOT PS2X_ENABLE_LTO)
        return()
    endif()

    if(IPO_SUPPORTED)
        set_property(TARGET ${TargetName} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    else()
        message(WARNING "Interprocedural optimization not supported: ${ipo_error}")
    endif()
endfunction()