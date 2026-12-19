// [legendia] Statically recompiled IOP modules (see iop_native.h and ps2xRecomp/src/iop_tool/iop_recomp.cpp).
#include "iop_native.h"

namespace ps2x::iop::detail
{
#if __has_include("generated/iop_native.inc")
#include "generated/iop_native.inc"
    static constexpr bool kHaveNative = true;
#else
    static constexpr bool kHaveNative = false;
#endif

    const IopNativeModule *iopNativeFindModule(uint64_t fileHash)
    {
        if constexpr (kHaveNative)
        {
#if __has_include("generated/iop_native.inc")
            for (const IopNativeModule &module : kIopNativeModules)
                if (module.hash == fileHash)
                    return &module;
#endif
        }
        (void)fileHash;
        return nullptr;
    }

    uint32_t iopNativeModuleCount()
    {
#if __has_include("generated/iop_native.inc")
        return static_cast<uint32_t>(sizeof(kIopNativeModules) / sizeof(kIopNativeModules[0]));
#else
        return 0u;
#endif
    }
}
