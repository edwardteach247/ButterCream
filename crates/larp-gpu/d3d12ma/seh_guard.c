// Direct C COM SEH guard for D3D12 shader compiler faults (amdxc64.dll /
// igc-default64.dll) adapted from iceboerg00/larp-amd fdfe2bd (GPL-3.0) via
// skuza-oss/vodka ad61e45 and DropItLikeItsHot c39a535.
// Keeps the entire __try/__except frame inside C so an access violation never
// unwinds across a Rust callback frame.
#define COBJMACROS
#include <windows.h>
#include <d3d12.h>
#include <stdint.h>

typedef struct LarpCompilerFault {
    uintptr_t instruction;
    uintptr_t module_base;
    uintptr_t read_address;
} LarpCompilerFault;

int larp_compiler_filter(const EXCEPTION_RECORD *record, HMODULE compiler, LarpCompilerFault *fault) {
    MEMORY_BASIC_INFORMATION region;
    if (!compiler || !record || record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        record->ExceptionFlags != 0 || record->NumberParameters < 2 ||
        record->ExceptionInformation[0] != 0 || record->ExceptionInformation[1] >= 0x10000 ||
        !VirtualQuery(record->ExceptionAddress, &region, sizeof(region)) ||
        region.Type != MEM_IMAGE || region.AllocationBase != (void *)compiler) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (fault) {
        fault->instruction = (uintptr_t)record->ExceptionAddress;
        fault->module_base = (uintptr_t)compiler;
        fault->read_address = record->ExceptionInformation[1];
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

// Resolve vendor shader compiler DLLs only on a fault (drivers may load them
// lazily inside the first PSO creation; never LoadLibrary or alter refcounts).
// Expanded to all vendor compiler modules (`68-hyperport a679f41`, GPL-3.0).
static int filter_compiler(EXCEPTION_POINTERS *ep, LarpCompilerFault *fault) {
    static const wchar_t *const COMPILER_MODULES[] = {
        L"amdxc64.dll",
        L"amdxcxx64.dll",
        L"nvwgf2umx.dll",
        L"nvgpucomp64.dll",
        L"igd12umd64.dll",
        L"igd12dxva64.dll",
        L"igd10um64xe.dll",
        L"igc-default64.dll",
        L"igc64.dll",
    };
    if (!ep || !ep->ExceptionRecord || ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    for (size_t i = 0; i < sizeof(COMPILER_MODULES) / sizeof(COMPILER_MODULES[0]); ++i) {
        HMODULE mod = GetModuleHandleW(COMPILER_MODULES[i]);
        if (mod && larp_compiler_filter(ep->ExceptionRecord, mod, fault) == EXCEPTION_EXECUTE_HANDLER) {
            return EXCEPTION_EXECUTE_HANDLER;
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

#if defined(_MSC_VER)
#define GUARDED_CREATE(name, device_type, desc_type, method)                    \
    HRESULT name(device_type *device, const desc_type *desc, REFIID iid,        \
                 void **out, LarpCompilerFault *fault) {                        \
        __try {                                                                 \
            return method(device, desc, iid, out);                              \
        } __except (filter_compiler(GetExceptionInformation(), fault)) {        \
            *out = NULL;                                                        \
            return E_FAIL;                                                      \
        }                                                                       \
    }
#else
#define GUARDED_CREATE(name, device_type, desc_type, method)                    \
    HRESULT name(device_type *device, const desc_type *desc, REFIID iid,        \
                 void **out, LarpCompilerFault *fault) {                        \
        (void)filter_compiler;                                                  \
        (void)fault;                                                            \
        return method(device, desc, iid, out);                                  \
    }
#endif

GUARDED_CREATE(larp_guard_compute, ID3D12Device, D3D12_COMPUTE_PIPELINE_STATE_DESC,
               ID3D12Device_CreateComputePipelineState)
GUARDED_CREATE(larp_guard_graphics, ID3D12Device, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
               ID3D12Device_CreateGraphicsPipelineState)
GUARDED_CREATE(larp_guard_stream, ID3D12Device2, D3D12_PIPELINE_STATE_STREAM_DESC,
               ID3D12Device2_CreatePipelineState)
