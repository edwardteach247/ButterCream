// kgnr.dll: DLSSNR-AMD's network for larp (KittyGasm 2.0, personal build).
//
// larp cuts its command list at the title's upscaler dispatch and calls kgnr_run on its D3D12 queue
// between the halves: the session copies the upscaler's colour into images shared with its own
// Vulkan device, runs the network there (ACO Mode per dlssnr-amd.ini), and copies the answer back,
// ordered on the GPU by a shared fence. Nothing waits on the CPU.
//
// Settings: dlssnr-amd.ini beside this DLL, the ReShade route's file ([DlssNr], [Network]), re-read
// when it changes. Data: dlssnr-amd\ beside it (shaders, models, aco\).
#include "nr_pe_session.hpp"
#include "nr_pe_config.hpp"
#include "nr_pe_log.hpp"

#include <d3d12.h>
#include <windows.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace {

std::mutex m;
std::unique_ptr<nr::pe::Session> session;
nr::pe::Config config;
std::string config_path;
std::atomic<uint64_t> ran{0}, declined{0};
std::string last_why;

void apply_settings(nr::pe::Session& s) {
    s.set_native_compose(false);
    s.set_history_strength(config.history);
    s.set_white_point(config.white_point);
    s.set_model_scale(config.model_scale);
    s.set_max_passes(uint32_t(config.controls.passes));
}

}  // namespace

extern "C" {

struct KgnrFrame {
    uint32_t size;   // sizeof(KgnrFrame), checked
    ID3D12Device* device;
    ID3D12CommandQueue* queue;
    ID3D12Resource* colour;
    uint32_t colour_state;
    ID3D12Resource* motion;
    uint32_t motion_state;
    ID3D12Resource* depth;
    uint32_t depth_state;
    uint32_t depth_inverted;
    float motion_scale_x, motion_scale_y;
    uint32_t reset;
    uint32_t linear_hdr;
};

__declspec(dllexport) uint32_t kgnr_abi() { return 1; }

// Reads the settings, starts the log and decides ACO Mode. Before any D3D12 device of larp's exists
// is best (the network's Vulkan device is made at the first frame either way). 1: on.
__declspec(dllexport) int kgnr_open() {
    std::lock_guard<std::mutex> l(m);
    const std::string folder = nr::pe::module_folder();
    if (folder.empty()) return 0;
    nr::pe::log("[nr] ---------------------------------------------------------------");
    nr::pe::log("[nr] kgnr.dll (larp) loaded from %s (build %s)", folder.c_str(), NR_BUILD_STAMP);
    config_path = folder + "\\dlssnr-amd.ini";
    config.load(config_path);
    nr::pe::configure_network(folder);
    nr::pe::log("[nr] settings file %s: enabled=%d intensity=%.2f history=%.2f passes=%d", config_path.c_str(),
                int(config.controls.enabled), config.controls.intensity, config.history, config.controls.passes);
    return config.controls.enabled ? 1 : 0;
}

// Runs the network on the frame in place of `colour`, on `queue`, behind what it was given so far.
// 1: ran (or queued on the GPU); 0: the frame passed through unchanged (building, off, refused).
__declspec(dllexport) int kgnr_run(const KgnrFrame* f) {
    if (!f || f->size != sizeof(KgnrFrame) || !f->device || !f->queue || !f->colour) return 0;
    std::lock_guard<std::mutex> l(m);
    if (!config_path.empty() && config.reload(config_path)) {
        nr::pe::log("[nr] settings reloaded: enabled=%d intensity=%.2f tone %.2f structure %.2f passes %d",
                    int(config.controls.enabled), config.controls.intensity, config.controls.local_tone,
                    config.controls.local_structure, config.controls.passes);
        if (session) apply_settings(*session);
    }
    if (!config.controls.enabled) { ++declined; return 0; }
    if (!session) {
        session = std::make_unique<nr::pe::Session>(std::string{});
        apply_settings(*session);
    }
    if (!session->bridged(f->device)) { ++declined; return 0; }
    nr::pe::Session::D3D12QueueFrame q{};
    q.device = f->device;
    q.queue = f->queue;
    q.flush = [] {};   // larp has handed the first half to the queue already
    q.target = f->colour;
    q.target_state = D3D12_RESOURCE_STATES(f->colour_state);
    q.motion = f->motion;
    q.motion_state = D3D12_RESOURCE_STATES(f->motion_state);
    q.depth = f->depth;
    q.depth_state = D3D12_RESOURCE_STATES(f->depth_state);
    q.depth_inverted = f->depth_inverted != 0;
    q.motion_scale_x = f->motion_scale_x;
    q.motion_scale_y = f->motion_scale_y;
    q.reset = f->reset != 0;
    q.linear_hdr = f->linear_hdr != 0;
    nr::Controls controls = config.controls;
    controls.enabled = true;
    const bool ok = session->run_d3d12_queue(q, controls);
    (ok ? ran : declined)++;
    return ok ? 1 : 0;
}

// One line for larp's log: frames run and passed through, and whether the network is still building.
__declspec(dllexport) int kgnr_status(char* out, int bytes) {
    if (!out || bytes <= 0) return 0;
    std::lock_guard<std::mutex> l(m);
    const char* state = !session ? "no frame yet" : session->failed() ? "failed (see dlssnr-amd.log)"
                      : session->building() ? "building the network" : "ready";
    const float gpu = session ? session->gpu_ms() : 0.0f, net = session ? session->network_ms() : 0.0f;
    return std::snprintf(out, size_t(bytes), "%s; %llu frames run, %llu passed through; network GPU %.2f ms (model %.2f); log %s",
                         state, (unsigned long long)ran.load(), (unsigned long long)declined.load(), gpu, net,
                         nr::pe::log_path());
}

// The Vulkan side's GPU time a frame (running average): all its work, and the model's part of it. Zero
// until the first timings are back.
__declspec(dllexport) void kgnr_gpu_ms(float* total, float* model) {
    std::lock_guard<std::mutex> l(m);
    if (total) *total = session ? session->gpu_ms() : 0.0f;
    if (model) *model = session ? session->network_ms() : 0.0f;
}

}  // extern "C"

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
        nr::pe::set_module(module);
    }
    return TRUE;
}

// The two pieces of the add-on and NGX builds this one does without: vulkan-1.dll is delay-loaded by the
// linker instead of the generated lazy loader, and larp has no Vulkan device of its own for the network to
// add features to (the bridge makes its own, Mode::Bridge).
extern "C" void nr_vk_load(void) {}
namespace nr::pe::vkdevice {
bool network_features_added(VkDevice) { return false; }
}
