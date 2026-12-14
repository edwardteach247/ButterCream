# kgnr.dll (KittyGasm 2.0, personal)

DLSS 5's neural rendering model on larp's frame before FSR, by DLSSNR-AMD's network
(MIT, https://github.com/hawttawtyprincess/DLSSNR-AMD, `v0.0.7-kg2-rdna3` / `main` `d534e7d`, forked from
https://github.com/Overclockers/DLSSNR-AMD), supporting RDNA 4 (RX 9000, FP8 + ACO Mode) and RDNA 3 (RX 7000, FP16
Cooperative Matrix), plus the patched old+new model extractor (`310.8.0` and `310.9.16`). larp loads it when `LARP_NR`
names it (`crates/larp-gpu/src/nr.rs`).

Build (Visual Studio 2022 Build Tools, x64):

1. Fetch DLSSNR-AMD at that commit, Vulkan-Headers e3b1eec0 into `toolchain/Vulkan-Headers` and the
   Windows glslang 16.5.0 release into `toolchain/glslang`.
2. `python windows/build/build_network.py rdna4` (RDNA 4 network), `python windows/build/build_network.py rdna3`
   (RDNA 3 FP16 network under `shaders/rdna3/`), and `python linux/build/build_network.py rdna4 --out build/aco-shaders`
   (the shaders ACO's records are for).
3. Build `vulkan-1.lib` from System32's `vulkan-1.dll`, then with `SRC` set to the checkout:
   `objs.bat` with `FILES` = core\nr_runtime.cpp core\nr_native_plan.cpp core\nr_renodx.cpp pe\nr_pe_log.cpp
   pe\nr_pe_crash.cpp pe\nr_pe_interop.cpp pe\nr_pe_session.cpp pe\nr_pe_bridge.cpp pe\nr_pe_d3d12split.cpp
   pe\nr_pe_config.cpp pe\nr_screenshot.cpp, then `dll.bat`.
4. Lay out `bin\dlssnr\`: kgnr.dll, dlssnr-amd.ini (`make_ini.py ... --aco`, the add-on file, with `LocalTone=0`:
   at 1 the network re-lights small bright lights differently each frame and the v1.0.2.1 game's lit windows flicker), and
   dlssnr-amd\ with shaders\ (the network), aco\{records,shaders,shell-aliases.txt}, and the models
   (dlssnr-small.bin, dlssnr.bin) extracted from your own nvngx_dlssnr.dll by dlssnr_extract_model.

The models are NVIDIA's: never commit or ship them. `kgnr_test.cpp` runs frames through the DLL outside the game;
`kgnr_bench.cpp` (`bench.bat`) times the hand-over at 2560x1440: the D3D12 span, the CPU call and the Vulkan GPU time.

`dlssnr-kg2.patch` is applied to the DLSSNR-AMD checkout before building: an MSVC fix in `nr_graph.cpp`, and
video memory margins that can be set (`NR_VRAM_RESERVE_MB`, default 1024; `NR_VRAM_LOW_MB`, default 384).
KittyGasm 2.0 caps larp's card memory (`--card-budget 11264` in `launch.ps1`) and lowers them to 256 and 128,
so the v1.0.2.1 game cannot grow into the network's room and the network is not refused for a margin larp already keeps.
