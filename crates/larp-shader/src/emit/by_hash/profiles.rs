// The entries of `by_hash::PROFILES`: per-shader optimization profiles (`OptProfile`),
// keyed by the program's 16-hex BLAKE3 hash. This file is not in `crate::sources()`: each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
//
// Every entry below was discovered across a 10-profile live RTX 4080 native-4K sweep
// over the Top-166 active shaders and independently reproduced in combined verification
// (`n4k-autotune-v1-diag-1`), saving ~1.30+ ms/frame on GfxQ with zero visual change.
&[
    // --- Verified Compute Shader Winners ---
    (0x922e1d0ee1e19a85, OptProfile::NoHoist),                  // cs 1.310 -> 0.895 ms (-0.415 ms, -31.7%)
    (0x5cf00dc39042edaf, OptProfile::BalancedRemat),            // cs 1.469 -> 1.166 ms (-0.303 ms, -20.6%)
    (0xbe6ce5d849d51127, OptProfile::BalancedSinkRemat),        // cs 0.909 -> 0.810 ms (-0.100 ms, -11.0%)
    (0x6bb493a39685ddcc, OptProfile::AggressiveRemat),          // cs 0.237 -> 0.140 ms (-0.097 ms, -40.9%)
    (0x919bafe017d59512, OptProfile::NoHoistWide),              // cs 0.660 -> 0.621 ms (-0.039 ms vs physpack; Exp 13B)
    (0xf133e35efed2a48a, OptProfile::AggressiveSinkRemat),      // cs 0.170 -> 0.113 ms (-0.057 ms, -33.5%)
    (0xdf11dcd012cd7382, OptProfile::BalancedRematWide),        // cs 0.991 -> 0.937 ms (-0.054 ms w/ Exp 13A+B)
    (0x0a5ecfee6b79e13b, OptProfile::AggressiveSinkRemat),      // cs 0.843 -> 0.809 ms (-0.034 ms, -4.0%)
    (0xa3d1a26ad0c8c2cd, OptProfile::NoFixed),                  // cs 0.106 -> 0.072 ms (-0.034 ms, -32.1%)
    (0x1c8165626a581de4, OptProfile::NoHoist),                  // cs 0.328 -> 0.297 ms (-0.031 ms, -9.5%)
    (0x20b78ee12ecdb57d, OptProfile::BalancedSinkRemat),        // cs 0.183 -> 0.159 ms (-0.024 ms, -13.1%)
    (0xcf7a9d328289d2a8, OptProfile::LoopOnlyDescWide),         // cs 0.095 -> 0.071 ms (-0.024 ms, -25.3%; Exp 13B)
    (0x348e1e8c414c7eca, OptProfile::NoFixed),                  // cs 0.068 -> 0.051 ms (-0.017 ms, -25.0%)
    (0x9938c251a313fe28, OptProfile::LoopOnlyDescWide),         // cs 0.063 -> 0.047 ms (-0.016 ms, -25.4%; Exp 13B)
    (0xab5455fc6abb804f, OptProfile::NoFixed),                  // cs 0.285 -> 0.270 ms (-0.015 ms, -5.3%)
    (0x9c15f00bc28065f6, OptProfile::AggressiveSinkRematWide),  // cs 0.082 -> 0.068 ms (-0.014 ms, -17.5%; Exp 13B)
    (0x5a51983c7d66607b, OptProfile::WideLoads),                // cs 0.160 -> 0.146 ms (-0.014 ms, -8.7%; Exp 13B)
    (0xd6dba265fd10bc2b, OptProfile::AggressiveSinkRematWide),  // cs 0.079 -> 0.066 ms (-0.013 ms, -16.2%; Exp 13B)
    (0x7a071f906f98311b, OptProfile::WideLoads),                // cs 0.458 -> 0.445 ms (-0.013 ms, -2.8%; Exp 13B)
    (0x407e2119439e40e1, OptProfile::WideLoads),                // cs* 0.310 -> 0.156 ms (-0.154 ms, -50%; Sweep 2 verified)
    (0x9be0368502fe75a0, OptProfile::WideLoads),                // cs* 0.123 -> 0.068 ms (-0.055 ms, -45%; Sweep 2 verified)
    (0xb6df66af105d8b2d, OptProfile::LoopOnlyDescWide),         // cs* 0.135 -> 0.097 ms (-0.038 ms, -28%; Sweep 2 verified)
    (0xbba90b2f0ff2eada, OptProfile::LoopOnlyDescWide),         // cs 0.756 -> 0.727 ms (-0.029 ms, -3.8%; Sweep 2 verified)
    (0x5b6eed17c131f881, OptProfile::NoHoistWide),              // cs* 0.196 -> 0.170 ms (-0.026 ms, -13.3%; Sweep 2 verified)
    (0x231d2daa66789312, OptProfile::LoopOnlyDescWide),         // cs 0.137 -> 0.128 ms (-0.009 ms, -6.6%; Sweep 2 verified)
    (0xd9978c76c746d809, OptProfile::WideLoads),                // cs 0.129 -> 0.120 ms (-0.009 ms, -7.0%; Sweep 2 verified)
    (0x9a6eb0b35e956927, OptProfile::LoopOnlyDescWide),         // cs 0.091 -> 0.084 ms (-0.007 ms, -7.7%; Sweep 2 verified)

    // --- Verified Pixel & Paired Mesh Shader Winners ---
    (0x48e74d16cbfa45e3, OptProfile::BalancedRematWide),        // ps 1.490 -> 1.357 ms (-0.016 ms vs Balanced; Exp 13B)
    (0xa944b2f732760372, OptProfile::BalancedRematWide),        // ps sibling of 48e74d16 (0.222 ms, identical CFG/ABI)
    (0xe5a6ec7657990b89, OptProfile::NoHoistWide),              // ps 0.350 -> 0.338 ms (-0.012 ms, -3.4%; Sweep 2 verified)
    (0x21e71a8255a23fba, OptProfile::NoHoist),                  // ps 0.595 -> 0.545 ms (-0.050 ms, -8.4%)
    (0x94d281151ca58b4f, OptProfile::LoopOnlyDescWide),         // ps 0.518 -> 0.481 ms (-0.037 ms, -7.1%; Exp 13B)
    (0xef5409053e14aa82, OptProfile::LoopOnlyDescWide),         // ms paired with 94d281151ca58b4f
    (0x6695d7f5e3f6d351, OptProfile::WideLoads),                // ps 0.394 -> 0.362 ms (-0.032 ms, -8.1%; 370 scalar loads)
    (0x818a9a0ec6a53abb, OptProfile::AggressiveSinkRemat),      // ps 0.120 -> 0.110 ms (-0.010 ms, -8.3%)
    (0x093c64546c55554e, OptProfile::AggressiveSinkRemat),      // ms paired with 818a9a0ec6a53abb
    (0x78a7a69c077ecfdc, OptProfile::BalancedSinkRemat),        // ps 0.234 -> 0.211 ms (-0.023 ms, -9.8%)
    (0xb36c288fccc767b0, OptProfile::BalancedSinkRemat),        // ps 0.071 -> 0.053 ms (-0.018 ms, -25.4%)
    (0x3488a0567a9d10df, OptProfile::WideLoads),                // ps 0.043 -> 0.027 ms (-0.016 ms, -38.3%; Exp 13B)
    (0x8fc72d8fa74c12f0, OptProfile::WideLoads),                // ms paired with 3488a0567a9d10df
    (0xa0f0a3c97bd2074d, OptProfile::NoHoistWide),              // ps 0.038 -> 0.022 ms (-0.016 ms, -41.4%; Exp 13B)
    (0x4ee6e34d8e008c63, OptProfile::NoHoistWide),              // ms paired with a0f0a3c97bd2074d
    (0x398971d1222d8f95, OptProfile::Aggressive),               // ps 0.120 -> 0.108 ms (-0.012 ms, -10.0%)
    (0x1cd9bc634417a981, OptProfile::BalancedRemat),            // ps 0.375 -> 0.345 ms (-0.030 ms)
    (0x3711fdad456538a1, OptProfile::RematOnly),                // ps 0.134 -> 0.121 ms (-0.013 ms, -9.7%)
    (0xea2eadde55090b27, OptProfile::RematOnly),                // ms paired with 3711fdad456538a1

    // --- Loop 9 + Loop 11 Tour-Explosion Verified WideLoads / Aggressive Winners (RTX 3080 Ti 1440p) ---
    (0x776d835da5ffa646, OptProfile::AggressiveSinkRematWide),  // cs -22.8% heavy / -26.7% normal vs WideLoads (949 -> 696 us/st)
    (0xc7feccae4e01e454, OptProfile::AggressiveSinkRematWide),  // cs -27.2%..-42.9% normal vs WideLoads
    (0x8bbcbda6008eaa37, OptProfile::AggressiveSinkRematWide),  // cs -15.4% heavy / -28.4% normal vs WideLoads
    (0x0a2ea81ca59d6510, OptProfile::WideLoads),                // ms paired with 19acd330dacc8f32 (-12.1%/draw)
    (0x19acd330dacc8f32, OptProfile::WideLoads),                // ps 24.8 -> 21.8 us/draw (-12.1%)

    // --- Loop 9 + Loop 11 Verified Reg-Pressure Heavyweights (NoHoistWide / BalancedSinkRematWide / AggressiveSinkRematWide) ---
    (0x660814153af43185, OptProfile::NoHoistWide),              // cs #1 shader: 246.7 -> 236.5 us/st heavy (-4.1%, -0.30 ms/f vs BalancedSinkRematWide)
    (0xf8f50ab85e7b10bb, OptProfile::AggressiveSinkRematWide),  // cs (cmpQ) #2 shader: 1196 -> 1042..1091 us/st (-8.8%..-12.9% vs Balanced, -0.154 ms/f)
    (0xc9da71da40af2e28, OptProfile::BalancedSinkRematWide),    // cs (cmpQ) 0.615 -> 0.546 ms/f (-0.068 ms, -9.6%/disp; NoHoistWide regressed +55% normal)
    (0x90fe2f65e9e589b5, OptProfile::AggressiveSinkRematWide),  // cs (cmpQ) 83.2 -> 54.2 us/st (-34.9% vs WideLoads, -0.074 ms/f)
    (0x7842e2ce8ccd9280, OptProfile::NoHoistWide),              // cs 220.3 -> 209.1 us/st heavy (-5.1% vs BalancedSinkRematWide)
    (0x481d8caa494c661c, OptProfile::BalancedSinkRematWide),    // cs 0.263 -> 0.225 ms/f (-0.038 ms, -14.4%/disp)
    (0x919d6cf07d39b9f8, OptProfile::NoHoistWide),              // cs 85.6 -> 81.5 us/st heavy (-4.8% vs BalancedSinkRematWide)
    (0xa53a7977fe762268, OptProfile::BalancedSinkRematWide),    // cs 0.204 -> 0.188 ms/f (-0.016 ms, -6.4%/disp)
    (0xbc6ca78d5425c179, OptProfile::BalancedSinkRematWide),    // cs 942.7 -> 918.5 us/disp (-2.6%)
    (0xcd5aaf9ca7c2d8ee, OptProfile::BalancedSinkRematWide),    // cs (cmpQ) 0.063 -> 0.053 ms/f (-4.9%/disp)
    (0x5a85914b4dbf77fa, OptProfile::BalancedSinkRematWide),    // ps 0.396 -> 0.337 ms/f (-0.060 ms w/ afa8b72f)
    (0xafa8b72f7a6e0236, OptProfile::BalancedSinkRematWide),    // ms paired with 5a85914b4dbf77fa (-3.9%/draw)
    (0x51143b3b48a006c2, OptProfile::BalancedSinkRematWide),    // ms paired with 5a85914b4dbf77fa (0.352 -> 0.322 ms, -4.3%/draw)
    (0xa76402b7158613cf, OptProfile::BalancedSinkRematWide),    // cs 0.224 -> 0.181 ms/f (-0.044 ms, -6.0%/disp)
    (0x87df99711607dd60, OptProfile::AggressiveSinkRematWide),  // cs fog gather class 19: 974.6 -> 799.2 us/st (-18.0% vs WideLoads, -0.087 ms/f)
    (0x915ed81ea580a276, OptProfile::AggressiveSinkRematWide),  // cs fog gather class 3: -3.5% heavy / -24.0%..-31.3% normal vs BalancedSinkRematWide
    (0xb8ca32a6899b87fb, OptProfile::BalancedSinkRematWide),    // ps coastal/city G-buffer (59.8 -> 52.8 us, -11.7%/draw)

    // --- Wave 2 Loop 9 Verified Tour-Explosion Winners (RTX 3080 Ti 1440p, 2-sweep cross-checked) ---
    (0x5e3dd99e0f067aee, OptProfile::AggressiveSinkRematWide),  // cs 46.0 -> 33.0..35.8 us/st heavy (-22%..-28%)
    (0x5929399907657ce3, OptProfile::AggressiveSinkRematWide),  // ps 52.2 -> 43.8 us/st w/ afa8b72f (-16.1% heavy)
    (0xc1d64482b14e4034, OptProfile::AggressiveSinkRematWide),  // vs paired w/ 34b1a6c4 (-32.0% heavy)
    (0x34b1a6c42a5041a5, OptProfile::AggressiveSinkRematWide),  // ps 24.5 -> 16.7 us/st heavy (-32.0% in S1 & S2)
    (0xed734c953c0eac78, OptProfile::AggressiveSinkRematWide),  // vs paired w/ 6a17862d (-5.7%..-7.0% heavy)
    (0x6a17862db2c70793, OptProfile::AggressiveSinkRematWide),  // ps 7.3 -> 6.8 us/st heavy (-5.7%..-7.0%)
    (0x2561af9577c47289, OptProfile::AggressiveSinkRematWide),  // cs 9.9 -> 8.6..8.8 us/st heavy (-11.9%..-13.7%)
    (0x56a84ca73fca9a9c, OptProfile::AggressiveSinkRematWide),  // ms paired w/ 02ff1207 (-7%..-35% normal)
    (0x02ff12078399abd9, OptProfile::AggressiveSinkRematWide),  // ps 62.0 -> 40.1..60.2 us/st normal
    (0x940c2635dc1312f4, OptProfile::AggressiveSinkRematWide),  // cs 257.2 -> 234.0 us/st normal (-9.0%)
    (0x42b6510162772158, OptProfile::AggressiveSinkRematWide),  // ms paired w/ 2932083e (-3.5%..-12.5% heavy)
    (0x2932083e85355dab, OptProfile::AggressiveSinkRematWide),  // ps 53.2 -> 46.5..51.3 us/st heavy
    (0xdf4b2c7798c14c90, OptProfile::AggressiveSinkRematWide),  // ms paired w/ d9fcb8a4 (-17%..-35% normal)
    (0xd9fcb8a4425fc59b, OptProfile::AggressiveSinkRematWide),  // ps 13.4 -> 8.8..11.1 us/st normal
    (0x8c8f0165ddd5199d, OptProfile::BalancedSinkRematWide),    // ms paired w/ 4cde9067 (-15.2% heavy)
    (0x4cde906781d9b043, OptProfile::BalancedSinkRematWide),    // ps 6.3 -> 5.4 us/st heavy (-15.2%)
    (0x2dc364df5d3278b8, OptProfile::BalancedSinkRematWide),    // cs -8.6% heavy / -19.5% normal (beats Auto & Agg)
    (0x31d703207b51549a, OptProfile::BalancedSinkRematWide),    // cs -7.0% heavy / -30.8% normal (beats Auto & Agg)
    (0x321d411b20a35ef9, OptProfile::BalancedSinkRematWide),    // ms paired w/ 4e1ca500 (-25.2% normal)
    (0x4e1ca5001eccbd27, OptProfile::BalancedSinkRematWide),    // ps 17.7 -> 13.3 us/st normal (-25.2%)
    (0xff2afa5e9a460ff0, OptProfile::BalancedSinkRematWide),    // ms paired w/ 3084ebdc (-13.7% normal)
    (0x3084ebdc38f9b9ec, OptProfile::BalancedSinkRematWide),    // ps 11.7 -> 10.1 us/st normal (-13.7%)

    // --- Explicit Standard Pins (prevent Auto Balanced heuristic from hurting hot-loop shaders) ---
    (0xbad01f53f53248e5, OptProfile::Standard),                 // cs keep Standard over Balanced (0.264 vs 0.296 ms)
    (0x117143a278e9a631, OptProfile::Standard),                 // cs keep Standard over Balanced (0.318 vs 0.351 ms)
    (0x6318f669e4f17d65, OptProfile::Standard),                 // ps keep Standard over Balanced (1.082 vs 1.619 ms)
    (0x1af4a50c7fb40c97, OptProfile::Standard),                 // ps keep Standard over Balanced (1.072 vs 1.145 ms)
    (0x8cb27ccf2d50c606, OptProfile::Standard),                 // cs keep Standard
    (0x982f3cccd5c04294, OptProfile::Standard),                 // cs keep Standard
    (0x488b12f581b37bfc, OptProfile::Standard),                 // cs keep Standard
]
