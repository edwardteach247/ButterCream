// 58eaf4a171102e0a, compute: CS_DenoiseSpatialSeparableY (vertical RT directional sun shadow denoiser).
// Adapted from `55-larp-lite` (oplite/Larp-Lite), GPL-3.0-or-later.
// ButterCream fixes:
// - Includes `view_heap_layout.hlsli` and replaces hardcoded HEAP_VIEW_SLOT/NULL_SLOT with
//   HEAP_VIEW_SLOT/NULL_SLOT so 1M and 2M descriptor heaps match `descriptor::host`.
// - Replaces the non-atomic RWBuffer<float4> RMW on R32_UINT tile buffer table0+0x780 (1920u)
//   with `InterlockedOr` on RWBuffer<uint> (matching 191ecaed66eea3b1.compute.hlsl:135) so
//   four 8x8 sub-tiles cannot race when setting bit 14 (0x4000u) for `tl_pbr_sun`.

#include "view_heap_layout.hlsli"
static precise bool _1079;

ByteAddressBuffer _27 : register(t252, space1);
ByteAddressBuffer _31 : register(t253, space1);
cbuffer _35_37 : register(b0, space0)
{
    float4 _37_m0[2] : packoffset(c0);
};

SamplerState _40 : register(s0, space0);

ByteAddressBuffer heap_ByteAddressBuffer(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<uint> heap_RWBuffer_uint(uint i) { RWBuffer<uint> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_RWTexture2D_float4(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_Texture2D_float4(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }

static precise uint3 gl_WorkGroupID;
static uint gl_LocalInvocationIndex;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint gl_LocalInvocationIndex : SV_GroupIndex;
};

groupshared uint _44[41];

void comp_main()
{
    uint qb_ = WaveGetLaneIndex() & 4294967292u;
    uint qb1_ = qb_ | 1u;
    uint qb2_ = qb_ | 2u;
    uint xp_ = 0u;
    precise uint _68 = select(WaveActiveAnyTrue(gl_LocalInvocationIndex == 0u), 0u, 32u);
    precise uint _74 = _68 + WaveGetLaneIndex();
    precise uint4 _86 = asuint(_37_m0[1u + asuint(_37_m0[1u]).z]);
    precise uint _87 = _86.y;
    precise uint _89 = (gl_WorkGroupID.x << 3u) + ((_68 + WaveGetLaneIndex()) % 8u);
    precise uint _91 = (gl_WorkGroupID.y << 3u) + ((_74 / 8u) % 8u);
    precise float _94 = 0.5f + float(_89);
    precise float _96 = 0.5f + float(_91);
    precise uint _108 = asuint(asfloat(_27.Load<uint>(min(((_87 >> 5u) << 2u), 2147483584u))));
    precise bool _111 = (_108 >> 31u) != 0u;
    precise uint _116 = min((select(_111, HEAP_VIEW_SLOT, _108)), NULL_SLOT);
    precise uint _129 = select(_111, (_108 << 4u), asuint(asfloat(_31.Load<uint>(min((min(_108, 2097151u) << 2u), 2147483584u)))));
    precise uint _130 = 76u + _129;
    precise uint _139 = 80u + _129;
    precise float _148 = asfloat(heap_ByteAddressBuffer(_116).Load<uint>(min((select((_130 < _129), 76u, _130)), 2147483584u))) * _94;
    precise uint _149 = asuint(_148);
    precise float _150 = asfloat(heap_ByteAddressBuffer(_116).Load<uint>(min((select((_139 < _129), 80u, _139)), 2147483584u))) * _96;
    precise uint _151 = asuint(_150);
    precise bool _152 = 0.0f > _148;
    precise bool _154 = 1.0f <= _148;
    precise bool _156 = 0.0f > _150;
    precise bool _157 = 1.0f <= _150;
    precise uint _158 = _86.x;
    precise uint _161 = (_74 >> 6u) << 1u;
    precise uint _162 = _74 & 63u;
    precise bool _168 = select(_157, false, (select(_156, false, (select(_154, false, (!_152))))));
    precise float4 _183 = heap_Texture2D_float4(min(asuint(asfloat(_27.Load<uint>(min((((_158 + 1664u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT)).Load(int3(uint2(_89, _91), 0u));
    precise uint _205 = min(asuint(asfloat(_27.Load<uint>(min((((_87 + 64u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT);
    precise uint _212 = select(_168, asuint(heap_Texture2D_float4(_205).Load(int3(uint2(_89, _91), 0u)).x), 0u);
    precise uint _227 = qb_;
    precise float _237 = asfloat(WaveReadLaneAt(_149, qb_));
    precise float _238 = asfloat(WaveReadLaneAt(_151, qb_));
    precise float _243 = asfloat(WaveReadLaneAt(_149, qb1_)) - _237;
    precise float _244 = asfloat(WaveReadLaneAt(_149, qb2_)) - _237;
    precise float _245 = asfloat(WaveReadLaneAt(_151, qb1_)) - _238;
    precise float _246 = asfloat(WaveReadLaneAt(_151, qb2_)) - _238;
    precise uint _266 = asuint(asfloat(_27.Load<uint>(min((((_87 + 192u) >> 5u) << 2u), 2147483584u))));
    precise bool _268 = (_266 >> 31u) != 0u;
    precise uint _271 = select(_268, (_266 << 4u), 0u);
    precise uint _272 = min((select(_268, HEAP_VIEW_SLOT, _266)), NULL_SLOT);
    precise uint _277 = min((_271 + 128u), 2147483584u);
    precise float3 _288 = asfloat(heap_ByteAddressBuffer(_272).Load3(_277).xyz);
    precise uint _295 = min((_271 + 144u), 2147483584u);
    precise float3 _305 = asfloat(heap_ByteAddressBuffer(_272).Load3(_295).xyz);
    precise float _309 = asfloat(select(_168, asuint(_183.y), 0u));
    precise float _310 = 255.0f * _309;
    precise float _312 = select(_168, _310, _148);
    precise uint _313 = asuint(_312);
    precise float _314 = asfloat(select(_168, asuint(_183.z), 0u));
    precise float _315 = 255.0f * _314;
    precise float _316 = select(_168, _315, _150);
    precise uint _317 = asuint(_316);
    precise float _318 = asfloat(select(_168, asuint(_183.w), 0u));
    precise float _319 = 255.0f * _318;
    precise float _320 = select(_168, _319, _309);
    precise uint _327 = select(_168, uint(_320), asuint(_320));
    precise uint _330 = select(_168, (((select(_168, uint(_316), _317)) << 8u) | (select(_168, uint(_312), _313))), _313);
    precise uint _337 = select(_168, (4095u & _330), _313);
    precise uint _341 = select(_168, (((select(_168, ((_327 << 16u) | _330), _317)) >> 12u) & 4095u), _317);
    precise float _343 = asfloat(_337);
    precise float _346 = asfloat(_341);
    precise float _348 = 0.00024420025874860584735870361328125f * (select(_168, float(_337), _343));
    precise float _351 = 0.00024420025874860584735870361328125f * (select(_168, float(_341), _346));
    precise float _353 = (select(_168, _348, _343)) * 2.0f;
    precise float _355 = _353 + (-1.0f);
    precise float _357 = select(_168, _355, 0.0f);
    precise float _358 = (select(_168, _351, _346)) * 2.0f;
    precise float _359 = _358 + (-1.0f);
    precise float _360 = select(_168, _359, 0.0f);
    precise float _362 = 1.0f - abs(_357);
    precise float _363 = asfloat(_327);
    precise float _367 = (select(_168, _362, _363)) - abs(_360);
    precise float _368 = select(_168, _367, _363);
    precise float _369 = (-0.0f) - _368;
    precise float _378 = select(_168, saturate(select(((asuint(_369) & 2147483647u) == 0u), _369, max(_369, _369))), _314);
    precise float _380 = (-0.0f) - _378;
    precise float _384 = _360 + (select(_168, (select((and((0.0f <= _360), _168)), _380, _378)), _318));
    precise float _385 = select(_168, _384, _346);
    precise float _389 = _385 * _385;
    precise float _391 = _357 + (select(_168, (select((and((0.0f <= _357), _168)), _380, _378)), _314));
    precise float _392 = select(_168, _391, _343);
    precise float _393 = _392 * _392;
    precise float _394 = _393 + (select(_168, _389, _318));
    precise float _396 = _368 * _368;
    precise float _397 = _396 + (select(_168, _394, _318));
    precise float _400 = select(_168, rsqrt(select(_168, _397, _318)), 0.0f);
    precise float _401 = _385 * _400;
    precise float _402 = select(_168, _401, _314);
    precise float _404 = _392 * _400;
    precise float _405 = select(_168, _404, 0.0f);
    precise float _406 = _368 * _400;
    precise float _407 = select(_168, _406, 0.0f);
    precise float _408 = _288.y * _402;
    precise float _410 = _305.y * _402;
    precise float _412 = _288.x * _405;
    precise float _413 = _412 + (select(_168, _408, _343));
    precise float _415 = _305.x * _405;
    precise float _416 = _415 + (select(_168, _410, _346));
    precise float _418 = _288.z * _407;
    precise float _419 = _418 + (select(_168, _413, _343));
    precise float _421 = _305.z * _407;
    precise float _422 = _421 + (select(_168, _416, _346));
    precise float _424 = abs(select(_168, _419, _343));
    precise float _425 = 1.0f - _424;
    precise float _427 = _424 * _424;
    precise float _428 = select(_168, _427, _363);
    precise float _429 = (-0.0f) - _424;
    precise float _430 = 0.212114393711090087890625f * _429;
    precise float _432 = _430 + 1.570728778839111328125f;
    precise float _435 = abs(select(_168, _422, _346));
    precise float _436 = (-0.0f) - _435;
    precise float _437 = 0.212114393711090087890625f * _436;
    precise float _438 = _437 + 1.570728778839111328125f;
    precise float _440 = _435 * _435;
    precise float _441 = select(_168, _440, 0.0f);
    precise float _442 = 1.0f - _435;
    precise float _443 = select(_168, _442, 0.0f);
    precise float _444 = _424 * _428;
    precise float _445 = select(_168, _444, _318);
    precise float _447 = 0.074261002242565155029296875f * _428;
    precise float _449 = _447 + (select(_168, _432, 0.0f));
    precise float _450 = select(_168, _449, 0.0f);
    precise float _452 = select(_168, sqrt(select(_168, _425, 0.0f)), 0.0f);
    precise float _453 = _435 * _441;
    precise float _455 = 0.074261002242565155029296875f * _441;
    precise float _456 = _455 + (select(_168, _438, 0.0f));
    precise float _457 = select(_168, _456, 0.0f);
    precise float _458 = (-0.0f) - _445;
    precise float _459 = 0.0187292993068695068359375f * _458;
    precise float _461 = _459 + _450;
    precise float _465 = (-0.0f) - (select(_168, _453, _346));
    precise float _466 = 0.0187292993068695068359375f * _465;
    precise float _467 = _466 + _457;
    precise float _469 = _452 * (select(_168, _461, _343));
    precise float _471 = (select(_168, sqrt(_443), _363)) * (select(_168, _467, _346));
    precise float _473 = asfloat(select(_168, asuint(heap_Texture2D_float4(min(asuint(asfloat(_27.Load<uint>(min((((_87 + 32u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT)).SampleGrad(_40, float2(_148, _150), float2(_243, _245), float2(_244, _246)).x), 0u));
    precise float _474 = 48.0f * _473;
    precise float _476 = select(_168, _474, _363);
    precise float _477 = 0.636619746685028076171875f * (select(_168, _469, _343));
    precise float _480 = 0.636619746685028076171875f * (select(_168, _471, _346));
    precise float _482 = _476 * (select(_168, _477, _343));
    precise float _483 = select(_168, _482, _343);
    precise float _484 = _476 * (select(_168, _480, _346));
    precise float _485 = select(_168, _484, _346);
    precise float _486 = (-0.0f) - _485;
    precise float _487 = _474 + _486;
    precise float _488 = select(_168, _487, _363);
    precise float _490 = (-0.0f) - _483;
    precise float _491 = _474 + _490;
    precise float _492 = select(_168, _491, _473);
    precise uint _493 = asuint(_492);
    precise float _494 = 0.25f * _488;
    precise float _496 = _494 + _485;
    precise float _497 = select(_168, _496, _346);
    precise uint _498 = asuint(_497);
    precise float _499 = 0.25f * _492;
    precise float _500 = _499 + _483;
    precise float _501 = select(_168, _500, _343);
    precise uint _502 = asuint(_501);
    precise bool _503 = 0.5f > _497;
    precise bool _506 = or(_157, (or(_156, (or(_154, _152)))));
    precise uint _526;
    precise uint _527;
    precise uint _528;
    precise bool c10_ = select(_503, _506, true);
    if (c10_)
    {
        _526 = asuint(_488);
        _527 = asuint(_402);
        _528 = asuint(_445);
    }
    else
    {
        { precise float4 v1_ = asfloat(_212).xxxx; precise uint2 i1_ = uint2(_89, _91); heap_RWTexture2D_float4(min(asuint(asfloat(_27.Load<uint>(min((((_87 + 160u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT))[i1_] = v1_; }
        _526 = _212;
        _527 = _212;
        _528 = _212;
    }
    precise uint _531 = min((_271 + 160u), 2147483584u);
    precise float3 _541 = asfloat(heap_ByteAddressBuffer(_272).Load3(_531).xyz);
    precise uint _545 = 8u + _129;
    precise uint _553 = 12u + _129;
    precise bool _561 = select(_503, false, _168);
    precise uint _563 = 1111490560u | _498;
    precise float _569 = asfloat(_526);
    precise float _570 = select(_561, (select(((_563 & 2147483647u) == 0u), asfloat(_563), min(48.0f, _497))), _569);
    precise float _575 = select(_561, float(_212 & 255u), _452);
    precise uint _579 = select(_561, ((_212 >> 8u) & 15u), _212);
    precise float _582 = 0.0039215688593685626983642578125f * _575;
    precise float _586 = select(_561, (select((_575 == 0.0f), 0.0f, _582)), _452);
    precise float _596 = select(_561, saturate(select(((asuint(_570) & 2147483647u) == 0u), _570, max(_570, _570))), asfloat(_528));
    precise uint _597 = asuint(_596);
    precise float _600 = select(_561, float(_579 & 255u), 0.0f);
    precise uint _601 = asuint(_600);
    precise float _602 = _600 * _596;
    precise bool _604 = _596 == 0.0f;
    precise uint _608 = asuint(select(_561, (select((or((_600 == 0.0f), _604)), 0.0f, _602)), 0.0f));
    precise uint _619 = min(asuint(asfloat(_27.Load<uint>(min((((_87 + 96u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT);
    precise float _627 = asfloat(_527);
    precise float _628 = _541.y * _627;
    precise float _630 = asfloat(heap_ByteAddressBuffer(_116).Load<uint>(min((select((_553 < _129), 12u, _553)), 2147483584u))) + 1.0f;
    precise float _631 = select(_561, _630, _627);
    precise float _632 = _541.x * _405;
    precise float _633 = _632 + (select(_561, _628, _450));
    precise float _635 = _541.z * _407;
    precise float _636 = _635 + (select(_561, _633, _450));
    precise float _637 = select(_561, _636, _450);
    precise float _640 = 1.0f - abs(_637);
    precise float _643 = _631 - asfloat(select(_561, asuint(heap_Texture2D_float4(_619).Load(int3(uint2(_89, _91), 0u)).x), _493));
    precise float _650 = 1.0f / (select(_561, _643, _405));
    precise float _652 = _586 * _586;
    precise float _653 = select(_561, _652, _405);
    precise uint _655 = select(_561, uint(int(select(_561, ceil(_570), _441))), asuint(_586));
    precise float _659 = select(_561, mad(select(_561, _640, _443), 0.0043750000186264514923095703125f, 0.000624999986030161380767822265625f), _441);
    precise uint _662 = select(_561, (select((and((!(4.0f > _570)), _561)), (select(_561, (select((and((16.0f > _570), _561)), 2u, 3u)), _493)), 1u)), 0u);
    precise float _663 = _653 * _596;
    precise uint _668 = asuint(select(_561, (select((or((_653 == 0.0f), _604)), 0.0f, _663)), _405));
    precise float _669 = abs(asfloat(heap_ByteAddressBuffer(_116).Load<uint>(min((select((_545 < _129), 8u, _545)), 2147483584u))));
    precise float _670 = abs(select(_561, _650, _457));
    precise float _671 = _669 * _670;
    precise bool _672 = _669 == 0.0f;
    precise float _676 = select(_561, (select((or(_672, (_670 == 0.0f))), 0.0f, _671)), _457);
    precise bool _678 = or(_503, _506);
    precise uint _802;
    precise uint _803;
    precise uint _804;
    precise uint _805;
    precise uint _806;
    precise bool c11_ = select((int(_662) < int(_655)), _678, true);
    if (c11_)
    {
        _802 = _597;
        _803 = _668;
        _804 = asuint(_637);
        _805 = _601;
        _806 = _608;
    }
    else
    {
        precise uint _687;
        precise uint _683;
        precise uint _685;
        precise uint _689;
        precise uint _691;
        precise bool _1078;
        precise uint _680 = 0u;
        precise uint _682 = _597;
        precise uint _684 = _668;
        precise uint _686 = _662;
        precise uint _688 = _601;
        precise uint _690 = _608;
        precise uint _692;
        precise float _701;
        precise float _703;
        precise uint _704;
        precise float _713;
        precise bool _716;
        [loop] for (;;)
        {
            _692 = _91 - _686;
            precise float _693 = float(int(_686));
            precise float _697 = _693 * _659;
            _701 = select((or((_693 == 0.0f), (_659 == 0.0f))), 0.0f, _697);
            precise float _702 = _570 - _693;
            _703 = saturate(_702);
            _704 = asuint(_703);
            precise float _705 = _631 - heap_Texture2D_float4(_619).Load(int3(uint2(_89, _692), 0u)).x;
            precise float _706 = 1.0f / _705;
            precise float _707 = abs(_706);
            precise float _708 = _669 * _707;
            precise float _712 = 1.0f / (select((or(_672, (_707 == 0.0f))), 0.0f, _708));
            _713 = (-0.0f) - _676;
            _716 = abs(mad(_713, _712, 1.0f)) < _701;
            precise uint _749;
            precise uint _750;
            precise uint _751;
            precise uint _752;
            precise bool c12_ = _716;
            if (c12_)
            {
                precise uint _720 = asuint(heap_Texture2D_float4(_205).Load(int3(uint2(_89, _692), 0u)).x);
                precise float _722 = _703 + asfloat(_682);
                precise float _725 = float(_720 & 255u);
                precise float _728 = 0.0039215688593685626983642578125f * _725;
                precise float _730 = select((_725 == 0.0f), 0.0f, _728);
                precise float _732 = float(((_720 >> 8u) & 15u) & 255u);
                precise float _734 = _730 * _730;
                precise uint _740 = asuint(_732) | _688;
                _749 = asuint(_722);
                _750 = asuint(mad(_734, _703, asfloat(_684)));
                _751 = asuint(select(((_740 & 2147483647u) == 0u), asfloat(_740), min(_732, asfloat(_688))));
                _752 = asuint(mad(_732, _703, asfloat(_690)));
            }
            else
            {
                _749 = _682;
                _750 = _684;
                _751 = _688;
                _752 = _690;
            }
            precise uint _753 = _686 + _91;
            precise float _757 = _631 - heap_Texture2D_float4(_619).Load(int3(uint2(_89, _753), 0u)).x;
            precise float _758 = 1.0f / _757;
            precise float _759 = abs(_758);
            precise float _760 = _669 * _759;
            precise float _764 = 1.0f / (select((or(_672, (_759 == 0.0f))), 0.0f, _760));
            precise bool c13_ = abs(mad(_713, _764, 1.0f)) < _701;
            if (c13_)
            {
                precise uint _771 = asuint(heap_Texture2D_float4(_205).Load(int3(uint2(_89, _753), 0u)).x);
                precise float _773 = asfloat(_749) + _703;
                precise float _776 = float(_771 & 255u);
                precise float _779 = 0.0039215688593685626983642578125f * _776;
                precise float _781 = select((_776 == 0.0f), 0.0f, _779);
                precise float _783 = float(((_771 >> 8u) & 15u) & 255u);
                precise float _785 = _781 * _781;
                precise uint _791 = asuint(_783) | _751;
                _683 = asuint(_773);
                _685 = asuint(mad(_785, _703, asfloat(_750)));
                _689 = asuint(select(((_791 & 2147483647u) == 0u), asfloat(_791), min(_783, asfloat(_751))));
                _691 = asuint(mad(_783, _703, asfloat(_752)));
            }
            else
            {
                _683 = _749;
                _685 = _750;
                _689 = _751;
                _691 = _752;
            }
            _687 = _686 + _662;
            precise bool c14_ = int(_687) >= int(_655);
            if (c14_)
            {
                _1078 = false;
                break;
            }
            else
            {
                precise uint _681 = _680 + 1u;
                precise bool c15_ = _681 < 4096u;
                if (c15_)
                {
                    _680 = _681;
                    _682 = _683;
                    _684 = _685;
                    _686 = _687;
                    _688 = _689;
                    _690 = _691;
                    continue;
                }
                else
                {
                    _1078 = true;
            return;
                    break;
                }
            }
        }
        _802 = _683;
        _803 = _685;
        _804 = _704;
        _805 = _689;
        _806 = _691;
    }
    precise float _807 = asfloat(_802);
    precise float _808 = 1.0f / _807;
    precise float _809 = select(_561, _808, _569);
    precise uint _810 = asuint(_809);
    precise uint _814 = _161 + 2u;
    precise uint _815 = _162 >> 5u;
    { precise uint v6_ = WaveActiveBallot(_561).x; _44[_814 + _815] = v6_; }
    GroupMemoryBarrierWithGroupSync();
    precise uint _818 = _814 + 1u;
    precise uint _824 = firstbitlow(_44[_818]);
    precise float _830 = asfloat(_803);
    precise float _831 = _809 * _830;
    precise bool _832 = _809 == 0.0f;
    precise uint _837 = asuint(select(_561, (select((or(_832, (_830 == 0.0f))), 0.0f, _831)), _627));
    precise float _838 = asfloat(_806);
    precise float _839 = _809 * _838;
    precise float _843 = asfloat(_804);
    precise bool _846 = and((0.0f < _807), _561);
    precise uint _848 = select(_561, (select(_846, _837, _803)), _810);
    precise uint _849 = select(_846, asuint(select(_561, (select((or(_832, (_838 == 0.0f))), 0.0f, _839)), _843)), _806);
    precise float _851 = asfloat(_805);
    precise bool c17_ = _162 == (select((_44[_814] != 0u), firstbitlow(_44[_814]), (select((_44[_818] == 0u), _824, (_824 + 32u)))));
    if (c17_)
    {
        { precise uint v7_ = _848; _44[_161] = v7_; }
    }
    GroupMemoryBarrierWithGroupSync();
    precise uint _856 = _44[_161];
    GroupMemoryBarrierWithGroupSync();
    precise float _858 = asfloat(_848);
    precise uint _863 = _161 + 4u;
    { precise uint v8_ = WaveActiveBallot(select((asfloat(_856) == _858), false, _561)).x; _44[_863 + _815] = v8_; }
    GroupMemoryBarrierWithGroupSync();
    precise uint _1002;
    precise uint _1003;
    precise uint _1004;
    precise bool c18_ = (countbits(_44[_863]) + countbits(_44[_863 + 1u])) != 0u;
    if (c18_)
    {
        precise uint _882 = select(_561, countbits(select((_162 >= 32u), 4294967295u, ((1u << (_162 & 31u)) - 1u))), _212);
        precise float _890 = select(_561, (select((((_502 | _498) & 2147483647u) == 0u), asfloat(_502 & _498), max(_501, _497))), _501);
        precise uint _894 = _161 + 6u;
        { precise uint v9_ = WaveActiveBallot(_561).x; _44[_894 + _815] = v9_; }
        GroupMemoryBarrierWithGroupSync();
        precise uint _897 = _894 + 1u;
        precise uint _903 = firstbitlow(_44[_897]);
        precise uint _911 = select((_162 < 32u), 0u, (_162 - 32u));
        precise uint _919 = select(_561, (countbits(select((_911 >= 32u), 4294967295u, ((1u << (_911 & 31u)) - 1u))) + _882), _498);
        precise uint _1081;
        precise uint _1083;
        precise uint _1085;
        precise bool c19_ = select((3.0f < _890), (select(((select((_44[_894] != 0u), firstbitlow(_44[_894]), (select((_44[_897] == 0u), _903, (_903 + 32u))))) == _919), _678, true)), true);
        if (c19_)
        {
            _1081 = asuint(_890);
            _1083 = _919;
            _1085 = _882;
        }
        else
        {
            precise uint _925 = _89 >> 4u;
            precise uint _926 = _91 >> 4u;
            precise uint _943 = 128u & asuint(heap_Texture2D_float4(min(asuint(asfloat(_27.Load<uint>(min((((_87 + 128u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT)).Load(int3(uint2(_925, _926), 0u)).x);
            precise uint _1080;
            precise uint _1082;
            precise uint _1084;
            precise bool c20_ = 0u == _943;
            if (c20_)
            {
                precise uint _945 = 68u + _129;
                precise uint _954 = 72u + _129;
                precise uint _963 = uint(asfloat(heap_ByteAddressBuffer(_116).Load<uint>(min((select((_945 < _129), 68u, _945)), 2147483584u))));
                precise uint _969 = (WaveReadLaneFirst(_963) + 15u) >> 4u;
                precise uint _975 = ((_969 * _926) + _925) + ((((WaveReadLaneFirst(uint(asfloat(heap_ByteAddressBuffer(_116).Load<uint>(min((select((_954 < _129), 72u, _954)), 2147483584u))))) + 15u) >> 4u) * _969) << 1u);
                precise uint _986 = min(asuint(asfloat(_27.Load<uint>(min((((_158 + 1920u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT);
                precise uint _990 = min(_975, 134217727u);
                uint _994 = 0u;
                InterlockedOr(heap_RWBuffer_uint(_986)[_990], 16384u, _994);
                _1080 = _975;
                _1082 = _994;
                _1084 = _963;
            }
            else
            {
                _1080 = _925;
                _1082 = _926;
                _1084 = _943;
            }
            _1081 = _1080;
            _1083 = _1082;
            _1085 = _1084;
        }
        _1002 = _1081;
        _1003 = _1083;
        _1004 = _1085;
    }
    else
    {
        _1002 = _502;
        _1003 = _498;
        _1004 = _579;
    }
    precise float _1006 = asfloat(_1002);
    precise float _1009 = 0.5f + asfloat(select(_561, _849, _837));
    precise float _1011 = select(_561, _1009, asfloat(_1003));
    precise uint _1012 = asuint(_1011);
    precise float _1016 = select(_561, mad(255.0f, select(_561, sqrt(_858), _1006), 0.5f), _1006);
    precise uint _1017 = asuint(_1016);
    precise uint _1020 = select(_561, (select((and((0.0f == _851), _561)), 0u, (select(_561, uint(_1011), _1012)))), _1012);
    precise uint _1027 = ((select(_561, (select((15u < _1020), 15u, _1020)), _1012)) << 8u) | (select(_561, uint(_1016), _1017));
    precise bool c21_ = _561;
    if (c21_)
    {
        { precise float4 v3_ = float4(asfloat(select(_561, _1027, _1017)), asfloat(select(_561, _1027, _1012)), asfloat(select(_561, _1027, _1004)), asfloat(select(_561, _1027, _810))); precise uint2 i3_ = uint2(_89, _91); heap_RWTexture2D_float4(min(asuint(asfloat(_27.Load<uint>(min((((_87 + 160u) >> 5u) << 2u), 2147483584u)))), NULL_SLOT))[i3_] = v3_; }
    }
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    { precise uint3 v4_ = stage_input.gl_WorkGroupID; gl_WorkGroupID = v4_; }
    gl_LocalInvocationIndex = stage_input.gl_LocalInvocationIndex;
    comp_main();
}
