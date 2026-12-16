// One clustered light: the body of tl_main's light loop (console 0x1770-0x39cc). Textual include: it reads
// tl_main's locals and adds to dacc, tacc and sacc. L is the light, rb its record's byte offset.
{
#ifdef TL_SHEEN
#define WETL asfloat(asuint(wet) | zb)
#define M41L asfloat(asuint(m41) | zb)
#else
#define WETL wet
#define M41L m41
#endif
    uint4 r40 = ld4(lr, rb + 0x40u);
    float kr = ub(r40.w, 3) * K255;
    // The roughness terms (0x9a0 and, widened by the light, 0x17c8): one formula for both.
#ifdef TL_SHEEN
    // zb is 0 but not known to the compiler: terms of these values are made per light, not kept from before
    // the loop.
    const uint zb = rb >> 31;
    // The view and reflection vectors are made again from the camera ray (as in tl_main) rather than kept.
    const float vinvl = asfloat(asuint(vinv) | zb);
    const float3 Vr = float3(vinvl * r0, vinvl * r1, vinvl * r2);
    const float dvnl = 2.0f * mad(Vr.z, N.z, mad(Vr.x, N.x, Vr.y * N.y));
    const float3 R = float3(mad(vinvl, r0, -(dvnl * N.x)), mad(vinvl, r1, -(dvnl * N.y)), mad(vinvl, r2, -(dvnl * N.z)));
    const float rrl = asfloat(asuint(rr) | zb), nvl = asfloat(asuint(nv) | zb);
#else
    const float rrl = rr, nvl = nv;
#endif
    float rL = rrl;
    if (!(kr <= 0.0f)) rL = mad(kr, 1.0f - rrl, rrl);
    float aL = max(0.001f, rL * rL);
    float lamL = sqrt(mad(nvl * nvl, mad(-aL, aL, 1.0f), aL * aL));
    float lodS = saturate(asfloat(0x3f8b2164u) * (rL + asfloat(0xbda3d70au)));
    uint4 r00 = ld4(lr, rb), r10 = ld4(lr, rb + 0x10u), r20 = ld4(lr, rb + 0x20u);
    const float3 C = asfloat(r00.xyz);
    float3 D = float3(h_lo(r10.y), h_hi(r10.y), h_lo(r10.z));
    D = U3(D * rsqrt((D.y * D.y + D.x * D.x) + D.z * D.z));
    float3 T = float3(h_lo(r20.x), h_hi(r20.x), h_lo(r20.y));
    T = U3(T * rsqrt((T.z * T.z) + ((T.y * T.y) + (T.x * T.x))));
    const float s70 = U(h_lo(r20.w)), s77 = U(h_hi(r20.w));
    const float3 Bv = U3(float3(T.z * D.y - T.y * D.z, T.x * D.z - T.z * D.x, T.y * D.x - T.x * D.y));
    const float3 Lv = C - P;
    const float d2 = mad(Lv.z, Lv.z, mad(Lv.x, Lv.x, Lv.y * Lv.y));
    const float il = rsqrt(d2);
    const float dist = sqrt(d2);
    const float3 Ln = float3(il * Lv.x, il * Lv.y, il * Lv.z);
    const uint type = r10.z >> 30;
    const bool st1 = (stencil & 3u) == 1u;

    float vis = 0.0f;
    if ((r10.z & 0x20000u) == 0u || st1) {
        if (!(st1 && ((r10.z >> 26) & 1u) == 1u)) {
            float g = 1.0f;
            if (!flagA) {
                if (((r10.z >> 22) & 1u) == 1u) g = wet;
                if (((r10.z >> 23) & 1u) == 1u) g = 1.0f - WETL;
            }
            if (((r10.z >> 20) & 1u) == 1u) g = g * m41;
            float vv = ((r10.z >> 21) & 1u) == 1u ? g * (1.0f - M41L) : g;
            if ((r10.z & 0x1000000u) != 0u) {
                float cp = 1.0f;
                uint r3c = ld1(lr, rb + 60u);
                if (!(r3c < 0x1000000u)) {
                    uint n = r3c >> 24, k = 0u;
                    do {
                        float4 pl = ldf4(lr, rb + 0xa0u + (k << 5));
                        float t = saturate(mad(-Lv.z, pl.z, mad(-Lv.x, pl.x, -Lv.y * pl.y)) + pl.w);
                        cp = (t * t) * cp;
                        k++;
                    } while (k < n);
                }
                if (((r10.z >> 27) & 1u) == 1u) cp = 1.0f - cp;
                vv = cp * vv;
            }
            vis = vv;
        }
    }

    if (lg(vis, 0.0f)) {
        uint4 r50 = ld4(lr, rb + 0x50u);
        float sh = 1.0f;
        uint slot = r50.y & 0x1ffu;
        if (slot != 0x1ffu) {
            Raw so = raw_view(tb, B_SHADOWOFS);
            int2 off = asint(ld2(so, slot << 3));
            int iy = int(0.5f + fy), ix = int(0.5f + fx);
            int ty = off.y + iy, tx = off.x + ix;
            ty = (ty + int(uint(ty >> 31) >> 29)) >> 3;
            tx = (tx + int(uint(tx >> 31) >> 29)) >> 3;
            uint mode = ld1(lcb, 0x88);
            uint tw = tex2u(ta, 0xf20).Load(int3(tx, ty, 0)).x;
            uint s2b = mode & 1u;
            float va = float(tw) * rcp(s2b == 1u ? 15.0f : 255.0f), vb = va;
            if (tw > 0xffu) {
                uint s24 = s2b + 1u, idx = tw - 256u;
                uint s3m = (mode << 2) & 4u;
                uint per = ld1(lcb, 0x50);
                uint q = idx / per;
                uint col = ((s3m ^ 4u) + 4u) * (idx - q * per) + ((uint(ix) / s24) & (s3m ^ 7u));
                uint row = (q << 3) | (uint(iy) & 7u);
                uint bt = tex2u(ta, 0x1220).Load(int3(col, row, 0)).x;
                if (s2b == 0u) { va = float(bt) * K255; vb = va; }
                else { vb = float(bt & 15u) * asfloat(0x3d888889u); va = float((bt >> 4) & 15u) * asfloat(0x3d888889u); }
            }
            sh = (ix & 1) == 1 ? va : vb;
        }
        uint2 r60 = ld2(lr, rb + 0x60u);
        sh = mad((sh + -1.0f) * K255, ub(r60.x, 3), 1.0f);
        const float vis2 = sh * vis;

        if (lg(vis2, 0.0f)) {
            const float dDL = mad(D.z, Lv.z, mad(D.x, Lv.x, D.y * Lv.y));
            const float s75 = U(h_lo(r50.x)), s28 = U(h_hi(r50.x));
            const float r2l = U(s70 * s70);
            uint4 r30 = ld4(lr, rb + 0x30u);
            const uint texA = r30.x & 0xffffffu, texB = r40.w & 0xffffffu;
            const float lodk = U(float((r10.x >> 18) & 15u));
            uint4 r70 = ld4(lr, rb + 0x70u);
            const float p50 = U(h_lo(r70.y)), p51 = U(h_hi(r70.y)), p36 = U(h_lo(r70.z)), p49 = U(h_hi(r70.z));
            if (type == 1u) {
                uint f7fc = ld1(fr, 0x7fc);
                float t = saturate(h_lo(f7fc) + s70 * h_hi(f7fc));
                float sq = sqrt(lodS);
                lodS = mad(t, lodS - sq, sq);
            }
            const float f0c = U(h_lo(r00.w));
            lodS = lodk * lodS;
            const float NL = mad(N.z, Ln.z, mad(N.x, Ln.x, N.y * Ln.y));
            const float f3c = U(h_lo(r30.w));
            const float inten0 = asfloat(r50.z);
            const float s42 = asfloat(r30.z);

            LightOut lo_;
            lo_.ld = Ln; lo_.ls = Ln; lo_.sa = 0.0f; lo_.df = 0.0f; lo_.gate = 0.0f; lo_.invls = 1.0f; lo_.d2 = d2;
            lo_.ta = 1.0f; lo_.tbd = 1.0f; lo_.tbs = 1.0f;
#ifdef TL_SHEEN
            lo_.fa = 0.0f; lo_.vdlf = 0.0f;   // each light type sets vdlf where the fuzz is on
#endif

            if (type == 1u) {
                #include "tl_pbr_light_spot.hlsli"
            } else if (type == 0u) {
                #include "tl_pbr_light_point.hlsli"
            } else if (type == 2u) {
                #include "tl_pbr_light_tube.hlsli"
            } else {
                #include "tl_pbr_light_rect.hlsli"
            }

            // ---- colour and texture tint (0x3468-0x35bc) ----
            float tf = U(float((r50.y >> 9) & 255u) * K255);
            float3 dmod = float3(mad(tf, lo_.tbd.x + -1.0f, 1.0f), mad(tf, lo_.tbd.y + -1.0f, 1.0f), mad(tf, lo_.tbd.z + -1.0f, 1.0f));
            const float h48 = U(f16tof32((r40.z << 5) & 0x7fe0u));
            float sscale = h48;
            Raw cols = raw_view(ta, A_COLORS);
            float4 col = ldf4(cols, (r10.x & 0x1ffu) << 4);
            float3 LC = U3(float3(col.x * col.w, col.y * col.w, col.z * col.w));
            float3 SC = LC;
            float3 tA = lo_.ta;
            if (texA != 0u) {
                uint tint = r40.x & 0xffffffu;
                if (tint != 0u) {
                    float g1 = 1.0f - tA.y;
                    float3 tc = saturate(float3(ub(tint, 0) * K255, ub(tint, 1) * K255, ub(tint, 2) * K255) + g1);
                    tA = float3(tc.x * tA.x, tc.y * tA.x, tc.z * tA.x);
                }
                float fade = saturate(mad(h_lo(r30.y), lo_.d2, asfloat(r60.y)));
                tA = mad(fade, 1.0f - tA, tA);
                sscale = asfloat(0x3eaaaaabu) * h48;
                SC = LC * tA;
                sscale = sscale * ((tA.x + tA.y) + tA.z);
            }

            // ---- water transmittance (0x35c0-0x365c) ----
            float3 Tr = 1.0f;
            if ((r10.z & 0x40000u) != 0u) {
                float3 sigma = water_sigma(ta, tb, P);
                Tr = float3(exp2((asfloat(0xbfb8aa3bu) * sigma.x) * dist), exp2((asfloat(0xbfb8aa3bu) * sigma.y) * dist),
                            exp2((asfloat(0xbfb8aa3bu) * sigma.z) * dist));
                float cz = max(-Ln.z, 0.0f);
                cz = (cz * cz) * cz;
                Tr = cz * Tr;
            }

            // ---- half vectors (0x3660-0x3720) ----
            float3 hd = lo_.ld - Vr, hs = lo_.ls - Vr;
            float ndl = saturate(mad(N.z, lo_.ld.z, mad(N.x, lo_.ld.x, N.y * lo_.ld.y)));
            float nls = saturate(mad(N.z, lo_.ls.z, mad(N.x, lo_.ls.x, N.y * lo_.ls.y)));
            float3 sc3 = float3(Tr.x * SC.x, Tr.y * SC.y, Tr.z * SC.z);
            float ihd = rsqrt(mad(hd.z, hd.z, mad(hd.x, hd.x, hd.y * hd.y)));
            float ihs = rsqrt(mad(hs.z, hs.z, mad(hs.x, hs.x, hs.y * hs.y)));
            float tI = (col.w * lo_.df) * sscale;
            float rsrc = h_hi(r40.z) * lo_.invls;
            hd *= ihd; hs *= ihs;
            float ldh = saturate(mad(lo_.ld.z, hd.z, mad(lo_.ld.x, hd.x, lo_.ld.y * hd.y)));
            float nhs = saturate(mad(N.z, hs.z, mad(N.x, hs.x, N.y * hs.y)));
            float lhs = saturate(mad(lo_.ls.z, hs.z, mad(lo_.ls.x, hs.x, lo_.ls.y * hs.y)));
            float3 DC = sc3, SC2 = sc3;
            if (texB != 0u) { DC = sc3 * dmod; SC2 = sc3 * lo_.tbs; }
            float lum = mad(asfloat(0x3d93a92au), SC2.z, mad(asfloat(0x3e59999au), SC2.x, asfloat(0x3f372474u) * SC2.y));
            SC2 = mad(lum - SC2, desat, SC2);

            // ---- BRDF with the cloth lobes (0x4024-0x44d4) ----
#ifdef TL_SHEEN
            if (lo_.gate > 0.0f) {
                // The sheen's own roughness, widened by the light like the specular one (0x1a94-0x1c14).
                const int3 xyl = int3(int(0.5f + fx), int(0.5f + fy), int(zb));
                const float f90l = asfloat(asuint(f90) | zb);
                const float3 F0l = asfloat(asuint(F0) | zb);
                const Cloth cl = cloth(ta, xyl);
                const float3 shc = cl.shc;
                const float shm = max(max(shc.x, shc.y), shc.z);
                const float w42 = cl.w42, g43 = cl.g43, s44 = cl.s44;
                const float g0x = tex2(ta, 0x1240).Load(xyl).x;
                float sr = 1.0f - g0x;
                {
                    float krs = ub(ld1(lr, rb + 0x4cu), 3) * K255;
                    if (!(krs <= 0.0f)) sr = mad(krs, g0x, sr);
                }
                const float saL = max(asfloat(0x3a83126fu), sr * sr);
                const float lvL = charlie_l(nvl, saL);
                const float dfgL = tex2(ta, 0x1080).SampleLevel(s_clamp_tri, float2(nvl, sr), 0).w;
                float fI = float((r30.w >> 16) & 255u) * (K255 * lo_.fa);
                float vdlf = lo_.vdlf;
                float a = aL;
                float omnv = 1.0f - nvl, omnl = 1.0f - ndl;
                float ldh2 = ldh * ldh;
                float p75 = omnv * omnv, p72 = omnl * omnl;
                p75 = p75 * p75; p72 = p72 * p72;
                float fv = p75 * omnv, fl = p72 * omnl;
                float a2x = a + a;
                float s71 = mad(p72, omnl, fv);
                float fd = mad(ldh2, a2x, -1.0f) * fv;
                s71 = mad(fd, fl, s71);
                float am = s44 == 0.0f ? mad(a, 0.5f, -1.0f) : -0.5f;
                float e = mad(fl, am, 1.0f) * mad(am, fv, 1.0f);
                float dm = mad(asfloat(0xbddc2d7du), a, KPI) * mad(s71, ldh2 * a2x, e);
                float hg = 0.0f;
                if (fz && s44 > 0.0f) {
                    float h = mad(g43 + g43, vdlf, mad(g43, g43, 1.0f));
                    float n = ((KPI * s44) * mad(asfloat(0xbf6ba0d0u), g43, 1.0f)) * e;
                    dm = dm * w42;
                    hg = n * mad(mad(-g43, g43, 1.0f), rcp(exp2(1.5f * log2(h))), 2.0f);
                }
                float isa = rcp(saL);
                float sn2 = mad(-nhs, nhs, 1.0f);
                float a2 = a * a;
                float spw = exp2((0.5f * isa) * log2(sn2));
                float an = nhs * a;
                float dterm = a * rcp(mad(an, an, sn2));
                dterm = dterm * dterm;
                float lamLs = sqrt(mad(nls * nls, mad(-a, a, 1.0f), a2));
                float vis = (rcp(mad(lamLs, nvl, nls * lamL)) * 0.5f) * nls;
                float lhe = (asfloat(0x3a83126fu) + lhs) * a2;
                float visv = (vis * (KPI * dterm)) * (lhe * rcp(mad(0.25f * rsrc, mad(3.0f, a, rsrc), lhe)));
                float omlh = 1.0f - lhs;
                float o2 = omlh * omlh;
                o2 = o2 * o2;
                float fc = o2 * omlh;
                float3 F = mad(fc, f90l - F0l, F0l);
                float pa = mad(a, asfloat(0x3f3bc212u), asfloat(0xc02784cbu));
                pa = mad(pa, a, asfloat(0x403168f1u));
                pa = mad(pa, a, asfloat(0xbe4fa051u));
                float pn = mad(nls, asfloat(0x4090924fu), asfloat(0xc15b4140u));
                pn = mad(pn, nls, asfloat(0x417e370du));
                pn = mad(pn, nls, asfloat(0xc111d1a2u));
                pn = mad(pn, nls, asfloat(0x404615a0u));
                float ms = rcp(mad(((asfloat(0xbfbacd9fu) * a) * pa) * nls, pn, 1.0f)) + -1.0f;
                float3 spec = (visv * F) * mad(ms, F0l, 1.0f);
                float3 omF = 1.0f - F;
                float lvl = charlie_l(nls, saL);
                float dsh = ((0.15915494f * nls) * (2.0f + isa)) * spw;
                float sa2 = asfloat(0x3f8020c5u) * (saL * saL);
                float snrm = sa2 * rcp(mad(0.25f * rsrc, mad(3.0f, saL, rsrc), sa2));
                float vsh = rcp(max(asfloat(0x38d1b717u), ((4.0f * nvl) * nls) * ((1.0f + lvL) + lvl)));
                float sbr = (dsh * vsh) * snrm;
                float base = max(0.0f, mad(-shm, dfgL, 1.0f));
                float hgI = hg * fI;
                dacc = mad(mad((omF * dm) * lo_.df, base, hgI), DC, dacc);
                tacc = mad(omF * tI, base, tacc);
                sacc = mad(SC2 * lo_.sa, mad(spec, base, sbr * shc), sacc);
            }
#else
            // ---- BRDF (0x3798-0x39cc) ----
            if (lo_.gate > 0.0f) {
                float a = aL;
                float omnv = 1.0f - nv, omnl = 1.0f - ndl;
                float a2x = a + a;
                float ldh2 = ldh * ldh;
                float p60 = omnv * omnv, p62 = omnl * omnl;
                float dd = mad(nhs * a, nhs * a, mad(-nhs, nhs, 1.0f));
                float am = mad(a, 0.5f, -1.0f);
                p60 = p60 * p60; p62 = p62 * p62;
                float a2 = a * a;
                float oma2 = mad(-a, a, 1.0f);
                float fv = p60 * omnv;
                float fl = p62 * omnl;
                float fd = mad(ldh2, a2x, -1.0f) * fv;
                float s58 = mad(fd, fl, mad(p62, omnl, fv));
                float e2 = mad(fl, am, 1.0f) * mad(am, fv, 1.0f);
                float lhe = (asfloat(0x3a83126fu) + lhs) * a2;
                float k63 = mad(mad(a, asfloat(0x3f3bc212u), asfloat(0xc02784cbu)), a, asfloat(0x403168f1u));
                float k64 = mad(mad(nls, asfloat(0x4090924fu), asfloat(0xc15b4140u)), nls, asfloat(0x417e370du));
                float lamLs = sqrt(mad(nls * nls, oma2, a2));
                k63 = mad(k63, a, asfloat(0xbe4fa051u));
                float visv = mad(lamLs, nv, nls * lamL);
                float r65 = mad(0.25f * rsrc, mad(3.0f, a, rsrc), lhe);
                float omlh = 1.0f - lhs;
                k63 = ((asfloat(0xbfbacd9fu) * a) * k63) * nls;
                k64 = mad(mad(k64, nls, asfloat(0xc111d1a2u)), nls, asfloat(0x404615a0u));
                visv = rcp(visv) * 0.5f;
                float dterm = a * rcp(dd);
                dterm = dterm * dterm;
                e2 = mad(s58, ldh2 * a2x, e2);
                k63 = mad(k63, k64, 1.0f);
                float o2 = omlh * omlh;
                o2 = o2 * o2;
                float dm = mad(asfloat(0xbeaced5au), a, 1.0f);
                visv = (dterm * (KPI * nls)) * visv;
                float fc = o2 * omlh;
                lhe = lhe * rcp(r65);
                dm = dm * e2;
                float3 F = mad(fc, f90 - F0, F0);
                visv = visv * lhe;
                float ms = rcp(k63) + -1.0f;
                dm = KPI * dm;
                float3 spec = F * visv;
                spec = spec * mad(ms, F0, 1.0f);
                float3 omF = 1.0f - F;
                spec = SC2 * spec;
                float3 dfc = dm * omF;
                dacc = mad(DC * lo_.df, dfc, dacc);
                tacc = mad(omF, tI, tacc);
                sacc = mad(spec, lo_.sa, sacc);
            }
#endif
        }
    }
}
#undef WETL
#undef M41L
