// The directional light and its shadow, for the variants that have one. Byte offsets are those of the
// console listing of 1cd9bc634417a981. Textual include in tl_main, before the caustic light: reads tl_main's
// locals and sets dacc and sacc. Everything here is dead before the light loop starts.
{
    // ---- shadow mask, filtered across depth where the tile asks for it (0xa34-0xe4c) ----
    float ssh = 0.0f;
    if (ld1(lcb, 0x30) != 0u) {
        uint tw = (uint(c44.x) + 15u) >> 4, th = (uint(c44.y) + 15u) >> 4;
        Buffer<float4> tfl = ResourceDescriptorHeap[view_slot(ta, 0x80)];
        uint fl = asuint(tfl.Load(tw * (y >> 4) + (x >> 4) + ((th * tw) << 1)).x);
        Texture2D<float4> tm = tex2(ta, 0xbe0);
        float s0 = tm.Load(xy).x;
        ssh = s0 * s0;
        if (((fl >> 14) & 1u) == 1u) {
            static const int2 tap[12] = {
                int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1), int2(-2, 0), int2(2, 0),
                int2(0, -2), int2(0, 2), int2(-4, 0), int2(4, 0), int2(0, -4), int2(0, 4) };
            Texture2D<float4> td = tex2(ta, 0xdc0);
            float dc = abs(tex2(ta, 0xf80).Load(xy, int2(0, 0)).x);
            float tol = asfloat(0x3b343958u) * dc;
            float cnt = 1.0f;
            [unroll] for (uint k = 0u; k < 12u; ++k) {
                int3 c = int3(int(x) + tap[k].x, int(y) + tap[k].y, 0);
                float s = tm.Load(c).x;
                if (abs(td.Load(c).x - dc) < tol) { ssh = mad(s, s, ssh); cnt += 1.0f; }
            }
            ssh = ssh * rcp(cnt);
        }
    }

    if (ssh > 0.0f) {
        // ---- cloud shadow (0xe50-0xfc8) ----
        Raw s2c = raw_view(ta, A_SSRCB);
        float cvis;
        {
            Raw cm = cb_view(tb, 0x160u);
            float4 m0 = ldf4(cm, 0x210), m1 = ldf4(cm, 0x220), m2 = ldf4(cm, 0x230);
            float cu = mad(m0.z, P.z, mad(m0.y, P.y, m0.x * P.x)) + m0.w;
            float cv = mad(m1.z, P.z, mad(m1.y, P.y, m1.x * P.x)) + m1.w;
            float cz = mad(m2.z, P.z, mad(m2.y, P.y, m2.x * P.x)) + m2.w;
            float ex = abs(mad(cu, 2.0f, -1.0f)), ey = abs(mad(cv, 2.0f, -1.0f));
            float3 cl = 0.0f;
            float edge = 1.0f;
            if (!(ex > 1.0f || ey > 1.0f)) {
                cl = tex2(ta, 0xea0).SampleLevel(s_clamp_lin, float2(cu, cv), 1.0f).xyz;
                edge = saturate(10.0f * (max(ex, ey) + asfloat(0xbf666666u)));
            }
            float2 c244 = asfloat(ld2(s2c, 0x244));
            float od = min(cl.z, max(0.0f, mad(cl.y, cz, -cl.x)));
            float tr = saturate(exp2(asfloat(0xbfb8aa3bu) * od) + c244.y);
            cvis = mad(c244.x - tr, edge, tr);
        }

        // ---- sky irradiance, sun colour (0x19e8-0x1e38) ----
        float4 c108 = ldf4(s2c, 0x108), c7cc = ldf4(s2c, 0x7cc), c0ec = ldf4(s2c, 0xec);
        float2 c118 = asfloat(ld2(s2c, 0x118));
        Raw vw = raw_view(tb, B_VIEW);
        float4 v110 = ldf4(vw, 0x110), v12c = ldf4(vw, 0x12c), v148 = ldf4(vw, 0x148);
        const float ndl = mad(-v110.z, N.z, mad(-v110.x, N.x, -v110.y * N.y));
        float3 col;
        {
            float2 su = float2(mad(c7cc.z, P.x, c7cc.x), mad(c7cc.z, P.y, c7cc.y));
            Texture2DArray<float4> sh = ResourceDescriptorHeap[view_slot(ta, 0x900)];
            float4 h0 = sh.SampleLevel(s_clamp_lin, float3(su, 0.0f), 0);
            float4 h1 = sh.SampleLevel(s_clamp_lin, float3(su, 1.0f), 0);
            float4 h2 = sh.SampleLevel(s_clamp_lin, float3(su, 2.0f), 0);
            float4 h3 = sh.SampleLevel(s_clamp_lin, float3(su, 3.0f), 0);
            float4 h4 = sh.SampleLevel(s_clamp_lin, float3(su, 4.0f), 0);
            float4 h5 = sh.SampleLevel(s_clamp_lin, float3(su, 5.0f), 0);
            float3 h6 = sh.SampleLevel(s_clamp_lin, float3(su, 6.0f), 0).xyz;
            const float k1 = asfloat(0x3f82fc67u), k2 = asfloat(0x3f5bab79u);
            float kz = k1 * c0ec.z, ky = k1 * c0ec.y, kx = k1 * c0ec.x;
            float k4 = c0ec.z * (k2 * c0ec.y), k3 = c0ec.z * (k2 * c0ec.x), k5 = c0ec.x * (k2 * c0ec.y);
            float k6 = asfloat(0x3f3e3d6fu) * (c0ec.z * c0ec.z) + asfloat(0xbe7da73eu);
            float k7 = asfloat(0x3edbab79u) * (c0ec.x * c0ec.x - c0ec.y * c0ec.y);
            float3 e = asfloat(0x3f62dfcfu) * h0.xyz;
            e = mad(kz, h2.xyz, e);
            e = mad(ky, h1.xyz, e);
            e = mad(kx, float3(h0.w, h1.w, h2.w), e);
            e = mad(k4, h4.xyz, e);
            e = mad(k3, h3.xyz, e);
            e = mad(k5, h5.xyz, e);
            e = mad(k6, h6, e);
            e = mad(k7, float3(h3.w, h4.w, h5.w), e);
            float e8 = ldf(raw_view(ta, A_EXPO), 0x8);
            float ic = rcp(max(asfloat(0x3a83126fu), cvis));
            float3 irr = (max(0.0f, e8 * e) * c108.z) * ic;

            float wz = max(0.0f, P.z - wc.z);
            Texture1D<float4> t153 = ResourceDescriptorHeap[view_slot(ta, 0x1320)];
            float3 tr = t153.SampleLevel(s_clamp_lin, exp2(0.25f * log2(asfloat(0x3903126fu) * wz)), 0).xyz;
            float c054 = ldf(raw_view(ta, A_SUNCB), 0x54);
            float3 sd = float3(c054 * v12c.x, c054 * v12c.y, c054 * v12c.z);
            float k = c108.w * (1.0f - cvis);
            col = mad(k, mad(-sd, tr, irr), sd * tr) * ssh;
            col = col * tex2(ta, 0xca0).SampleLevel(s_clamp_tri, float2(c44.z * (0.5f + fx), c44.w * (0.5f + fy)), 0).xyz;
        }
        float3 aof = mad(v148.xyz + -1.0f, m41, 1.0f);
        float3 tint = col * aof;
        float lum = mad(asfloat(0x3d93a92au), tint.z, mad(asfloat(0x3e59999au), tint.x, asfloat(0x3f372474u) * tint.y));
        float3 scol = mad(mad(aof, -col, lum), desat, tint);

        // ---- directions: the specular one bent toward the reflection within the disc (0x1d7c-0x1f54) ----
        const float3 Ld = float3(0.0f - v110.x, 0.0f - v110.y, 0.0f - v110.z);
        float rdl = saturate(mad(-v110.z, R.z, mad(-v110.x, R.x, -v110.y * R.y)));
        float3 Ls = R;
        if (rdl < c118.y) {
            float3 p = mad(Ld, -rdl, R);
            float ip = rsqrt(mad(p.z, p.z, mad(p.x, p.x, p.y * p.y)));
            float3 q = mad(c118.x * p, ip, -v110.xyz);
            float iq = rsqrt(mad(q.z, q.z, mad(q.x, q.x, q.y * q.y)));
            Ls = q * iq;
        }
        float3 hs = Ls - Vr;
        float3 Hs = rsqrt(mad(hs.z, hs.z, mad(hs.x, hs.x, hs.y * hs.y))) * hs;
        float3 hd = Ld - Vr;
        float3 Hd = rsqrt(mad(hd.z, hd.z, mad(hd.x, hd.x, hd.y * hd.y))) * hd;
        const float ndlD = saturate(ndl);
        const float nls = saturate(mad(N.z, Ls.z, mad(N.x, Ls.x, N.y * Ls.y)));
        const float ldh = saturate(mad(Ld.z, Hd.z, mad(Ld.x, Hd.x, Ld.y * Hd.y)));
        const float lhs = saturate(mad(Ls.z, Hs.z, mad(Ls.x, Hs.x, Ls.y * Hs.y)));
        const float nhs = saturate(mad(N.z, Hs.z, mad(N.x, Hs.x, N.y * Hs.y)));

        // ---- roughness, widened by the sun's setting (0x1f58-0x1f8c) ----
        float bias = mad(c108.x - c108.y, cvis, c108.y);
        float rs = rr;
        if (bias > 0.0f) rs = mad(bias, 1.0f - rr, rr);
        const float a = max(asfloat(0x3a83126fu), rs * rs);
        const float a2 = a * a, oma2 = mad(-a, a, 1.0f);
        const float lam = sqrt(mad(nv * nv, oma2, a2));

#ifdef TL_SHEEN
        // ---- BRDF with the cloth lobes (0x2214-0x27fc of the sheen variant 78a7a69c077ecfdc) ----
        // The sheen's roughness is widened by the same setting; the fuzz looks along the sun's direction.
        const Cloth cl = cloth(ta, xy);
        const float shm = max(max(cl.shc.x, cl.shc.y), cl.shc.z);
        float srs = rough0;
        if (bias > 0.0f) srs = mad(bias, g0.x, rough0);
        const float saS = max(asfloat(0x3a83126fu), srs * srs);
        const float lvS = charlie_l(nv, saS);
        const float dfgS = tex2(ta, 0x1080).SampleLevel(s_clamp_tri, float2(nv, srs), 0).w;
        const float2 area2 = tex2(ta, 0xc80).SampleLevel(s_clamp_lin, float2(sgn_sqrt_u(ndl), 1.0f), 0).xy;
        const float vdlS = mad(-Vr.z, Ld.z, mad(-Vr.x, Ld.x, -Vr.y * Ld.y));
        float omnl = 1.0f - ndlD, omnv = 1.0f - nv;
        float t2 = ldh * ldh;
        t2 = mad(ldh, ldh, t2);
        float p61 = omnl * omnl, p64 = omnv * omnv;
        p61 = p61 * p61; p64 = p64 * p64;
        float fl = p61 * omnl, fv = p64 * omnv;
        float am = cl.s44 == 0.0f ? mad(a, 0.5f, -1.0f) : -0.5f;
        float dsum = mad(p61, omnl, fv);
        dsum = mad(fl * fv, mad(t2, a, -1.0f), dsum);
        float e = mad(am, fl, 1.0f) * mad(am, fv, 1.0f);
        float dm = mad(asfloat(0xbddc2d7du), a, KPI) * mad(dsum, t2 * a, e);
        float hg = 0.0f;
        if (fz && cl.s44 > 0.0f) {
            float h = mad(cl.g43 + cl.g43, vdlS, mad(cl.g43, cl.g43, 1.0f));
            float n = ((KPI * cl.s44) * mad(asfloat(0xbf6ba0d0u), cl.g43, 1.0f)) * e;
            dm = dm * cl.w42;
            hg = n * mad(mad(-cl.g43, cl.g43, 1.0f), rcp(exp2(1.5f * log2(h))), 2.0f);
        }
        float isa = rcp(saS);
        float sn2 = mad(-nhs, nhs, 1.0f);
        float spw = exp2((0.5f * isa) * log2(sn2));
        float an = a * nhs;
        float dterm = a * rcp(mad(an, an, sn2));
        dterm = dterm * dterm;
        float lamLs = sqrt(mad(nls * nls, oma2, a2));
        float vis = (rcp(mad(lamLs, nv, lam * nls)) * 0.5f) * nls;
        float lhe = a2 * (asfloat(0x3a83126fu) + lhs);
        float visv = (vis * (KPI * dterm)) * (lhe * rcp(mad(0.25f * c118.x, mad(3.0f, a, c118.x), lhe)));
        float omlh = 1.0f - lhs;
        float o2 = omlh * omlh;
        o2 = o2 * o2;
        float fc = o2 * omlh;
        float3 F = mad(fc, f90 - F0, F0);
        float pa = mad(a, asfloat(0x3f3bc212u), asfloat(0xc02784cbu));
        float pn = mad(nls, asfloat(0x4090924fu), asfloat(0xc15b4140u));
        pa = mad(pa, a, asfloat(0x403168f1u));
        pn = mad(pn, nls, asfloat(0x417e370du));
        pa = mad(pa, a, asfloat(0xbe4fa051u));
        pn = mad(pn, nls, asfloat(0xc111d1a2u));
        pn = mad(pn, nls, asfloat(0x404615a0u));
        float ms = rcp(mad(((asfloat(0xbfbacd9fu) * nls) * pn) * a, pa, 1.0f)) + -1.0f;
        float3 spec = (visv * F) * mad(ms, F0, 1.0f);
        float lvl = charlie_l(nls, saS);
        float dsh = ((0.15915494f * nls) * (2.0f + isa)) * spw;
        float vsh = rcp(max(asfloat(0x38d1b717u), ((4.0f * nv) * nls) * ((1.0f + lvS) + lvl)));
        float sa2 = asfloat(0x3f8020c5u) * (saS * saS);
        float snrm = sa2 * rcp(mad(0.25f * c118.x, mad(3.0f, saS, c118.x), sa2));
        float sbr = (dsh * vsh) * snrm;
        float base = max(0.0f, mad(-shm, dfgS, 1.0f));
        sacc = scol * mad(spec, base, sbr * cl.shc);
        dacc = tint * mad(((1.0f - F) * dm) * area2.x, base, hg * area2.y);
#else
        // ---- BRDF (0x1f90-0x21a0) ----
        float area = tex2(ta, 0xc80).SampleLevel(s_clamp_lin, float2(sgn_sqrt_u(ndl), 1.0f), 0).x;
        float omnl = 1.0f - ndlD, omnv = 1.0f - nv;
        float p61 = omnl * omnl, p64 = omnv * omnv;
        p61 = p61 * p61; p64 = p64 * p64;
        float fl = p61 * omnl, fv = p64 * omnv;
        float t2 = ldh * ldh;
        t2 = mad(ldh, ldh, t2);
        float dsum = mad(p61, omnl, fv);
        dsum = mad(fl * fv, mad(t2, a, -1.0f), dsum);
        dsum = dsum * (t2 * a);
        float am = mad(a, 0.5f, -1.0f);
        dsum = mad(mad(am, fl, 1.0f), mad(am, fv, 1.0f), dsum);
        float dm = KPI * (mad(asfloat(0xbeaced5au), a, 1.0f) * dsum);
        float omlh = 1.0f - lhs;
        float o2 = omlh * omlh;
        o2 = o2 * o2;
        float fc = o2 * omlh;
        float an = a * nhs;
        float dterm = a * rcp(mad(an, an, mad(-nhs, nhs, 1.0f)));
        dterm = dterm * dterm;
        float lamLs = sqrt(mad(nls * nls, oma2, a2));
        float3 F = mad(fc, f90 - F0, F0);
        float lhe = a2 * (asfloat(0x3a83126fu) + lhs);
        float vr = rcp(mad(lamLs, nv, lam * nls)) * 0.5f;
        lhe = lhe * rcp(mad(0.25f * c118.x, mad(3.0f, a, c118.x), lhe));
        float visv = ((dterm * (KPI * nls)) * vr) * lhe;
        float pa = mad(a, asfloat(0x3f3bc212u), asfloat(0xc02784cbu));
        float pn = mad(nls, asfloat(0x4090924fu), asfloat(0xc15b4140u));
        pa = mad(pa, a, asfloat(0x403168f1u));
        pn = mad(pn, nls, asfloat(0x417e370du));
        pa = mad(pa, a, asfloat(0xbe4fa051u));
        pn = mad(pn, nls, asfloat(0xc111d1a2u));
        pn = mad(pn, nls, asfloat(0x404615a0u));
        float ms = rcp(mad(((asfloat(0xbfbacd9fu) * nls) * pn) * a, pa, 1.0f)) + -1.0f;
        sacc = scol * ((F * visv) * mad(ms, F0, 1.0f));
        dacc = (area * tint) * ((1.0f - F) * dm);
#endif
    }
}
