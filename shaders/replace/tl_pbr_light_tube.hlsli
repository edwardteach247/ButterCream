// Light type 2 (console 0x2430-0x28e8): a segment source along D of length s77, cube textures.
{
    float hl = 0.5f * s77;
    float3 sg = U3(float3(s77 * D.x, s77 * D.y, s77 * D.z));
    const float3 A0 = U3(float3(C.x - D.x * hl, C.y - D.y * hl, C.z - D.z * hl));
    float seg2 = U((sg.z * sg.z) + ((sg.y * sg.y) + (sg.x * sg.x)));
    float3 PA = P - A0;
    float tt2 = saturate(mad(sg.z, PA.z, mad(sg.x, PA.x, sg.y * PA.y)) * rcp(seg2));
    float3 Q = float3(mad(tt2, sg.x, A0.x), mad(tt2, sg.y, A0.y), mad(tt2, sg.z, A0.z));
    float3 Lc = Q - P;
    float3 Cq = C - Q;
    float dc2 = mad(Lc.z, Lc.z, mad(Lc.x, Lc.x, Lc.y * Lc.y));
    float ilc = rsqrt(dc2);
    float ratio = r2l * rcp(dc2);
    lo_.ld = float3(Lc.x * ilc, Lc.y * ilc, Lc.z * ilc);
    float nlc = mad(N.z, lo_.ld.z, mad(N.x, lo_.ld.x, N.y * lo_.ld.y));
#ifdef TL_SHEEN
    float2 lut2 = tex2(ta, 0xc80).SampleLevel(s_clamp_lin, float2(sgn_sqrt_u(nlc), lut_v(ratio)), 0).xy;
    float lutv = lut2.x;
#else
    float lutv = tex2(ta, 0xc80).SampleLevel(s_clamp_lin, float2(sgn_sqrt_u(nlc), lut_v(ratio)), 0).x;
#endif
    float aa = aL * aL;
    float3 Rd = float3(mad(mad(Lc.x, ilc, -R.x), aa, R.x), mad(mad(Lc.y, ilc, -R.y), aa, R.y), mad(mad(Lc.z, ilc, -R.z), aa, R.z));
    float3 AP = A0 - P;
    float sR = mad(sg.z, Rd.z, mad(sg.x, Rd.x, sg.y * Rd.y));
    float sA = mad(sg.z, AP.z, mad(sg.x, AP.x, sg.y * AP.y));
    float RA = mad(Rd.z, AP.z, mad(Rd.x, AP.x, Rd.y * AP.y));
    float t2 = saturate(mad(sR, RA, -sA) * rcp(mad(-sR, sR, s77 * s77)));
    float3 Pc = float3(mad(sg.x, t2, AP.x), mad(sg.y, t2, AP.y), mad(sg.z, t2, AP.z));
    float fall2 = saturate(mad(dc2, f3c, s42));
    float pr = mad(Pc.z, Rd.z, mad(Pc.x, Rd.x, Pc.y * Rd.y));
    float3 e = float3(mad(pr, Rd.x, -Pc.x), mad(pr, Rd.y, -Pc.y), mad(pr, Rd.z, -Pc.z));
    float kk2 = U(ub(r30.x, 3) * K255);
    float3 Lc2 = float3(mad(kk2, Cq.x, Lc.x), mad(kk2, Cq.y, Lc.y), mad(kk2, Cq.z, Lc.z));
    float tTy = mad(T.x, Lc2.x, T.y * Lc2.y);
    float e2s = asfloat(0x38d1b717u) + mad(e.z, e.z, mad(e.x, e.x, e.y * e.y));
    float cTn = mad(-T.z, Lc2.z, -tTy);
    float kpc = saturate(rsqrt(e2s) * s70);
    float win = f0c * dc2;
    float3 Ls = float3(mad(kpc, e.x, Pc.x), mad(kpc, e.y, Pc.y), mad(kpc, e.z, Pc.z));
    win = saturate(mad(-win, win, 1.0f));
    float3 ke = float3(kpc * e.x, kpc * e.y, kpc * e.z);
    float ls2 = mad(Ls.z, Ls.z, mad(Ls.x, Ls.x, Ls.y * Ls.y));
    float A = ((win * win) * vis2) * fall2;
    float bB = mad(Bv.z, Lc2.z, mad(Bv.x, Lc2.x, Bv.y * Lc2.y));
    float il2 = rsqrt(asfloat(0x38d1b717u) + ls2);
    float dD = mad(D.z, Lc2.z, mad(D.x, Lc2.x, D.y * Lc2.y));
    float dI = (inten0 * ratio) * A;
    lo_.ls = float3(Ls.x * il2, Ls.y * il2, Ls.z * il2);
    lo_.sa = (il2 * il2) * A;
    lo_.df = dI * lutv;
    lo_.gate = dI;
    lo_.invls = il2;
    lo_.d2 = dc2;
#ifdef TL_SHEEN
    // fuzz: the segment's point nearest the view ray (0x2b10-0x2be4)
    lo_.fa = dI * lut2.y;
    if (fz) {
        float sV = mad(-Vr.z, sg.z, mad(-Vr.x, sg.x, -Vr.y * sg.y));
        float AV = mad(AP.z, -Vr.z, mad(AP.x, -Vr.x, AP.y * -Vr.y));
        float tf = saturate(mad(sV, AV, -sA) * rcp(mad(-sV, sV, s77 * s77)));
        float3 Pf = float3(mad(sg.x, tf, AP.x), mad(sg.y, tf, AP.y), mad(sg.z, tf, AP.z));
        float pv = mad(-Vr.z, Pf.z, mad(-Vr.x, Pf.x, -Vr.y * Pf.y));
        float3 ef = float3(mad(pv, -Vr.x, -Pf.x), mad(pv, -Vr.y, -Pf.y), mad(pv, -Vr.z, -Pf.z));
        float kf = saturate(rsqrt(mad(ef.z, ef.z, mad(ef.x, ef.x, ef.y * ef.y))) * s70);
        float3 f = float3(mad(kf, ef.x, Pf.x), mad(kf, ef.y, Pf.y), mad(kf, ef.z, Pf.z));
        const float3 lf = f * rsqrt(mad(f.z, f.z, mad(f.x, f.x, f.y * f.y)));
        lo_.vdlf = mad(-Vr.z, lf.z, mad(-Vr.x, lf.x, -Vr.y * lf.y));
    }
#endif
    if (texA != 0u) {
        TextureCube<float4> tx = ResourceDescriptorHeap[title_slot(texA)];
        lo_.ta = tx.SampleLevel(s_clamp_lin, float3(bB, cTn, dD), 0).xyz;
    }
    if (texB != 0u) {
        TextureCube<float4> tx = ResourceDescriptorHeap[title_slot(texB)];
        lo_.tbd = tx.SampleLevel(s_wrap_tri, float3(bB, cTn, dD), 40.0f * s70).xyz;
        float3 dv = float3(mad(-ke.x, rL, Ls.x) * il2, mad(-ke.y, rL, Ls.y) * il2, mad(-ke.z, rL, Ls.z) * il2);
        float pc2 = mad(Pc.z, Pc.z, mad(Pc.x, Pc.x, Pc.y * Pc.y));
        float pd = mad(dv.z, Pc.z, mad(dv.x, Pc.x, dv.y * Pc.y));
        pd = pd - sqrt(max(0.0f, mad(pd, pd, r2l - pc2)));
        float3 h = float3(mad(pd, dv.x, P.x - C.x), mad(pd, dv.y, P.y - C.y), mad(pd, dv.z, P.z - C.z));
        float hB = mad(Bv.z, h.z, mad(Bv.x, h.x, Bv.y * h.y));
        float hT = mad(T.z, h.z, mad(T.x, h.x, T.y * h.y));
        float hD = mad(D.z, h.z, mad(D.x, h.x, D.y * h.y));
        lo_.tbs = tx.SampleLevel(s_wrap_tri, float3(-hB, hT, -hD), lodS).xyz;
    }
}
