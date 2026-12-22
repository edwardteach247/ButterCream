// Light type 0 (console 0x28f0-0x2c18): a sphere source, cube projector and second cube texture.
{
    float u = sgn_sqrt_u(NL);
    float ratio = r2l * rcp(d2);
    float cTn = mad(-T.z, Ln.z, -mad(T.x, Ln.x, T.y * Ln.y));
#ifdef TL_SHEEN
    float2 lut2 = tex2(ta, 0xc80).SampleLevel(s_clamp_lin, float2(u, lut_v(ratio)), 0).xy;
    float lutv = lut2.x;
#else
    float lutv = tex2(ta, 0xc80).SampleLevel(s_clamp_lin, float2(u, lut_v(ratio)), 0).x;
#endif
    float LR = mad(Lv.z, R.z, mad(Lv.x, R.x, Lv.y * R.y));
    float3 e = float3(mad(LR, R.x, -Lv.x), mad(LR, R.y, -Lv.y), mad(LR, R.z, -Lv.z));
    float kpc = saturate(rsqrt(mad(e.z, e.z, mad(e.x, e.x, e.y * e.y))) * s70);
    float3 Ls = float3(mad(kpc, e.x, Lv.x), mad(kpc, e.y, Lv.y), mad(kpc, e.z, Lv.z));
    float win = f0c * d2;
    win = saturate(mad(-win, win, 1.0f));
    float fall2 = saturate(mad(f3c, d2, s42));
    float il2 = rsqrt(mad(Ls.z, Ls.z, mad(Ls.x, Ls.x, Ls.y * Ls.y)));
    float A = ((win * win) * vis2) * fall2;
    float bBn = mad(Bv.z, Ln.z, mad(Bv.x, Ln.x, Bv.y * Ln.y));
    float dDn = mad(D.z, Ln.z, mad(D.x, Ln.x, D.y * Ln.y));
    float dI = (inten0 * ratio) * A;
    lo_.ls = float3(Ls.x * il2, Ls.y * il2, Ls.z * il2);
    lo_.sa = (il2 * il2) * A;
    lo_.df = dI * lutv;
    lo_.gate = dI;
    lo_.invls = il2;
#ifdef TL_SHEEN
    // fuzz: the sphere's point nearest the view ray (0x3020-0x3098)
    lo_.fa = dI * lut2.y;
    if (fz) {
        float dv = mad(-Vr.z, Lv.z, mad(-Vr.x, Lv.x, -Vr.y * Lv.y));
        float3 ef = float3(mad(dv, -Vr.x, -Lv.x), mad(dv, -Vr.y, -Lv.y), mad(dv, -Vr.z, -Lv.z));
        float kf = saturate(rsqrt(mad(ef.z, ef.z, mad(ef.x, ef.x, ef.y * ef.y))) * s70);
        float3 f = float3(mad(kf, ef.x, Lv.x), mad(kf, ef.y, Lv.y), mad(kf, ef.z, Lv.z));
        const float3 lf = f * rsqrt(mad(f.z, f.z, mad(f.x, f.x, f.y * f.y)));
        lo_.vdlf = mad(-Vr.z, lf.z, mad(-Vr.x, lf.x, -Vr.y * lf.y));
    }
#endif
    if (texA != 0u) {
        TextureCube<float4> tx = ResourceDescriptorHeap[title_slot(texA)];
        lo_.ta = tx.SampleLevel(s_clamp_lin, float3(bBn, cTn, dDn), 0).xyz;
    }
    if (texB != 0u) {
        TextureCube<float4> tx = ResourceDescriptorHeap[title_slot(texB)];
        lo_.tbd = tx.SampleLevel(s_wrap_tri, float3(bBn, cTn, dDn), 40.0f * s70).xyz;
        float3 dv = float3(mad(Ln.x - lo_.ls.x, rL, lo_.ls.x), mad(Ln.y - lo_.ls.y, rL, lo_.ls.y), mad(Ln.z - lo_.ls.z, rL, lo_.ls.z));
        float pd = mad(dv.z, Lv.z, mad(dv.x, Lv.x, dv.y * Lv.y));
        pd = pd - sqrt(max(0.0f, mad(pd, pd, r2l - d2)));
        float3 h = float3(mad(pd, dv.x, -Lv.x), mad(pd, dv.y, -Lv.y), mad(pd, dv.z, -Lv.z));
        float hT = mad(T.z, h.z, mad(T.x, h.x, T.y * h.y));
        float hB = mad(Bv.z, h.z, mad(Bv.x, h.x, Bv.y * h.y));
        float hD = mad(D.z, h.z, mad(D.x, h.x, D.y * h.y));
        lo_.tbs = tx.SampleLevel(s_wrap_tri, float3(-hB, hT, -hD), lodS).xyz;
    }
}
