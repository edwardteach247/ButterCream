// Light type 3 (console 0x2c20-0x3450): a rectangle (half sizes s70 along T, s77 along Bv) facing -D;
// diffuse by the solid angle of its four corners, specular to the nearest point of the rectangle.
if (dDL < -0.0f) {
    float fall2 = saturate(mad(f3c, d2, s42));
    float nw = 0.0f - s70, nh = 0.0f - s77;
    float fv = fall2 * vis2;
    float qT = mad(-Lv.z, T.z, mad(-Lv.x, T.x, -(T.y * Lv.y)));
    float qB = mad(-Lv.z, Bv.z, mad(-Lv.x, Bv.x, -(Bv.y * Lv.y)));
    float win = f0c * d2;
    bool gT = 0.0f <= qT, gB = 0.0f <= qB;
    float sw = gT ? s70 : nw, sh_ = gB ? s77 : nh;
    float m80 = mad(-sw, T.y, mad(-qB, Bv.y, -Lv.y));
    float m81 = mad(-sw, T.x, mad(-qB, Bv.x, -Lv.x));
    float m83 = mad(-sw, T.z, mad(-qB, Bv.z, -Lv.z));
    float m70 = mad(-sh_, Bv.y, mad(-qT, T.y, -Lv.y));
    float m74 = mad(-sh_, Bv.x, mad(-qT, T.x, -Lv.x));
    float m82 = mad(-sh_, Bv.z, mad(-qT, T.z, -Lv.z));
    float i84 = rsqrt(mad(m83, m83, mad(m81, m81, m80 * m80)));
    float i71 = rsqrt(mad(m82, m82, mad(m74, m74, m70 * m70)));
    win = saturate(mad(-win, win, 1.0f));
    float bw = U(Bv.z * s77);
    float u80 = mad(T.z, i84 * m83, mad(T.x, i84 * m81, T.y * (i84 * m80)));
    float u70 = mad(Bv.z, i71 * m82, mad(Bv.x, i71 * m74, Bv.y * (i71 * m70)));
    float tw = U(T.z * s70);
    float c82 = U(tw - bw);
    float txw = U(T.x * s70);
    float e71 = saturate(mad(gT ? -u80 : u80, h_lo(r10.w), h_hi(r10.w)));
    float bxh = U(Bv.x * s77);
    float e70 = saturate(mad(gB ? -u70 : u70, h_lo(r20.z), h_hi(r20.z)));
    float c87 = U(txw - bxh);
    float p72 = fv * mad(-2.0f, e71, 3.0f);
    float ww = (win * e71) * e70;
    float p74 = mad(e70, -2.0f, 3.0f);
    float byh = U(Bv.y * s77);
    float q71 = p72 * p74;
    float tyw = U(T.y * s70);
    float c85 = U(tyw - byh);
    ww = ww * ww;
    const float A = q71 * ww;
    // Corners c0 = L+Tw+Bh, c1 = L+Tw-Bh, c2 = L-Tw+Bh, c3 = L-Tw-Bh (normalized), the normals of the edges
    // c0c1, c2c0, c1c3, c2c3, and the angles between them; each corner is dropped once both its edges exist.
    float c0x = bxh + (txw + Lv.x), c0y = byh + (tyw + Lv.y), c0z = bw + (tw + Lv.z);
    float i76 = rsqrt(mad(c0z, c0z, mad(c0x, c0x, c0y * c0y)));
    c0z = i76 * c0z; c0x = i76 * c0x; c0y = i76 * c0y;
    float r0 = mad(N.z, c0z, mad(N.x, c0x, N.y * c0y)), n0 = saturate(r0);
    float y83 = c85 + Lv.y, x76 = c87 + Lv.x, z81 = c82 + Lv.z;
    float i84b = rsqrt(mad(z81, z81, mad(x76, x76, y83 * y83)));
    float c1y = i84b * y83, c1z = i84b * z81, c1x = i84b * x76;
    float r1 = mad(N.z, c1z, mad(N.x, c1x, N.y * c1y)), n1 = saturate(r1);
    float k86 = mad(c0y, c1x, -(c0x * c1y));
    float k87 = mad(c0x, c1z, -(c0z * c1x));
    float k91 = mad(c0z, c1y, -(c0y * c1z));
    float g76 = rsqrt(mad(k86, k86, mad(k91, k91, k87 * k87)));
    float b77 = g76 * k87, b78 = g76 * k91, b76 = g76 * k86;
    float y85 = Lv.y - c85, x87 = Lv.x - c87, z82 = Lv.z - c82;
    float i86 = rsqrt(mad(z82, z82, mad(x87, x87, y85 * y85)));
    float c2y = i86 * y85, c2x = i86 * x87, c2z = i86 * z82;
    float r2_ = mad(N.z, c2z, mad(N.x, c2x, N.y * c2y)), n2 = saturate(r2_);
    float k92 = mad(c2z, c0y, -(c2y * c0z));
    float k90 = mad(c2y, c0x, -(c2x * c0y));
    float k89 = mad(c2x, c0z, -(c2z * c0x));
    float g81 = rsqrt(mad(k90, k90, mad(k92, k92, k89 * k89)));
    float a82 = g81 * k89, a85 = g81 * k92, a81 = g81 * k90;
    float d77 = mad(b76, a81, mad(b78, a85, b77 * a82));
    float x70 = (Lv.x - txw) - bxh, y72 = (Lv.y - tyw) - byh, z77 = (Lv.z - tw) - bw;
    float i3 = rsqrt(mad(z77, z77, mad(x70, x70, y72 * y72)));
    float c3z = i3 * z77, c3x = i3 * x70, c3y = i3 * y72;
    float r3 = mad(N.z, c3z, mad(N.x, c3x, N.y * c3y)), n3 = saturate(r3);
    float g63 = mad(c1x, c3z, -(c1z * c3x));
    float k95 = mad(c1z, c3y, -(c1y * c3z));
    float k78 = mad(c1y, c3x, -(c1x * c3y));
    float g68 = rsqrt(mad(k78, k78, mad(k95, k95, g63 * g63)));
    float e63 = g68 * g63, e74 = g68 * k95, e68 = g68 * k78;
    float d80 = mad(e68, b76, mad(e74, b78, e63 * b77));
    float k94 = mad(c2z, c3x, -(c2x * c3z));
    float k93 = mad(c2x, c3y, -(c2y * c3x));
    float k0 = mad(c2y, c3z, -(c2z * c3y));
    float g78 = rsqrt(mad(k93, k93, mad(k0, k0, k94 * k94)));
    float f88 = g78 * k94, f89 = g78 * k0, f78 = g78 * k93;
    float d82 = mad(a81, f78, mad(a85, f89, a82 * f88));
    float d63 = mad(f78, e68, mad(f89, e74, f88 * e63));
    float om = (((acos_neg(d80) + asfloat(0xc0c90fdbu)) + acos_neg(d77)) + acos_neg(d82)) + acos_neg(d63);
#ifdef TL_SHEEN
    // the corner dots are kept raw; their parts in front of and behind the surface are taken here
    float csum = ((saturate(r1) + saturate(r3)) + saturate(r0)) + saturate(r2_);
    const float fsum = ((saturate(-r1) + saturate(-r3)) + saturate(-r0)) + saturate(-r2_);
#else
    float csum = ((n1 + n3) + n0) + n2;
#endif
    csum = mad(4.0f, saturate(NL), csum);
    float dI = (inten0 * A) * max(0.0f, om);
    lo_.df = (asfloat(0x3d22f983u) * dI) * csum;
    lo_.gate = dI;
#ifdef TL_SHEEN
    // fuzz: the corners behind the surface (0x3750-0x39c4)
    lo_.fa = (asfloat(0x3da2f983u) * dI) * fsum;
#endif
    float dRy = saturate(mad(R.z, D.z, mad(D.x, R.x, D.y * R.y)));
    float dR1 = asfloat(0x3a83126fu) + dRy;
    float rpy = mad(D.y, -dR1, R.y), rpx = mad(D.x, -dR1, R.x), rpz = mad(D.z, -dR1, R.z);
    float tr = dDL * rcp(mad(D.z, rpz, mad(D.x, rpx, D.y * rpy)));
    float hy = mad(rpy, tr, P.y - C.y), hx = mad(rpx, tr, P.x - C.x), hz = mad(rpz, tr, P.z - C.z);
    float hT = mad(T.z, hz, mad(T.x, hx, T.y * hy));
    float hB = mad(Bv.z, hz, mad(Bv.x, hx, Bv.y * hy));
    float cu = med3(hT, nw, s70), cv = med3(hB, nh, s77);
    float qy = mad(Bv.y, cv, mad(T.y, cu, Lv.y));
    float qx = mad(Bv.x, cv, mad(T.x, cu, Lv.x));
    float qz = mad(Bv.z, cv, mad(T.z, cu, Lv.z));
    float iq = rsqrt(asfloat(0x358637bdu) + mad(qz, qz, mad(qx, qx, qy * qy)));
    lo_.ls = float3(qx * iq, qy * iq, qz * iq);
    float cl = saturate(mad(D.z, -lo_.ls.z, -mad(D.x, lo_.ls.x, D.y * lo_.ls.y)));
    lo_.sa = ((iq * iq) * A) * cl;
    lo_.invls = iq;
#ifdef TL_SHEEN
    // fuzz: the rectangle's point nearest the view ray (0x39d8-0x3aa8)
    if (fz) {
        float fd = saturate(mad(mad(D.z, Vr.z, mad(D.x, Vr.x, D.y * Vr.y)), asfloat(0x3f8ccccdu), asfloat(0x3e4ccccdu))) + asfloat(0x3a83126fu);
        float3 fp = float3(mad(D.x, -fd, Vr.x), mad(D.y, -fd, Vr.y), mad(D.z, -fd, Vr.z));
        float tf = dDL * rcp(mad(D.z, fp.z, mad(D.x, fp.x, D.y * fp.y)));
        float fy = mad(fp.y, tf, P.y - C.y), fx_ = mad(fp.x, tf, P.x - C.x), fz_ = mad(fp.z, tf, P.z - C.z);
        float fu = med3(mad(T.z, fz_, mad(T.x, fx_, T.y * fy)), nw, s70);
        float fw = med3(mad(Bv.z, fz_, mad(Bv.x, fx_, Bv.y * fy)), nh, s77);
        float3 f = float3(mad(Bv.x, fw, mad(T.x, fu, Lv.x)), mad(Bv.y, fw, mad(T.y, fu, Lv.y)), mad(Bv.z, fw, mad(T.z, fu, Lv.z)));
        const float3 lf = f * rsqrt(mad(f.z, f.z, mad(f.x, f.x, f.y * f.y)));
        lo_.vdlf = mad(-Vr.z, lf.z, mad(-Vr.x, lf.x, -Vr.y * lf.y));
    }
#endif
    if (texA != 0u) {
        float ih = rcp(1.0f - dDL) * 0.5f;
        float2 uv = float2(mad(h_lo(r70.x) * (s28 * qB), ih, 0.5f), mad(-(h_hi(r70.x) * (s75 * qT)), ih, 0.5f));
        Texture2D<float4> tx = ResourceDescriptorHeap[title_slot(texA)];
        lo_.ta = tx.SampleLevel(s_clamp_lin, uv, 0).xyz;
    }
    if (texB != 0u) {
        float iom = rcp(1.0f - dDL);
        float lodB = lodk * saturate((-0.5f * dDL) * (s28 + s75));
        Texture2D<float4> tx = ResourceDescriptorHeap[title_slot(texB)];
        lo_.tbd = tx.SampleLevel(s_clamp_tri, float2(mad(p50 * qB, iom, p36), mad(-(p51 * qT), iom, p49)), lodB).xyz;
        lo_.tbs = tx.SampleLevel(s_clamp_tri, float2(mad(hB, p50, p36), mad(-hT, p51, p49)), lodS).xyz;
    }
}
