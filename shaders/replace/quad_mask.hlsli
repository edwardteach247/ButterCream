// Contains work from Larp-Lite (https://git.gtahub.st/oplite/Larp-Lite), GPL-3.0-or-later.
// quad mask variant kill
void larp_quad_kill(float4 position, uint mask)
{
    uint bit = (uint(position.x) & 1u) | ((uint(position.y) & 1u) << 1u);
    if (((mask >> bit) & 1u) == 0u)
        discard;
}
