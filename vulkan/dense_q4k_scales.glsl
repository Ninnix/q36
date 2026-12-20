/* The high two bits of each low-group byte complete a high-group nibble. */
void q4k_scales(uint a, uint b, uint c, uint group, out uint sc, out uint mn) {
    uint shift = 8u * (group & 3u);
    sc = ((group < 4u ? a : ((c & 0x0f0f0f0fu) | ((a & 0xc0c0c0c0u) >> 2u))) >> shift) & 63u;
    mn = ((group < 4u ? b : (((c >> 4u) & 0x0f0f0f0fu) | ((b & 0xc0c0c0c0u) >> 2u))) >> shift) & 63u;
}
