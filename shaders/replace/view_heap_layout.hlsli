#ifndef LARP_VIEW_HEAP_LAYOUT_INCLUDED
#define LARP_VIEW_HEAP_LAYOUT_INCLUDED

// The build supplies the descriptor count for each installed variant.
// Match descriptor::host::title_end and its reserved single and staged regions.
#ifndef LARP_VIEW_HEAP_SIZE
#define LARP_VIEW_HEAP_SIZE 1000000u
#endif
static const uint NULL_SLOT = LARP_VIEW_HEAP_SIZE - 1u;
static const uint TITLE_LIMIT = NULL_SLOT - 1u - (1u << 15u) - (3u << 16u);
static const uint HEAP_VIEW_SLOT = TITLE_LIMIT + 1u;
// V3-5.1 Option B: permanent 4.75 MiB ReBAR IndirectionTable raw SRV (`dynamic_base + 3`).
// When `-DLARP_INDIRECTION_TABLE=1`, virtual title view slots (`0..VIRTUAL_VIEWS_MAX`)
// are translated to physical heap slots (`0..TITLE_LIMIT`) via a single uniform raw SRV load.
static const uint INDIRECTION_SLOT = HEAP_VIEW_SLOT + 3u;
static const uint VIRTUAL_VIEWS_MAX = 1245184u;

uint resolve_virt_slot(uint virt)
{
#ifdef LARP_INDIRECTION_TABLE
    ByteAddressBuffer ind = ResourceDescriptorHeap[INDIRECTION_SLOT];
    return min(ind.Load(min(virt, VIRTUAL_VIEWS_MAX) << 2u), TITLE_LIMIT);
#else
    return min(virt, TITLE_LIMIT);
#endif
}

#endif
