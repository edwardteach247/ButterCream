//! Host-readability refresh helpers for SRV buffers/textures, `ReadableL1Cache`,
//! and view diagnostic formatting (`describe`).

use super::*;

#[cold]
#[inline(never)]
pub(super) fn readable_buffer_refresh_cold(
    list: &HostList,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    who: Who,
    declared: bool,
) -> Option<Steady> {
    shadow.refresh(list, address, len, Ask::sized(who, len));
    #[cfg(feature = "diagnostics")]
    {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::BUFFER_REFRESH, 1);
        drawstat::add(drawstat::REFRESHES, 1);
    }
    if !declared && !shadow.gathered() { Some(Steady::Read) } else { None }
}

#[inline(never)]
pub(super) fn readable_buffer_uav_write(
    list: &HostList,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    stores: bool,
) {
    if stores {
        shadow.gpu_writes_held(list, address, len);
        if shadow.writes_stay() || shadow.owned() {
            list.note_gpu_write(shadow, address, len);
        }
    } else {
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
            crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
        }
    }
}

#[cold]
#[inline(never)]
pub(super) fn readable_texture_alias_cold(list: &HostList, this: This) -> bool {
    crate::resource::alias_of(this).is_some_and(|source| crate::texture::alias(list, this, source))
}

#[cold]
#[inline(never)]
pub(super) fn readable_texture_twin_wrote_cold(
    list: &HostList,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    twin: &std::sync::Arc<crate::resource::Twin>,
    desc: Option<&[u32; 10]>,
) {
    list.holds_twin(twin);
    list.twin_wrote(copy, crate::resource::twin_view_planes(twin, desc));
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn readable_buffer(
    list: &HostList,
    kind: ResourceType,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    stores: bool,
    fed_held_list: &mut u64,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _ = fed_held_list;
    let who = match kind {
        ResourceType::Srv => Who::TableSrv,
        ResourceType::Uav => Who::TableUav,
        ResourceType::Cbv => Who::TableCbv,
        _ => Who::TableOther,
    };
    let declared = kind == ResourceType::Uav && !shadow.writes_stay();
    let steady = if shadow.only_held() {
        let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
        #[cfg(not(feature = "diagnostics"))]
        if shadow.fed() {
            let lid = list.id();
            if *fed_held_list != lid {
                *fed_held_list = lid;
            }
        }
        let s = match (shadow.uploaded(), declared) {
            (_, true) => None,
            (true, false) => Some(Steady::Object),
            // `W11A++-4` (`63-sixseven 627eb1b`, `fabionfsc` / `jgoyvaerts/larp-upstream`):
            // only mark `writes: true` when this bind actually declared a storing UAV
            // write, so an earlier SRV bind on the same slot cannot suppress later UAV
            // write-range tracking in `Seen`.
            (false, false) => Some(Steady::Held {
                writes: shadow.writes_stay() && kind == ResourceType::Uav && stores,
            }),
        };
        #[cfg(feature = "diagnostics")]
        {
            drawstat::add(drawstat::BUFFER_OWNED, 1);
            drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
            drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(s, Some(Steady::Object))));
        }
        s
    } else {
        readable_buffer_refresh_cold(list, shadow, address, len, who, declared)
    };
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
    if kind == ResourceType::Uav {
        readable_buffer_uav_write(list, shadow, address, len, stores);
    }
    steady
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn readable_texture_side(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    cast: bool,
    copy: Option<&std::sync::Arc<crate::resource::HostTexture>>,
    twin: Option<&std::sync::Arc<crate::resource::Twin>>,
    alias: bool,
    placed_is_some: bool,
    kept_is_some: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut steady = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE, 1);
            let this = *resource as This;
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(copy.is_some()));
            // Acquire the live render-target alias owner dynamically under the
            // address index so the command list pins its host resources (`W9C-6`).
            let aliased = alias && readable_texture_alias_cold(list, this);
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = copy {
                #[cfg(feature = "diagnostics")]
                let written_here = cast && {
                    *cast_dirty = true;
                    cast_use.read(*resource)
                };
                #[cfg(not(feature = "diagnostics"))]
                let written_here = cast && *cast_dirty && cast_use.read(*resource);
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                copy.note_drawn();
                const RT_DS_UAV: u32 = 0x1 | 0x2 | 0x8;
                if !alias
                    && !cast
                    && (!placed_is_some || (copy.flags() & RT_DS_UAV == 0 && copy.rest().is_none()))
                {
                    steady = Some(Steady::Texture);
                }
            } else if !alias && kept_is_some {
                steady = Some(Steady::ListTexture);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, desc), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_UNORDERED, 1);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match twin {
                    Some(twin) => readable_texture_twin_wrote_cold(list, copy, twin, desc.as_ref()),
                    None => {
                        *cast_dirty = true;
                        cast_use.wrote(*resource);
                    }
                }
            }
        }
        (View::Placed(false, resource, _), ResourceType::Srv)
            if resource[0] != 1 && !placed_is_some && kept_is_some =>
        {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::OTHER, 1);
            steady = Some(Steady::ListTexture);
        }
        _ => {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::OTHER, 1);
        }
    }
    steady
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
pub(super) fn readable_unstaged(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    stores: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
    fed_held_list: &mut u64,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::OTHER, 1);
        return Some(Steady::Any);
    }
    let fresh_placed = crate::descriptor::host::placed_texture(view);
    let placed_is_some = fresh_placed.is_some();
    let view = fresh_placed.as_ref().unwrap_or(view);
    #[cfg(feature = "diagnostics")]
    if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
        drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
    }
    if let Some((copy, address, len)) = crate::descriptor::host::buffer_copy(view) {
        return readable_buffer(list, kind, &copy, address, len, stores, fed_held_list);
    }
    #[cfg(feature = "diagnostics")]
    if view.is_buffer() {
        drawstat::add(drawstat::BUFFER_NONE, 1);
        return None;
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            let this = *resource as This;
            let alias = crate::resource::made_for_views(this);
            let cast = placed_is_some && !alias;
            let copy = crate::resource::host_side_ref(this).map(|(copy, _)| copy);
            return readable_texture_side(
                list,
                kind,
                view,
                cast,
                copy,
                None,
                alias,
                placed_is_some,
                false,
                cast_dirty,
                cast_use,
            );
        }
        (View::Unordered(resource, ..), ResourceType::Uav) => {
            let (copy, twin) = match crate::resource::host_side_with_twin_ref(*resource as This) {
                Some((copy, twin)) => (Some(copy), twin),
                None => (None, None),
            };
            return readable_texture_side(
                list,
                kind,
                view,
                false,
                copy,
                twin,
                false,
                placed_is_some,
                false,
                cast_dirty,
                cast_use,
            );
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::OTHER, 1);
    None
}

/// Tiny per-`State` direct-mapped L1 memo of staged `Shadow` (`Steady::Held`)
/// and sampled-only `HostTexture` (`Steady::Texture`) pointers already confirmed
/// readable on the current `HostList`, eliminating serial L3/DRAM pointer chases
/// into `Shadow` (~700 B) and `HostTexture` inside `readable_staged`.
/// Lazily invalidated whenever `list.id()` (or `list.texture_writes()`) changes;
/// safe without holding extra `Arc`s because `HostList` pins every accepted
/// resource until reset.
#[cfg(not(feature = "diagnostics"))]
pub(super) const READABLE_L1_LEN: usize = 256;

#[cfg(not(feature = "diagnostics"))]
pub(super) struct ReadableL1Cache {
    pub(super) shadow_list: u64,
    pub(super) shadow_valid: [u64; 4],
    pub(super) shadows: [usize; READABLE_L1_LEN],
    pub(super) tex_list: u64,
    pub(super) tex_writes: u64,
    pub(super) tex_valid: [u64; 4],
    pub(super) textures: [usize; READABLE_L1_LEN],
}

#[cfg(not(feature = "diagnostics"))]
impl Default for ReadableL1Cache {
    fn default() -> Self {
        Self {
            shadow_list: 0,
            shadow_valid: [0; 4],
            shadows: [0; READABLE_L1_LEN],
            tex_list: 0,
            tex_writes: 0,
            tex_valid: [0; 4],
            textures: [0; READABLE_L1_LEN],
        }
    }
}

#[cfg(not(feature = "diagnostics"))]
impl ReadableL1Cache {
    #[inline(always)]
    pub(super) fn slot(ptr: usize) -> usize {
        ((ptr >> 6) ^ (ptr >> 12)) & (READABLE_L1_LEN - 1)
    }

    #[inline(always)]
    pub(super) fn lookup_shadow(&self, list_id: u64, ptr: usize) -> Option<bool> {
        if self.shadow_list != list_id {
            return None;
        }
        let idx = Self::slot(ptr);
        if (self.shadow_valid[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        let entry = self.shadows[idx];
        ((entry & !1) == ptr).then_some((entry & 1) != 0)
    }

    #[inline(always)]
    pub(super) fn insert_shadow(&mut self, list_id: u64, ptr: usize, writes: bool) {
        if self.shadow_list != list_id {
            self.shadow_list = list_id;
            self.shadow_valid = [0; 4];
        }
        let idx = Self::slot(ptr);
        self.shadow_valid[idx >> 6] |= 1u64 << (idx & 63);
        self.shadows[idx] = ptr | usize::from(writes);
    }

    #[inline(always)]
    pub(super) fn lookup_texture(&self, list_id: u64, tex_writes: u64, ptr: usize) -> bool {
        if self.tex_list != list_id || self.tex_writes != tex_writes {
            return false;
        }
        let idx = Self::slot(ptr);
        (self.tex_valid[idx >> 6] & (1u64 << (idx & 63))) != 0 && self.textures[idx] == ptr
    }

    #[inline(always)]
    pub(super) fn insert_texture(&mut self, list_id: u64, tex_writes: u64, ptr: usize) {
        if self.tex_list != list_id || self.tex_writes != tex_writes {
            self.tex_list = list_id;
            self.tex_writes = tex_writes;
            self.tex_valid = [0; 4];
        }
        let idx = Self::slot(ptr);
        self.tex_valid[idx >> 6] |= 1u64 << (idx & 63);
        self.textures[idx] = ptr;
    }
}

#[cfg(not(feature = "diagnostics"))]
#[inline(never)]
pub(super) fn readable_texture_side_staged_slow(
    list: &HostList,
    kind: ResourceType,
    tview: &View,
    kept: &crate::descriptor::host::TextureUse,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
) -> Option<Steady> {
    let placed_is_some = kept.placed.is_some();
    let resolved_view = kept.placed.as_ref().unwrap_or(tview);
    readable_texture_side(
        list,
        kind,
        resolved_view,
        kept.side.cast,
        kept.side.copy.as_ref(),
        kept.side.twin.as_ref(),
        kept.side.alias,
        placed_is_some,
        true,
        cast_dirty,
        cast_use,
    )
}

/// Specialized staged-entry path of [`readable`]: avoids passing an unused
/// `taken.view()` across the call boundary and consults [`ReadableL1Cache`]
/// before dereferencing `Shadow` or `HostTexture`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn readable_staged(
    list: &HostList,
    kind: ResourceType,
    taken: &crate::descriptor::stage::Taken,
    stores: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
    fed_held_list: &mut u64,
    #[cfg(not(feature = "diagnostics"))] readable_cache: &mut ReadableL1Cache,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    {
        readable(list, kind, taken.view(), Some(taken), stores, cast_dirty, cast_use, fed_held_list)
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        const {
            assert!(std::mem::align_of::<crate::shadow::Shadow>() >= 8);
            assert!(std::mem::align_of::<crate::resource::HostTexture>() >= 8);
        }
        match taken.resolve_fast(kind == ResourceType::Srv) {
            crate::descriptor::stage::StagedFast::Buffer { shadow, address, len } => {
                let cache_key = if kind != ResourceType::Uav {
                    let list_id = list.id();
                    let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                    if let Some(writes) = readable_cache.lookup_shadow(list_id, ptr) {
                        if len != 0 && crate::host::async_compute_active() {
                            list.note_held_range(shadow, address, len, false);
                        }
                        return Some(Steady::Held { writes });
                    }
                    Some((list_id, ptr))
                } else {
                    None
                };
                shadow.used_again();
                let res = readable_buffer(list, kind, shadow, address, len, stores, fed_held_list);
                if let Some((list_id, ptr)) = cache_key
                    && let Some(Steady::Held { writes }) = res
                {
                    readable_cache.insert_shadow(list_id, ptr, writes);
                }
                res
            }
            crate::descriptor::stage::StagedFast::ShaderTexture {
                resource,
                copy,
                placed,
                no_write_or_rest,
            } => {
                let list_id = list.id();
                let tex_writes = list.texture_writes();
                let ptr = std::sync::Arc::as_ptr(copy) as usize;
                if readable_cache.lookup_texture(list_id, tex_writes, ptr) {
                    list.note_gpu_commands(|| true);
                    return Some(Steady::Texture);
                }
                const SHADER_READ: u32 = 0x40 | 0x80;
                list.uses(resource as This, copy, SHADER_READ);
                copy.note_drawn();
                if !placed || no_write_or_rest {
                    if no_write_or_rest {
                        readable_cache.insert_texture(list_id, tex_writes, ptr);
                    }
                    return Some(Steady::Texture);
                }
                None
            }
            crate::descriptor::stage::StagedFast::Texture { view: tview, texture: Some(kept) } => {
                readable_texture_side_staged_slow(list, kind, tview, kept, cast_dirty, cast_use)
            }
            crate::descriptor::stage::StagedFast::Texture { view: uview, texture: None }
            | crate::descriptor::stage::StagedFast::Other { view: uview } => {
                readable_unstaged(list, kind, uview, stores, cast_dirty, cast_use, fed_held_list)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
    stores: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
    fed_held_list: &mut u64,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Single-branch fused staged resolution: zero `Option<TextureSide>` /
    // `Option<View>` / `Option<(Found, u64, u64)>` Drop locals on the 99.88%
    // hot path (`StagedResolved::Buffer` and kept `StagedResolved::Texture`).
    if let Some(taken) = staged {
        match taken.resolve() {
            crate::descriptor::stage::StagedResolved::Buffer { view: bview, answer: ((shadow, address, len), _stamp, _range) } => {
                #[cfg(feature = "diagnostics")]
                {
                    drawstat::add(drawstat::RESOLVED_STAGED, 1);
                    if crate::perf_flags::diag_checks() {
                        let now = crate::descriptor::host::buffer_copy(bview);
                        resolved_check::compare(
                            Asker::TableView.words(),
                            "the staged view",
                            address,
                            len,
                            _stamp,
                            Some(_range),
                            Some((shadow, address, len)),
                            now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                        );
                    }
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = bview;
                shadow.used_again();
                return readable_buffer(list, kind, shadow, address, len, stores, fed_held_list);
            }
            crate::descriptor::stage::StagedResolved::Texture { view: tview, texture: Some(kept) } => {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::descriptor::host::texture_check;
                    drawstat::add(drawstat::TEXTURE_KEPT, 1);
                    if crate::perf_flags::diag_checks() {
                        texture_check::compare(tview, kept);
                    }
                }
                let placed_is_some = kept.placed.is_some();
                let resolved_view = kept.placed.as_ref().unwrap_or(tview);
                return readable_texture_side(
                    list,
                    kind,
                    resolved_view,
                    kept.side.cast,
                    kept.side.copy.as_ref(),
                    kept.side.twin.as_ref(),
                    kept.side.alias,
                    placed_is_some,
                    true,
                    cast_dirty,
                    cast_use,
                );
            }
            crate::descriptor::stage::StagedResolved::Texture { view: uview, texture: None }
            | crate::descriptor::stage::StagedResolved::Other { view: uview } => {
                return readable_unstaged(list, kind, uview, stores, cast_dirty, cast_use, fed_held_list);
            }
        }
    }
    readable_unstaged(list, kind, view, stores, cast_dirty, cast_use, fed_held_list)
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16
                && !crate::regions::owned(*address as usize, 16)
                && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}
