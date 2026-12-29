//! The PC container around emitted DXIL: feature flags (`SFI0`), the
//! signatures (`ISG1`, `OSG1`), pipeline state validation (`PSV0`) and the
//! program (`DXIL`), laid out as validator version 1.6 lays them out, plus
//! the container hash that D3D12 checks.

/// One signature element: one row (D3D12 links stages by semantic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SigElement {
    pub name: String,
    pub index: u32,
    /// DXIL semantic kind (0 arbitrary, 1 vertex id, 3 position, 16 target...).
    pub kind: u8,
    /// DXIL component type (4 i32, 5 u32, 9 f32, 1 i1).
    pub comp: u8,
    /// DXIL interpolation mode (0 for none).
    pub interp: u8,
    /// Start row, if the element has a register.
    pub row: Option<u32>,
    pub col: u8,
    pub cols: u8,
    /// Components read (inputs) or written (outputs), relative to `col`.
    pub usage: u8,
    /// 16-bit on the console (declared 32-bit here).
    pub half: bool,
}

impl SigElement {
    fn system_value(&self) -> u32 {
        match self.kind {
            1 => 6,  // vertex id
            2 => 8,  // instance id
            3 => 1,  // position
            4 => 4,  // render target array index
            5 => 5,  // viewport array index
            6 => 2,  // clip distance
            7 => 3,  // cull distance
            10 => 7, // primitive id
            12 => 10,
            13 => 9, // front face
            14 => 66,
            15 => 70,
            16 => 64, // target
            17 => 65, // depth
            18 => 68,
            19 => 67,
            20 => 69,
            28 => 23, // barycentrics
            30 => 25, // cull primitive
            _ => 0,
        }
    }

    fn sig_comp(&self) -> u32 {
        match self.comp {
            1 | 5 => 1, // bool and u32
            4 => 2,
            9 => 3,
            _ => 0,
        }
    }

    fn mask(&self) -> u8 {
        ((1u8 << self.cols) - 1) << self.col
    }
}

/// `ISG1`/`OSG1`: 32-byte rows, then the names.
pub(crate) fn signature(elements: &[SigElement], input: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((elements.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    // Validator 1.6 writes one name per element in element order, repeats
    // included, except that system values share theirs (it keys names by
    // the semantic's string, which is one static string per system value);
    // the validator breaks register ties by serialized semantic offset,
    // independent of the channel mask (`63-sixseven fb10fca` / `LarpCity faf162a6`, `W11D++-2`).
    let mut offsets: Vec<u32> = Vec::new();
    let mut next = 8 + 32 * elements.len() as u32;
    let mut names = Vec::new();
    for (i, e) in elements.iter().enumerate() {
        let shared = (e.kind != 0)
            .then(|| (0..i).find(|&j| elements[j].kind == e.kind))
            .flatten();
        match shared {
            Some(j) => offsets.push(offsets[j]),
            None => {
                offsets.push(next);
                next += e.name.len() as u32 + 1;
                names.push(&e.name);
            }
        }
    }
    let mut order: Vec<usize> = (0..elements.len()).collect();
    order.sort_by_key(|&i| (elements[i].row.unwrap_or(u32::MAX), offsets[i]));
    for i in order {
        let (e, offset) = (&elements[i], offsets[i]);
        let used = e.usage << e.col;
        let rw = if input { used } else { !used & 0xf };
        for v in [
            0,
            offset,
            e.index,
            e.system_value(),
            e.sig_comp(),
            e.row.unwrap_or(u32::MAX),
        ] {
            out.extend(v.to_le_bytes());
        }
        out.extend([e.mask(), rw, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    for name in names {
        out.extend(name.as_bytes());
        out.push(0);
    }
    out
}

/// Inspects LLVM 3.7 bitcode (`BC\xC0\xDE`) for surviving `addrspace(3)`
/// (groupshared / LDS) `GLOBALVAR` declarations and sums their byte size.
///
/// Handles both unabbreviated records (emitted by `Module::write()`) and
/// abbreviated bitcode with `BLOCKINFO_BLOCK` / `DEFINE_ABBREV` (emitted by
/// `dxcompiler.dll`). Returns `Some(0)` when no `addrspace(3)` global survives
/// (or all surviving ones are zero-length), `Some(bytes)` when live LDS globals
/// survive (each rounded up to 4-byte allocation alignment), or `None` if the
/// bitcode is malformed or contains an unsized/unsupported LDS type (fail closed).
pub(crate) fn bitcode_live_lds_bytes(bitcode: &[u8]) -> Option<u32> {
    const BLOCKINFO_BLOCK: u64 = 0;
    const MODULE_BLOCK: u64 = 8;
    const TYPE_BLOCK: u64 = 17;

    const END_BLOCK: u64 = 0;
    const ENTER_SUBBLOCK: u64 = 1;
    const DEFINE_ABBREV: u64 = 2;
    const UNABBREV_RECORD: u64 = 3;

    const MAX_RECORDS_GUARD: usize = 65_536;

    #[derive(Clone, Copy)]
    enum AbbrevOp {
        Literal(u64),
        Fixed(u32),
        Vbr(u32),
        Char6,
    }

    #[derive(Clone)]
    enum AbbrevItem {
        Scalar(AbbrevOp),
        Array(AbbrevOp),
        Blob,
    }

    enum BcType {
        Scalar { bytes: u64, align: u64 },
        Ptr { pointee: usize, space: u32 },
        Array { count: u64, elem: usize },
        Vector { count: u64, elem: usize },
        Struct { fields: Vec<usize>, packed: bool },
        Unsized,
    }

    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> Bits<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }

        fn remaining(&self) -> usize {
            self.data.len().saturating_mul(8).saturating_sub(self.pos)
        }

        fn read(&mut self, width: u32) -> Option<u64> {
            if width == 0 {
                return Some(0);
            }
            if width > 64 || self.remaining() < width as usize {
                return None;
            }
            let mut out = 0u64;
            let mut got = 0u32;
            while got < width {
                let byte = *self.data.get(self.pos / 8)? as u64;
                let bit = (self.pos % 8) as u32;
                let take = (width - got).min(8 - bit);
                let mask = if take == 8 { 0xff } else { (1u64 << take) - 1 };
                out |= ((byte >> bit) & mask) << got;
                self.pos += take as usize;
                got += take;
            }
            Some(out)
        }

        fn vbr(&mut self, width: u32) -> Option<u64> {
            if width < 2 || width > 32 {
                return None;
            }
            let data_bits = width - 1;
            let data_mask = (1u64 << data_bits) - 1;
            let cont_bit = 1u64 << data_bits;
            let mut out = 0u64;
            let mut shift = 0u32;
            loop {
                let chunk = self.read(width)?;
                let piece = chunk & data_mask;
                if shift >= 64 || (shift > 0 && (piece << shift) >> shift != piece) {
                    return None;
                }
                out |= piece << shift;
                if chunk & cont_bit == 0 {
                    return Some(out);
                }
                shift = shift.checked_add(data_bits)?;
            }
        }

        fn align32(&mut self) -> Option<()> {
            let aligned = self.pos.checked_add(31)? & !31;
            if aligned > self.data.len().checked_mul(8)? {
                return None;
            }
            self.pos = aligned;
            Some(())
        }

        fn skip_bits(&mut self, n: usize) -> Option<()> {
            if self.remaining() < n {
                return None;
            }
            self.pos += n;
            Some(())
        }

        fn read_abbrev_op(&mut self) -> Option<AbbrevOp> {
            let is_lit = self.read(1)?;
            if is_lit == 1 {
                return Some(AbbrevOp::Literal(self.vbr(8)?));
            }
            match self.read(3)? {
                1 => Some(AbbrevOp::Fixed(self.vbr(5)? as u32)),
                2 => Some(AbbrevOp::Vbr(self.vbr(5)? as u32)),
                4 => Some(AbbrevOp::Char6),
                _ => None,
            }
        }

        fn read_define_abbrev(&mut self) -> Option<Vec<AbbrevItem>> {
            let count = self.vbr(5)? as usize;
            if count == 0 || count > 256 {
                return None;
            }
            let mut items = Vec::with_capacity(count);
            let mut i = 0;
            while i < count {
                let is_lit = self.read(1)?;
                if is_lit == 1 {
                    items.push(AbbrevItem::Scalar(AbbrevOp::Literal(self.vbr(8)?)));
                    i += 1;
                    continue;
                }
                match self.read(3)? {
                    1 => items.push(AbbrevItem::Scalar(AbbrevOp::Fixed(self.vbr(5)? as u32))),
                    2 => items.push(AbbrevItem::Scalar(AbbrevOp::Vbr(self.vbr(5)? as u32))),
                    3 => {
                        if i + 2 != count {
                            return None;
                        }
                        let elem = self.read_abbrev_op()?;
                        items.push(AbbrevItem::Array(elem));
                        break;
                    }
                    4 => items.push(AbbrevItem::Scalar(AbbrevOp::Char6)),
                    5 => {
                        if i + 1 != count {
                            return None;
                        }
                        items.push(AbbrevItem::Blob);
                        break;
                    }
                    _ => return None,
                }
                i += 1;
            }
            Some(items)
        }

        fn eval_op(&mut self, op: AbbrevOp) -> Option<u64> {
            match op {
                AbbrevOp::Literal(v) => Some(v),
                AbbrevOp::Fixed(w) => self.read(w),
                AbbrevOp::Vbr(w) => self.vbr(w),
                AbbrevOp::Char6 => {
                    let c = self.read(6)? as u8;
                    let ch = match c {
                        0..=25 => b'a' + c,
                        26..=51 => b'A' + (c - 26),
                        52..=61 => b'0' + (c - 52),
                        62 => b'.',
                        63 => b'_',
                        _ => return None,
                    };
                    Some(u64::from(ch))
                }
            }
        }

        fn read_record(&mut self, abbrev_id: u64, abbrevs: &[Vec<AbbrevItem>], out: &mut Vec<u64>) -> Option<Option<u64>> {
            out.clear();
            if abbrev_id == UNABBREV_RECORD {
                let code = self.vbr(6)?;
                let len = self.vbr(6)? as usize;
                if len > MAX_RECORDS_GUARD {
                    return None;
                }
                out.reserve(len);
                for _ in 0..len {
                    out.push(self.vbr(6)?);
                }
                return Some(Some(code));
            }
            let idx = usize::try_from(abbrev_id.checked_sub(4)?).ok()?;
            let items = abbrevs.get(idx)?;
            let mut code = None;
            let mut push_val = |v: u64| {
                if code.is_none() {
                    code = Some(v);
                } else {
                    out.push(v);
                }
            };
            for item in items {
                match *item {
                    AbbrevItem::Scalar(op) => push_val(self.eval_op(op)?),
                    AbbrevItem::Array(elem) => {
                        let len = self.vbr(6)? as usize;
                        if len > MAX_RECORDS_GUARD {
                            return None;
                        }
                        for _ in 0..len {
                            push_val(self.eval_op(elem)?);
                        }
                    }
                    AbbrevItem::Blob => {
                        let len = self.vbr(6)? as usize;
                        self.align32()?;
                        self.skip_bits(len.checked_mul(8)?)?;
                        self.align32()?;
                        return Some(None);
                    }
                }
            }
            Some(code)
        }
    }

    fn type_layout(types: &[BcType], idx: usize, depth: u32) -> Option<(u64, u64)> {
        if depth > 16 {
            return None;
        }
        match types.get(idx)? {
            BcType::Scalar { bytes, align } => Some((*bytes, *align)),
            BcType::Array { count, elem } => {
                if *count == 0 {
                    let (_, align) = type_layout(types, *elem, depth + 1)?;
                    return Some((0, align));
                }
                let (size, align) = type_layout(types, *elem, depth + 1)?;
                let stride = size.checked_next_multiple_of(align.max(1))?;
                Some((stride.checked_mul(*count)?, align.max(1)))
            }
            BcType::Vector { count, elem } => {
                let (size, align) = type_layout(types, *elem, depth + 1)?;
                let total = size.checked_mul(*count)?;
                let vec_align = total.next_power_of_two().max(align).min(16);
                Some((total, vec_align))
            }
            BcType::Struct { fields, packed } => {
                let mut offset = 0u64;
                let mut max_align = 1u64;
                for &f in fields {
                    let (size, align) = type_layout(types, f, depth + 1)?;
                    let eff_align = if *packed { 1 } else { align.max(1) };
                    offset = offset.checked_next_multiple_of(eff_align)?;
                    offset = offset.checked_add(size)?;
                    max_align = max_align.max(eff_align);
                }
                let total = if *packed {
                    offset
                } else {
                    offset.checked_next_multiple_of(max_align)?
                };
                Some((total, max_align))
            }
            BcType::Ptr { .. } | BcType::Unsized => None,
        }
    }

    fn parse_blockinfo(
        r: &mut Bits<'_>,
        abbrev_w: u32,
        defaults: &mut std::collections::HashMap<u64, Vec<Vec<AbbrevItem>>>,
    ) -> Option<()> {
        let mut ops = Vec::new();
        let mut current_bid: Option<u64> = None;
        loop {
            let abbrev = r.read(abbrev_w)?;
            match abbrev {
                END_BLOCK => {
                    r.align32()?;
                    return Some(());
                }
                ENTER_SUBBLOCK => {
                    let _bid = r.vbr(8)?;
                    let _nw = r.vbr(4)?;
                    r.align32()?;
                    let words = r.read(32)? as usize;
                    r.skip_bits(words.checked_mul(32)?)?;
                }
                DEFINE_ABBREV => {
                    let ab = r.read_define_abbrev()?;
                    if let Some(bid) = current_bid {
                        let list = defaults.entry(bid).or_default();
                        if list.len() > MAX_RECORDS_GUARD {
                            return None;
                        }
                        list.push(ab);
                    }
                }
                other => {
                    if let Some(1) = r.read_record(other, &[], &mut ops)? {
                        current_bid = ops.first().copied();
                    }
                }
            }
        }
    }

    fn parse_type_block(
        r: &mut Bits<'_>,
        abbrev_w: u32,
        defaults: &std::collections::HashMap<u64, Vec<Vec<AbbrevItem>>>,
        types: &mut Vec<BcType>,
    ) -> Option<()> {
        let mut abbrevs = defaults.get(&TYPE_BLOCK).cloned().unwrap_or_default();
        let mut ops = Vec::new();
        loop {
            let abbrev = r.read(abbrev_w)?;
            match abbrev {
                END_BLOCK => {
                    r.align32()?;
                    return Some(());
                }
                ENTER_SUBBLOCK => {
                    let _bid = r.vbr(8)?;
                    let _nw = r.vbr(4)?;
                    r.align32()?;
                    let words = r.read(32)? as usize;
                    r.skip_bits(words.checked_mul(32)?)?;
                }
                DEFINE_ABBREV => {
                    if abbrevs.len() > MAX_RECORDS_GUARD {
                        return None;
                    }
                    abbrevs.push(r.read_define_abbrev()?);
                }
                other => {
                    let Some(code) = r.read_record(other, &abbrevs, &mut ops)? else {
                        continue;
                    };
                    if types.len() > MAX_RECORDS_GUARD {
                        return None;
                    }
                    match code {
                        1 | 19 => {} // NUMENTRY / STRUCT_NAME
                        2 | 5 | 6 | 9 | 13 | 14 | 15 | 16 | 21 => types.push(BcType::Unsized),
                        3 => types.push(BcType::Scalar { bytes: 4, align: 4 }),
                        4 => types.push(BcType::Scalar { bytes: 8, align: 8 }),
                        7 => {
                            let bits = *ops.first()?;
                            let bytes = bits.div_ceil(8).max(1);
                            let align = bytes.next_power_of_two().min(8);
                            types.push(BcType::Scalar { bytes, align });
                        }
                        8 => {
                            let pointee = usize::try_from(*ops.first()?).ok()?;
                            let space = u32::try_from(ops.get(1).copied().unwrap_or(0)).ok()?;
                            types.push(BcType::Ptr { pointee, space });
                        }
                        10 => types.push(BcType::Scalar { bytes: 2, align: 2 }),
                        11 => {
                            let count = *ops.first()?;
                            let elem = usize::try_from(*ops.get(1)?).ok()?;
                            types.push(BcType::Array { count, elem });
                        }
                        12 => {
                            let count = *ops.first()?;
                            let elem = usize::try_from(*ops.get(1)?).ok()?;
                            types.push(BcType::Vector { count, elem });
                        }
                        18 | 20 => {
                            let packed = ops.first().copied().unwrap_or(0) != 0;
                            let mut fields = Vec::with_capacity(ops.len().saturating_sub(1));
                            for &f in ops.iter().skip(1) {
                                fields.push(usize::try_from(f).ok()?);
                            }
                            types.push(BcType::Struct { fields, packed });
                        }
                        _ => types.push(BcType::Unsized),
                    }
                }
            }
        }
    }

    if bitcode.len() < 8 || &bitcode[0..4] != b"BC\xC0\xDE" {
        return None;
    }
    let mut r = Bits::new(&bitcode[4..]);
    let mut defaults: std::collections::HashMap<u64, Vec<Vec<AbbrevItem>>> =
        std::collections::HashMap::new();
    let mut types: Vec<BcType> = Vec::new();
    let mut lds_globals: Vec<(usize, bool)> = Vec::new();
    let mut saw_module = false;

    while r.remaining() >= 2 {
        let abbrev = r.read(2)?;
        if abbrev == END_BLOCK {
            break;
        }
        if abbrev != ENTER_SUBBLOCK {
            return None;
        }
        let bid = r.vbr(8)?;
        let nw = r.vbr(4)? as u32;
        r.align32()?;
        let words = r.read(32)? as usize;
        let end_pos = r.pos.checked_add(words.checked_mul(32)?)?;
        if end_pos > r.data.len().checked_mul(8)? {
            return None;
        }
        if bid == BLOCKINFO_BLOCK {
            parse_blockinfo(&mut r, nw, &mut defaults)?;
            r.pos = end_pos;
            continue;
        }
        if bid != MODULE_BLOCK {
            r.pos = end_pos;
            continue;
        }
        saw_module = true;
        let mut abbrevs = defaults.get(&MODULE_BLOCK).cloned().unwrap_or_default();
        let mut ops = Vec::new();
        while r.pos < end_pos {
            let ab = r.read(nw)?;
            match ab {
                END_BLOCK => {
                    r.align32()?;
                    break;
                }
                ENTER_SUBBLOCK => {
                    let sub_id = r.vbr(8)?;
                    let sub_w = r.vbr(4)? as u32;
                    r.align32()?;
                    let sub_words = r.read(32)? as usize;
                    let sub_end = r.pos.checked_add(sub_words.checked_mul(32)?)?;
                    if sub_end > end_pos {
                        return None;
                    }
                    match sub_id {
                        BLOCKINFO_BLOCK => {
                            let prev_len = defaults.get(&MODULE_BLOCK).map_or(0, Vec::len);
                            parse_blockinfo(&mut r, sub_w, &mut defaults)?;
                            if let Some(list) = defaults.get(&MODULE_BLOCK)
                                && list.len() > prev_len
                            {
                                let added = list[prev_len..].iter().cloned();
                                let tail = abbrevs.split_off(prev_len.min(abbrevs.len()));
                                abbrevs.extend(added);
                                abbrevs.extend(tail);
                            }
                        }
                        TYPE_BLOCK => parse_type_block(&mut r, sub_w, &defaults, &mut types)?,
                        _ => {}
                    }
                    r.pos = sub_end;
                }
                DEFINE_ABBREV => {
                    if abbrevs.len() > MAX_RECORDS_GUARD {
                        return None;
                    }
                    abbrevs.push(r.read_define_abbrev()?);
                }
                other => {
                    if let Some(7) = r.read_record(other, &abbrevs, &mut ops)? {
                        if ops.len() < 2 {
                            return None;
                        }
                        let ty_idx = usize::try_from(ops[0]).ok()?;
                        let flags = ops[1];
                        let explicit_type = (flags & 2) != 0;
                        if explicit_type {
                            let space = (flags >> 2) as u32;
                            if space == 3 {
                                lds_globals.push((ty_idx, true));
                            }
                        } else {
                            lds_globals.push((ty_idx, false));
                        }
                    }
                }
            }
        }
        r.pos = end_pos;
    }

    if !saw_module {
        return None;
    }
    let mut total_bytes = 0u64;
    for (ty_idx, explicit_type) in lds_globals {
        let pointee = if explicit_type {
            ty_idx
        } else {
            match types.get(ty_idx)? {
                BcType::Ptr { pointee, space: 3 } => *pointee,
                BcType::Ptr { .. } => continue,
                _ => return None,
            }
        };
        let (size, _) = type_layout(&types, pointee, 0)?;
        if size > 0 {
            total_bytes = total_bytes.checked_add(size.checked_next_multiple_of(4)?)?;
        }
    }
    u32::try_from(total_bytes).ok()
}

/// The most a mesh shader's outputs may take, in bytes (D3D12).
pub(crate) const MESH_OUTPUT_LIMIT: u64 = 32 * 1024;

/// A mesh shader's output size as the DXIL validator measures it against
/// [`MESH_OUTPUT_LIMIT`]: 4 bytes per component of every vertex element
/// and primitive element, times the maxima rounded up to multiples of 32.
pub(crate) fn mesh_output_bytes(
    vertex: &[SigElement],
    primitive: &[SigElement],
    max_vertices: u32,
    max_primitives: u32,
) -> u64 {
    let scalars = |els: &[SigElement]| els.iter().map(|e| u64::from(e.cols)).sum::<u64>();
    let align = |n: u32| u64::from(n).next_multiple_of(32);
    4 * (scalars(vertex) * align(max_vertices) + scalars(primitive) * align(max_primitives))
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 4 raw SRV, 7 raw UAV.
    pub kind: u32,
    pub space: u32,
    pub register: u32,
    /// Inclusive upper register bound (`register` for single bindings, `u32::MAX` for unbounded tables).
    pub upper: u32,
    /// DXIL resource kind (13 cbuffer, 14 sampler).
    pub dxil_kind: u32,
}

pub(crate) struct Psv<'a> {
    /// PSV shader kind: 0 pixel, 1 vertex, 2 geometry, 5 compute.
    pub stage: u8,
    /// Vertex: writes `SV_Position`. Pixel: writes depth.
    pub flag: bool,
    pub inputs: &'a [SigElement],
    pub outputs: &'a [SigElement],
    /// Mesh: per-primitive outputs.
    pub prims: &'a [SigElement],
    /// Mesh: its state and the group-shared bytes it declares.
    pub mesh: Option<(super::shader::Mesh, u32)>,
    /// Geometry (triangles in, triangle strips out on stream 0): its
    /// maximum vertex count. `flag`: writes `SV_Position`.
    pub geometry: Option<u32>,
    pub bindings: &'a [Binding],
    /// Compute: thread-group size and required wave size.
    pub threads: [u32; 3],
    pub wave_size: Option<u32>,
    /// Exact input-to-output scalar dependency bitmask table (`ni * no.div_ceil(32)` u32s),
    /// matching `dx.viewIdState` when `Some`; `None` falls back to conservative all-ones.
    pub view_id: Option<&'a [u32]>,
    /// Shader model minor version (6..=10); SM 6.8–6.9 uses `PSVRuntimeInfo3` (52 bytes),
    /// SM 6.10+ uses `PSVRuntimeInfo4` (60 bytes, DXIL Validator 1.10+).
    pub sm_minor: u32,
}

/// `PSV0` with runtime info version 2 (SM 6.6–6.7, 48 bytes), version 3 (SM 6.8–6.9, 52 bytes),
/// or version 4 (SM 6.10+, 60 bytes).
pub(crate) fn psv(p: &Psv) -> Vec<u8> {
    let vectors = |els: &[SigElement]| {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0)
    };
    let (in_vectors, out_vectors) = (vectors(p.inputs), vectors(p.outputs));
    let mut out = Vec::new();
    let u32s = |out: &mut Vec<u8>, vs: &[u32]| {
        for v in vs {
            out.extend(v.to_le_bytes());
        }
    };
    let is_psv3 = p.sm_minor >= 8;
    let is_psv4 = p.sm_minor >= 10;
    // Names of arbitrary semantics (system values use ""), plus entry name for PSV3+.
    let mut strings = vec![0u8];
    let entry_name_off = if is_psv3 {
        let off = strings.len() as u32;
        strings.extend_from_slice(b"main\0");
        off
    } else {
        0
    };
    let runtime_info_size = if is_psv4 {
        60
    } else if is_psv3 {
        52
    } else {
        48
    };
    u32s(&mut out, &[runtime_info_size]);
    let mut info = [0u8; 48];
    info[0] = u8::from(p.flag);
    if p.stage == 0 {
        // PSInfo.SampleFrequency: an input interpolated per sample, or the
        // sample index.
        info[1] = u8::from(
            p.inputs
                .iter()
                .any(|e| matches!(e.interp, 6 | 7) || e.kind == 12),
        );
    }
    let (min, max) = p.wave_size.map_or((0, u32::MAX), |n| (n, n));
    info[16..20].copy_from_slice(&min.to_le_bytes());
    info[20..24].copy_from_slice(&max.to_le_bytes());
    info[24] = p.stage;
    for (k, n) in p.threads.into_iter().enumerate() {
        info[36 + 4 * k..40 + 4 * k].copy_from_slice(&n.to_le_bytes());
    }
    info[28] = p.inputs.len() as u8;
    info[29] = p.outputs.len() as u8;
    info[31] = in_vectors as u8;
    info[32] = out_vectors as u8;
    if let Some((mesh, shared)) = p.mesh {
        info[0..4].copy_from_slice(&shared.to_le_bytes());
        info[12..14].copy_from_slice(&(mesh.max_vertices as u16).to_le_bytes());
        info[14..16].copy_from_slice(&(mesh.max_primitives as u16).to_le_bytes());
        info[26] = vectors(p.prims) as u8;
        info[27] = mesh.topology;
        info[30] = p.prims.len() as u8;
    }
    if let Some(max_vertices) = p.geometry {
        // Input primitive (3: triangles), output topology (5: triangle
        // strips), stream mask, position written; the vertex maximum.
        info[0..4].copy_from_slice(&3u32.to_le_bytes());
        info[4..8].copy_from_slice(&5u32.to_le_bytes());
        info[8..12].copy_from_slice(&1u32.to_le_bytes());
        info[12] = u8::from(p.flag);
        info[26..28].copy_from_slice(&(max_vertices as u16).to_le_bytes());
    }
    out.extend(info);
    if is_psv3 {
        out.extend(entry_name_off.to_le_bytes());
    }
    if is_psv4 {
        // PSVRuntimeInfo4 (DXIL 1.10 / SM 6.10): 8-byte extension past PSVRuntimeInfo3.
        out.extend([0u8; 8]);
    }
    u32s(&mut out, &[p.bindings.len() as u32]);
    if !p.bindings.is_empty() {
        u32s(&mut out, &[24]);
        for b in p.bindings {
            u32s(
                &mut out,
                &[b.kind, b.space, b.register, b.upper, b.dxil_kind, 0],
            );
        }
    }
    let mut indices: Vec<u32> = Vec::new();
    let mut elements = Vec::new();
    for e in p.inputs.iter().chain(p.outputs).chain(p.prims) {
        let name = if e.kind == 0 {
            let needle: Vec<u8> = e.name.bytes().chain([0]).collect();
            match find(&strings, &needle) {
                Some(at) => at,
                None => {
                    strings.extend(&needle);
                    strings.len() - needle.len()
                }
            }
        } else {
            0
        };
        let index = match indices.iter().position(|&i| i == e.index) {
            Some(at) => at,
            None => {
                indices.push(e.index);
                indices.len() - 1
            }
        };
        let (start, alloc) = match e.row {
            Some(r) => (r as u8, 0x40 | (e.col << 4)),
            None => (0, 0),
        };
        elements.push((name as u32, index as u32, start, e.cols | alloc, e));
    }
    strings.resize(strings.len().next_multiple_of(4), 0);
    u32s(&mut out, &[strings.len() as u32]);
    out.extend(&strings);
    u32s(&mut out, &[indices.len() as u32]);
    u32s(&mut out, &indices);
    if !elements.is_empty() {
        u32s(&mut out, &[16]);
        for (name, index, start, cols, e) in elements {
            u32s(&mut out, &[name, index]);
            out.extend([1, start, cols, e.kind, e.sig_comp() as u8, e.interp, 0, 0]);
        }
    }
    // Input-to-output dependencies, matching `dx.viewIdState` (exact when provided,
    // conservative all-ones otherwise).
    if in_vectors > 0 && out_vectors > 0 {
        let scalars = |els: &[SigElement]| {
            els.iter()
                .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                .max()
                .unwrap_or(0)
        };
        let (ni, no) = (scalars(p.inputs), scalars(p.outputs));
        let per = (out_vectors * 4).div_ceil(32);
        let exact_per = no.div_ceil(32);
        for i in 0..in_vectors * 4 {
            for k in 0..per {
                let mask = if i < ni {
                    if let Some(deps) = p.view_id {
                        if k < exact_per {
                            deps[(i * exact_per + k) as usize]
                        } else {
                            0
                        }
                    } else {
                        let bits = no.saturating_sub(32 * k).min(32);
                        if bits == 32 {
                            u32::MAX
                        } else {
                            (1u32 << bits) - 1
                        }
                    }
                } else {
                    0
                };
                u32s(&mut out, &[mask]);
            }
        }
    }
    out
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let mut at = 0;
    while at < hay.len() {
        let end = hay[at..]
            .iter()
            .position(|&b| b == 0)
            .map_or(hay.len(), |n| at + n + 1);
        if &hay[at..end] == needle {
            return Some(at);
        }
        at = end;
    }
    None
}

/// The container: parts in order, hashed.
pub(crate) fn build(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend(b"DXBC");
    out.extend([0; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend(*fourcc);
        out.extend((d.len() as u32).to_le_bytes());
        out.extend(*d);
    }
    let digest = hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

/// Standard RFC 1321 MD5 sine constants: `floor(|sin(i + 1)| * 2^32)`.
const MD5_K: [u32; 64] = [
    0xd76a_a478, 0xe8c7_b756, 0x2420_70db, 0xc1bd_ceee,
    0xf57c_0faf, 0x4787_c62a, 0xa830_4613, 0xfd46_9501,
    0x6980_98d8, 0x8b44_f7af, 0xffff_5bb1, 0x895c_d7be,
    0x6b90_1122, 0xfd98_7193, 0xa679_438e, 0x49b4_0821,
    0xf61e_2562, 0xc040_b340, 0x265e_5a51, 0xe9b6_c7aa,
    0xd62f_105d, 0x0244_1453, 0xd8a1_e681, 0xe7d3_fbc8,
    0x21e1_cde6, 0xc337_07d6, 0xf4d5_0d87, 0x455a_14ed,
    0xa9e3_e905, 0xfcef_a3f8, 0x676f_02d9, 0x8d2a_4c8a,
    0xfffa_3942, 0x8771_f681, 0x6d9d_6122, 0xfde5_380c,
    0xa4be_ea44, 0x4bde_cfa9, 0xf6bb_4b60, 0xbebf_bc70,
    0x289b_7ec6, 0xeaa1_27fa, 0xd4ef_3085, 0x0488_1d05,
    0xd9d4_d039, 0xe6db_99e5, 0x1fa2_7cf8, 0xc4ac_5665,
    0xf429_2244, 0x432a_ff97, 0xab94_23a7, 0xfc93_a039,
    0x655b_59c3, 0x8f0c_cc92, 0xffef_f47d, 0x8584_5dd1,
    0x6fa8_7e4f, 0xfe2c_e6e0, 0xa301_4314, 0x4e08_11a1,
    0xf753_7e82, 0xbd3a_f235, 0x2ad7_d2bb, 0xeb86_d391,
];

/// The container hash D3D12 checks: MD5 whose last block carries the bit
/// count first and `2 × bytes + 1` last instead of standard padding.
pub(crate) fn hash(data: &[u8]) -> [u8; 16] {
    let len = data.len();
    let left = len % 64;
    let mut tail = [0u8; 128];
    let tail_len = if left < 56 {
        tail[..4].copy_from_slice(&((len as u32) << 3).to_le_bytes());
        tail[4..4 + left].copy_from_slice(&data[len - left..]);
        tail[4 + left] = 0x80;
        tail[60..64].copy_from_slice(&(((len as u32) << 1) | 1).to_le_bytes());
        64
    } else {
        tail[..left].copy_from_slice(&data[len - left..]);
        tail[left] = 0x80;
        tail[64..68].copy_from_slice(&((len as u32) << 3).to_le_bytes());
        tail[124..128].copy_from_slice(&(((len as u32) << 1) | 1).to_le_bytes());
        128
    };
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    for block in data[..len - left]
        .as_chunks::<64>()
        .0
        .iter()
        .chain(tail[..tail_len].as_chunks::<64>().0)
    {
        md5_block(&mut state, block);
    }
    let mut out = [0; 16];
    for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        o.copy_from_slice(&s.to_le_bytes());
    }
    out
}

#[inline]
fn md5_block(state: &mut [u32; 4], block: &[u8; 64]) {
    const S0: [u32; 4] = [7, 12, 17, 22];
    const S1: [u32; 4] = [5, 9, 14, 20];
    const S2: [u32; 4] = [4, 11, 16, 23];
    const S3: [u32; 4] = [6, 10, 15, 21];

    let mut x = [0u32; 16];
    for (dst, chunk) in x.iter_mut().zip(block.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(*chunk);
    }
    let [mut a, mut b, mut c, mut d] = *state;

    for i in 0..16 {
        let f = (b & c) | (!b & d);
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[i])
            .rotate_left(S0[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }
    for i in 16..32 {
        let f = (d & b) | (!d & c);
        let g = (5 * i + 1) & 15;
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[g])
            .rotate_left(S1[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }
    for i in 32..48 {
        let f = b ^ c ^ d;
        let g = (3 * i + 5) & 15;
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[g])
            .rotate_left(S2[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }
    for i in 48..64 {
        let f = c ^ (b | !d);
        let g = (7 * i) & 15;
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[g])
            .rotate_left(S3[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Original reference implementation (dynamic `sin()` + `Vec` allocations).
    fn hash_reference(data: &[u8]) -> [u8; 16] {
        const S: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
        let len = data.len();
        let left = len % 64;
        let mut tail = Vec::with_capacity(128);
        if left < 56 {
            tail.extend(((len as u32) << 3).to_le_bytes());
            tail.extend(&data[len - left..]);
            tail.push(0x80);
            tail.resize(60, 0);
        } else {
            tail.extend(&data[len - left..]);
            tail.push(0x80);
            tail.resize(64, 0);
            tail.extend(((len as u32) << 3).to_le_bytes());
            tail.resize(124, 0);
        }
        tail.extend(((len as u32) << 1 | 1).to_le_bytes());
        let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        for block in data[..len - left]
            .as_chunks::<64>()
            .0
            .iter()
            .chain(tail.as_chunks::<64>().0)
        {
            let x: Vec<u32> = block.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let [mut a, mut b, mut c, mut d] = state;
            for i in 0..64 {
                let (f, g) = match i / 16 {
                    0 => ((b & c) | (!b & d), i),
                    1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                    2 => (b ^ c ^ d, (3 * i + 5) % 16),
                    _ => (c ^ (b | !d), (7 * i) % 16),
                };
                let k = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
                let rotated = a
                    .wrapping_add(f)
                    .wrapping_add(k)
                    .wrapping_add(x[g])
                    .rotate_left(S[(i / 16) * 4 + i % 4]);
                (a, b, c, d) = (d, b.wrapping_add(rotated), b, c);
            }
            for (s, v) in state.iter_mut().zip([a, b, c, d]) {
                *s = s.wrapping_add(v);
            }
        }
        let mut out = [0; 16];
        for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn packed_rows_keep_semantic_offset_tiebreak_and_channel_masks() {
        let fields = [(Some(2), 2), (None, 0), (Some(2), 1), (Some(1), 0)]
            .into_iter()
            .enumerate()
            .map(|(i, (row, col))| SigElement {
                name: "TEXCOORD".repeat(10),
                index: i as u32,
                kind: 0,
                comp: 9,
                interp: 2,
                row,
                col,
                cols: 1,
                usage: 1,
                half: false,
            })
            .collect::<Vec<_>>();
        for input in [true, false] {
            let data = signature(&fields, input);
            let rows = data[8..].chunks_exact(32).take(fields.len());
            for (row, index) in rows.zip([3usize, 0, 2, 1]) {
                let word = |at| u32::from_le_bytes(row[at..at + 4].try_into().unwrap());
                assert_eq!(word(8), index as u32);
                assert_eq!(
                    word(4) as usize,
                    8 + fields.len() * 32 + index * (fields[index].name.len() + 1)
                );
                let mask = 1 << fields[index].col;
                assert_eq!(row[24], mask);
                assert_eq!(row[25], if input { mask } else { mask ^ 15 });
            }
        }

        // Tie-break on the same row when an element shares an earlier system-value name offset:
        // element 2 (`SV_ClipDistance`, index 1, shares offset of element 0) must sort ahead of
        // element 1 (`TEXCOORD`, larger name offset) on row 1.
        let tied = vec![
            SigElement {
                name: "SV_ClipDistance".into(),
                index: 0,
                kind: 6,
                comp: 9,
                interp: 2,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(1),
                col: 0,
                cols: 2,
                usage: 0x3,
                half: false,
            },
            SigElement {
                name: "SV_ClipDistance".into(),
                index: 1,
                kind: 6,
                comp: 9,
                interp: 2,
                row: Some(1),
                col: 2,
                cols: 2,
                usage: 0x3,
                half: false,
            },
        ];
        let data = signature(&tied, false);
        let rows: Vec<_> = data[8..].chunks_exact(32).take(3).collect();
        let off = |r: &[u8]| u32::from_le_bytes(r[4..8].try_into().unwrap());
        let idx = |r: &[u8]| u32::from_le_bytes(r[8..12].try_into().unwrap());
        assert_eq!(idx(rows[0]), 0);
        assert_eq!(idx(rows[1]), 1, "shared SV_ClipDistance offset must sort ahead of TEXCOORD");
        assert_eq!(off(rows[1]), off(rows[0]));
        assert_eq!(idx(rows[2]), 0);
        assert!(off(rows[2]) > off(rows[1]));
    }

    #[test]
    fn psv0_string_table_matches_nul_boundaries_exactly() {
        let hay = b"\0main\0TEXCOORD\0BARFOO\0FOO\0";
        assert_eq!(find(hay, b"\0"), Some(0));
        assert_eq!(find(hay, b"main\0"), Some(1));
        assert_eq!(find(hay, b"in\0"), None, "must not match suffix of main");
        assert_eq!(find(hay, b"TEX\0"), None, "must not match prefix of TEXCOORD");
        assert_eq!(find(hay, b"COORD\0"), None, "must not match suffix of TEXCOORD");
        assert_eq!(find(hay, b"TEXCOORD\0"), Some(6));
        assert_eq!(find(hay, b"FOO\0"), Some(22), "must skip suffix in BARFOO and find exact entry");
        assert_eq!(find(hay, b"MISSING\0"), None);
        assert_eq!(find(b"", b"\0"), None);

        let elem = |name: &str, row: u32| SigElement {
            name: name.into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let inputs = vec![
            elem("TEXCOORD", 0),
            elem("COORD", 1),
            elem("TEX", 2),
            elem("in", 3),
            elem("TEXCOORD", 4),
        ];
        let out = psv(&Psv {
            stage: 0,
            flag: false,
            inputs: &inputs,
            outputs: &[],
            prims: &[],
            mesh: None,
            geometry: None,
            bindings: &[],
            threads: [0; 3],
            wave_size: None,
            view_id: None,
            sm_minor: 8,
        });
        // PSVRuntimeInfo3 header: 4-byte size + 52-byte info + 4-byte binding count (0) = 60 bytes.
        let str_len = u32::from_le_bytes(out[60..64].try_into().unwrap()) as usize;
        let table = &out[64..64 + str_len];
        let el_off = 64 + str_len + 4 + 4; // skip indices count (4) + single index 0 (4)
        let stride = u32::from_le_bytes(out[el_off..el_off + 4].try_into().unwrap()) as usize;
        assert_eq!(stride, 16);
        let name_at = |i: usize| {
            let start = u32::from_le_bytes(
                out[el_off + 4 + i * stride..el_off + 8 + i * stride]
                    .try_into()
                    .unwrap(),
            ) as usize;
            assert!(start == 0 || table[start - 1] == 0, "name offset {start} not at NUL boundary");
            let end = table[start..].iter().position(|&b| b == 0).unwrap();
            (start, std::str::from_utf8(&table[start..start + end]).unwrap())
        };
        let (o0, s0) = name_at(0);
        let (o1, s1) = name_at(1);
        let (o2, s2) = name_at(2);
        let (o3, s3) = name_at(3);
        let (o4, s4) = name_at(4);
        assert_eq!((s0, s1, s2, s3, s4), ("TEXCOORD", "COORD", "TEX", "in", "TEXCOORD"));
        assert_eq!(o0, o4, "exact duplicate semantic should share string-table offset");
        assert_ne!(o1, o0);
        assert_ne!(o2, o0);
        assert!(o3 > 5, "semantic 'in' must not alias suffix of PSV3 entry name 'main'");
    }

    #[test]
    fn md5_constants_and_container_hash_are_bit_exact() {
        for (i, &k) in MD5_K.iter().enumerate() {
            let expected = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
            assert_eq!(k, expected, "MD5_K[{i}] mismatch");
        }
        // Exhaustively verify every tail-padding boundary (0..=200) plus a large blob.
        let buf: Vec<u8> = (0..4096usize).map(|i| ((i * 131 + 17) & 0xff) as u8).collect();
        for len in (0..=200).chain([511, 512, 1023, 1024, 4096]) {
            assert_eq!(hash(&buf[..len]), hash_reference(&buf[..len]), "mismatch at len={len}");
        }
    }

    #[test]
    fn bitcode_live_lds_bytes_handles_unabbrev_abbreviated_and_malformed() {
        use super::super::bitcode::{Bin, Term};
        use super::super::shader::Shader;

        // 1. No addrspace(3) globals -> Some(0).
        let mut s_none = Shader::new(false);
        s_none.threads = Some([64, 1, 1]);
        let b0 = s_none.entry;
        let z = s_none.m.i32(0);
        let _ = s_none.m.bin(b0, Bin::Add, z, z);
        s_none.m.terminate(b0, Term::Ret);
        let bc_none = s_none.m.write();
        assert_eq!(bitcode_live_lds_bytes(&bc_none), Some(0));

        // 2. [0 x i32] addrspace(3) -> Some(0).
        let mut s_zero = Shader::new(false);
        s_zero.threads = Some([64, 1, 1]);
        s_zero.lds_dwords = 0;
        let _ = s_zero.lds();
        s_zero.m.terminate(s_zero.entry, Term::Ret);
        assert_eq!(bitcode_live_lds_bytes(&s_zero.m.write()), Some(0));

        // 3. [64 x i32] addrspace(3) -> Some(256).
        let mut s_live = Shader::new(false);
        s_live.threads = Some([64, 1, 1]);
        s_live.lds_dwords = 64;
        let lds = s_live.lds();
        let i0 = s_live.m.i32(0);
        let p0 = s_live.m.element(s_live.entry, lds, i0);
        s_live.m.store(s_live.entry, p0, i0);
        s_live.m.terminate(s_live.entry, Term::Ret);
        assert_eq!(bitcode_live_lds_bytes(&s_live.m.write()), Some(256));

        // 4. Multiple addrspace(3) globals (struct + array) + non-explicit-type ptr GLOBALVAR.
        struct BitOut {
            bytes: Vec<u8>,
            cur: u64,
            bits: u32,
        }
        impl BitOut {
            fn new() -> Self {
                Self { bytes: b"BC\xC0\xDE".to_vec(), cur: 0, bits: 0 }
            }
            fn emit(&mut self, v: u64, w: u32) {
                self.cur |= v << self.bits;
                self.bits += w;
                while self.bits >= 8 {
                    self.bytes.push(self.cur as u8);
                    self.cur >>= 8;
                    self.bits -= 8;
                }
            }
            fn vbr(&mut self, mut v: u64, w: u32) {
                let d = w - 1;
                let mask = (1u64 << d) - 1;
                while v >= (1u64 << d) {
                    self.emit((v & mask) | (1u64 << d), w);
                    v >>= d;
                }
                self.emit(v, w);
            }
            fn align32(&mut self) {
                while self.bits != 0 || self.bytes.len() % 4 != 0 {
                    self.emit(0, 1);
                }
            }
            fn enter(&mut self, id: u64, w: u32, cur_w: u32) -> usize {
                self.emit(1, cur_w);
                self.vbr(id, 8);
                self.vbr(u64::from(w), 4);
                self.align32();
                let patch = self.bytes.len();
                self.bytes.extend_from_slice(&0u32.to_le_bytes());
                patch
            }
            fn exit(&mut self, patch: usize, cur_w: u32) {
                self.emit(0, cur_w);
                self.align32();
                let words = ((self.bytes.len() - (patch + 4)) / 4) as u32;
                self.bytes[patch..patch + 4].copy_from_slice(&words.to_le_bytes());
            }
            fn unabbrev(&mut self, code: u64, ops: &[u64], cur_w: u32) {
                self.emit(3, cur_w);
                self.vbr(code, 6);
                self.vbr(ops.len() as u64, 6);
                for &o in ops {
                    self.vbr(o, 6);
                }
            }
            fn finish(mut self) -> Vec<u8> {
                self.align32();
                self.bytes
            }
        }
        let mut bw = BitOut::new();
        let mp = bw.enter(8, 3, 2); // MODULE_BLOCK
        // BLOCKINFO defining abbrev #4 for MODULE_BLOCK: [lit 7, vbr6, vbr6, lit 0, lit 0]
        let bp = bw.enter(0, 2, 3);
        bw.unabbrev(1, &[8], 2); // SETBID = MODULE_BLOCK
        bw.emit(2, 2); // DEFINE_ABBREV
        bw.vbr(5, 5); // 5 ops
        // lit 7
        bw.emit(1, 1);
        bw.vbr(7, 8);
        // vbr6 (ty)
        bw.emit(0, 1);
        bw.emit(2, 3);
        bw.vbr(6, 5);
        // vbr6 (flags)
        bw.emit(0, 1);
        bw.emit(2, 3);
        bw.vbr(6, 5);
        // lit 0 (init)
        bw.emit(1, 1);
        bw.vbr(0, 8);
        // lit 0 (linkage)
        bw.emit(1, 1);
        bw.vbr(0, 8);
        bw.exit(bp, 2);

        let tp = bw.enter(17, 4, 3); // TYPE_BLOCK
        bw.unabbrev(1, &[5], 4);
        bw.unabbrev(7, &[32], 4); // 0: i32 (4B)
        bw.unabbrev(7, &[64], 4); // 1: i64 (8B)
        bw.unabbrev(18, &[0, 0, 1], 4); // 2: { i32, i64 } (16B padded)
        bw.unabbrev(11, &[4, 2], 4); // 3: [4 x { i32, i64 }] (64B)
        bw.unabbrev(8, &[3, 3], 4); // 4: ptr addrspace(3) to [4 x { i32, i64 }]
        bw.exit(tp, 4);

        // Emit abbreviated GLOBALVAR #4 referencing pointer type 4 (explicit_type = 0).
        bw.emit(4, 3);
        bw.vbr(4, 6);
        bw.vbr(0, 6);
        // Emit unabbreviated GLOBALVAR explicit_type=1, space=3 to [4 x { i32, i64 }] (64B).
        bw.unabbrev(7, &[3, (3u64 << 2) | 2, 0, 0], 3);
        // Emit unabbreviated GLOBALVAR space=0 (must NOT be counted).
        bw.unabbrev(7, &[0, 2, 0, 0], 3);
        bw.exit(mp, 3);
        assert_eq!(bitcode_live_lds_bytes(&bw.finish()), Some(128));

        // 5. Malformed/truncated bitcode -> None (fail closed).
        assert_eq!(bitcode_live_lds_bytes(b""), None);
        assert_eq!(bitcode_live_lds_bytes(b"NOPE1234"), None);
        assert_eq!(bitcode_live_lds_bytes(b"BC\xC0\xDE\xff\xff\xff\xff"), None);
    }

    #[test]
    fn psv_emits_distinct_upper_bound_for_unbounded_table() {
        let bindings = [
            Binding {
                kind: 2,
                space: 0,
                register: 3,
                upper: 3,
                dxil_kind: 13,
            },
            Binding {
                kind: 4,
                space: 5,
                register: 0,
                upper: u32::MAX,
                dxil_kind: 11,
            },
        ];
        let bytes = psv(&Psv {
            stage: 5,
            flag: false,
            inputs: &[],
            outputs: &[],
            prims: &[],
            mesh: None,
            geometry: None,
            bindings: &bindings,
            threads: [32, 1, 1],
            wave_size: Some(32),
            view_id: None,
            sm_minor: 6,
        });
        // Runtime info size (4B) + PSVRuntimeInfo2 (48B) + binding_count (4B) + binding_size (4B) = 60B.
        let read_u32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(read_u32(0), 48);
        assert_eq!(read_u32(52), 2);
        assert_eq!(read_u32(56), 24);
        // Binding 0: single CBV t/b3 -> lower=3, upper=3.
        assert_eq!(read_u32(60 + 8), 3);
        assert_eq!(read_u32(60 + 12), 3);
        // Binding 1: unbounded SRV table space=5 -> lower=0, upper=u32::MAX.
        assert_eq!(read_u32(84 + 4), 5);
        assert_eq!(read_u32(84 + 8), 0);
        assert_eq!(read_u32(84 + 12), u32::MAX);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_container_md5_hash() {
        use std::time::Instant;
        let payload: Vec<u8> = (0..(512 << 10)).map(|i| ((i * 73 + 11) & 0xff) as u8).collect();
        let iters = 100usize;

        let t0 = Instant::now();
        let mut ref_digest = [0u8; 16];
        for _ in 0..iters {
            ref_digest = hash_reference(&payload);
        }
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        let mut new_digest = [0u8; 16];
        for _ in 0..iters {
            new_digest = hash(&payload);
        }
        let new_dt = t1.elapsed();
        assert_eq!(ref_digest, new_digest);
        eprintln!(
            "container::hash ({iters} x 512 KiB): old={:.2} ms -> new={:.2} ms, speedup={:.2}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }
}
