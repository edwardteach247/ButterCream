//! Title-agnostic shader patch provider interface (`NS4-5`).
//!
//! Keeps `larp-title-api` completely decoupled from `larp-shader` internals
//! while allowing title cartridges to declare pre-decode code replacements,
//! lowering rules, and per-container `by_hash` decisions.

/// Shader pipeline stage for a [`ShaderPatchQuery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    Pixel,
    Compute,
    Mesh,
    Amplification,
    Library,
    Unknown,
}

/// Lookup key passed to [`ShaderPatchProvider::decide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderPatchQuery {
    /// First 8 bytes of the container BLAKE3 digest (16-hex program hash).
    pub container_hash: u64,
    /// First 8 bytes of the code/DXIL part BLAKE3 digest (`~code`).
    pub code_hash: u64,
    /// Raw GFX10 bytecode length in bytes.
    pub gfx10_len: usize,
    /// 64-bit FNV-1a hash of the raw GFX10 bytecode.
    pub gfx10_fnv: u64,
    /// Pipeline stage being translated.
    pub stage: ShaderStage,
}

/// Category of per-title shader intervention declared by a cartridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderPatchAction {
    /// Pre-decode GFX10 bytecode replacement.
    ReplaceCode,
    /// Lowering-stage override keyed by `code_hash`.
    LoweringRule,
    /// Per-container program rule keyed by `container_hash`.
    ProgramRule,
    /// Skip translating/emitting a known broken title shader.
    Skip,
}

/// Abstract decision returned by a [`ShaderPatchProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderPatchDecision {
    pub action: ShaderPatchAction,
    pub rule_tag: &'static str,
    pub wave32_only: bool,
    pub reason: &'static str,
}

/// Abstract interface supplying title-scoped shader rules without coupling to `larp-shader`.
pub trait ShaderPatchProvider: Send + Sync {
    /// Stable identifier for logging and diagnostics.
    fn provider_id(&self) -> &'static str;

    /// Returns a title-specific patch decision for `query`, or `None` for stock translation.
    fn decide(&self, query: &ShaderPatchQuery) -> Option<ShaderPatchDecision>;

    /// Total number of scoped rules owned by this provider.
    fn scoped_rule_count(&self) -> usize {
        0
    }
}

/// Default no-op shader patch provider used by [`crate::DefaultScarlettProfile`].
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopShaderPatchProvider;

impl ShaderPatchProvider for NoopShaderPatchProvider {
    fn provider_id(&self) -> &'static str {
        "noop"
    }

    fn decide(&self, _query: &ShaderPatchQuery) -> Option<ShaderPatchDecision> {
        None
    }

    fn scoped_rule_count(&self) -> usize {
        0
    }
}
