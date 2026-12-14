//! AMD discrete GPU generation lookup by PCI DeviceId (`17-revive` `15e0e1b` / `iceboerg00/larp-amd`, GPL-3.0-or-later).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AmdGen {
    Rdna1,
    Rdna2,
    Rdna3,
    Rdna4,
}

impl AmdGen {
    #[allow(dead_code)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            AmdGen::Rdna1 => "RDNA 1 (RX 5000)",
            AmdGen::Rdna2 => "RDNA 2 (RX 6000)",
            AmdGen::Rdna3 => "RDNA 3 (RX 7000)",
            AmdGen::Rdna4 => "RDNA 4 (RX 9000)",
        }
    }
}

pub(crate) fn generation(device_id: u32) -> Option<AmdGen> {
    match device_id {
        0x7310..=0x737f => Some(AmdGen::Rdna1),
        0x73a0..=0x73ff | 0x7420..=0x743f => Some(AmdGen::Rdna2),
        0x7440..=0x749f => Some(AmdGen::Rdna3),
        0x7500..=0x75ff => Some(AmdGen::Rdna4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{AmdGen, generation};

    #[test]
    fn pci_ids_map_to_expected_rdna_generations() {
        assert_eq!(generation(0x731F), Some(AmdGen::Rdna1));
        assert_eq!(generation(0x73BF), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x73DF), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x73FF), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x743F), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x744C), Some(AmdGen::Rdna3));
        assert_eq!(generation(0x7480), Some(AmdGen::Rdna3));
        assert_eq!(generation(0x7550), Some(AmdGen::Rdna4));
        assert_eq!(generation(0x7590), Some(AmdGen::Rdna4));
        assert_eq!(generation(0x1586), None);
    }
}
