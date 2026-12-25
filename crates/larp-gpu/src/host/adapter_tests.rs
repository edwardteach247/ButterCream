#[test]
fn an_asked_adapter_is_found_by_index_or_name() {
    use super::adapter_named;
    let discrete = "NVIDIA GeForce RTX 4060 Laptop GPU";
    let igpu = "Intel(R) UHD Graphics";
    assert!(adapter_named("1", 1, discrete));
    assert!(!adapter_named("1", 0, igpu));
    assert!(adapter_named("rtx", 1, discrete));
    assert!(!adapter_named("rtx", 0, igpu));
    assert!(adapter_named("intel", 0, igpu));
    assert!(!adapter_named("", 0, igpu));
}

#[test]
fn basic_render_driver_and_software_flags_are_rejected() {
    use super::is_software_adapter;
    use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE};
    let mut desc = DXGI_ADAPTER_DESC1::default();
    desc.VendorId = 0x10de;
    desc.DeviceId = 0x2684;
    assert!(!is_software_adapter(&desc));
    desc.VendorId = 0x1414;
    desc.DeviceId = 0x008c;
    assert!(is_software_adapter(&desc));
    desc.VendorId = 0x10de;
    desc.DeviceId = 0x2684;
    desc.Flags = DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32;
    assert!(is_software_adapter(&desc));
}
