//! LAB (issue #26, by Ego): analog keyboards. A read-only bridge to a Wooting Analog SDK plugin, ABI v1, such as the
//! Universal Analog Plugin's `abiv1.dll`, which turns supported keyboards' key travel into standard HID key codes.
//!
//! Nothing here runs unless the LAB setting is on (`larp_hle::native::lab_analog`): the plugin is looked for and
//! loaded the first time it is asked for with the setting on, never before.

use std::ffi::{OsStr, OsString, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW, GetProcAddress, LoadLibraryW,
};

type DeviceEvent = unsafe extern "C" fn(*mut c_void, i32, *mut c_void);
type Initialise = unsafe extern "C" fn(*mut c_void, DeviceEvent) -> i32;
type DeviceInfo = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type ReadAnalog = unsafe extern "C" fn(u16, u64) -> f32;

struct Api {
    device_info: DeviceInfo,
    read_analog: ReadAnalog,
}

static API: OnceLock<Option<Api>> = OnceLock::new();

unsafe extern "C" fn ignore_device_event(_: *mut c_void, _: i32, _: *mut c_void) {}

/// Where the plugin is looked for: beside this DLL, `JFPC_ANALOG_PLUGIN`, then where the Wooting SDK keeps its plugins.
fn candidates() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut module = std::ptr::null_mut();
    // SAFETY: `load` is an address in this DLL; the unchanged refcount takes no new reference.
    if unsafe {
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, load as *const () as *const u16, &mut module)
    } != 0
    {
        let mut buffer = vec![0u16; 32_768];
        // SAFETY: `module` is this loaded DLL and `buffer` holds the longest Windows path.
        let length = unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
        if length != 0 && length < buffer.len() {
            let mut folder = PathBuf::from(OsString::from_wide(&buffer[..length]));
            folder.pop();
            paths.push(folder.join("abiv1.dll"));
        }
    }
    if let Some(path) = std::env::var_os("JFPC_ANALOG_PLUGIN") {
        paths.push(PathBuf::from(path));
    }
    for variable in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(root) = std::env::var_os(variable) {
            paths.push(PathBuf::from(root).join("WootingAnalogPlugins/universal-analog-plugin/abiv1.dll"));
        }
    }
    paths
}

/// An export, as the plugin contract's signature `T`. `name` ends in a NUL.
fn symbol<T: Copy>(module: HMODULE, name: &[u8]) -> Option<T> {
    // SAFETY: `name` is NUL-terminated.
    let address = unsafe { GetProcAddress(module, name.as_ptr()) }? as *const () as usize;
    // SAFETY: each export's signature is the SDK's ABI v1 contract.
    Some(unsafe { std::mem::transmute_copy::<usize, T>(&address) })
}

fn load() -> Option<Api> {
    for path in candidates() {
        if !path.is_file() {
            continue;
        }
        let wide: Vec<u16> = OsStr::new(&path).encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            tracing::warn!(path = %path.display(), "native input: LAB analog plugin did not load");
            continue;
        }
        let (Some(initialise), Some(device_info), Some(read_analog)) = (
            symbol::<Initialise>(module, b"initialise\0"),
            symbol::<DeviceInfo>(module, b"device_info\0"),
            symbol::<ReadAnalog>(module, b"read_analog\0"),
        ) else {
            tracing::warn!(path = %path.display(), "native input: LAB analog plugin lacks the ABI v1 exports");
            continue;
        };
        // SAFETY: the callback does nothing and lives as long as the process.
        let devices = unsafe { initialise(std::ptr::null_mut(), ignore_device_event) };
        tracing::info!(path = %path.display(), devices, "native input: LAB analog plugin loaded");
        return Some(Api { device_info, read_analog });
    }
    tracing::info!("native input: LAB analog keyboard is on, but no abiv1.dll was found");
    None
}

fn api() -> Option<&'static Api> {
    if !larp_hle::native::lab_analog() {
        return None;
    }
    API.get_or_init(load).as_ref()
}

/// Whether the LAB setting is on and the plugin has an analog keyboard.
pub fn available() -> bool {
    if !larp_hle::native::lab_analog() {
        return false;
    }
    let Some(api) = api() else {
        larp_hle::native::set_lab_analog_state(1);
        return false;
    };
    let mut devices = [std::ptr::null_mut(); 16];
    // SAFETY: ABI v1 writes at most `devices.len()` opaque pointers here.
    let found = unsafe { (api.device_info)(devices.as_mut_ptr(), devices.len() as u32) > 0 };
    larp_hle::native::set_lab_analog_state(if found { 3 } else { 2 });
    found
}

/// A Windows virtual key's HID usage, for the keys a movement binding is likely on.
fn hid(vk: u32) -> Option<u16> {
    Some(match vk {
        0x41..=0x5A => 0x04 + (vk - 0x41) as u16,
        0x31..=0x39 => 0x1E + (vk - 0x31) as u16,
        0x30 => 0x27,
        0x08 => 0x2A, // Backspace
        0x09 => 0x2B, // Tab
        0x0D => 0x28, // Enter
        0x1B => 0x29, // Escape
        0x20 => 0x2C, // Space
        0x25 => 0x50, // Left
        0x26 => 0x52, // Up
        0x27 => 0x4F, // Right
        0x28 => 0x51, // Down
        _ => return None,
    })
}

/// A key's travel, 0 to 1; `None` for a key the plugin cannot name, or with the LAB setting off.
pub fn travel(vk: u32) -> Option<f32> {
    let code = hid(vk)?;
    let api = api()?;
    // Device 0: any connected keyboard the plugin supports.
    // SAFETY: an ABI v1 export with its own signature.
    let value = unsafe { (api.read_analog)(code, 0) };
    value.is_finite().then(|| value.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::hid;

    #[test]
    fn letters_and_digits_are_hid_usages() {
        assert_eq!(hid(u32::from(b'A')), Some(0x04));
        assert_eq!(hid(u32::from(b'W')), Some(0x1A));
        assert_eq!(hid(u32::from(b'Z')), Some(0x1D));
        assert_eq!(hid(u32::from(b'1')), Some(0x1E));
        assert_eq!(hid(u32::from(b'9')), Some(0x26));
        assert_eq!(hid(u32::from(b'0')), Some(0x27));
        assert_eq!(hid(0x10), None);
    }

    #[test]
    fn off_without_the_lab_setting() {
        assert!(!larp_hle::native::lab_analog());
        assert!(super::travel(u32::from(b'W')).is_none());
        assert!(super::API.get().is_none(), "nothing may be loaded with the setting off");
    }
}
