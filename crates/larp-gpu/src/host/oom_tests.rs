use super::*;

fn refused(code: u32) -> windows::core::Error {
    windows::core::Error::from(windows::core::HRESULT(code as i32))
}

#[test]
fn only_out_of_memory_is_tried_again() {
    for code in [0x8007_0057_u32, 0x887A_0005, 0x887A_0006] {
        let (mut tries, mut relieved) = (0, 0);
        let r: windows::core::Result<()> = again_on_oom_with(
            || {
                tries += 1;
                Err(refused(code))
            },
            || relieved += 1,
            |_| {},
        );
        assert_eq!(r.unwrap_err().code().0 as u32, code);
        assert_eq!((tries, relieved), (1, 0), "{code:#x}");
    }
}

#[test]
fn a_make_that_succeeds_is_called_once_with_no_relief_and_no_wait() {
    let (mut tries, mut relieved, mut waited) = (0, 0, 0);
    let r = again_on_oom_with(
        || {
            tries += 1;
            Ok(7)
        },
        || relieved += 1,
        |ms| waited += ms,
    );
    assert_eq!(r.unwrap(), 7);
    assert_eq!((tries, relieved, waited), (1, 0, 0));
}

#[test]
fn out_of_memory_is_relieved_and_tried_again_until_made() {
    let (mut tries, mut relieved, mut waited) = (0, 0, Vec::new());
    let r = again_on_oom_with(
        || {
            tries += 1;
            if tries < 3 { Err(refused(0x8007_000E)) } else { Ok(7) }
        },
        || relieved += 1,
        |ms| waited.push(ms),
    );
    assert_eq!(r.unwrap(), 7);
    assert_eq!((tries, relieved), (3, 2));
    assert_eq!(waited, [10, 50]);
}

#[test]
fn out_of_memory_is_tried_again_five_times_at_most() {
    let (mut tries, mut relieved, mut waited) = (0, 0, 0);
    let r: windows::core::Result<()> = again_on_oom_with(
        || {
            tries += 1;
            Err(refused(0x8007_000E))
        },
        || relieved += 1,
        |ms| waited += ms,
    );
    assert_eq!(r.unwrap_err().code(), OOM_HRESULT);
    assert_eq!((tries, relieved, waited), (6, 5, 1_760));
}

#[test]
fn a_later_other_refusal_ends_the_tries() {
    let mut tries = 0;
    let r: windows::core::Result<()> = again_on_oom_with(
        || {
            tries += 1;
            Err(refused(if tries == 1 { 0x8007_000E } else { 0x887A_0005 }))
        },
        || {},
        |_| {},
    );
    assert_eq!(r.unwrap_err().code().0 as u32, 0x887A_0005);
    assert_eq!(tries, 2);
}
