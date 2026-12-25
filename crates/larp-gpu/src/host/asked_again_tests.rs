use super::asked_again;
use std::time::Duration;
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY};

#[test]
fn a_refusal_for_lack_of_memory_is_asked_again() {
    let mut asks = 0;
    let made = asked_again("test", Duration::from_secs(10), || {
        asks += 1;
        if asks < 3 { Err(E_OUTOFMEMORY.into()) } else { Ok(asks) }
    });
    assert_eq!(made.unwrap(), 3);
}

#[test]
fn it_gives_up_in_time_and_at_once_on_any_other_error() {
    let refused = asked_again("test", Duration::from_millis(5), || Err::<(), _>(E_OUTOFMEMORY.into()));
    assert_eq!(refused.unwrap_err().code(), E_OUTOFMEMORY);
    let mut asks = 0;
    let failed = asked_again("test", Duration::from_secs(10), || {
        asks += 1;
        Err::<(), _>(E_FAIL.into())
    });
    assert_eq!((failed.unwrap_err().code(), asks), (E_FAIL, 1));
}
