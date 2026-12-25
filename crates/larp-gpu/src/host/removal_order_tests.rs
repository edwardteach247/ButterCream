use super::{LISTS_NAMED, Removal, check_removal, persist_culprits_before_removal_query};
use std::cell::RefCell;
use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED};

#[test]
fn fence_max_defers_driver_query_and_normal_fences_still_probe() {
    for completed in [[u64::MAX, 1], [1, u64::MAX], [u64::MAX; 2]] {
        assert!(matches!(
            check_removal(completed, || panic!("GetDeviceRemovedReason must not run before save")),
            Some(Removal::Fence)
        ));
    }
    assert!(check_removal([1, 2], || Ok(())).is_none());
    let hung = windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_HUNG);
    assert!(matches!(check_removal([1, 2], || Err(hung)), Some(Removal::Driver(_))));
}

#[test]
fn persists_culprit_pipelines_before_calling_removal_query() {
    let events = RefCell::new(Vec::<String>::new());
    let removed = check_removal([0, u64::MAX], || panic!("early query")).unwrap();
    let pipelines = vec![
        Some(vec!["pipe_a".to_owned(), "pipe_b".to_owned()]),
        None,
    ];
    let err = persist_culprits_before_removal_query(
        "card wait: fence (1000 ms)",
        removed,
        pipelines,
        |saved| events.borrow_mut().push(format!("save:{saved}")),
        || {
            events.borrow_mut().push("query".to_owned());
            Ok(())
        },
    );
    assert_eq!(err.code(), DXGI_ERROR_DEVICE_REMOVED);
    let log = events.into_inner();
    assert_eq!(log.len(), 2);
    assert!(log[0].starts_with("save:card wait: fence (1000 ms); list 0 pipelines [\"pipe_a\", \"pipe_b\"]; list 1 pipelines (busy)"), "{log:?}");
    assert_eq!(log[1], "query");
}

#[test]
fn caps_persisted_lists_at_lists_named() {
    let mut saved = String::new();
    let many = (0..(LISTS_NAMED + 10)).map(|i| Some(vec![format!("p{i}")]));
    let err = persist_culprits_before_removal_query(
        "relay",
        Removal::Fence,
        many,
        |text| saved = text.to_owned(),
        || Err(windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_HUNG)),
    );
    assert_eq!(err.code(), DXGI_ERROR_DEVICE_HUNG);
    assert!(saved.contains(&format!("list {} pipelines", LISTS_NAMED - 1)));
    assert!(!saved.contains(&format!("list {LISTS_NAMED} pipelines")));
}
