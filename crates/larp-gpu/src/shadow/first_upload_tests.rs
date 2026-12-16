//! Refuse staging allocations without exhausting the driver (#1441).

use std::cell::Cell;

use crate::staging::{Made, Want};
#[cfg(windows)]
use super::*;
#[cfg(windows)]
use crate::{descriptor::stage, regions};

thread_local! {
    static REFUSE: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
    #[cfg(windows)]
    static REFUSE_CLOSE_ARENA: Cell<bool> = const { Cell::new(false) };
}

#[cfg(windows)]
pub(crate) fn refuse_close_arena() -> bool {
    if !REFUSE_CLOSE_ARENA.take() {
        return false;
    }
    assert!(BUFFERS.try_write().is_ok());
    assert!(OWNED_SENDS.try_lock().is_ok());
    true
}

pub(super) fn make(want: Want) -> Option<Made> {
    // Consume the refusal before the callback so a competing find can allocate normally.
    let Some(before_refusal) = REFUSE.take() else {
        return want.make();
    };
    assert!(super::BUFFERS.try_write().is_ok());
    assert!(super::OWNED_SENDS.try_lock().is_ok());
    before_refusal();
    None
}

#[cfg(windows)]
pub(crate) fn refuse_once<T>(test: impl FnOnce() -> T) -> T {
    assert!(REFUSE.replace(Some(Box::new(|| {}))).is_none());
    let result = test();
    assert!(REFUSE.take().is_none(), "did not reach staging allocation");
    result
}

/// A registered, CPU-backed object whose source can be reused after recording.
/// The tests never submit a command list or rely on inducing real memory pressure.
#[cfg(windows)]
pub(crate) fn with_object(test: impl FnOnce(&mut [u8])) {
    with_object_size(5 << 20, test)
}

#[cfg(windows)]
pub(crate) fn with_object_size(len: usize, test: impl FnOnce(&mut [u8])) {
    use crate::bufobj::{self, Heap, Object};
    use std::sync::Arc;

    struct RegisteredObject(Arc<Object>);
    impl Drop for RegisteredObject {
        fn drop(&mut self) {
            REFUSE.set(None);
            drop(super::owned_sends(0));
            super::let_go_object(&self.0);
            bufobj::released(self.0.start);
        }
    }

    assert!(!bufobj::direct_wanted(), "run without LARP_OBJECT_DIRECT");
    assert!(super::buffers().is_empty() && !super::owned_sends_waiting(), "run in isolation");
    let mut bytes = vec![0x35u8; len];
    let object = Object::new(bytes.as_mut_ptr() as usize, bytes.len(), 0, 0, Heap::Coherent, false, false);
    assert!(bufobj::created(&object).is_empty());
    let _guard = RegisteredObject(object.clone());
    super::register_object(object);
    test(&mut bytes);
}

#[cfg(windows)]
pub(crate) fn fresh_small(len: usize) -> (Vec<u8>, Shadow) {
    let backing = vec![0u8; len];
    let object = crate::bufobj::Object::new(backing.as_ptr() as usize, len, 0, 0,
        crate::bufobj::Heap::Coherent, false, false);
    (backing, Shadow::uploaded_copy(object).unwrap())
}

#[cfg(windows)]
pub(crate) fn reset_idle_staging() {
    assert!(!owned_sends_waiting());
    assert_eq!(crate::host::started(), crate::host::finished());
    let mut sends = OWNED_SENDS.lock().unwrap();
    assert!(sends.sends.is_empty());
    sends.staging = crate::staging::Staging::new("test first-upload arena", crate::bufobj::upload_memory);
}

#[cfg(windows)]
fn assert_idle() {
    assert_eq!(crate::host::submissions(), (0, 0), "run this test alone");
    assert!(buffers().is_empty());
    assert!(LOOSE.read().unwrap().is_empty());
    assert_eq!(regions::taken_now(), [0, 0]);
    assert_eq!(taken_copies(), [0, 0]);
    assert!(!owned_sends_waiting());
    assert!(OWNED_SENDS.lock().unwrap().sends.is_empty());
    assert!(REFUSE.take().is_none());
    assert!(!REFUSE_CLOSE_ARENA.take());
}

#[cfg(windows)]
struct Registration(usize);

#[cfg(windows)]
impl Drop for Registration {
    fn drop(&mut self) {
        REFUSE.set(None);
        REFUSE_CLOSE_ARENA.set(false);
        // Nothing was submitted. Release the test's sends and copy even on panic.
        drop(owned_sends(0));
        unregister_from(buffers_mut, self.0, self.0 as u64, stage::changed, drop);
        regions::untake(self.0);
    }
}

#[cfg(windows)]
fn check_bytes(send: &OwnedSend, expected: &[u8]) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;

    assert!(send.own_buffer());
    assert_eq!((send.offset, send.len), (0, expected.len() as u64));
    let read = D3D12_RANGE {
        Begin: 0,
        End: expected.len(),
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: this dedicated upload is still held and has no GPU users. Balance
    // the additional read mapping before reporting a mismatch.
    let matches = unsafe {
        assert_eq!(send.upload.GetDesc().Width, send.len);
        send.upload.Map(0, Some(&read), Some(&mut data)).unwrap();
        let equal = !data.is_null()
            && std::slice::from_raw_parts(data.cast::<u8>(), expected.len()) == expected;
        send.upload.Unmap(0, Some(&D3D12_RANGE::default()));
        equal
    };
    assert!(matches, "queued upload did not contain the expected snapshot");
}

#[cfg(windows)]
#[test]
#[ignore = "requires an isolated process and a D3D12 device with enhanced barriers"]
fn refused_close_arena_queues_exact_dedicated_snapshots_in_order() {
    crate::host::host().expect("a D3D12 device with enhanced barriers");
    assert_idle();
    {
        let mut bytes = vec![0u8; 4099];
        let start = bytes.as_ptr() as usize;
        let (a, n) = (start as u64, bytes.len() as u64);
        assert!(regions::take(start, bytes.len()));
        let _registration = Registration(start);
        // Publish without initial data, leaving staging empty for the first close.
        insert(start, a, n, Registered::Taken(false));
        let copy = find(a, n).expect("published taken buffer");
        assert!(copy.taken && copy.owned());
        assert!(!owned_sends_waiting());
        let failures = OWNED_UPLOADS[4].load(Ordering::Relaxed);
        let mut snapshots = Vec::new();
        for salt in [0x35, 0xa6] {
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = (i ^ (i >> 8)) as u8 ^ salt;
            }
            snapshots.push(bytes.clone());
            REFUSE_CLOSE_ARENA.set(true);
            assert_eq!(taken_written(a), Some(true));
            assert!(!REFUSE_CLOSE_ARENA.take(), "did not request an arena");
            assert!(owned_sends_waiting());
            assert_eq!(OWNED_SENDS.lock().unwrap().sends.len(), snapshots.len());
            bytes.fill(0xcd);
        }
        assert_eq!(OWNED_UPLOADS[4].load(Ordering::Relaxed), failures);
        let sends = owned_sends(0);
        assert_eq!(sends.len(), snapshots.len());
        for (send, expected) in sends.iter().zip(&snapshots) {
            assert!(Arc::ptr_eq(&copy, &send.copy));
            check_bytes(send, expected);
        }
    }
    assert_idle();
}

#[cfg(windows)]
#[test]
#[ignore = "requires an isolated process and a D3D12 device with enhanced barriers"]
fn refused_first_upload_preserves_pending_bytes_and_honors_a_winner() {
    use std::rc::Rc;

    crate::host::host().expect("a D3D12 device with enhanced barriers");
    for competing in [false, true] {
        assert_idle();
        // Above the 4 MiB arena limit, every first upload must call make.
        let mut bytes = (0..(5usize << 20))
            .map(|i| (i ^ (i >> 8) ^ (i >> 16)) as u8)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let start = bytes.as_ptr() as usize;
        let (a, n) = (start as u64, bytes.len() as u64);
        assert!(regions::take(start, bytes.len()));
        let _registration = Registration(start);
        insert(start, a, n, Registered::Taken(false));
        assert_eq!(taken_written(a), Some(false));
        let seq = stage::seq();

        let copy = if competing {
            let winner = Rc::new(Cell::new(None));
            let result = winner.clone();
            REFUSE.set(Some(Box::new(move || {
                result.set(Some(find(a + 256, 512).expect("competing first upload")));
            })));
            let outer = find(a, n).expect("the competing copy should win");
            let inner = winner.take().expect("hook was not called");
            assert!(Arc::ptr_eq(&outer, &inner));
            outer
        } else {
            for _ in 0..2 {
                REFUSE.set(Some(Box::new(|| {})));
                let refused = find(a, n);
                assert!(REFUSE.take().is_none(), "did not reach staging allocation");
                assert!(
                    refused.is_none(),
                    "published a copy without its first upload"
                );
                {
                    let map = buffers();
                    let entry = &map[&(a, start)];
                    assert_eq!(entry.end, a + n);
                    assert!(entry.taken && entry.upload && entry.object.is_none());
                    assert!(entry.shadow.is_none());
                }
                assert_eq!(stage::seq(), seq);
                assert_eq!(taken_copies(), [0, 0]);
                assert!(!owned_sends_waiting());
                assert!(OWNED_SENDS.lock().unwrap().sends.is_empty());
            }
            for byte in &mut bytes {
                *byte ^= 0xa5;
            }
            find(a + 256, 512).expect("overlapping retry should upload the latest bytes")
        };

        assert_eq!(copy.span(), (a, n));
        assert!(copy.taken && copy.owned());
        assert_eq!(taken_copies(), [1, n]);
        assert!(!buffers()[&(a, start)].upload);
        assert!(Arc::ptr_eq(&copy, &find(a, n).expect("published copy")));
        assert!(owned_sends_waiting());
        let sends = owned_sends(0);
        assert_eq!(sends.len(), 1);
        assert!(Arc::ptr_eq(&copy, &sends[0].copy));
        check_bytes(&sends[0], &bytes);
        assert!(!owned_sends_waiting());
    }
    assert_idle();
}
