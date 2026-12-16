use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use super::*;

pub(crate) struct QueueGate(ID3D12Fence, Sender<()>);

impl QueueGate {
    pub(crate) fn new(host: &Host, queue: usize, timeout: Duration) -> Self {
        Self::on_queue(host, &host.queues[queue], timeout)
    }

    pub(crate) fn copy(host: &Host, timeout: Duration) -> Self {
        Self::on_queue(host, &host.copy_queue, timeout)
    }

    fn on_queue(host: &Host, queue: &ID3D12CommandQueue, timeout: Duration) -> Self {
        let fence: ID3D12Fence =
            unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { queue.Wait(&fence, 1) }.unwrap();
        let (cancel, stopped) = channel();
        let watchdog_fence = fence.clone();
        // Keep a synchronous submission from hanging the suite if it
        // incorrectly waits for this queue before the test can resume it.
        std::thread::spawn(move || {
            if stopped.recv_timeout(timeout).is_err() {
                let _ = unsafe { watchdog_fence.Signal(1) };
            }
        });
        Self(fence, cancel)
    }

    pub(crate) fn is_closed(&self) -> bool {
        unsafe { self.0.GetCompletedValue() == 0 }
    }
}

impl Drop for QueueGate {
    fn drop(&mut self) {
        let result = unsafe { self.0.Signal(1) };
        let _ = self.1.send(());
        if !std::thread::panicking() {
            result.expect("release the host queue gate");
        }
    }
}

#[derive(Debug)]
pub(crate) struct QueueState {
    pub signalled: u64,
    pub completed: u64,
    pub waited_for_other: u64,
}

pub(crate) fn queue_state(host: &Host, queue: usize) -> QueueState {
    QueueState {
        signalled: host.signalled[queue].load(Ordering::Acquire),
        completed: unsafe { host.fences[queue].GetCompletedValue() },
        waited_for_other: host.waited.lock().unwrap_or_else(|e| e.into_inner())[queue],
    }
}

pub(crate) fn adapter_name(host: &Host) -> String {
    let adapter = host
        .adapter
        .as_ref()
        .expect("identify the test's D3D12 adapter");
    let description = unsafe { adapter.GetDesc1() }.expect("describe the test's D3D12 adapter");
    String::from_utf16_lossy(&description.Description)
        .trim_end_matches('\0')
        .to_owned()
}

#[test]
#[ignore = "requires a D3D12 adapter with graphics and copy queues"]
fn sparse_unmap_waits_for_pending_copies() {
    let host = host().expect("a D3D12 device with enhanced barriers");
    println!("D3D12 adapter: {}", adapter_name(host));
    let _submission = host.submitted.lock().unwrap();
    let gate = QueueGate::on_queue(host, &host.copy_queue, Duration::from_secs(5));
    let progress: ID3D12Fence =
        unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();

    // Publish the queued gate through the same fence as an outstanding upload.
    COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
    host.signal_copies();
    let pending = host.copy_sent.load(Ordering::Acquire);

    let ordered = host.tiles_after_copies();
    host.tiles_send(false, |graphics| {
        let waited = host.copy_waited.lock().unwrap()[crate::queues::GRAPHICS];
        assert_eq!(waited == pending, ordered, "new mapping copy policy");
        unsafe { graphics.Signal(&progress, 1) }.unwrap()
    });
    if !ordered {
        wait_for_marker(&progress, 1);
    }
    assert!(gate.is_closed(), "the copy gate timed out before the unmap");

    host.tiles_send(true, |graphics| {
        assert_eq!(
            host.copy_waited.lock().unwrap()[crate::queues::GRAPHICS],
            pending,
            "the unmap reached the graphics queue before the copy wait"
        );
        unsafe { graphics.Signal(&progress, 2) }.unwrap();
    });
    assert!(unsafe { host.copy_fence.GetCompletedValue() } < pending);
    assert_eq!(unsafe { progress.GetCompletedValue() }, if ordered { 0 } else { 1 });

    drop(gate);
    wait_for_marker(&progress, 2);
    assert!(unsafe { host.copy_fence.GetCompletedValue() } >= pending);
}

#[cfg(windows)]
fn transfer_word(host: &Host, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    // Committed staging buffers avoid allocating two full-size pooled heaps.
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer = None;
    unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut buffer,
        )
    }
    .unwrap();
    buffer.unwrap()
}

// Run this exact test in separate processes with LARP_TILES_AFTER_COPIES
// unset (AMD default), 0 and 1. The host caches that policy on first use.
#[cfg(windows)]
#[test]
#[ignore = "requires an isolated process and a hardware D3D12 adapter with tiled resources tier 2"]
fn sparse_idle_geometry_unmap_orders_later_copy() {
    use crate::queues::GRAPHICS;
    use crate::sparse::idle_test;

    let host = host().expect("a D3D12 device with enhanced barriers");
    let desc = unsafe { host.adapter.as_ref().unwrap().GetDesc1() }.unwrap();
    assert!(hardware_adapter(&desc), "requires a hardware adapter");
    let setting = std::env::var("LARP_TILES_AFTER_COPIES").ok();
    let ordered = match setting.as_deref().map(str::trim) {
        None => desc.VendorId == 0x1002,
        Some("0") => false,
        Some("1") => true,
        _ => panic!("unset LARP_TILES_AFTER_COPIES or use 0 or 1"),
    };
    println!(
        "D3D12 adapter: {}, override={setting:?}, ordered={ordered}",
        adapter_name(host)
    );
    assert_eq!(host.tiles_after_copies(), ordered);
    let _submission = host.submitted.lock().unwrap();
    assert_eq!(submissions(), (0, 0), "run this test alone");
    let upload = transfer_word(host, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let readback = transfer_word(host, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    const WORD: u32 = 0x5a17_c0de;
    let mut data = std::ptr::null_mut();
    // SAFETY: the CPU owns the four-byte upload until the copy is submitted.
    unsafe {
        upload.Map(0, None, Some(&mut data)).unwrap();
        data.cast::<u32>().write(WORD);
        upload.Unmap(0, None);
    }
    let fence = || -> ID3D12Fence {
        unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap()
    };
    let graphics = fence();
    let probe = fence();

    // Like Host::submit, hold retired resources and tile allocations until
    // both queues finish, including when a failed assertion unwinds the test.
    let number = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
    retire((upload.clone(), readback.clone()));
    let before = host.tiles_sent.load(Ordering::Relaxed);
    let (buffer, first, second) = idle_test::two_tiles(host);
    let mapped = before + 1;
    assert_eq!(host.tiles_sent.load(Ordering::Relaxed), mapped);
    host.copies_behind_tiles();
    wait_for_marker(&host.tiles_fence, mapped);
    assert_eq!(host.tiles_waited.load(Ordering::Relaxed), mapped);

    let gate = QueueGate::new(host, GRAPHICS, Duration::from_secs(5));
    idle_test::unmap_first(host, &buffer, first);
    let expected = mapped + u64::from(ordered);
    assert_eq!(host.tiles_sent.load(Ordering::Relaxed), expected);
    unsafe {
        host.queues[GRAPHICS].Signal(&graphics, 1).unwrap();
        host.copy_queue.Signal(&probe, 1).unwrap();
    }
    host.copies_behind_tiles();
    assert_eq!(host.tiles_waited.load(Ordering::Relaxed), expected);
    // Only the probe may pass the gated unmap in the negative control.
    // Put an independent safety wait AFTER it so even a missing production
    // wait cannot race the real upload against UpdateTileMappings.
    unsafe {
        host.copy_queue.Signal(&probe, 2).unwrap();
        host.copy_queue.Wait(&graphics, 1).unwrap();
    }
    let survivor = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;
    // Separate executions let the buffer decay to COMMON between copies.
    for (from, to, offset, at) in [
        (&upload, buffer.resource(), 0, survivor),
        (buffer.resource(), &readback, survivor, 0),
    ] {
        host.copy_send(
            number,
            &[CopyUp { class: CopyClass::Pieces, to, from, offset, at, len: 4 }],
        );
    }
    let copied = host.copy_sent.load(Ordering::Acquire) + 1;
    host.signal_copies();
    assert_eq!(host.copy_sent.load(Ordering::Acquire), copied);
    if ordered {
        wait_for_marker(&probe, 1);
        // Give an accidentally unordered signal time to reach the CPU.
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(unsafe { probe.GetCompletedValue() }, 1);
    } else {
        wait_for_marker(&probe, 2);
    }
    assert_eq!(unsafe { host.tiles_fence.GetCompletedValue() }, mapped);
    assert_eq!(unsafe { graphics.GetCompletedValue() }, 0);
    assert!(unsafe { host.copy_fence.GetCompletedValue() } < copied);
    assert!(gate.is_closed(), "graphics gate timed out");
    drop(gate);
    wait_for_marker(&probe, 2);
    wait_for_marker(&host.copy_fence, copied);
    wait_for_marker(&graphics, 1);
    wait_for_marker(&host.tiles_fence, expected);
    // SAFETY: both copies have completed, and the second tile is still held.
    let got = unsafe {
        readback.Map(0, None, Some(&mut data)).unwrap();
        let word = data.cast::<u32>().read();
        readback.Unmap(0, None);
        word
    };
    drop((second, buffer));
    crate::sparse::send(host);
    unsafe { host.queues[GRAPHICS].Signal(&graphics, 2) }.unwrap();
    wait_for_marker(&graphics, 2);
    FINISHED.store(number, Ordering::Release);
    bury(number);
    assert_eq!(got, WORD, "copy to the surviving geometry tile");
}

fn wait_for_marker(fence: &ID3D12Fence, value: u64) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let completed = unsafe { fence.GetCompletedValue() };
        assert_ne!(
            completed,
            u64::MAX,
            "device removed waiting for marker {value}"
        );
        if completed >= value {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for marker {value}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
