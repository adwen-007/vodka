//! Adapted from the goal of adwen-007's vodka#1441. vodka#1856 motivates
//! deferred returns outside allocator locks; vodka#1583 documents the gap
//! between COM destruction and queue completion.
//!
//! Experimental exact-capacity reuse for small uploaded copies. An exposed
//! COM object or GPU VA permanently disqualifies its generation. No placed
//! resource is aliased: the same resource and its heap hold move together.
use crate::{host::Host, ownedslab::Placed};
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{
    Mutex, OnceLock,
    mpsc::{SyncSender, sync_channel},
};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

#[derive(Default)]
pub(super) struct Tracking {
    pub(super) exposed: OnceLock<(&'static std::panic::Location<'static>, usize)>,
    pub(super) copy_done: AtomicU64,
}

struct Buffer {
    resource: ID3D12Resource,
    place: Placed,
    size: u64,
    uploaded: u64,
    owned: bool,
    since: Instant,
}

// Bound both the work queue and the number of whole heaps pinned by spares.
const LIMIT: usize = 4;
type Origin = (&'static std::panic::Location<'static>, usize, bool);

struct Site {
    origin: OnceLock<Origin>,
    count: AtomicU64,
    bytes: AtomicU64,
}

static SITES: [Site; 256] = [const {
    Site { origin: OnceLock::new(), count: AtomicU64::new(0), bytes: AtomicU64::new(0) }
}; 256];
static OVERFLOW: AtomicU64 = AtomicU64::new(0);

pub(super) fn rejected(origin: Origin, bytes: u64) {
    EXPOSED.fetch_add(1, Ordering::Relaxed);
    ESCAPES[origin.1].fetch_add(1, Ordering::Relaxed);
    let start = origin.0.line() as usize ^ (origin.1 << 6) ^ ((origin.2 as usize) << 7);
    for n in 0..SITES.len() {
        let site = &SITES[(start+n) % SITES.len()];
        if *site.origin.get_or_init(|| origin) == origin {
            site.count.fetch_add(1, Ordering::Relaxed);
            site.bytes.fetch_add(bytes, Ordering::Relaxed);
            return;
        }
    }
    OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn report_sites() {
    let mut rows: Vec<_> = SITES.iter().filter_map(|s| {
        let &(loc, kind, owned) = s.origin.get()?;
        Some((s.count.load(Ordering::Relaxed), s.bytes.load(Ordering::Relaxed), loc, kind, owned))
    }).collect();
    rows.sort_unstable_by_key(|r| std::cmp::Reverse(r.0));
    for (count, bytes, loc, kind, owned) in rows {
        tracing::info!(site=%loc, kind=if kind==0 {"resource"} else {"gpu_va"}, owned, count,
            cumulative_kib=bytes>>10, "PR1441 first escape");
    }
    let unlisted = OVERFLOW.load(Ordering::Relaxed);
    if unlisted != 0 { tracing::info!(unlisted, "PR1441 escape site overflow"); }
}

pub(super) static ESCAPES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) fn escapes() -> [u64; 2] {
    [ESCAPES[0].load(Ordering::Relaxed), ESCAPES[1].load(Ordering::Relaxed)]
}
pub(super) static EXPOSED: AtomicU64 = AtomicU64::new(0);
pub(super) static UNSENT: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static CLEARED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn counters() -> [u64; 6] {
    [&EXPOSED, &UNSENT, &BUSY, &CLEARED, &FAILED, &EXPIRED].map(|c| c.load(Ordering::Relaxed))
}

fn trim() {
    loop {
        let expired = {
            let mut ready = READY.lock().unwrap_or_else(|p| p.into_inner());
            let Some(i) = ready.iter().position(|b| b.since.elapsed() >= Duration::from_secs(3)) else { break };
            ready.swap_remove(i)
        };
        drop(expired);
        EXPIRED.fetch_add(1, Ordering::Relaxed);
    }
}

static HITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static REUSED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn stats() -> [u64; 3] {
    [HITS[0].load(Ordering::Relaxed), HITS[1].load(Ordering::Relaxed), REUSED.load(Ordering::Relaxed)]
}

static READY: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());
static WORKER: OnceLock<Option<SyncSender<Buffer>>> = OnceLock::new();

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_UPLOADED_SLAB_REUSE", "PR1441 uploaded buffer reuse")
}

impl Tracking {
    pub(super) fn retire(self, resource: ID3D12Resource, place: Placed, size: u64, owned: bool) {
        if let Some(Some(worker)) = WORKER.get() {
            // Never take a slab, descriptor, submission or ready-cache lock in Drop.
            if worker.try_send(Buffer {
                since: Instant::now(),
                resource,
                place,
                size,
                owned,
                uploaded: self.copy_done.into_inner(),
            }).is_err() {
                BUSY.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(super) fn take(size: u64, owned: bool) -> Option<(ID3D12Resource, Placed)> {
    if !enabled() || size == 0 || size > 1 << 20 {
        return None;
    }
    WORKER
        .get_or_init(|| {
            let (sender, receiver) = sync_channel(LIMIT);
            std::thread::Builder::new()
                .name("larp-upload-recycle".into())
                .spawn(move || {
                    let Some(host) = crate::host::host() else {
                        return;
                    };
                    let Some(mut cleaner) = Cleaner::new(host) else {
                        return;
                    };
                    loop {
                        trim();
                        let mut buffer = match receiver.recv_timeout(Duration::from_secs(1)) {
                            Ok(buffer) => buffer,
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(_) => break,
                        };
                        // Only this worker adds spares. A full cache cannot use another clear.
                        if READY.lock().unwrap_or_else(|p| p.into_inner()).len() >= LIMIT {
                            BUSY.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if !cleaner.clear(host, &buffer) {
                            FAILED.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        CLEARED.fetch_add(1, Ordering::Relaxed);
                        buffer.since = Instant::now();
                        let mut ready = READY.lock().unwrap_or_else(|p| p.into_inner());
                        if ready.len() < LIMIT && ready.try_reserve(1).is_ok() {
                            ready.push(buffer);
                        } else {
                            BUSY.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                })
                .ok()?;
            Some(sender)
        })
        .as_ref()?;
    let mut ready = READY.try_lock().ok()?;
    let index = ready.iter().position(|b| b.size == size && b.owned == owned)?;
    let buffer = ready.swap_remove(index);
    HITS[owned as usize].fetch_add(1, Ordering::Relaxed);
    REUSED.fetch_add(size, Ordering::Relaxed);
    Some((buffer.resource, buffer.place))
}

#[cfg(test)]
pub(crate) fn ready_at(address: u64) -> bool {
    READY
        .lock()
        .unwrap()
        .iter()
        .any(|b| unsafe { b.resource.GetGPUVirtualAddress() == address })
}

#[cfg(test)]
pub(crate) static REFUSE_ZERO: AtomicBool = AtomicBool::new(false);

static CONTEXTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn contexts() -> u64 {
    CONTEXTS.load(Ordering::Relaxed)
}

struct Commands {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    done: ID3D12Fence,
    value: u64,
}

struct Cleaner {
    commands: Option<Commands>,
    queue: ID3D12CommandQueue,
    zeros: ID3D12Resource,
}

impl Cleaner {
    fn new(host: &Host) -> Option<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        };
        // SAFETY: independent copy queue, with no submissions until clear.
        let queue = unsafe { host.device.CreateCommandQueue(&desc) }.ok()?;
        let allocate = || host.upload_buffer(crate::hostmem::Pool::Copies, 1 << 20);
        #[cfg(test)]
        let allocate = || {
            if REFUSE_ZERO.swap(false, Ordering::AcqRel) {
                None
            } else {
                allocate()
            }
        };
        let (zeros, ptr) = allocate()?;
        if ptr.is_null() {
            return None;
        }
        // SAFETY: the mapped upload is one MiB and is immutable thereafter.
        unsafe { std::ptr::write_bytes(ptr, 0, 1 << 20) };
        Some(Self { queue, zeros, commands: None })
    }

    fn clear(&mut self, host: &Host, buffer: &Buffer) -> bool {
        // SAFETY: recording users have retired. This watermark was captured
        // while holding the destination at submission, not during destruction.
        unsafe {
            // Taking ownership discards the context on any error. Only a
            // completed submission can put it back for the next reset.
            let mut cmd = match self.commands.take() {
                Some(cmd) => {
                    if cmd.allocator.Reset().is_err() || cmd.list.Reset(&cmd.allocator, None).is_err() {
                        return false;
                    }
                    cmd
                }
                None => {
                    let kind = D3D12_COMMAND_LIST_TYPE_COPY;
                    let Ok(allocator) = host.device.CreateCommandAllocator::<ID3D12CommandAllocator>(kind) else {
                        return false;
                    };
                    let Ok(list) = host.device.CreateCommandList(0, kind, &allocator, None) else {
                        return false;
                    };
                    let Ok(done) = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) else {
                        return false;
                    };
                    CONTEXTS.fetch_add(1, Ordering::Relaxed);
                    Commands { allocator, list, done, value: 0 }
                }
            };
            cmd.value += 1;
            let value = cmd.value;
            let list = &cmd.list;
            let done = &cmd.done;
            if host.device.GetDeviceRemovedReason().is_err() {
                return false;
            }
            list.CopyBufferRegion(&buffer.resource, 0, &self.zeros, 0, buffer.size);
            let Ok(native) = list.cast::<ID3D12CommandList>() else {
                return false;
            };
            if list.Close().is_err()
                || self
                    .queue
                    .Wait(host.upload_fence(), buffer.uploaded)
                    .is_err()
            {
                return false;
            }
            self.queue.ExecuteCommandLists(&[Some(native)]);
            // Past Execute, retain every operand until a signal is accepted
            // and completed, or the device is removed. Only this worker waits.
            while self.queue.Signal(done, value).is_err() {
                if host.device.GetDeviceRemovedReason().is_err() {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if done.SetEventOnCompletion(value, Default::default()).is_err() {
                while done.GetCompletedValue() < value {
                    if host.device.GetDeviceRemovedReason().is_err() {
                        return false;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            if done.GetCompletedValue() != value || host.device.GetDeviceRemovedReason().is_err() {
                return false;
            }
            if value < u64::MAX - 1 {
                self.commands = Some(cmd);
            }
            true
        }
    }
}
