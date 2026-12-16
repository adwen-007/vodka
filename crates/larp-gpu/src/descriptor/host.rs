//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;
use crate::shadow::UploadUnavailable;

type CopyPin = std::cell::OnceCell<std::sync::Arc<crate::shadow::Shadow>>;

#[derive(Default)]
pub(super) struct DescriptorOwner(pub(super) Option<std::sync::Arc<crate::shadow::Shadow>>);

impl Drop for DescriptorOwner {
    fn drop(&mut self) {
        if let Some(copy) = self.0.take() {
            crate::host::retire(copy);
        }
    }
}

#[derive(Clone, Copy)]
enum Scope<'a> {
    External,
    List(&'a crate::host::HostList),
    Slot(&'a CopyPin),
}

impl Scope<'_> {
    fn buffer(self, copy: &std::sync::Arc<crate::shadow::Shadow>) -> &ID3D12Resource {
        match self {
            Self::List(list) => copy.recorded_copy_source(list),
            Self::Slot(pin) => copy.descriptor_buffer(pin),
            Self::External => &copy.buffer,
        }
    }
}

struct SlotHold {
    resource: ID3D12Resource,
    _owner: DescriptorOwner,
}

impl SlotHold {
    fn retire(self) {
        crate::host::retire(self.resource);
    }
}

impl std::ops::Deref for SlotHold {
    type Target = ID3D12Resource;
    fn deref(&self) -> &Self::Target { &self.resource }
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// Required for every view heap. Sampler heaps have no view copies.
    shadow: Option<ViewShadow>,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// Fixed at adapter selection, just like the shader translation policy.
    pub(super) amd: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Its lock is held by every making from the
    /// read of the record to the end of its judgement.
    made: crate::renderopt::Made,
    /// Lock-free mirror of fully-published slot keys (`generation << 32 | index`).
    /// Cleared to 0 under `made` lock before mutating a slot and stored with
    /// `Release` only after the D3D12 descriptor and `kept` state are committed.
    made_ready: Box<[std::sync::atomic::AtomicU64]>,
    /// RAM copy of the write-combined strides and membership of the buffer set.
    mirror: Option<Box<crate::renderopt::Mirror>>,
    /// Sampler keys published only after the corresponding host slot is made.
    sampler_made: Box<[std::sync::atomic::AtomicU64]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<SlotHold>>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset), packed as a bitset (1 = taken, 0 = free).
    next: Mutex<DynamicSlots>,
    /// Dynamic slots (`index >= dynamic_base`) that currently hold a resource
    /// in `kept`, packed as atomic bitset words so `release()` skips locking
    /// `kept` for single slots held by lists (`make_held`).
    kept_dynamic: Box<[std::sync::atomic::AtomicU64]>,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`], which owns the backing buffer so clones such as
    /// `stage::REGION` never outlive its mapping; larp #5488). Every slot of
    /// the heap lies below that count.
    shifts: Option<(u64, std::sync::Arc<Shifts>)>,
    /// Title slots holding buffer views (lock-free atomic bitset, `larpcity/larp#888`).
    /// Such a view gets its host slot (and its memory a host copy) only when
    /// something reads it: a draw through a table, or [`HostHeap::buffer_slots`]
    /// for shaders that pick buffers from the whole heap.
    buffers: AtomicSlotSet,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them (lock-free 2-level bitset).
    changed: AtomicChangeSet,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table.
    Draw,
    /// The buffer pass resolving this slot for its own picks.
    HeapPass,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// An empty record on Radeon can still have a live descriptor while
/// slotfree holds the slot (lemonteaau's larp-amd#209 via vodka-rdna
/// 1d86ea3). Only the heap pass needs to distinguish this from removal.
pub(crate) enum Mirrored {
    Held,
    Resolved(Option<View>),
}

impl Mirrored {
    fn recorded_view(self) -> Option<View> {
        match self {
            Self::Held => None,
            Self::Resolved(view) => view,
        }
    }
}

/// Lock-free atomic bitset of title descriptor slots (`HostHeap::buffers`).
struct AtomicSlotSet {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    len: u32,
}

impl AtomicSlotSet {
    fn new(len: u32) -> Self {
        let words = (len as usize).div_ceil(64);
        Self {
            bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            len,
        }
    }

    #[inline]
    fn insert(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].fetch_or(mask, std::sync::atomic::Ordering::AcqRel) & mask) == 0
    }

    #[inline]
    fn remove(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].fetch_and(!mask, std::sync::atomic::Ordering::AcqRel) & mask) != 0
    }

    #[inline]
    fn contains(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].load(std::sync::atomic::Ordering::Acquire) & mask) != 0
    }

    fn collect_all(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (w, word) in self.bits.iter().enumerate() {
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire);
            if bits == 0 {
                continue;
            }
            let base = (w as u32) << 6;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                out.push(base + b);
            }
        }
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn collect_from(&self, from: u32, most: usize) -> Vec<u32> {
        if from >= self.len || most == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(most.min(64));
        let start_word = (from >> 6) as usize;
        let first_mask = !0u64 << (from & 63);
        for (offset, word) in self.bits[start_word..].iter().enumerate() {
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire);
            if offset == 0 {
                bits &= first_mask;
            }
            if bits == 0 {
                continue;
            }
            let base = ((start_word + offset) as u32) << 6;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                out.push(base + b);
                if out.len() == most {
                    return out;
                }
            }
        }
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|w| w.load(std::sync::atomic::Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| w.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
}

/// Lock-free 2-level atomic change bitset (`HostHeap::changed`).
///
/// Writers set the leaf bit first (`SeqCst`) and then ensure the coarse
/// summary bit is set; drainers clear the summary word first (`SeqCst`) and
/// then swap each flagged leaf word (`SeqCst`). By `SeqCst` total order, any
/// leaf write that lands after a drainer's leaf swap sees either the cleared
/// summary bit (and re-sets it) or a concurrent writer's fresh summary bit, so
/// no change can ever be lost.
struct AtomicChangeSet {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    summary: Box<[std::sync::atomic::AtomicU64]>,
    len: u32,
}

impl AtomicChangeSet {
    fn new(len: u32) -> Self {
        let words = (len as usize).div_ceil(64);
        let summary_words = words.div_ceil(64);
        Self {
            bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            summary: (0..summary_words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            len,
        }
    }

    #[inline]
    fn insert(&self, index: u32) {
        use std::sync::atomic::Ordering;
        if index >= self.len {
            return;
        }
        let word = (index >> 6) as usize;
        let mask = 1u64 << (index & 63);
        self.bits[word].fetch_or(mask, Ordering::SeqCst);
        let sw = word >> 6;
        let smask = 1u64 << (word & 63);
        if self.summary[sw].load(Ordering::SeqCst) & smask == 0 {
            self.summary[sw].fetch_or(smask, Ordering::Release);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    #[inline]
    fn contains(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].load(std::sync::atomic::Ordering::Acquire) & mask) != 0
    }

    fn drain(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering;
        let mut out = Vec::new();
        for (sw, summary_word) in self.summary.iter().enumerate() {
            if summary_word.load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut sm = summary_word.swap(0, Ordering::SeqCst);
            let word_base = sw << 6;
            while sm != 0 {
                let bit = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let word_idx = word_base + bit;
                let mut bits = self.bits[word_idx].swap(0, Ordering::SeqCst);
                let slot_base = (word_idx as u32) << 6;
                while bits != 0 {
                    let b = bits.trailing_zeros();
                    bits &= bits - 1;
                    out.push(slot_base + b);
                }
            }
        }
        out
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| w.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
}

/// `buffer` names the maker of a live buffer, or is None for a removal.
/// The heap pass updates this very pick from the view it just made. Skip
/// only its own insertion: a title write may already have queued the same
/// slot since the pass took the changes. Adapted from iceboerg00/larp-amd
/// 9fc9808c (larp-amd-refined d7f9d664, GPL-3.0), scoped to the producer.
fn queue_buffer_change(changed: &AtomicChangeSet, index: u32, buffer: Option<By>) {
    if buffer != Some(By::HeapPass) {
        changed.insert(index);
    }
}

/// Commit under the slot lock after replacing the descriptor and its hold.
/// The writer cleared `ready` before touching either. A failed upload leaves
/// both keys clear, even when the same record was previously ready.
fn publish_mirror_key(
    made: &mut crate::renderopt::MadeSlot<'_>,
    ready: &std::sync::atomic::AtomicU64,
    changed: &AtomicChangeSet,
    index: u32,
    publication: Result<u64, UploadUnavailable>,
) {
    let Ok(key) = publication else {
        made.set(0);
        // The pass took its batch before making any slots. Explicitly queue
        // this one for the next pass even when note_buffer skipped our write.
        queue_buffer_change(changed, index, None);
        return;
    };
    made.set(key);
    if key != 0 && key != REMADE_AWAY {
        ready.store(key, std::sync::atomic::Ordering::Release);
    }
}

/// Drains `changed` lock-free via its 2-level summary bitset.
fn drain_buffer_changes(changed: &AtomicChangeSet) -> Vec<u32> {
    changed.drain()
}

/// Updates lock-free `buffers` membership for title slot `index` (serialized
/// by the caller's `self.made.lock(index)`) and notifies `changed`. When
/// `mirror` is active, both non-buffer-to-non-buffer and buffer-to-buffer
/// steady-state writes skip touching `buffers`.
fn update_buffer_membership(
    buffers: &AtomicSlotSet,
    changed: &AtomicChangeSet,
    mirror: Option<&crate::renderopt::Mirror>,
    index: u32,
    is_buffer: bool,
    by: Option<By>,
) {
    if is_buffer {
        if mirror.is_none_or(|m| !m.is_buffer(index)) {
            buffers.insert(index);
            if let Some(mirror) = mirror {
                mirror.set_buffer(index, true);
            }
        }
        queue_buffer_change(changed, index, by);
        return;
    }
    if mirror.is_some_and(|m| !m.is_buffer(index)) {
        return;
    }
    let was = buffers.remove(index);
    if let Some(mirror) = mirror {
        mirror.set_buffer(index, false);
    }
    if was {
        queue_buffer_change(changed, index, None);
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some((stride, raw, format.0 as u32))
}

fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

// t255 layout adapted from lemonteaau's iceboerg00/larp-amd#209 via
// VGLALALA/vodka-rdna 1d86ea3. Keep the original flags and slot tracking:
// a CBV has a discriminator on AMD, but never a raw buffer's element stride.
fn stride_word(stride: Option<u32>, kind: u32, constant: bool, amd: bool) -> u32 {
    match stride {
        Some(bytes) => bytes | kind,
        None if amd && constant => larp_shader::emit::SLOT_STRIDE_CBV,
        None => 0,
    }
}

fn view_kind(view: &View) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match view_elements(view) {
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

// vkd3d can accept a larger heap even though replacement shaders still
// require the portable layout (PR #204).
fn probe_large_heap(wine: bool, amd: bool, uncapped: Option<&str>) -> bool {
    !wine && (!amd || uncapped.is_some_and(|v| v.trim() == "1"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // WARP validates against its own translation settings. Opening a
        // gameplay device here would silently switch to hardware limits.
        if crate::shader_cache::offline_warp() {
            return;
        }
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        // The replacement lighting shaders use the portable heap's fixed slots.
        // On Radeon, translating for the larger heap also crashes amdxc64
        // on RT resolves (vodka-rdna 1e96b93). Other drivers keep the probe.
        let probe = probe_large_heap(
            crate::host::on_wine(),
            larp_shader::emit::host_is_amd(),
            std::env::var("LARP_UNCAPPED_VIEWS").ok().as_deref(),
        );
        let views = if probe && fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        larp_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        tracing::debug!(
            title_slots = end,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        larp_shader::emit::set_view_title_limit(end);
    });
}

/// Keep the title clamp and raw heap-view index baked into shaders fixed.
/// Only the split inside this reservation is private to the host. Promoted
/// descriptor bundles need contiguous runs and cannot fall back to staging,
/// while an unstaged view can still be made in a list's own slots.
const LIST_SLOTS: u32 = (1 << 17) + (1 << 18);

/// The dynamic slots of a view heap: promoted bundles, single slots for
/// constants and unstaged views, the views of scratch chunks, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
///
/// Keep the long-standing split until peak use in demanding scenes is
/// measured ([`note_singles_peak`]): moving slots from the staged region
/// trades staged views for bundle room.
const SINGLES: u32 = 1 << 17;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = LIST_SLOTS - SINGLES;

const _: () = assert!(SINGLES == 131_072 && STAGED == 262_144);

/// The most single slots any view heap had taken at once since the start
/// (fixed slots included), for headroom reports.
static SINGLES_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The highest eighth of the single slots already reported in the log.
static SINGLES_PEAK_EIGHTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The lifetime peak of single slots in use, and the capacity per heap.
#[cfg(any(feature = "diagnostics", test))]
fn singles_peak() -> (u32, u32) {
    (SINGLES_PEAK.load(std::sync::atomic::Ordering::Relaxed), SINGLES)
}

/// A view heap reached a new peak of `used` of its `capacity` single slots.
/// Logs once for each new eighth from half full on, so release logs show
/// the real headroom without a per-frame cost.
#[cold]
fn note_singles_peak(used: u32, capacity: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if SINGLES_PEAK.fetch_max(used, Relaxed) >= used || capacity == 0 {
        return;
    }
    let eighth = (u64::from(used) * 8 / u64::from(capacity)) as u32;
    if eighth >= 4 && SINGLES_PEAK_EIGHTH.fetch_max(eighth, Relaxed) < eighth {
        tracing::info!(
            used,
            capacity,
            staged = STAGED,
            "dynamic descriptor slots: new peak, {}% of the single slots in use",
            u64::from(used) * 100 / u64::from(capacity),
        );
    }
}

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`larp_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(super) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + LIST_SLOTS)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            larp_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it. Under vkd3d-proton that stopped the card (an MMU fault in
            // the draw of PS_DecorationBlend, whose title heap has 128
            // samplers; its breadcrumbs named the draw). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => {
                    // SAFETY: a live heap; slots inside it.
                    unsafe {
                        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                        let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
                        let plain = D3D12_SAMPLER_DESC {
                            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            MaxLOD: f32::MAX,
                            MaxAnisotropy: 1,
                            ..Default::default()
                        };
                        for i in count..size {
                            host.device.CreateSampler(
                                &plain,
                                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step },
                            );
                        }
                    }
                    (heap, count, size)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's slots end where the translator was told.
            let end = title_end(size);
            if count > end {
                tracing::warn!(count, end, "host view heap: title slots past {end} read a null slot");
            }
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        crate::hostmem::view_capacity(&heap, u64::from(size) * u64::from(step));
        // Bundle allocation assumes that a published view heap can copy every
        // slot. Refuse it before registration if we cannot provide legal sources.
        let shadow = ViewShadow::for_heap(sampler, step, || {
            // SAFETY: same type and size as the visible heap, CPU-only.
            unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: size,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
        })
        .inspect_err(|e| tracing::warn!(error = %e, size, "host view heap: CPU shadow unavailable"))
        .ok()?;
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let table = |what: &'static str| {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let strides = table("element strides by view heap slot");
        let shifts = table("raw view shifts by view heap slot")
            .map(|(buffer, gpu, data)| (gpu, std::sync::Arc::new(Shifts::new(buffer, data as *mut u32))));
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots, the staged views, null to the end.
        let (dynamic, dynamic_base) = if sampler {
            (0, count)
        } else {
            let end = if null == 0 { count } else { title_end(size) };
            (SINGLES, end + 1)
        };
        #[cfg(feature = "diagnostics")]
        let slots_end = if sampler { count } else { dynamic_base + SINGLES + STAGED };
        // `kept` covers title slots, `title_null`, and dynamic `SINGLES`; the
        // `STAGED` region holds its own resources in `super::stage::Staged`
        // and never touches `HostHeap::kept`.
        let kept_len = if sampler { count } else { dynamic_base + SINGLES };
        // The dynamic slots that are never handed out.
        let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
        let h = HostHeap {
            heap,
            cpu,
            shadow,
            gpu,
            step,
            count,
            dynamic,
            dynamic_base,
            sampler,
            amd: larp_shader::emit::host_is_amd(),
            heap_view: Default::default(),
            made: crate::renderopt::Made::new(count as usize),
            made_ready: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            mirror: (!sampler).then(|| {
                let words = if strides.is_some() {
                    count.min(larp_shader::emit::SLOT_STRIDES_COUNT) as usize
                } else {
                    0
                };
                crate::renderopt::Mirror::new(words, count as usize)
            }).flatten(),
            sampler_made: (0..if sampler { count } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            kept: (0..kept_len).map(|_| Mutex::new(None)).collect(),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new(DynamicSlots::new(dynamic, fixed)),
            kept_dynamic: (0..(dynamic as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            strides,
            shifts,
            buffers: AtomicSlotSet::new(if sampler { 0 } else { count }),
            changed: AtomicChangeSet::new(if sampler { 0 } else { count }),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { slots_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap: its slots not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap: its slots made null");
        if let Some(shadow) = &h.shadow {
            let shifts = h.shifts.as_ref().map(|s| s.1.clone());
            super::stage::use_region(&h.heap, h.cpu, h.step, dynamic_base + SINGLES, STAGED, shifts, shadow);
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(h.cpu, h.step, [dynamic_base, dynamic_base + SINGLES, slots_end]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                if let Some(shadow) = &self.shadow {
                    host.device.CopyDescriptorsSimple(n, shadow.at(done), start, kind);
                }
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Binds of a stage's tables (one per stage of a draw or dispatch),
    /// and ticks in them.
    pub(crate) const TABLES: usize = 0;
    pub(crate) const TABLES_T: usize = 1;
    /// Entries looked at in the title's own slots (`HostHeap::mirror` for
    /// a draw), those made anew, buffer views among them, ticks making.
    pub(crate) const LOOKED: usize = 2;
    pub(crate) const MADE: usize = 3;
    pub(crate) const MADE_BUFFERS: usize = 4;
    pub(crate) const MADE_T: usize = 5;
    /// Times the heap's lock was held by another thread, ticks blocked.
    pub(crate) const LOCK_WAITS: usize = 6;
    pub(crate) const LOCK_T: usize = 7;
    /// Asks that a view's memory be readable (`crate::draw`, `readable`),
    /// ticks.
    pub(crate) const READABLE: usize = 8;
    pub(crate) const READABLE_T: usize = 9;
    /// The asks by what they found: a buffer view of a copy whose card
    /// buffer is the layer's (its copy held, nothing else), a buffer view
    /// with a refresh step recorded, a buffer view with no host copy, a
    /// texture view, an unordered texture view, none of these (14 unused).
    pub(crate) const BUFFER_OWNED: usize = 10;
    pub(crate) const BUFFER_REFRESH: usize = 11;
    pub(crate) const BUFFER_NONE: usize = 12;
    pub(crate) const TEXTURE: usize = 13;
    pub(crate) const TEXTURE_UNORDERED: usize = 15;
    pub(crate) const OTHER: usize = 16;
    /// Finds made for root shader resource views (with [`FINDS`]).
    pub(crate) const FIND_ROOT_SRV: usize = 17;
    /// Dynamic slots taken by the one-view tables of root UAVs.
    pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
    /// Stage binds through lists (`crate::draw`, `table_lists`) and their
    /// ticks; binds of stages that name table entries and read none through
    /// lists; binds dropped (a table nothing described, no scratch memory,
    /// no single slot).
    pub(crate) const LIST_BINDS: usize = 19;
    pub(crate) const LIST_T: usize = 20;
    pub(crate) const LIST_NONE: usize = 21;
    pub(crate) const LIST_DROPPED: usize = 22;
    /// View tables bound at those binds.
    pub(crate) const LIST_TABLES: usize = 23;
    /// Entries built or walked again: a staged view's slot, a constant
    /// view's place, another single slot, the null slot; and the staged
    /// views of a view heap without the staged region (made at a single
    /// slot).
    pub(crate) const LIST_STAGED: usize = 24;
    pub(crate) const LIST_CONSTANT: usize = 25;
    pub(crate) const LIST_SINGLE: usize = 26;
    pub(crate) const LIST_NULL: usize = 27;
    pub(crate) const LIST_ELSEWHERE: usize = 28;
    /// Single slots taken.
    pub(crate) const LIST_SINGLES: usize = 29;
    /// Host copies the bind path asked for by address (`crate::draw`'s
    /// `Asker`): finds made, [`FIND_KINDS`] kinds from
    /// here (a vertex buffer, an index buffer, a root constant view, a root
    /// view's bias, a table's constant view, indirect arguments or count, a
    /// table's buffer view resolved again: one or two finds; a buffer view
    /// staged: its making's find).
    pub(crate) const FINDS: usize = 30;
    pub(crate) const FIND_KINDS: usize = 8;
    /// Answers taken from a staged view's resolved copy, and from a draw
    /// state's memo, in place of a find; and asks for bytes of the fed
    /// heap, answered with its one copy ([`RESOLVED_FED`]).
    pub(crate) const RESOLVED_STAGED: usize = 38;
    pub(crate) const RESOLVED_MEMO: usize = 39;
    /// The check: those answers compared with a find,
    /// and those different: with no change told since the answer's stamp
    /// that could account for it (a staged view's: none met its range; a
    /// memo's: none at all), and after one.
    pub(crate) const CHECK_COMPARED: usize = 40;
    pub(crate) const CHECK_DIFFERENT: usize = 41;
    pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
    /// Texture reads (`crate::draw`'s `readable`) whose host side was found
    /// (asked once, or kept by their staged view); the check:
    /// staged views' kept textures (`super::TextureUse`) compared with what
    /// a use finds now, and those different; draws whose targets were noted
    /// as used, and those that skipped the note (the list's last uses
    /// unchanged); the check: textures of skipped notes
    /// looked up in the list's last uses, and those last used otherwise.
    /// Asks of `readable` answered by a staged view's kept texture, of any
    /// kind ([`TEXTURE_KEPT`]).
    pub(crate) const TEXTURE_RESOLVED: usize = 43;
    pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
    pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
    pub(crate) const TARGETS_NOTED: usize = 46;
    pub(crate) const TARGETS_SKIPPED: usize = 47;
    pub(crate) const TARGETS_COMPARED: usize = 48;
    pub(crate) const TARGETS_DIFFERENT: usize = 49;
    /// Views at a bind (`crate::draw`'s `list_entry`, `Seen`; 50 to 52
    /// unused): refresh steps asked by `readable`; host copies held by a
    /// list (`HostList::hold_copy`,
    /// every asker), first and again; the check: entries
    /// named with no more work checked, and those whose refresh, copy hold
    /// or open-lock note the list does not have.
    pub(crate) const REFRESHES: usize = 53;
    pub(crate) const COPIES_HELD: usize = 54;
    pub(crate) const COPIES_HELD_AGAIN: usize = 55;
    pub(crate) const REPEAT_COMPARED: usize = 56;
    pub(crate) const REPEAT_DIFFERENT: usize = 57;
    /// Staged entries by `crate::draw`'s `Sight`: answered by the kept
    /// views' table, by a carried slot, by the fallback, made now; first
    /// and later sights in a list.
    pub(crate) const SIGHTS: usize = 58;
    /// Tables' constant views (`crate::draw`'s `table_constants`): of those
    /// read in the heap view by offset, the ones not on 256 bytes; those in
    /// the fed heap that the heap view does not show (or off 16 bytes) and
    /// that are not bound in its card buffer; filled into
    /// the list's scratch memory at submission; raw views made at a single
    /// slot (every one not read in the heap view).
    pub(crate) const CONSTANTS_OFF_256: usize = 64;
    pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
    pub(crate) const CONSTANTS_FILLED: usize = 66;
    pub(crate) const CONSTANTS_MADE: usize = 67;
    /// Tables' entries built whose record and the kind the layout names them
    /// as do not agree on constants: named as constants with another view's
    /// record (the stage reads that view's slot as a raw view of constants);
    /// a constant view's record in the heap view named as another kind (the
    /// stage reads the null slot).
    pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
    pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
    /// Tables' constant views with no address or no bytes (the title's
    /// null constant view), read through a raw view that reads zeros.
    pub(crate) const CONSTANTS_NULL: usize = 70;
    /// `crate::draw`'s `readable` asked for a buffer view of a copy whose
    /// card buffer is the layer's (a table's entry once per list and view,
    /// standing while the list does; an unordered view whose writes are
    /// declared, and a view outside a list, at every use): with the list's
    /// hold of the copy new, and held already; of them, reads of a buffer
    /// object's copy (a table's entry asked again after a write lock on an
    /// object opens). Unordered views through a copy whose shader writes do
    /// not stay (asked at every use), of any copy.
    pub(crate) const OWNED_FIRST: usize = 71;
    pub(crate) const OWNED_AGAIN: usize = 72;
    pub(crate) const OWNED_OBJECT: usize = 73;
    pub(crate) const UNORDERED_DECLARED: usize = 74;
    pub(crate) const RESOLVED_FED: usize = 75;
    pub(crate) const TEXTURE_KEPT: usize = 76;
    const N: usize = 77;

    static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The fewest dynamic slots free after some were taken (`u64::MAX`:
    /// none taken), since the last report.
    static FEWEST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);
    thread_local! {
        static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
    }
    /// A moment to measure ticks against.
    static BASE: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

    /// The processor's tick count.
    pub(crate) fn ticks() -> u64 {
        // SAFETY: reads the time stamp counter.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
    }

    pub(crate) fn add(what: usize, n: u64) {
        LOCAL.with(|l| l[what].set(l[what].get() + n));
    }

    /// `free` dynamic slots are left after some were taken.
    pub(crate) fn free_left(free: u32) {
        FEWEST_FREE.fetch_min(u64::from(free), Relaxed);
    }

    /// A span of the thread's time: counted once and its ticks added when
    /// dropped.
    pub(crate) struct Span(usize, usize, u64);

    pub(crate) fn span(count: usize, time: usize) -> Span {
        Span(count, time, ticks())
    }

    impl Drop for Span {
        fn drop(&mut self) {
            let t = ticks().wrapping_sub(self.2);
            add(self.0, 1);
            add(self.1, t);
            if self.0 == TABLES && LOCAL.with(|l| l[TABLES].get()) >= 256 {
                flush();
            }
        }
    }

    /// The thread's counts into the totals.
    fn flush() {
        BASE.get_or_init(|| (std::time::Instant::now(), ticks()));
        LOCAL.with(|l| {
            for (cell, total) in l.iter().zip(&TOTAL) {
                let n = cell.replace(0);
                if n != 0 {
                    total.fetch_add(n, Relaxed);
                }
            }
        });
    }

    /// The lines, per frame.
    pub(crate) fn line(frames: f64) {
        let v: Vec<f64> = TOTAL.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
        // Milliseconds per tick, from the ticks since the first flush.
        let per_tick = BASE.get().map_or(0.0, |(at, t)| {
            let ticks = ticks().wrapping_sub(*t).max(1) as f64;
            at.elapsed().as_secs_f64() * 1e3 / ticks
        });
        let ms = |i: usize| v[i] * per_tick;
        tracing::debug!(
            "  views for draws per frame, all recording threads: {:.0} binds' tables {:.1} ms; {:.0} entries looked at in the title's slots, {:.0} of them made anew ({:.0} buffer views, {:.1} ms), {:.0} waits for the heap's lock {:.1} ms; {:.0} asks that a view's memory be readable {:.1} ms: buffer views of memory the layer owns {:.0}, with a refresh step {:.0}, with no host copy {:.0}, texture views {:.0}, unordered texture views {:.0}, others {:.0}",
            v[TABLES],
            ms(TABLES_T),
            v[LOOKED],
            v[MADE],
            v[MADE_BUFFERS],
            ms(MADE_T),
            v[LOCK_WAITS],
            ms(LOCK_T),
            v[READABLE],
            ms(READABLE_T),
            v[BUFFER_OWNED],
            v[BUFFER_REFRESH],
            v[BUFFER_NONE],
            v[TEXTURE],
            v[TEXTURE_UNORDERED],
            v[OTHER],
        );
        tracing::debug!(
            "  texture reads on the bind path per frame: {:.0} with their host side found; {:.0} asks answered by a \
             staged view's kept texture; check: {:.0} kept textures \
             compared with what a use finds now, {:.1} different; targets noted as used at {:.0} draws, not at {:.0} \
             (their list's last uses unchanged); check: {:.0} compared, {:.1} different",
            v[TEXTURE_RESOLVED],
            v[TEXTURE_KEPT],
            v[TEXTURE_CHECK_COMPARED],
            v[TEXTURE_CHECK_DIFFERENT],
            v[TARGETS_NOTED],
            v[TARGETS_SKIPPED],
            v[TARGETS_COMPARED],
            v[TARGETS_DIFFERENT],
        );
        let fewest = match FEWEST_FREE.swap(u64::MAX, Relaxed) {
            u64::MAX => "none were taken".to_owned(),
            free => format!("the fewest free were {free}"),
        };
        let (peak, singles) = super::singles_peak();
        tracing::debug!(
            "  dynamic slots taken per frame: {:.0} by the one-view tables of root UAVs; since the last report {fewest}; \
             most in use since the start {peak} of {singles}",
            v[SLOTS_ROOT_UAVS],
        );
        tracing::debug!(
            "  descriptor tables as lists of view slots per frame: {:.0} stage binds through lists {:.1} ms, {:.0} binds of \
             stages that name table entries and read none through lists, {:.0} binds dropped (a table nothing described, \
             no scratch memory or single slot); {:.0} view tables bound at them; entries built or walked again: {:.0} \
             staged views, {:.0} constant views, {:.0} other single slots, {:.0} null ({:.0} staged views of a view heap \
             without the staged region); {:.0} single slots taken",
            v[LIST_BINDS],
            ms(LIST_T),
            v[LIST_NONE],
            v[LIST_DROPPED],
            v[LIST_TABLES],
            v[LIST_STAGED],
            v[LIST_CONSTANT],
            v[LIST_SINGLE],
            v[LIST_NULL],
            v[LIST_ELSEWHERE],
            v[LIST_SINGLES],
        );
        crate::tablefill::line(frames);
        tracing::debug!(
            "  tables' constant views per frame: {:.0} entries built or walked again; {:.0} with no address or no bytes, read as zeros; \
             {:.0} read by a raw view made at a single slot ({:.0} of them filled into scratch memory at submission, the \
             rest read in a copy on the card), the others in the heap view by offset, {:.0} of those not on 256 bytes; \
             {:.0} in the fed heap that the heap view does not show or off 16 bytes; entries named as constants with \
             another view's record {:.1}, constant views in the heap view named as another kind {:.1}",
            v[LIST_CONSTANT],
            v[CONSTANTS_NULL],
            v[CONSTANTS_MADE],
            v[CONSTANTS_FILLED],
            v[CONSTANTS_OFF_256],
            v[CONSTANTS_NOT_VIEWED],
            v[CONSTANTS_OTHER_RECORD],
            v[CONSTANTS_OTHER_KIND],
        );
        let finds = &v[FINDS..FINDS + FIND_KINDS];
        tracing::debug!(
            "  host copies by address on the bind path per frame: {:.0} answered by a staged view's resolved copy, {:.0} by \
             a draw state's memo, {:.0} by the fed heap's one copy; {:.0} asked of the copies' table (vertex buffers {:.0}, index \
             buffers {:.0}, root constant views {:.0}, root shader resource views {:.0}, root view biases {:.0}, tables' \
             constant views {:.0}, indirect \
             arguments and counts {:.0}, tables' buffer views resolved again {:.0} and buffer views staged {:.0}, one to \
             three finds each); check: {:.0} compared, {:.1} different with no change told \
             since the answer's stamp that meets it, {:.1} different after such a change",
            v[RESOLVED_STAGED],
            v[RESOLVED_MEMO],
            v[RESOLVED_FED],
            finds.iter().sum::<f64>() + v[FIND_ROOT_SRV],
            finds[0],
            finds[1],
            finds[2],
            v[FIND_ROOT_SRV],
            finds[3],
            finds[4],
            finds[5],
            finds[6],
            finds[7],
            v[CHECK_COMPARED],
            v[CHECK_DIFFERENT],
            v[CHECK_DIFFERENT_TOLD],
        );
        let sights = &v[SIGHTS..SIGHTS + 6];
        tracing::debug!(
            "  views at a bind per frame (staged entries of tables' lists): {:.0} answered by the kept views' table, {:.0} \
             by the slot their record carried, {:.0} by the fallback (the thread's views of per-frame memory made at a \
             bind, views of placed memory kept by address), {:.0} made now; {:.0} first sights in their list, {:.0} \
             repeat sights; refresh steps asked {:.0} (asked again after the list's refreshes are emptied); asks for a \
             buffer view of \
             memory the layer owns (a table's entry once per list and view) {:.0} with the list's hold of their copy \
             new, {:.0} with it held already, {:.0} of them reads of a buffer object's copy (a table's entry again \
             after a write lock on an object opens); {:.0} unordered views through a copy whose writes do not stay \
             (asked at every use); host copies held by lists (every asker) {:.0} first, \
             {:.0} again; check: {:.0} entries named with no more work compared, {:.1} \
             whose refresh, copy hold or open-lock note the list did not have",
            sights[0],
            sights[1],
            sights[2],
            sights[3],
            sights[4],
            sights[5],
            v[REFRESHES],
            v[OWNED_FIRST],
            v[OWNED_AGAIN],
            v[OWNED_OBJECT],
            v[UNORDERED_DECLARED],
            v[COPIES_HELD],
            v[COPIES_HELD_AGAIN],
            v[REPEAT_COMPARED],
            v[REPEAT_DIFFERENT],
        );
        let [highest, past] = super::DEVICE_WRITES.each_ref().map(|c| c.load(Relaxed));
        tracing::debug!(
            "  title slots device calls wrote, since the start: the highest {} (the host's title slots end at {}), {past} writes at or past that end",
            highest.saturating_sub(1),
            larp_shader::emit::view_title_limit(),
        );
    }
}

/// Bitmask with bits `[lo, hi)` set (`0 <= lo < hi <= 64`).
#[inline]
fn word_mask(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    let bits = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    bits << lo
}

/// Packed bitset allocator for dynamic descriptor slots (`1` = taken, `0` = free).
/// The 16 KiB bitmap (131,072 slots), free count, peak and failed-run cache
/// change under one lock.
struct DynamicSlots {
    next: u32,
    len: u32,
    free: u32,
    /// The most slots taken at once (fixed slots included).
    peak: u32,
    /// Shortest failed search since the last release. Until a release,
    /// free runs can only shrink, so avoid repeating a full bitmap scan.
    too_long: u32,
    words: Box<[u64]>,
}

impl DynamicSlots {
    fn new(len: u32, fixed: u32) -> Self {
        let mut words = vec![0u64; (len as usize).div_ceil(64)].into_boxed_slice();
        let rem = (len as usize) % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last |= !0u64 << rem;
        }
        let fixed = fixed.min(len);
        let mut slots = Self {
            next: 0,
            len,
            free: len - fixed,
            peak: fixed,
            too_long: u32::MAX,
            words,
        };
        if fixed > 0 {
            slots.set_range(0, fixed as usize);
            slots.next = if fixed == len { 0 } else { fixed };
        }
        slots
    }

    fn take_batch(&mut self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let batch = batch_size(n, preferred, self.free, self.len);
        if batch > n
            && let Some(first) = self.take(batch as usize)
        {
            return Some((first as u32, batch));
        }
        self.take(n as usize).map(|first| (first as u32, n))
    }

    fn take(&mut self, n: usize) -> Option<usize> {
        if n == 0 || n > self.free as usize || n >= self.too_long as usize {
            return None;
        }
        let Some(first) = self.find_and_take(n) else {
            self.too_long = n as u32;
            return None;
        };
        self.free -= n as u32;
        Some(first)
    }

    fn find_and_take(&mut self, n: usize) -> Option<usize> {
        if n == 1 {
            return self.take_one();
        }
        let next = self.next as usize;
        let len = self.len as usize;
        // The second search reaches `n - 1` past `next`: a run that lies
        // across `next` starts before it and is missed by the first.
        let first = self
            .find_run_in(next, len, n)
            .or_else(|| self.find_run_in(0, (next + n - 1).min(len), n))?;
        self.set_range(first, n);
        self.next = ((first + n) % len) as u32;
        Some(first)
    }

    fn take_one(&mut self) -> Option<usize> {
        let len = self.len as usize;
        if len == 0 {
            return None;
        }
        let start = self.next as usize;
        let start_w = start / 64;
        let start_b = start % 64;
        let head = (!self.words[start_w]) & (!0u64 << start_b);
        let idx = if head != 0 {
            start_w * 64 + head.trailing_zeros() as usize
        } else if let Some((off, &w)) = self.words[start_w + 1..].iter().enumerate().find(|(_, w)| **w != u64::MAX) {
            (start_w + 1 + off) * 64 + (!w).trailing_zeros() as usize
        } else if let Some((w_idx, &w)) = self.words[..start_w].iter().enumerate().find(|(_, w)| **w != u64::MAX) {
            w_idx * 64 + (!w).trailing_zeros() as usize
        } else if start_b > 0 {
            let tail = (!self.words[start_w]) & ((1u64 << start_b) - 1);
            if tail == 0 {
                return None;
            }
            start_w * 64 + tail.trailing_zeros() as usize
        } else {
            return None;
        };
        self.words[idx / 64] |= 1u64 << (idx % 64);
        self.next = if idx + 1 == len { 0 } else { (idx + 1) as u32 };
        Some(idx)
    }

    fn find_run_in(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        if end.saturating_sub(start) < n {
            return None;
        }
        let mut run = 0usize;
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let b = pos % 64;
            let word = self.words[w];
            if b == 0 && word == u64::MAX {
                run = 0;
                pos += 64;
                continue;
            }
            if b == 0 && word == 0 {
                let avail = (end - pos).min(64);
                if run + avail >= n {
                    return Some(pos - run);
                }
                run += avail;
                pos += avail;
                continue;
            }
            let limit = (end - w * 64).min(64);
            let mut rem = limit - b;
            let mut bits = word >> b;
            while rem > 0 {
                if bits & 1 != 0 {
                    let taken = (bits.trailing_ones() as usize).min(rem);
                    run = 0;
                    pos += taken;
                    rem -= taken;
                    bits = if taken >= 64 { 0 } else { bits >> taken };
                } else {
                    let free = (bits.trailing_zeros() as usize).min(rem);
                    if run + free >= n {
                        return Some(pos - run);
                    }
                    run += free;
                    pos += free;
                    rem -= free;
                    bits = if free >= 64 { 0 } else { bits >> free };
                }
            }
        }
        None
    }

    fn set_range(&mut self, start: usize, len: usize) {
        let mut pos = start;
        let end = start + len;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            self.words[w] |= word_mask(lo, hi);
            pos = w * 64 + hi;
        }
    }

    fn clear_range_count(&mut self, start: usize, end: usize) -> u32 {
        let mut given = 0u32;
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            let mask = word_mask(lo, hi);
            let prev = self.words[w];
            given += (prev & mask).count_ones();
            self.words[w] = prev & !mask;
            pos = w * 64 + hi;
        }
        if given > 0 {
            self.free += given;
            self.too_long = u32::MAX;
        }
        given
    }

    /// Takes resources from slots that are still allocated. The caller holds
    /// the allocator lock until it also clears the range.
    fn take_kept<T>(
        &self,
        start: usize,
        end: usize,
        base: usize,
        kept_bits: &[std::sync::atomic::AtomicU64],
        kept: &[Mutex<Option<T>>],
    ) -> Vec<T> {
        use std::sync::atomic::Ordering::{Acquire, AcqRel};
        let mut old = Vec::new();
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            let mask = word_mask(lo, hi) & self.words[w];
            let word = &kept_bits[w];
            if word.load(Acquire) & mask != 0 {
                let mut set = word.fetch_and(!mask, AcqRel) & mask;
                while set != 0 {
                    let bit = set.trailing_zeros() as usize;
                    set &= set - 1;
                    let slot = &kept[base + w * 64 + bit];
                    if let Some(resource) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        old.push(resource);
                    }
                }
            }
            pos = w * 64 + hi;
        }
        old
    }
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_batch(n, n).map(|(first, _)| first)
    }

    /// Acquire one contiguous range. A failed speculative batch isn't a dropped
    /// draw. Retry the exact request under the same allocator lock.
    pub(crate) fn dynamic_batch(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let _zone = larp_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let taken = guard.take_batch(n, preferred);
        let free = guard.free;
        let used = guard.len - free;
        let new_peak = used > guard.peak;
        if new_peak {
            guard.peak = used;
        }
        drop(guard);
        if new_peak {
            note_singles_peak(used, self.dynamic);
        }
        let Some((first, n)) = taken else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, free, capacity = self.dynamic, "dynamic descriptor slots: no free run"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        drawstat::free_left(free);
        Some((self.dynamic_base + first, n))
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made, when the heap is
    /// not fed, or when the slot is not the one shaders know.
    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                .then(|| ((address - start) / 16) as u32)
        };
        // (The end is stored last: with it, the start is there.)
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        // (Tried and not made.)
        if start == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "heap view: none in a view heap whose first dynamic slot {} is not the slot shaders read it at ({}), \
                     its tables' constants are read through views made at each bind",
                    self.dynamic_base,
                    larp_shader::emit::heap_view_slot()
                );
            });
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        tracing::debug!(
            "heap view: a raw view of {from:#x}+{len:#x} of the title's graphics heap fed in the card's memory at \
             view heap slot {}; tables' constants there are read through it by offset",
            self.dynamic_base
        );
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Whether this is a sampler heap's host heap.
    pub(crate) fn is_sampler(&self) -> bool {
        self.sampler
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.0)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.1.buffer)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.1), index, shift);
    }

    /// Reads the cached raw-buffer view shift (0, 4, 8 or 12; `SHIFT_STRUCTURE`
    /// for RTAS slots) for host slot `index` directly from system RAM.
    #[inline]
    pub(crate) fn slot_shift(&self, index: u32) -> u8 {
        self.shifts
            .as_ref()
            .and_then(|s| s.1.held.get(index as usize))
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Records the encoded DXIL SRV/UAV shape of host slot `index`.
    #[inline]
    pub(crate) fn set_slot_shape(&self, index: u32, shape: u8) {
        write_slot_shape(self.shifts.as_ref().map(|s| &*s.1), index, shape);
    }

    /// Reads the recorded encoded DXIL SRV/UAV shape for host slot `index`.
    #[inline]
    pub(crate) fn slot_shape(&self, index: u32) -> u8 {
        self.shifts
            .as_ref()
            .and_then(|s| s.1.shape.get(index as usize))
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        if index >= self.count {
            return false;
        }
        let mut made = self.made.lock(index);
        let shows = self.kept.get(index as usize).is_some_and(|k| {
            k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|kept| kept.as_raw() == texture.as_raw())
        });
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            #[cfg(feature = "diagnostics")]
            super::RECORDS[super::LINGER_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let [tag, i, generation] = super::read_record::<3>(handle);
            crate::texevents::nulled_naming((tag == VIEW_TAG).then(|| view_at(i, generation)).flatten().as_ref());
        }
        self.unmake(&mut made, index);
        true
    }

    /// Only a published title slot made from an expired object view can
    /// qualify. Dynamic slots, address-only records and registry holds have
    /// independent lifetimes. The caller has drained the host queues.
    pub(super) fn unmake_reset_views(&self, start: u64, step: u64, keys: &std::collections::HashSet<u64>) -> u32 {
        let mut cleared = 0;
        for (i, ready) in self.made_ready.iter().enumerate() {
            let key = ready.load(std::sync::atomic::Ordering::Acquire);
            if key == 0 || !keys.contains(&key) {
                continue;
            }
            // A recording thread could have remade this slot after the
            // fast check. The title handle here is only a registry key.
            let index = i as u32;
            let mut made = self.made.lock(index);
            if made.get() == key
                && view_at(key as u32, (key >> 32) as u32).is_none()
                && crate::texevents::linger_over(start + step * u64::from(index))
                && self.keeps(index)
            {
                self.clear_stale(&mut made, index);
                cleared += 1;
            }
        }
        cleared
    }

    /// Invalidate the draw fast path before replacing the descriptor.
    /// make_null clears the shift and retires the old resource via keep.
    /// note_buffer also invalidates the stride and the cached buffer picks.
    fn clear_stale(&self, made: &mut crate::renderopt::MadeSlot<'_>, index: u32) {
        let old_key = made.get();
        made.set(0);
        self.made_ready[index as usize].store(0, std::sync::atomic::Ordering::Release);
        if self.amd {
            let was_buffer = !self.sampler && self.mirrored_buffer(index);
            let old = (old_key != 0 && old_key != REMADE_AWAY)
                .then(|| view_at(old_key as u32, (old_key >> 32) as u32))
                .flatten();
            self.note_buffer(index, None);
            self.make_null(index, old.as_ref(), was_buffer);
        } else {
            self.make_null(index, None, false);
            self.note_buffer(index, None);
        }
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, index: u32, f: impl FnOnce() -> R) -> R {
        if index >= self.count {
            return f();
        }
        let _made = match self.made.try_lock(index) {
            Some(made) => made,
            None => {
                #[cfg(feature = "diagnostics")]
                super::RECORDS[super::EVENT_WRITES_WAITED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.made.lock(index)
            }
        };
        f()
    }

    /// Resets host slot `index` to a neutral 2D texture or a matching null view.
    fn unmake(&self, made: &mut crate::renderopt::MadeSlot<'_>, index: u32) {
        let key = made.get();
        if key == 0 {
            return;
        }
        made.set(0);
        if let Some(slot) = self.made_ready.get(index as usize) {
            slot.store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(slot) = self.sampler_made.get(index as usize) {
            slot.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let at = self.write_cpu(index);
        let (stand_in, shape) = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => neutral_for(&view, at),
            None => {
                null_view(at);
                (None, 2)
            }
        };
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
        self.keep(index, stand_in);
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.collect_all()
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        self.buffers.collect_from(from, most)
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffers.count()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        drain_buffer_changes(&self.changed)
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.changed.contains(index)
    }

    fn mirrored_buffer(&self, index: u32) -> bool {
        if index >= self.count {
            return false;
        }
        match &self.mirror {
            Some(mirror) => mirror.is_buffer(index),
            None => self.buffers.contains(index),
        }
    }

    /// Count frees immediately. A held slot stays in the buffer pass until
    /// the return to the title pool invalidates the slot and its metadata.
    pub(crate) fn buffer_slot_freed(&self, index: u32, held: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        if held {
            if self.mirrored_buffer(index) {
                FREED_SLOTS[1].fetch_add(1, Relaxed);
            }
            return;
        }
        if index >= self.count || self.mirror.as_ref().is_some_and(|m| !m.is_buffer(index)) {
            return;
        }
        if self.buffers.contains(index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
            self.changed.insert(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    fn note_buffer(&self, index: u32, publication: Option<(&View, By)>) {
        if self.sampler {
            return;
        }
        let view = publication.map(|(view, _)| view);
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {}
        }
        let stride = view.and_then(view_stride);
        let kind = view.map_or(0, view_kind);
        let stride_val = stride_word(stride, kind, matches!(view, Some(View::Constant(..))), self.amd);
        if let Some((_, _, data)) = &self.strides
            && index < larp_shader::emit::SLOT_STRIDES_COUNT
        {
            if self.mirror.as_ref().is_none_or(|m| m.stride_changes(index, stride_val)) {
                // SAFETY: inside the mapping; shaders read it while we write (a
                // dword, either value is one the slot had).
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride_val) };
            }
        }
        update_buffer_membership(
            &self.buffers,
            &self.changed,
            self.mirror.as_deref(),
            index,
            stride.is_some(),
            publication.map(|(_, by)| by),
        );
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let start = at as usize;
        let end = at.saturating_add(n).min(self.dynamic) as usize;
        if start >= end {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        // Keep extraction and recycling under the same allocator lock so
        // the next owner can install its resource as soon as it takes the slot.
        let old = guard.take_kept(start, end, self.dynamic_base as usize, &self.kept_dynamic, &self.kept);
        guard.clear_range_count(start, end);
        drop(guard);
        for resource in old {
            resource.retire();
        }
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why.get(index as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize) {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    fn make_null(&self, index: u32, old: Option<&View>, was_buffer: bool) {
        if self.sampler {
            if let Some(slot) = self.sampler_made.get(index as usize) {
                slot.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            self.null_sampler(index);
            self.set_slot_shape(index, 0);
        } else if let Some(old) = old {
            // The title object can already be gone. Use the recorded slot
            // class, never its former resource pointer, to choose the null.
            let shape = write_null(old, self.write_cpu(index), |_| was_buffer);
            self.publish_slot(index);
            self.set_slot_shape(index, shape);
        } else if was_buffer {
            null_buffer_view(self.write_cpu(index));
            self.publish_slot(index);
            self.set_slot_shape(index, 11);
        } else {
            null_view(self.write_cpu(index));
            self.publish_slot(index);
            self.set_slot_shape(index, 2);
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Makes slot `index` (a single slot of a list) from `view`, falling back
    /// to a neutral texture or a matching null view. Returns the resource for
    /// the list to hold and what was published. An upload error publishes nothing.
    pub(crate) fn make_held(&self, list: &crate::host::HostList, index: u32, view: &View) -> Result<HeldView, UploadUnavailable> {
        self.make_held_with(list, index, view, |view, at| make_for_list(view, at, Scope::List(list)))
    }

    /// Makes slot `index` (a single slot of a list) from `view`, forcing a
    /// typed buffer UAV to be created as a raw (`DXGI_FORMAT_R32_TYPELESS |
    /// D3D12_BUFFER_UAV_FLAG_RAW`, `UAV_SHAPE | 11`) view so promoted
    /// `RWByteAddressBuffer` bindings never fall back to null.
    pub(crate) fn make_held_raw_uav(&self, list: &crate::host::HostList, index: u32, view: &View) -> Result<HeldView, UploadUnavailable> {
        self.make_held_with(list, index, view, |v, at| make_raw_uav(v, at, Scope::List(list)))
    }

    fn make_held_with(
        &self,
        list: &crate::host::HostList,
        index: u32,
        view: &View,
        make: impl FnOnce(&View, D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<MadeView>,
    ) -> Result<HeldView, UploadUnavailable> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let at = self.write_cpu(index);
        let made = make(view, at)?;
        if let Some((_, _, _, Some((shadow, _, _)))) = &made
            && crate::shadow::uploaded_reuse::enabled() && shadow.has_uploaded()
        {
            list.hold_copy(shadow);
        }
        let shaped = made.map(|(kept, shift, shape, _)| (kept, shift, shape));
        let (kind, (kept, shift, shape)) = HeldViewKind::resolve(view, shaped, || {
            let (resource, shape) = neutral_for(view, at);
            (resource, 0, shape)
        });
        self.publish_slot(index);
        self.set_shift(index, shift);
        self.set_slot_shape(index, shape);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if kind == HeldViewKind::Made && let Some(resource) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        Ok((kept, kind))
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        let shape = null_for_shaped(view, self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
    }

    /// Notes whether dynamic slot `index` currently holds a resource in `kept`.
    #[inline]
    fn mark_kept_dynamic(&self, index: u32, kept: bool) {
        let Some(rel) = index.checked_sub(self.dynamic_base) else { return };
        if rel < self.dynamic {
            let w = (rel as usize) / 64;
            let bit = 1u64 << ((rel as usize) % 64);
            if kept {
                self.kept_dynamic[w].fetch_or(bit, std::sync::atomic::Ordering::Release);
            } else {
                self.kept_dynamic[w].fetch_and(!bit, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if let Some(old) = self.replace_kept(index, resource, DescriptorOwner::default()) {
            old.retire();
        }
    }

    /// Install the new hold before publishing the slot. A running submission
    /// may still read the displaced resource, so the caller must retire it.
    fn replace_kept(&self, index: u32, resource: Option<ID3D12Resource>, owner: DescriptorOwner) -> Option<SlotHold> {
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        if let Some(slot) = self.kept.get(index as usize) {
            let has = resource.is_some();
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            // A mip range can change without replacing the resource. The
            // existing reference already protects every reader of this slot.
            if let (Some(old), Some(new)) = (&*kept, &resource)
                && old.resource == *new
                && (owner.0.is_none() || old._owner.0.is_some())
            {
                drop(kept);
                let mut duplicate = owner;
                drop(duplicate.0.take());
                self.mark_kept_dynamic(index, true);
                return None;
            }
            let old = std::mem::replace(&mut *kept, resource.map(|resource| SlotHold { resource, _owner: owner }));
            drop(kept);
            self.mark_kept_dynamic(index, has);
            return old;
        }
        None
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        use windows::core::Interface;
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            if kept.as_ref().is_some_and(|k| k.as_raw() == resource.as_raw()) {
                self.mark_kept_dynamic(index, true);
                return;
            }
            let old = kept.replace(SlotHold { resource: resource.clone(), _owner: DescriptorOwner::default() });
            drop(kept);
            self.mark_kept_dynamic(index, true);
            // As in `keep`.
            if let Some(old) = old {
                old.retire();
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        crate::byteviews::srv(&host.device, buffer, &desc, 4, self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 11);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 11);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null SRV matching `encoded_shape`
    /// (`1,2,4,5,6,7,10,11`, bit `0x80` = uint component type), reading zeros.
    pub(crate) fn null_srv_of_shape(&self, index: u32, encoded_shape: u8) {
        let shape = encoded_shape & 0x7F;
        if shape == 11 {
            self.null_raw_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let is_uint = encoded_shape & 0x80 != 0;
        let fmt = if shape == 10 {
            if is_uint {
                DXGI_FORMAT_R32G32B32A32_UINT
            } else {
                DXGI_FORMAT_R32G32B32A32_FLOAT
            }
        } else if is_uint {
            DXGI_FORMAT_R8G8B8A8_UINT
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        };
        let (dim, anon) = match shape {
            1 => (
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            4 => (
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            5 => (
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            6 => (
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            ),
            7 => (
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            ),
            10 => (
                D3D12_SRV_DIMENSION_BUFFER,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { NumElements: 1, ..Default::default() },
                },
            ),
            _ => (
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: dim,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: anon,
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device
                .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), self.write_cpu(index))
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null UAV of DXIL shape
    /// `encoded_shape` (`1,2,4,6,7,10,11`, bit `0x80` = uint component type):
    /// stores through it are dropped, loads read zeros.
    pub(crate) fn null_uav_of_shape(&self, index: u32, encoded_shape: u8) {
        let Some(host) = host() else { return };
        let base = encoded_shape & 0x3F;
        let (desc, recorded_shape) = if base == 11 {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            (desc, UAV_SHAPE | 11)
        } else if base == 10 {
            let is_uint = encoded_shape & 0x80 != 0;
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: if is_uint {
                    DXGI_FORMAT_R32G32B32A32_UINT
                } else {
                    DXGI_FORMAT_R32G32B32A32_FLOAT
                },
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        ..Default::default()
                    },
                },
            };
            (desc, UAV_SHAPE | 10)
        } else {
            let dim = shape_uav_dimension(base);
            (null_uav_desc(Some(dim.0 as u32)), uav_dimension_shape(dim))
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            )
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
        self.set_shift(index, 0);
        self.set_slot_shape(index, recorded_shape);
        self.keep(index, None);
    }

    /// Copies the view of slot `from` to slot `to` (a dynamic one a list
    /// holds), with what the heap's tables say of it.
    pub(crate) fn copy_slot(&self, to: u32, from: u32) {
        let Some(host) = host() else { return };
        let Some(shadow) = &self.shadow else { return };
        // SAFETY: the dynamic destination is distinct from the source. Publish
        // from the copied CPU slot so it can itself be a later source.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1, shadow.at(to), shadow.at(from), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        self.publish_slot(to);
        self.set_shift(to, u32::from(self.slot_shift(from)));
        self.set_slot_shape(to, self.slot_shape(from));
    }

    /// Copies `from_slots` into consecutive dynamic slots starting at `first`
    /// in the CPU shadow, publishing each completed batch to the visible heap.
    pub(crate) fn copy_bundle(&self, first: u32, from_slots: &[u32]) {
        match from_slots {
            [] => return,
            &[from] => return self.copy_slot(first, from),
            _ => {}
        }
        let Some(shadow) = &self.shadow else { return };
        let Some(host) = host() else { return };
        let mut src_handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 64];
        let mut src_sizes = [1u32; 64];
        for (chunk_idx, chunk) in from_slots.chunks(64).enumerate() {
            let dst_base = first + (chunk_idx * 64) as u32;
            let n = chunk.len();
            let mut ranges = 0usize;
            for (k, &from) in chunk.iter().enumerate() {
                if k > 0 && chunk[k - 1].checked_add(1) == Some(from) {
                    src_sizes[ranges - 1] += 1;
                } else {
                    src_handles[ranges] = shadow.at(from);
                    src_sizes[ranges] = 1;
                    ranges += 1;
                }
                let to = dst_base + k as u32;
                self.set_shift(to, u32::from(self.slot_shift(from)));
                self.set_slot_shape(to, self.slot_shape(from));
            }
            let dst_start = shadow.at(dst_base);
            let dst_count = n as u32;
            // SAFETY: the new dynamic run is disjoint from the source slots.
            // Both copies read only CPU descriptors, including chained copies.
            unsafe {
                host.device.CopyDescriptors(
                    1,
                    &dst_start,
                    Some(&dst_count),
                    ranges as u32,
                    src_handles.as_ptr(),
                    Some(src_sizes.as_ptr()),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
                host.device.CopyDescriptorsSimple(
                    dst_count, self.cpu(dst_base), dst_start, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            );
            crate::shows::wrote(self.cpu(index), Some(buffer), "as a root view's raw buffer view")
        };
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            )
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    #[inline]
    fn write_cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.shadow.as_ref().map_or_else(|| self.cpu(index), |shadow| shadow.at(index))
    }

    #[inline]
    fn publish_slot(&self, index: u32) {
        if let Some(shadow) = &self.shadow {
            publish_view_descriptor(self.cpu(index), shadow.at(index));
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        #[cfg(feature = "diagnostics")]
        super::RECORDS[super::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from(index, handle, by, true);
    }

    /// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`] and [`By::HeapPass`]),
    /// which also copy their data: a host copy is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, false).recorded_view()
    }

    /// Report the hold under the same slot lock that judged the record.
    /// A second check after unlocking could race the return to the pool.
    pub(crate) fn mirror_for_heap_pass(&self, index: u32, handle: u64) -> Mirrored {
        self.make_from(index, handle, By::HeapPass, false)
    }

    /// [`HostHeap::mirror_by`]; `again`: the record is taken for changed
    /// whether it is or not ([`HostHeap::remake`]).
    ///
    /// The record is read under the lock over `made` and judged under it
    /// to the end: a making that read it before the lock could make the
    /// slot from a record older than the one a making on another thread
    /// made it from meanwhile, and the layer's writes of a record the
    /// slot's own (`super::event_record`) are made under it.
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    fn make_from(&self, index: u32, handle: u64, by: By, again: bool) -> Mirrored {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        let for_draw = matches!(by, By::Draw | By::HeapPass);
        // Diagnostics: the title slots device calls write (they must lie
        // below the host's own regions).
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "host view heap: a title slot past its end, not made"
                );
            }
            return Mirrored::Resolved(None);
        }
        // Original VODKA lock-free fast path for already-published draw slots:
        // avoids serializing all translator threads on `self.made` mutex when
        // the slot is unchanged (`for_draw && !again`).
        #[cfg(not(feature = "diagnostics"))]
        if for_draw && !again {
            let [tag, i, generation] = super::read_record::<3>(handle);
            if tag == VIEW_TAG {
                let key = u64::from(generation) << 32 | u64::from(i);
                if key != 0
                    && self.made_ready[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
                    && let Some(view) = view_at(i, generation)
                {
                    return Mirrored::Resolved(Some(view));
                }
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let mut made = self.made.lock(index);
        // For a draw, the wait is timed only when another thread holds
        // the lock.
        #[cfg(feature = "diagnostics")]
        let mut made = {
            let free = if for_draw {
                drawstat::add(drawstat::LOOKED, 1);
                self.made.try_lock(index)
            } else {
                None
            };
            free.unwrap_or_else(|| {
                let _blocked = for_draw.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                self.made.lock(index)
            })
        };
        let [tag, i, generation] = super::read_record::<3>(handle);
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || made.get() != current) && crate::texevents::freed_held(handle, view.as_ref(), for_draw) {
            return Mirrored::Resolved(view);
        }
        if self.amd && view.is_none() && crate::slotfree::waits(handle) {
            return Mirrored::Held;
        }
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made.get() != 0 {
                #[cfg(feature = "diagnostics")]
                {
                    let buffer = self.buffers.contains(index);
                    let was = made.get();
                    let what = || match view_at(was as u32, (was >> 32) as u32) {
                        _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                        // The title makes views of no resource (null views): nothing to describe.
                        Some(View::Shader(0, _)) | Some(View::Unordered(0, _, _)) => {
                            "a view of no resource (a null view of the title's)".to_string()
                        }
                        // (A view in the table is of a resource the title has not released.)
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                            format!("a view of an object, {}", crate::resource::shape(r as crate::object::This))
                        }
                        Some(View::Placed(_, resource, _)) => format!(
                            "a placed view: resource dimension {} {}x{} format {}",
                            resource[0], resource[4], resource[6], resource[8]
                        ),
                        Some(_) => "a view of another kind".to_string(),
                        None => "a view that has ended".to_string(),
                    };
                    let showed = crate::slotfree::nulled(handle, buffer, what, || {
                        let kept =
                            self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some());
                        let from = match view_at(was as u32, (was >> 32) as u32) {
                            _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                            Some(View::Placed(buffer, resource, desc)) => {
                                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                format!(
                                    "a placed view (buffer {buffer}, resource dimension {}, view dimension {}) at {at:#x}, \
                                     a mip handle {}",
                                    resource[0],
                                    desc[1],
                                    crate::mips::is_handle(at)
                                )
                            }
                            Some(View::Shader(_, desc)) => {
                                format!("a view of an object, view dimension {:?}", desc.map(|d| d[1]))
                            }
                            Some(_) => "a view of another kind".to_string(),
                            None => "a view that has ended".to_string(),
                        };
                        format!(
                            "by {by:?}{}, made from {from}; a host resource kept {kept}; its null reason before {}",
                            if again { " (made again)" } else { "" },
                            self.null_why(index)
                        )
                    });
                    // The texture the slot lets go of with this null
                    // (`crate::host::let_go_at_null`).
                    let kept = self
                        .kept
                        .get(index as usize)
                        .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|v| v.resource.clone()));
                    if let (Some(showed), Some(texture)) = (showed, kept) {
                        crate::host::let_go_at_null(&texture, index, handle, &showed, || {
                            use windows::core::Interface;
                            let mut first = Vec::new();
                            let mut n = 0;
                            for (i, k) in self.kept.iter().enumerate() {
                                if i != index as usize
                                    && k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.as_raw() == texture.as_raw())
                                {
                                    n += 1;
                                    if first.len() < 8 {
                                        first.push(i as u32);
                                    }
                                }
                            }
                            (n, first)
                        });
                    }
                }
                self.clear_stale(&mut made, index);
                crate::texevents::not_shown(handle);
            } else {
                if for_draw || (by == By::Drain && self.amd) {
                    // A deferred view can have a stride or CBV marker even
                    // when it never got a made key or a retained resource.
                    self.note_buffer(index, None);
                }
                if !for_draw {
                    crate::texevents::not_held(handle);
                }
            }
            return Mirrored::Resolved(None);
        };
        if !again && made.get() == key {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw {
                crate::texevents::record_as_made(handle);
            }
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = crate::texevents::takes(&view);
            let mut making = None;
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            if event {
                match crate::texevents::hold(handle, key, &view, for_draw) {
                    crate::texevents::Hold::Keep => {
                        // Made again and kept: the slot shows what it was
                        // made of from this record, which names another
                        // texture now; the making that ends the hold makes
                        // it ([`REMADE_AWAY`]).
                        if again && made.get() == key {
                            made.set(REMADE_AWAY);
                            self.made_ready[index as usize].store(0, std::sync::atomic::Ordering::Release);
                            if let Some(slot) = self.sampler_made.get(index as usize) {
                                slot.store(0, std::sync::atomic::Ordering::Relaxed);
                            }
                            #[cfg(feature = "diagnostics")]
                            super::RECORDS[super::REMADE_KEPT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        return Mirrored::Resolved(Some(view));
                    }
                    crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                }
            } else {
                // A record that is not the registry's (a buffer view, a
                // structure view, another texture's): the slot shows no
                // texture of the registry from here on, and a hold of it
                // is over. (A buffer view in a slot made from nothing, as
                // buffer views written are, showed no texture: the registry
                // is not asked.)
                if view.is_buffer() && made.get() == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            // Clear an old stride before a texture replaces the buffer.
            // Publish a live stride only after installing the new view.
            let publish_late = self.amd
                && (matches!(view, View::Constant(..)) || view_stride(&view).is_some());
            if !publish_late {
                self.note_buffer(index, Some((&view, by)));
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture gets its copy (`super::make_waiting`), or
            // here when a draw reads the slot through a table. One the
            // title fills and has stated written does not wait: the copy
            // is made here, and its making queues its fill from the
            // statement ahead of the next submission's lists
            // (`crate::texevents` `object_made`); until then the copy holds
            // the zeros a null slot reads. Not inside a submission's drain,
            // whose lists that fill would be sent behind: there the slot
            // waits and the next submission makes copy and slot
            // (`super::stated_late`).
            let waiting = if for_draw { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    super::stated_late(texture);
                }
                #[cfg(feature = "diagnostics")]
                super::MAKINGS[if by == By::Drain { super::COPY_LEFT_BY_DRAIN } else { super::COPY_AT_WRITE }]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                by == By::Drain
            });
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
                // A statement recorded between the question above and the
                // slot's waiting found no slot to make the copy for
                // (`crate::texevents` `feed`): asked again now that the
                // slot waits, and the next submission makes the copy.
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    super::stated_late(texture);
                }
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            let sampler_slot = self.sampler_made.get(index as usize);
            if let Some(slot) = sampler_slot {
                slot.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let ready = &self.made_ready[index as usize];
            ready.store(0, std::sync::atomic::Ordering::Release);
            let mut publication = Ok(if later { 0 } else { key });
            #[cfg(feature = "diagnostics")]
            let _making = for_draw.then(|| {
                drawstat::add(drawstat::MADE_BUFFERS, u64::from(view.is_buffer()));
                drawstat::span(drawstat::MADE, drawstat::MADE_T)
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as n;
                n::clear();
                n::path(if for_draw { n::PATH_DRAW } else { n::PATH_WRITTEN });
            }
            let at = self.write_cpu(index);
            // With the bytes a raw buffer view begins early by.
            let pin = CopyPin::new();
            let kept = if later {
                None
            } else if let Some(title) = super::structure_address(&view) {
                // A structure view: the host top level at its address
                // (`crate::rt`, programs that pick it from the heap), its
                // shift the mark those programs trace only a slot with.
                crate::rt::show(handle, title, at)
                    .map(|k| (Some(k), larp_shader::emit::SHIFT_STRUCTURE, 0u8))
            } else if let Some(found) = judged {
                // A placed texture of the registry (every such record was
                // judged above): the texture `crate::texevents::hold` found
                // for it, under which it noted the slot in the same step,
                // so a mip handle's exchange or a release after the
                // judgement finds the slot and acts on it once this making
                // lets the lock go.
                let event = make_event_found(at, found.take());
                match (&event, making) {
                    // No entry for it yet: the slot reads null and is not
                    // counted made, so the record's event, which writes
                    // the same words, makes it. (Or the texture could not
                    // be shown.) It shows nothing of the registry.
                    (None, _) => {
                        publication = Ok(0);
                        crate::texevents::unshown(handle);
                    }
                    (Some(_), Some(m)) => crate::texevents::slot_made(m),
                    (Some(_), None) => {}
                }
                event.map(|(kept, _, shape)| (kept, 0, shape))
            } else {
                match make_shaped(&view, at, &pin) {
                    Ok(kept) => kept,
                    Err(error) => {
                        publication = Err(error);
                        None
                    }
                }
            };
            let (stand_in, fallback_shape) = if kept.is_none() && !self.sampler {
                neutral_for(&view, at)
            } else {
                (None, 0)
            };
            self.publish_slot(index);
            // A shader view the title placed at an object's memory, made
            // at its write.
            #[cfg(feature = "diagnostics")]
            if by == By::Write && !event && matches!(&view, View::Placed(false, resource, _) if resource[0] != 1) {
                use std::sync::atomic::Ordering::Relaxed;
                super::MAKINGS[super::PLACED_AT_WRITE].fetch_add(1, Relaxed);
                if kept.is_none() {
                    super::MAKINGS[super::PLACED_AT_WRITE_NULL].fetch_add(1, Relaxed);
                }
            }
            self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
            self.set_slot_shape(index, kept.as_ref().map_or(fallback_shape, |k| k.2));
            let kept = kept.map(|k| k.0);
            // A title slot keeps why it reads nothing for the draws that
            // read it later; a texture not copied yet is copied by then.
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, Some(crate::nullviews::last()).filter(|&w| w != crate::nullviews::NOT_FILLED).unwrap_or(0));
            let displaced = self.replace_kept(index, kept.flatten().or(stand_in), DescriptorOwner(pin.into_inner()));
            if publish_late {
                // CPU ordering only. The slotfree fence protects reuse by
                // the GPU, including writes to write-combined mappings.
                std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::Release);
                self.note_buffer(index, Some((&view, by)));
            }
            publish_mirror_key(&mut made, ready, &self.changed, index, publication);
            if let Some(slot) = sampler_slot
                && matches!(view, View::Sampler(_) | View::ConsoleSampler(_))
            {
                slot.store(made.get(), std::sync::atomic::Ordering::Release);
            }
            // The descriptor, its hold and both fast paths are now published.
            // Keep the old reference locally until after unlocking, so neither
            // the retirement queue nor a final COM release blocks this stripe.
            drop(made);
            if let Some(old) = displaced {
                old.retire();
            }
            if publication.is_err() && by == By::HeapPass {
                // Drop any old pick. Looking up the copy again here could
                // associate a new upload with the neutral descriptor.
                return Mirrored::Resolved(None);
            }
        }
        Mirrored::Resolved(Some(view))
    }

    /// Skips the heap's making lock when the sampler already shows this record.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn mirror_sampler_fast(&self, index: u32, handle: u64) {
        if let Some(slot) = self.sampler_made.get(index as usize) {
            let [tag, i, generation] = super::read_record::<3>(handle);
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG && key != 0 && slot.load(std::sync::atomic::Ordering::Acquire) == key {
                return;
            }
        }
        let _ = self.mirror(index, handle, false);
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.as_ref()?;
        Some(windows::core::Interface::as_raw(&shown.resource) == windows::core::Interface::as_raw(buffer))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        if index >= self.count {
            return None;
        }
        let key = self.made.lock(index).get();
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// What a shader that picks title slot `index` of this view heap reads
    /// there, in a line (diagnostics, `LARP_DUMP_DRAW_BYTES` `slot@`):
    /// whether the host slot is null (it holds no resource: a null view,
    /// which reads zeros), else the resource it views (dimension, size,
    /// levels, format); the view it was made from, and whether that is the
    /// one the title's slot (`handle`) holds now; why a placed texture view
    /// reads nothing; and for a texture of `crate::texevents` whether its
    /// first copy has drained. As now, on the
    /// thread that records the draw; slots that wait for a texture's host
    /// copy are made at submission (`crate::descriptor::make_waiting`).
    /// What [`HostHeap::describe_pick`] says of title slot `index`, as
    /// numbers to tell a change by (`crate::pickwatch`): the view the host
    /// slot was made from (0 none), the resource it holds (0 none), the
    /// view the title's slot (`handle`) holds now (0 none of ours), and its
    /// texture's state if the registry's (1 its first copy drained, 2 not,
    /// 3 no entry; 0 not the registry's). All 0 with 4 for a slot past the
    /// title's or a sampler heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pick_key(&self, index: u32, handle: Option<u64>) -> (u64, usize, u64, u8) {
        let end = larp_shader::emit::view_title_limit();
        if self.sampler || index >= self.count || (end != 0 && index >= end) {
            return (0, 0, 0, 4);
        }
        let made = if index < self.count { self.made.lock(index).get() } else { 0 };
        let kept = self
            .kept
            .get(index as usize)
            .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| windows::core::Interface::as_raw(&r.resource) as usize))
            .unwrap_or(0);
        let title = handle.filter(|&h| h != 0).map_or(0, |h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
        });
        let ready = match view_at(title as u32, (title >> 32) as u32).filter(crate::texevents::takes) {
            Some(view) => match crate::texevents::peek_ready(&view) {
                Some(true) => 1,
                Some(false) => 2,
                None => 3,
            },
            None => 0,
        };
        (made, kept, title, ready)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_pick(&self, index: u32, handle: Option<u64>) -> String {
        use std::fmt::Write as _;
        if self.sampler {
            return "a sampler heap".to_owned();
        }
        // A computed index is clamped to the end of the host's title slots
        // (`larp_shader::emit::view_title_limit`), a null slot.
        let end = larp_shader::emit::view_title_limit();
        if end != 0 && index >= end {
            return format!(
                "CLAMPED: past the host's title slots (they end at {end}; the title's heap has {}): the program reads \
                 the null slot, zeros",
                self.count
            );
        }
        if index >= self.count {
            return format!(
                "past the title's {} slots: one of the host's own (the null slot ends the title's)",
                self.count
            );
        }
        let made = if index < self.count { self.made.lock(index).get() } else { 0 };
        let kept = self.kept.get(index as usize).and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|v| v.resource.clone()));
        let mut text = String::new();
        match &kept {
            None => text.push_str("NULL (holds no resource: reads zeros)"),
            Some(resource) => {
                // SAFETY: a live resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let _ = write!(
                    text,
                    "holds {:?} {}x{}x{} levels {} format {}",
                    d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                );
            }
        }
        // The view in the title's slot now, and the one the host slot was
        // made from.
        let title = handle.filter(|&h| h != 0).map(|h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
        });
        match made {
            0 => text.push_str("; made from nothing (never made, left null, or waiting)"),
            key => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; made from {words}");
            }
        }
        match title {
            None => text.push_str("; no title slot"),
            Some(None) => text.push_str("; the title's slot holds no view of ours"),
            Some(Some(key)) if key == made => text.push_str("; the title's slot holds that view"),
            Some(Some(key)) => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; the title's slot holds ANOTHER view: {words}");
            }
        }
        let why = self.null_why(index);
        if why == crate::nullviews::MISMATCH {
            let _ = write!(text, "; {}", crate::nullviews::name(why));
        } else if why != 0 {
            let _ = write!(text, "; reads nothing: {}", crate::nullviews::name(why));
        }
        // How far its texture is filled.
        let current = title.flatten().and_then(|key| view_at(key as u32, (key >> 32) as u32));
        if let Some(view) = current.as_ref().filter(|v| crate::texevents::takes(v)) {
            let _ = write!(
                text,
                "; registry texture: {}",
                match crate::texevents::peek_ready(view) {
                    Some(true) => "first copy drained",
                    Some(false) => "first copy NOT drained",
                    None => "NO entry of that description at its address",
                }
            );
        }
        text
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    buffer_extent_with_read_end(view, None)
}

fn buffer_extent_with_read_end(view: &View, read_end: Option<u64>) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = read_end.unwrap_or_else(|| {
                buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len))
            });
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

type BufferCopy = (crate::shadow::Found, u64, u64);

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn try_buffer_copy(view: &View) -> MakeResult<BufferCopy> {
    Ok(buffer_copy_watched(view)?.and_then(|(copy, _)| copy))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn buffer_copy(view: &View) -> Option<BufferCopy> {
    try_buffer_copy(view).ok().flatten()
}

/// The host copy as [`try_buffer_copy`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> MakeResult<(Option<BufferCopy>, (u64, u64))> {
    let Some((address, len)) = buffer_range(view).filter(|&(_, len)| len != 0) else {
        return Ok(None);
    };
    let end = address.saturating_add(len);
    let extent = buffer_extent_with_read_end(view, Some(end));
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::try_found(base, width)?
    {
        return Ok(Some((Some((shadow, address, len)), watch)));
    }
    let found = crate::shadow::try_found(address, len)?.map(|shadow| (shadow, address, len));
    Ok(Some((found, watch)))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

pub(crate) type HeldView = (Kept, HeldViewKind);

/// Classify before substituting the fallback. A neutral texture can have
/// both a live resource and exactly the shape requested by the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldViewKind {
    Made,
    DescribedNull,
    Placeholder,
}

impl HeldViewKind {
    pub(crate) fn resolve<T>(view: &View, made: Option<T>, fallback: impl FnOnce() -> T) -> (Self, T) {
        match made {
            Some(descriptor) => (Self::Made, descriptor),
            None if super::stage::of_nothing(view) || matches!(view, View::Constant(0, _) | View::Constant(_, 0)) => {
                (Self::DescribedNull, fallback())
            }
            None => (Self::Placeholder, fallback()),
        }
    }
}

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts<B = ID3D12Resource> {
    /// Backing resource owning the mapped memory at `card`, kept alive for as
    /// long as any `Arc<Shifts>` (including `stage::REGION`) exists (larp #5488).
    buffer: B,
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    held: Box<[std::sync::atomic::AtomicU8]>,
    /// Encoded DXIL SRV/UAV shape currently stored in each slot, for O(1)
    /// Tier-3 descriptor-table verification.
    shape: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: `buffer` owns the mapping for as long as `Shifts` lives; a slot's
// dword has one writer at a time ([`write_shift`]).
unsafe impl Send for Shifts<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Shifts<ID3D12Resource> {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl<B> Shifts<B> {
    #[cfg(test)]
    pub(super) fn held_for_test(&self, index: u32) -> u8 {
        self.held[index as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Over the table mapped at `card`, kept alive by `buffer`:
    /// `SLOT_STRIDES_COUNT` dwords of zero.
    fn new(buffer: B, card: *mut u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        let shape = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self { buffer, card, held, shape }
    }
}

/// CPU handles are valid for the lifetime of the owning heap. Staging keeps
/// its own COM reference alongside the visible heap and the shift table.
#[derive(Clone)]
pub(super) struct ViewShadow {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: usize,
}

impl ViewShadow {
    fn for_heap(
        sampler: bool,
        step: u32,
        create: impl FnOnce() -> windows::core::Result<ID3D12DescriptorHeap>,
    ) -> windows::core::Result<Option<Self>> {
        if sampler {
            return Ok(None);
        }
        let heap = create()?;
        // SAFETY: the returned shadow owns this CPU-only heap.
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        Ok(Some(Self { _heap: heap, cpu, step: step as usize }))
    }

    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + index as usize * self.step }
    }
}

#[derive(Clone, Copy)]
pub(super) struct StagedTarget<'a> {
    pub visible: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub shadow: &'a ViewShadow,
    pub index: u32,
    pub shifts: Option<&'a Shifts>,
}

impl StagedTarget<'_> {
    fn publish(self, shape: u8) {
        publish_view_descriptor(self.visible, self.shadow.at(self.index));
        write_slot_shape(self.shifts, self.index, shape);
    }
}

/// Copies one CBV/SRV/UAV descriptor from a CPU-only shadow heap to a
/// shader-visible heap slot (spec-legal CPU->GPU copy).
#[inline]
pub(super) fn publish_view_descriptor(
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(host) = host() else { return };
    // SAFETY: `src` is a live non-shader-visible view slot and `dst` is a live view slot.
    unsafe {
        host.device
            .CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
}

/// Records the encoded DXIL SRV/UAV shape currently held at host slot `index`.
#[inline]
pub(super) fn write_slot_shape<B>(shifts: Option<&Shifts<B>>, index: u32, shape: u8) {
    if let Some(cell) = shifts.and_then(|s| s.shape.get(index as usize)) {
        cell.store(shape, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Encodes a D3D12 SRV's `(ViewDimension, Format)` into the DXIL shape byte
/// (`1,2,4,5,6,7,10,11`; `0` if unsupported).
fn srv_desc_shape(desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>, texture: Option<&ID3D12Resource>) -> u8 {
    let (dim, _fmt, raw_buf) = if let Some(d) = desc {
        let raw_buf = d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && {
            // SAFETY: ViewDimension == BUFFER.
            let b = unsafe { d.Anonymous.Buffer };
            d.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
        };
        let typed_buf = d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && !raw_buf && {
            // SAFETY: ViewDimension == BUFFER.
            let b = unsafe { d.Anonymous.Buffer };
            b.StructureByteStride == 0
        };
        if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && !raw_buf && !typed_buf {
            return 0;
        }
        let fmt = if d.Format == DXGI_FORMAT_UNKNOWN {
            // SAFETY: live texture when Some.
            texture.map_or(d.Format, |t| unsafe { t.GetDesc() }.Format)
        } else {
            d.Format
        };
        (d.ViewDimension, fmt, raw_buf)
    } else if let Some(t) = texture {
        // SAFETY: live texture.
        let rd = unsafe { t.GetDesc() };
        let dim = match rd.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                if rd.DepthOrArraySize > 1 {
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY
                } else {
                    D3D12_SRV_DIMENSION_TEXTURE1D
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                if rd.SampleDesc.Count > 1 {
                    return 0;
                }
                if rd.DepthOrArraySize > 1 {
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                } else {
                    D3D12_SRV_DIMENSION_TEXTURE2D
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_SRV_DIMENSION_TEXTURE3D,
            _ => return 0,
        };
        (dim, rd.Format, false)
    } else {
        return 0;
    };
    if raw_buf {
        return 11;
    }
    match dim {
        D3D12_SRV_DIMENSION_TEXTURE1D => 1,
        D3D12_SRV_DIMENSION_TEXTURE2D => 2,
        D3D12_SRV_DIMENSION_TEXTURE3D => 4,
        D3D12_SRV_DIMENSION_TEXTURECUBE => 5,
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => 6,
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => 7,
        D3D12_SRV_DIMENSION_BUFFER => 10,
        _ => 0,
    }
}

/// What marks a slot's recorded shape ([`HostHeap::slot_shape`]) as an
/// unordered access view: the bit, with the DXIL shape (`1,2,4,6,7,10,11`)
/// below it.
pub(crate) const UAV_SHAPE: u8 = 0x40;

fn uav_desc_shape(desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, texture: &ID3D12Resource) -> u8 {
    let dim = match desc {
        Some(d) => d.ViewDimension,
        None => {
            // SAFETY: a live texture.
            let rd = unsafe { texture.GetDesc() };
            let array = rd.DepthOrArraySize > 1;
            match rd.Dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D if array => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => D3D12_UAV_DIMENSION_TEXTURE1D,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D if rd.SampleDesc.Count > 1 => return 0,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D if array => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D => D3D12_UAV_DIMENSION_TEXTURE2D,
                D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_UAV_DIMENSION_TEXTURE3D,
                _ => return 0,
            }
        }
    };
    uav_dimension_shape(dim)
}

pub(crate) fn uav_dimension_shape(dim: D3D12_UAV_DIMENSION) -> u8 {
    UAV_SHAPE
        | match dim {
            D3D12_UAV_DIMENSION_TEXTURE1D => 1,
            D3D12_UAV_DIMENSION_TEXTURE2D => 2,
            D3D12_UAV_DIMENSION_TEXTURE3D => 4,
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => 6,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => 7,
            _ => return 0,
        }
}

pub(crate) fn shape_uav_dimension(shape: u8) -> D3D12_UAV_DIMENSION {
    match shape & 0x3F {
        1 => D3D12_UAV_DIMENSION_TEXTURE1D,
        4 => D3D12_UAV_DIMENSION_TEXTURE3D,
        6 => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
        7 => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        _ => D3D12_UAV_DIMENSION_TEXTURE2D,
    }
}

// Shrink reservations before single-slot requests can fragment the last
// available bundle runs. Never move the boundary of the guest view heap.
fn batch_size(min: u32, preferred: u32, free: u32, capacity: u32) -> u32 {
    // A 48-slot promoted bundle cannot share a 64-slot batch with its
    // successor. Avoid stranding the tail until that list retires.
    if min > preferred / 2 || free <= capacity / 4 {
        min
    } else if free <= capacity / 2 {
        min.max(preferred / 2)
    } else {
        min.max(preferred)
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(super) fn write_shift<B>(shifts: Option<&Shifts<B>>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return;
    }
    held.store(shift as u8, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    uav: bool,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
        && (raw || stride > 0 || {
            let required = if uav {
                D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
            } else {
                D3D12_FORMAT_SUPPORT1_BUFFER
            };
            format_support(format).contains(required)
        })
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
/// Bytes a typed buffer view reaches past the last element the title gave
/// it, within its host copy ([`elements_inside`] still bounds it there; owned
/// copies are whole 64 KiB; larp #5522 вЂ” fixes stale fog/cloud tiles in open sky).
const VIEW_SLACK: u64 = 4096;

/// `count` elements of `element` bytes, and [`VIEW_SLACK`] bytes more.
fn with_slack(count: u32, element: u64) -> u32 {
    if element == 0 || count == 0 {
        return count;
    }
    count.saturating_add(u32::try_from(VIEW_SLACK / element).unwrap_or(0))
}

fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
fn left_null(_why: u8, _unordered: bool, _address: u64, _len: u64, _element: u64, _first: u64) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen = std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// Whether a structured view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) is left structured by
/// [`raw_window`] for its start alone: whole dwords, but not starting on
/// 16 bytes.
#[cfg(feature = "diagnostics")]
fn structured_off_16(offset: u64, first: u64, count: u32, stride: u32) -> bool {
    let bytes = u64::from(count) * u64::from(stride);
    stride != 0
        && bytes.is_multiple_of(4)
        && u32::try_from(bytes / 4).is_ok()
        && first
            .checked_mul(u64::from(stride))
            .and_then(|b| b.checked_add(offset))
            .is_some_and(|start| !start.is_multiple_of(16))
}

/// Diagnostics: a buffer view made (`crate::nullviews::BUFFER_HOW`), from
/// the title's description `title` with `format`: as a raw view from the
/// 16 bytes at or below an untyped view's bytes, by the bytes it begins
/// early (`shift`, see `raw_window`), a structured view's and the title's
/// raw view's apart; else by the description. A structured view left
/// structured for its start alone (none is: `raw_window` takes any start on
/// 4) is noted as read through raw handles (`crate::nullviews::MISMATCH`)
/// for the stage that reads it.
#[cfg(feature = "diagnostics")]
fn made_how(unordered: bool, format: DXGI_FORMAT, title: (u64, u32, u32, bool), shift: Option<u32>, offset: u64) {
    use crate::nullviews as n;
    let (first, count, stride, title_raw) = title;
    let how = if let Some(shift) = shift {
        let by = (shift / 4) as usize;
        if title_raw { n::HOW_RAW + by } else { n::HOW_STRUCTURED_RAW + by }
    } else if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        if structured_off_16(offset, first, count, stride) {
            n::made(n::MISMATCH);
            n::HOW_STRUCTURED_OFF_16
        } else {
            n::HOW_STRUCTURED_OTHER
        }
    } else {
        n::HOW_TYPED
    };
    n::BUFFER_HOW[usize::from(unordered)][how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostics: which refusal of [`buffer_view_ok`] a view met.
fn refusal(format: DXGI_FORMAT, first: u64, count: u32, raw: bool, unit: u64, width: u64) -> u8 {
    use buffer_null as w;
    let f = format.0 as u32;
    if count == 0 {
        w::NO_ELEMENTS
    } else if first.saturating_mul(unit.max(1)) >= width {
        w::PAST_END
    } else if raw {
        w::RAW_REFUSED
    } else if f != 0 && crate::resource::family(f) == f && crate::resource::family(f + 1) == f {
        w::TYPELESS
    } else {
        w::REFUSED
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`larp-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

/// Ok(None) allows a fallback for this bind. An upload failure aborts it.
type MakeResult<T> = Result<Option<T>, UploadUnavailable>;
type MadeView = (Kept, u32, u8, Option<BufferCopy>);

fn buffer_srv(
    list: Scope<'_>,
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> MakeResult<MadeView> {
    let Some(shadow) = crate::shadow::try_found(address, len)? else {
        null_buffer(buffer_null::NO_COPY);
        return Ok(None);
    };
    let buffer = list.buffer(&shadow);
    let Some((on_grid, shift, shape)) = buffer_srv_on(&shadow, buffer, address, len, desc, at) else {
        return Ok(None);
    };
    let kept = on_grid.unwrap_or_else(|| buffer.clone());
    Ok(Some((Some(kept), shift, shape, Some((shadow, address, len)))))
}

/// Why a placed shader view of a buffer has no [`fed_bytes`].
pub(super) enum NotFed {
    /// Typed: the title gave it a format.
    Typed,
    /// The buffer it is of, or the bytes it reads, not wholly in the fed
    /// heap (or no heap fed, or before its card buffer is made);
    /// or it reads no bytes.
    Outside,
}

/// The bytes the view `resource`, `desc` reads (a placed shader view of a
/// buffer), their address and length, if the title describes it as raw or
/// structured and its buffer and they lie in the graphics heap fed in the
/// card's memory (`crate::heapfeed`).
///
/// Every title buffer that lies in the fed heap answers with the fed heap's
/// one copy (`crate::shadow`'s lookup: a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run. The other
/// classes a lookup answers first lie in other reservations of the title's
/// (buffer objects and taken buffers in the write-combined and coherent
/// heaps, the alias pool, the pager's window), and the heap's own title
/// buffer, registered over all of it, holds the view's buffer. So the bytes
/// such a view reads are that copy's, at their place in it, whatever the
/// title registers or releases meanwhile: a list names them by their place
/// in the heap view (`larp_shader::emit::BYTES_IN_HEAP`, `crate::draw`)
/// with no view made and no lookup, and no change can meet them.
///
/// Typed views are left to [`make`]: a shader reads them through a typed
/// handle. The views the title makes at every draw are the raw ones of a
/// table's fill; its
/// address binders' are raw, structured or typed as their caller says.
pub(super) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32), NotFed> {
    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
    let desc_host = srv_desc(words);
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc_host.Anonymous.Buffer };
    // As `buffer_srv_on` tells the untyped views it makes raw (`raw_window`).
    let raw = desc_host.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let structured = desc_host.Format == DXGI_FORMAT_UNKNOWN && b.StructureByteStride > 0;
    if !raw && !structured {
        return Err(NotFed::Typed);
    }
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let element = element_size(&desc_host);
    let read = base.checked_add(b.FirstElement.saturating_mul(element)).unwrap_or(u64::MAX);
    let bytes = u64::from(b.NumElements) * element;
    match u32::try_from(bytes) {
        Ok(len)
            if len > 0
                && crate::heapfeed::copy_holding(base, width.max(1)).is_some()
                && crate::heapfeed::holds(read, bytes) =>
        {
            Ok((read, len))
        }
        _ => Err(NotFed::Outside),
    }
}

/// [`buffer_srv`] on `shadow`, the copy of the title buffer `[address,
/// address + len)`: the buffer of the host's on the element grid it was
/// made on instead of the copy's own (a typed view off the copy's elements,
/// `crate::shadow::Shadow::on_element`: the fed heap's heap, or a loose
/// window's heap of its own for stride-12 views вЂ” issue #266), and the
/// bytes its raw view begins early by.
fn buffer_srv_on(
    shadow: &crate::shadow::Shadow,
    native_buffer: &ID3D12Resource,
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Option<ID3D12Resource>, u32, u8)> {
    use buffer_null as w;
    let offset = shadow.offset(address);
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && structured.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let element = match () {
        () if title_raw => 4,
        () if desc.Format == DXGI_FORMAT_UNKNOWN => structured.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, structured.FirstElement, structured.NumElements, element);
    if let Some((first, count, _)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let shift = window.map_or(0, |w| w.2);
    // A typed view of a typeless format: in its float format, if it has one
    // for shaders (`typeless_as_float`).
    // SAFETY: a buffer view's union member.
    let typed = window.is_none() && {
        let b = unsafe { desc.Anonymous.Buffer };
        b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
    };
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
        #[cfg(feature = "diagnostics")]
        crate::nullviews::BUFFER_MADE[crate::nullviews::MADE_AS_FLOAT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    // The host buffer the view is made on: the copy, or for a typed view
    // not on an element of it, a buffer of the same bytes on the element's
    // grid where the copy has one (`Shadow::on_element`: the fed heap, or
    // a loose window's heap of its own), with its bytes.
    let mut on_grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            let grid = (element > 0).then(|| shadow.on_element(address, element)).flatten();
            let Some((grid, at, bytes)) = grid else {
                once!(
                    offset,
                    element,
                    "buffer view: not on an element of its host copy, left null"
                );
                let why = match () {
                    () if element == 0 => w::REFUSED,
                    () if shadow.has_grids() => w::OFF_ELEMENT_NO_ALIAS,
                    () => w::OFF_ELEMENT,
                };
                left_null(why, false, address, len, element, buffer.FirstElement);
                null_buffer(why);
                return None;
            };
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews::{BUFFER_MADE, MADE_ON_GRID, MADE_ON_GRID_12};
                BUFFER_MADE[MADE_ON_GRID].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BUFFER_MADE[MADE_ON_GRID_12].fetch_add(u64::from(element == 12), std::sync::atomic::Ordering::Relaxed);
            }
            start = at;
            on_grid = Some((grid, bytes));
        }
        buffer.FirstElement += start / element;
    }
    let width = on_grid.as_ref().map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width, false) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, false, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view: the host would refuse it, left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    let on_grid = on_grid.map(|g| g.0);
    // The bytes of an element, as `buffer_view_ok` took them.
    let bytes = match () {
        () if raw => 4,
        () if stride > 0 => u64::from(stride),
        () => crate::resource::element(desc.Format.0 as u32).map_or(0, |e| e.0),
    };
    crate::byteviews::srv(&host.device, on_grid.as_ref().unwrap_or(native_buffer), &desc, bytes, at);
    #[cfg(feature = "diagnostics")]
    made_how(
        false,
        title_format,
        (structured.FirstElement, structured.NumElements, structured.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    let shape = srv_desc_shape(Some(&desc), None);
    Some((on_grid, shift, shape))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    scope: Scope<'_>,
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> MakeResult<MadeView> {
    buffer_uav_inner(scope, address, len, desc, at, false)
}

fn buffer_uav_inner(
    scope: Scope<'_>,
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    force_raw: bool,
) -> MakeResult<MadeView> {
    use buffer_null as w;
    let Some(shadow) = crate::shadow::try_found(address, len)? else {
        null_buffer(w::NO_COPY);
        return Ok(None);
    };
    let flags = shadow.host_shape().1;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered buffer view: shaders cannot write its host copy, left null");
        null_buffer(w::NOT_WRITABLE);
        return Ok(None);
    }
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // SAFETY: a buffer view's union member.
    #[cfg(feature = "diagnostics")]
    let title = unsafe { desc.Anonymous.Buffer };
    let format = desc.Format;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let title_raw = format == DXGI_FORMAT_R32_TYPELESS && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    let untyped = match () {
        () if title_raw => 4,
        () if format == DXGI_FORMAT_UNKNOWN => buffer.StructureByteStride,
        () if force_raw && element > 0 && element <= u64::from(u32::MAX) => element as u32,
        () => 0,
    };
    let window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
    let shift = window.map_or(0, |w| w.2);
    if let Some((first, count, _)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view: not on an element of its host copy, left null");
            left_null(w::OFF_ELEMENT, true, address, len, element, buffer.FirstElement);
            null_buffer(w::OFF_ELEMENT);
            return Ok(None);
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width, true) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, true, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view: the host would refuse it, left null"
        );
        return Ok(None);
    }
    let Some(host) = host() else { return Ok(None) };
    // SAFETY: a live buffer and a slot of our heap.
    let buffer = scope.buffer(&shadow);
    unsafe {
        host.device
            .CreateUnorderedAccessView(buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, Some(buffer), "as an unordered buffer view");
    #[cfg(feature = "diagnostics")]
    made_how(
        true,
        title_format,
        (title.FirstElement, title.NumElements, title.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    let kept = buffer.clone();
    let shape = if raw {
        UAV_SHAPE | 11
    } else if stride == 0 {
        UAV_SHAPE | 10
    } else {
        0
    };
    Ok(Some((Some(kept), shift, shape, Some((shadow, address, len)))))
}

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (under vkd3d-proton an MMU fault and a submission that
/// never ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with
/// seven unordered access views of two 128x512 textures).
pub(crate) fn in_texture(texture: &ID3D12Resource, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    in_texture_desc(&d, words, at, unordered)
}

fn in_texture_desc(d: &D3D12_RESOURCE_DESC, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        match dimension {
            // Texture1D, Texture2D, Texture3D, a cube.
            2 | 4 | 8 | 9 => within(words[at], words[at + 1], mips),
            // Texture1D and Texture2D arrays.
            3 | 5 => within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth),
            _ => true,
        }
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
fn fits(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "texture view: its format is of another family than its texture's, not made");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Capabilities of one DXGI format on the host device. Standard formats
/// are queried once and shared by the buffer and texture checks.
fn format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    use std::sync::OnceLock;
    static FORMATS: [OnceLock<D3D12_FORMAT_SUPPORT1>; 256] = [const { OnceLock::new() }; 256];
    let cached = FORMATS.get(format.0 as usize);
    if let Some(&support) = cached.and_then(OnceLock::get) {
        return support;
    }
    let Some(host) = host() else { return D3D12_FORMAT_SUPPORT1_NONE };
    let query = || {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: a plain query into a struct of its size.
        let result = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if result.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    };
    match cached {
        Some(slot) => *slot.get_or_init(query),
        None => query(),
    }
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
fn stores(format: u32, unordered: bool) -> bool {
    if !unordered
        || format_support(DXGI_FORMAT(format as i32))
            .contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
    {
        return true;
    }
    once!(format, "unordered texture view: in a format the host cannot store, its writes are dropped");
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `Ok(None)` if refused. An upload failure must not cache a null.
#[allow(dead_code)]
pub(super) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32)> {
    Ok(make_inner(view, at)?.map(|(kept, shift, _, _)| (kept, shift)))
}

fn make_shaped(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, pin: &CopyPin) -> MakeResult<(Kept, u32, u8)> {
    Ok(make_for_list(view, at, Scope::Slot(pin))?.map(|(kept, shift, shape, _)| (kept, shift, shape)))
}

/// [`make_shaped`], forcing buffer UAVs (including typed ones) to be emitted as
/// raw `R32_TYPELESS | D3D12_BUFFER_UAV_FLAG_RAW` views.
fn make_raw_uav(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, scope: Scope<'_>) -> MakeResult<MadeView> {
    match view {
        View::Unordered(resource, _, Some(desc)) => {
            let resource = *resource as crate::object::This;
            if crate::resource::host_resource(resource).is_none()
                && let Some((data, len)) = crate::resource::buffer_bytes(resource)
            {
                return Ok(
                    buffer_uav_inner(scope, data as u64, len, uav_desc(desc), at, true)?,
                );
            }
        }
        View::Placed(true, resource, desc) if !crate::texevents::takes(view) && resource[0] == 1 => {
            if let Some((address, len)) = buffer_extent(view) {
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                return Ok(
                    buffer_uav_inner(scope, address, len, uav_desc(words), at, true)?,
                );
            }
        }
        _ => {}
    }
    make_for_list(view, at, scope)
}

/// [`make`], also returning the buffer view's resolved host copy within
/// `range` (matching `try_buffer_copy`, without repeating the `shadow::found`
/// table lookup when the view's read range starts inside its buffer extent).
pub(super) fn make_resolved(
    view: &View,
    at: StagedTarget<'_>,
    range: Option<(u64, u64)>,
) -> MakeResult<(Kept, u32, Option<super::stage::Resolved>, DescriptorOwner)> {
    let write_at = at.shadow.at(at.index);
    let pin = CopyPin::new();
    let Some((kept, shift, shape, found)) = make_for_list(view, write_at, Scope::Slot(&pin))? else { return Ok(None) };
    let resolved = if let (Some((start, end)), Some((shadow, base, width))) = (range, found)
        && let Some((address, len)) = buffer_range(view)
        && len != 0
    {
        if address >= base && address - base < width.max(1) {
            (base >= start && base.saturating_add(width.max(1)) <= end)
                .then(|| (shadow.shared(), address, len))
        } else if address >= start && address.saturating_add(len) <= end {
            // The descriptor is already written. Clear it before dropping
            // its resource if this second lookup aborts staging.
            crate::shadow::try_found(address, len)
                .inspect_err(|_| null_for(view, at))?
                .map(|s| (s.shared(), address, len))
        } else {
            None
        }
    } else {
        None
    };
    at.publish(shape);
    Ok(Some((kept, shift, resolved, DescriptorOwner(pin.into_inner()))))
}

fn make_inner(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<MadeView> {
    make_for_list(view, at, Scope::External)
}

fn make_for_list(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, list: Scope<'_>) -> MakeResult<MadeView> {
    let Some(host) = host() else { return Ok(None) };
    let device = &host.device;
    Ok(match view {
        &View::Constant(address, size) => {
            let Some(shadow) = crate::shadow::try_find(address, u64::from(size))? else { return Ok(None) };
            let (gpu, buffer) = match list {
                Scope::List(list) => (shadow.recorded_gpu(list, address), shadow.recorded_copy_source(list)),
                Scope::Slot(pin) => {
                    let buffer = shadow.descriptor_buffer(pin);
                    (unsafe { buffer.GetGPUVirtualAddress() } + shadow.offset(address), buffer)
                }
                Scope::External => (shadow.gpu(address), &shadow.buffer),
            };
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant view: not on 256 bytes on the host, not made"
                );
                return Ok(None);
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, Some(buffer), "as a constant view");
            Some((Some(buffer.clone()), 0, 0, Some((crate::shadow::Found::Shared(shadow), address, u64::from(size)))))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // SAFETY: a live resource. Its immutable description serves
                // both the format and the subresource checks.
                let shape = unsafe { texture.GetDesc() };
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    let own = shape.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::debug!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view: of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), false, copy.casts()) {
                    return Ok(None);
                }
                if let Some(d) = &desc
                    && !in_texture_desc(&shape, &view_words(d), 4, false)
                {
                    return Ok(None);
                }
                // A list already sent may read the slot: the texture must be
                // resident before its view is there (`crate::residency`).
                crate::residency::settle(texture);
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::shows::wrote(at, Some(texture), "as a shader view of an object");
                let shape = srv_desc_shape(desc.as_ref(), Some(texture));
                Some((Some(texture.clone()), 0, shape, None))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                return buffer_srv(list, data as u64, len, srv_desc(desc), at);
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(list, data as u64, len, uav_desc(desc), at)
                    }
                    _ => Ok(None),
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::debug!(
                        ?resource,
                        view = ?desc,
                        "unordered texture view: of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            // SAFETY: the selected texture or its twin is live.
            let shape = unsafe { texture.GetDesc() };
            if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
                return Ok(None);
            }
            if let Some(d) = &desc
                && !in_texture_desc(&shape, &view_words(d), 2, true)
            {
                return Ok(None);
            }
            crate::residency::settle(texture);
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::shows::wrote(at, Some(texture), "as an unordered view of an object");
            let shape = uav_desc_shape(desc.as_ref(), texture);
            Some((Some(texture.clone()), 0, shape, None))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = crate::mip_bias::adjust(unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            });
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0, 0, None))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::mip_bias::adjust_console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0, 0, None))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return Ok(make_event(view, at).map(|(kept, _, shape)| (kept, 0, shape, None)));
            }
            if let Some(view) = placed_texture_with(view, true) {
                let made = make_for_list(&view, at, list);
                #[cfg(feature = "diagnostics")]
                if matches!(made, Ok(None))
                    && let View::Shader(r, _) = view
                {
                    crate::nullviews::made(if crate::resource::host_resource(r as crate::object::This).is_none() {
                        crate::nullviews::OLD_NO_HOST
                    } else {
                        crate::nullviews::OLD_REFUSED
                    });
                }
                return made;
            }
            const BUFFER: u32 = 1;
            #[cfg(feature = "diagnostics")]
            if !*unordered && resource[0] != BUFFER {
                crate::nullviews::made(crate::nullviews::OLD_NO_RESOURCE);
            }
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "unordered texture view: of a texture the title placed, not mirrored, not made");
                return Ok(None);
            }
            // The resource description's width, after the alignment, cut
            // to the buffer it pads ([`buffer_extent`]).
            let Some((address, len)) = buffer_extent(view) else { return Ok(None) };
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            return if *unordered {
                buffer_uav(list, address, len, uav_desc(words), at)
            } else {
                buffer_srv(list, address, len, srv_desc(words), at)
            };
        }
    })
}

/// The host view of a placed texture of `crate::texevents`: of its entry's
/// texture, with the view's levels moved to those it holds; with the entry's
/// texture. `None` (a null view): no entry of the view's description at its
/// address, or a view the host refuses.
fn make_event(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>, u8)> {
    make_event_found(at, crate::texevents::lookup(view))
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making: what
/// `crate::texevents::hold` judged).
fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>, u8)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok(found) => found,
        Err(_miss) => {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(match _miss {
                crate::texevents::Miss::NoEntry => crate::nullviews::NO_ENTRY,
                crate::texevents::Miss::Other => crate::nullviews::OTHER_DESC,
                crate::texevents::Miss::NoMemory => crate::nullviews::NO_MEMORY,
                crate::texevents::Miss::Creation => crate::nullviews::CREATION,
            });
            return None;
        }
    };
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture(crate::texevents::Maker::Slot) else {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    };
    let mut desc = srv_desc(&words);
    // SAFETY: the hosted texture stays live through descriptor construction.
    let shape = unsafe { texture.GetDesc() };
    if !fits(&shape, Some(&mut desc.Format), false, &[]) || !in_texture_desc(&shape, &view_words(&desc), 4, false) {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made(if hosted.ready() { 0 } else { crate::nullviews::NOT_FILLED });
    crate::residency::settle(texture);
    // SAFETY: a live texture and a slot of our heap.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    crate::shows::wrote(at, Some(texture), "as a view of a placed texture");
    let shape = srv_desc_shape(Some(&desc), Some(texture));
    Some((Some(texture.clone()), hosted, shape))
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use); one in another
/// format, of the memory of a texture the host writes, that the pair table
/// casts (`crate::formatviews`), as a view of that texture.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::Shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views are kept for the run).
pub(crate) struct TextureUse {
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<View>,
    /// The host side of the view (as placed).
    pub(crate) side: TextureSide,
}

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[derive(Default)]
pub(crate) struct TextureSide {
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// Of a shader view of a texture made for a placed view: the texture the
    /// host writes in the same memory, whose texels it shows
    /// (`crate::resource::alias_of`).
    pub(crate) alias: Option<usize>,
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::host_side(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSide { copy: Some(copy), twin, ..TextureSide::default() },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }

    /// Whether `other` is the same host side.
    #[cfg(feature = "diagnostics")]
    fn same(&self, other: &TextureSide) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        self.cast == other.cast
            && same(&self.copy, &other.copy)
            && same(&self.twin, &other.twin)
            && self.alias == other.alias
    }
}

/// What a use of `view` finds it to be ([`TextureUse`]), asked as a use asks,
/// if it is a view of a texture: a shader or unordered view of one, or a
/// view the title placed in a texture's memory. None for a view of a buffer
/// and of nothing.
pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let placed = placed_texture(view);
    let shown = placed.as_ref().unwrap_or(view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse { placed, side })
}

/// Diagnostics builds: at every use of a
/// staged view's kept [`TextureUse`], it is compared with the one a use
/// finds now ([`texture_use`]); differences counted (`drawstat`), the first
/// few said. What a use finds now is asked as a use asks: the host copy of
/// a texture the kept one does not name is made if it is not yet, as the
/// use would have made it without the kept one.
#[cfg(feature = "diagnostics")]
pub(crate) mod texture_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{TextureUse, View, drawstat};

    /// `kept`, a staged view's of `view`, against what a use finds now.
    pub(crate) fn compare(view: &View, kept: &TextureUse) {
        drawstat::add(drawstat::TEXTURE_CHECK_COMPARED, 1);
        let fresh = super::texture_use(view);
        if fresh.as_ref().is_some_and(|f| f.placed == kept.placed && f.side.same(&kept.side)) {
            return;
        }
        drawstat::add(drawstat::TEXTURE_CHECK_DIFFERENT, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let describe = |t: Option<&TextureUse>| match t {
                Some(t) => format!(
                    "placed {:?}, cast {}, copy {:?}, twin {}, alias {:x?}",
                    t.placed,
                    t.side.cast,
                    t.side.copy.as_ref().map(std::sync::Arc::as_ptr),
                    t.side.twin.is_some(),
                    t.side.alias,
                ),
                None => "no texture".into(),
            };
            tracing::warn!(
                ?view,
                "bind path check: a staged view kept another texture than a use finds now: kept {}, found {} \
                 (the first 16 are said)",
                describe(Some(kept)),
                describe(fresh.as_ref()),
            );
        }
    }
}

/// A shared gray texel for 2D texture views waiting for their uploads.
fn neutral_texture(host: &crate::host::Host) -> Option<&'static ID3D12Resource> {
    use std::mem::ManuallyDrop;
    use std::sync::OnceLock;
    use windows::core::Interface;

    static TEXTURE: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    TEXTURE.get_or_init(|| {
        let device = &host.device;
        let (upload, data) = host.upload_buffer(crate::hostmem::Pool::Textures, 256)?;
        // SAFETY: the upload mapping holds the texel. The copy queue and
        // both resources stay live until the fence signals.
        unsafe {
            std::ptr::write_bytes(data, 0x80, 4);
            let mut texture: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            ).ok()?;
            let texture = texture?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            }).ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
            let command: ID3D12CommandList = list.cast().ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(texture.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(upload.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
            drop(ManuallyDrop::into_inner(to.pResource));
            drop(ManuallyDrop::into_inner(source.pResource));
            list.Close().ok()?;
            queue.ExecuteCommandLists(&[Some(command)]);
            queue.Signal(&fence, 1).ok()?;
            // A null event makes the fence wait synchronously.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
            Some(texture)
        }
    }).as_ref()
}

/// Zero samples decode to green in YCoCg and two-channel normals. Give
/// waiting 2D SRVs a gray sample and use matching nulls for other views.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> (Option<ID3D12Resource>, u8) {
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let dimension = D3D12_SRV_DIMENSION(dimension as i32);
    let (fields, shape) = match dimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => (
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
            2u8,
        ),
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => (
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            },
            7u8,
        ),
        _ => {
            let sh = null_for_shaped(view, at);
            return (None, sh);
        }
    };
    let Some(host) = host() else {
        return (None, 0);
    };
    let Some(texture) = neutral_texture(host) else {
        let sh = null_for_shaped(view, at);
        return (None, sh);
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: fields,
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    crate::shows::wrote(at, Some(texture), "neutral");
    (Some(texture.clone()), shape)
}

fn null_for_shaped(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> u8 {
    write_null(view, at, |r| crate::resource::buffer_bytes(*r as crate::object::This).is_some())
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(super) fn null_for(view: &View, at: StagedTarget<'_>) {
    let write_at = at.shadow.at(at.index);
    let shape = null_for_shaped(view, write_at);
    #[cfg(test)]
    if let Some((_, dim)) = LAST_NULL_UAV.get() {
        LAST_NULL_UAV.set(Some((at.visible.ptr, dim)));
    }
    at.publish(shape);
}

/// [`null_for`] for a slot whose title object may already have been freed:
/// the host resource the slot still holds says whether its view is a buffer.
pub(super) fn null_for_retired(view: &View, at: StagedTarget<'_>, resource: &ID3D12Resource) {
    let write_at = at.shadow.at(at.index);
    let shape = write_null(view, write_at, |_| {
        // SAFETY: the staging slot retains this host reference through the descriptor write.
        unsafe { resource.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER }
    });
    #[cfg(test)]
    if let Some((_, dim)) = LAST_NULL_UAV.get() {
        LAST_NULL_UAV.set(Some((at.visible.ptr, dim)));
    }
    at.publish(shape);
}

// D3D12 descriptors are opaque. Observe the actual null UAV written by this thread.
#[cfg(test)]
thread_local! {
    pub(super) static LAST_NULL_UAV: std::cell::Cell<Option<(usize, D3D12_UAV_DIMENSION)>> =
        const { std::cell::Cell::new(None) };
}

fn write_null(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, is_buffer: impl Fn(&usize) -> bool) -> u8 {
    let Some(host) = host() else { return 0 };
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            null_buffer_view(at);
            return 11;
        }
        View::Placed(false, resource, _) if resource[0] == 1 => {
            null_buffer_view(at);
            return 11;
        }
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, None, "null");
            return 0;
        }
        _ => {
            null_view(at);
            return 2;
        }
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    #[cfg(test)]
    LAST_NULL_UAV.set(Some((at.ptr, desc.ViewDimension)));
    crate::shows::wrote(at, None, "null");
    0
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) -> u8 {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        null_view(at);
        return 2;
    }
    let Some(host) = host() else { return 0 };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
    srv_desc_shape(Some(&desc), None)
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_heap_refuses_missing_cpu_copy_sources_but_samplers_need_none() {
        let result = ViewShadow::for_heap(false, 32, || Err(windows::Win32::Foundation::E_OUTOFMEMORY.into()));
        assert!(matches!(result, Err(e) if e.code() == windows::Win32::Foundation::E_OUTOFMEMORY));
        let sampler = ViewShadow::for_heap(true, 16, || panic!("sampler requested a view shadow"));
        assert!(matches!(sampler, Ok(None)));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and queued object uploads"]
    fn slot_owner_survives_blocked_submission() {
        use crate::host::wait_test_support::{QueueGate, queue_state};
        use crate::queues::GRAPHICS;
        use crate::shadow::{first_upload_tests::with_object_size, uploaded_reuse::ready_at};
        use std::time::{Duration, Instant};
        let device = crate::host::host().unwrap();
        let views = crate::descriptor::test_view_heap();
        let heap = views.host().unwrap();
        let mut old = 0;
        let mut weak = std::sync::Weak::new();
        let mut record = [0u64; 4];
        let handle = record.as_mut_ptr() as u64;
        with_object_size(65536, |bytes| {
            let base = bytes.as_ptr() as u64;
            let mut resource = [0u32;14];
            resource[0] = 1;
            resource[4] = 65536;
            let mut desc = [0u32;16];
            desc[1] = 1;
            desc[2] = 5768;
            desc[6] = 64;
            desc[7] = 4;
            desc[10] = base as u32;
            desc[11] = (base >> 32) as u32;
            assert!(crate::descriptor::write_record(handle, View::Placed(false, resource, desc)));
            heap.mirror_for_heap_pass(2, handle);
            let list = device.new_list().unwrap();
            list.note_gpu_work();
            list.close();
            device.execute(&[&list]);
            let lock = heap.kept[2].lock().unwrap();
            let held = lock.as_ref().unwrap();
            let owner = held._owner.0.as_ref().unwrap();
            assert!(owner.tracks_upload());
            weak = std::sync::Arc::downgrade(owner);
            old = unsafe { held.resource.GetGPUVirtualAddress() };
        });
        crate::host::settle_for_fence();
        assert!(weak.upgrade().is_some());
        let gate = QueueGate::new(device, GRAPHICS, Duration::from_secs(10));
        let list = device.new_list().unwrap();
        list.note_gpu_work();
        list.close();
        crate::list::submit_pin_test(device, list);
        let state = queue_state(device, GRAPHICS);
        assert!(gate.is_closed() && state.completed < state.signalled);
        heap.keep(2, None);
        assert!(weak.upgrade().is_some() && !ready_at(old));
        drop(gate);
        crate::host::settle_for_fence();
        let deadline = Instant::now()+Duration::from_secs(5);
        while !ready_at(old) {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(weak.upgrade().is_none());
    }

    #[test]
    #[ignore = "requires an isolated D3D12 device and queued object uploads"]
    fn heap_pass_retries_a_real_failed_upload_without_a_record_change() {
        use crate::shadow::{self, first_upload_tests::{refuse_once, with_object}};
        use std::sync::atomic::Ordering;

        crate::host::host().expect("D3D12 device");
        with_object(|bytes| {
            let heap = crate::descriptor::test_view_heap();
            let host = heap.host().unwrap();
            let mut record = [0u64; 4];
            let handle = record.as_mut_ptr() as u64;
            let view = View::Constant(bytes.as_ptr() as u64, 256);
            assert!(crate::descriptor::write_record(handle, view.clone()));
            let original = record;
            let slot = 2;
            for _ in 0..2 {
                refuse_once(|| host.mirror_for_heap_pass(slot, handle));
                assert_eq!(host.made.lock(slot).get(), 0);
                assert_eq!(host.made_ready[slot as usize].load(Ordering::Acquire), 0);
                assert_eq!(host.buffer_changes(), [slot]);
                assert!(!shadow::owned_sends_waiting());
            }
            host.mirror_for_heap_pass(slot, handle);
            let key = host.made.lock(slot).get();
            assert_ne!(key, 0);
            assert_eq!(host.made_ready[slot as usize].load(Ordering::Acquire), key);
            assert!(host.buffer_changes().is_empty());
            let sends = shadow::owned_sends(0);
            assert_eq!(sends.len(), 1);
            let shown = host.kept[slot as usize].lock().unwrap().as_ref().unwrap().resource.clone();
            assert_eq!(shown, sends[0].copy.buffer);
            host.mirror_for_heap_pass(slot, handle);
            assert!(!shadow::owned_sends_waiting());
            assert_eq!(record, original);
        });
    }

    #[test]
    fn held_view_distinguishes_empty_descriptors_from_failed_creation() {
        for view in [View::Shader(0, None), View::Unordered(0, 0, None), View::Constant(0, 256), View::Constant(1, 0)] {
            assert_eq!(HeldViewKind::resolve(&view, None, || 9), (HeldViewKind::DescribedNull, 9));
        }
        let mut placed = [0; 16];
        placed[10] = 0x1000;
        for view in [View::Shader(1, None), View::Unordered(1, 0, None), View::Placed(false, [3; 14], placed)] {
            assert_eq!(HeldViewKind::resolve(&view, None, || 9), (HeldViewKind::Placeholder, 9));
            assert_eq!(HeldViewKind::resolve(&view, Some(10), || panic!("unexpected fallback")), (HeldViewKind::Made, 10));
        }
    }

    #[test]
    fn unavailable_mirror_retries_the_same_record_once_per_pass_until_published() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let keys = crate::renderopt::Made::new(2);
        let ready = AtomicU64::new(0);
        let changed = AtomicChangeSet::new(64);
        let key = 1u64 << 32 | 7;
        let index = 1;
        let publish = |result| {
            let mut made = keys.lock(index);
            ready.store(0, Ordering::Release); // make_from invalidates before writing.
            queue_buffer_change(&changed, index, Some(By::HeapPass));
            publish_mirror_key(&mut made, &ready, &changed, index, result);
            (made.get(), ready.load(Ordering::Acquire))
        };

        assert_eq!(publish(Ok(key)), (key, key));
        assert!(drain_buffer_changes(&changed).is_empty());
        // A forced remake of an already published record loses both keys.
        assert_eq!(publish(Err(UploadUnavailable)), (0, 0));
        queue_buffer_change(&changed, index, Some(By::Write));
        assert_eq!(drain_buffer_changes(&changed), [index]);
        assert_eq!(publish(Err(UploadUnavailable)), (0, 0));
        assert_eq!(drain_buffer_changes(&changed), [index]);
        assert_eq!(publish(Ok(key)), (key, key));
        assert!(drain_buffer_changes(&changed).is_empty());
        // Ordinary deferral leaves no key and does not force another pass.
        assert_eq!(publish(Ok(0)), (0, 0));
        assert!(drain_buffer_changes(&changed).is_empty());
    }

    #[test]
    fn ordinary_mirror_reports_the_record_even_when_the_descriptor_is_held() {
        assert!(Mirrored::Held.recorded_view().is_none());
        assert!(Mirrored::Resolved(None).recorded_view().is_none());
        let live = Mirrored::Resolved(Some(View::Constant(256, 64)));
        assert!(matches!(live.recorded_view(), Some(View::Constant(256, 64))));
    }

    #[test]
    fn heap_pass_skips_only_its_own_live_buffer_notification() {
        let changed = AtomicChangeSet::new(64);
        queue_buffer_change(&changed, 1, Some(By::HeapPass));
        queue_buffer_change(&changed, 2, Some(By::Draw));
        queue_buffer_change(&changed, 3, Some(By::Write));
        queue_buffer_change(&changed, 4, Some(By::Drain));
        queue_buffer_change(&changed, 5, None); // Buffer removed.
        queue_buffer_change(&changed, 6, Some(By::HeapPass));
        assert_eq!(drain_buffer_changes(&changed), [2, 3, 4, 5]);
    }

    #[test]
    fn heap_pass_preserves_concurrent_title_writes_after_taking_changes() {
        let changed = AtomicChangeSet::new(64);
        queue_buffer_change(&changed, 1, Some(By::Write));
        let taken = drain_buffer_changes(&changed);
        assert_eq!(taken, [1]);

        let written = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                queue_buffer_change(&changed, 1, Some(By::Write));
                written.wait();
                queue_buffer_change(&changed, 2, Some(By::Write));
                queue_buffer_change(&changed, 3, Some(By::Write));
            });
            written.wait(); // Slot 1 is queued again. Slot 2 can race the pass.
            for index in [1, 2, 4] {
                queue_buffer_change(&changed, index, Some(By::HeapPass));
            }
        });
        assert_eq!(drain_buffer_changes(&changed), [1, 2, 3]);
    }

    #[test]
    fn stride_word_distinguishes_amd_constants_from_null_without_losing_flags() {
        use larp_shader::emit::{SLOT_STRIDE_CBV, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
        for amd in [false, true] {
            assert_eq!(stride_word(None, 0, false, amd), 0);
            for bytes in [1, 4, 16, 2048] {
                for flags in [0, VIEW_INTEGER, VIEW_INTEGER | VIEW_SIGNED] {
                    let word = stride_word(Some(bytes), flags, false, amd);
                    assert_eq!(word & VIEW_STRIDE_BITS, bytes);
                    assert_eq!(word & !VIEW_STRIDE_BITS, flags);
                    assert_ne!(word & VIEW_STRIDE_BITS, SLOT_STRIDE_CBV);
                }
            }
        }
        assert_eq!(stride_word(None, 0, true, false), 0);
        assert_eq!(stride_word(None, 0, true, true), SLOT_STRIDE_CBV);
        assert_eq!(SLOT_STRIDE_CBV & (VIEW_INTEGER | VIEW_SIGNED), 0);
    }

    #[test]
    fn one_texture_description_checks_format_mips_and_slices() {
        let mut shape = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            MipLevels: 4,
            DepthOrArraySize: 3,
            ..Default::default()
        };
        let mut format = shape.Format;
        assert!(fits(&shape, Some(&mut format), false, &[]));
        let mut srv = [0; 10];
        srv[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        srv[4..8].copy_from_slice(&[2, 2, 1, 2]);
        assert!(in_texture_desc(&shape, &srv, 4, false));
        srv[5] = 3;
        assert!(!in_texture_desc(&shape, &srv, 4, false));
        srv[5] = u32::MAX;
        assert!(in_texture_desc(&shape, &srv, 4, false));
        srv[7] = 3;
        assert!(!in_texture_desc(&shape, &srv, 4, false));

        let mut uav = [0; 10];
        uav[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        uav[2..5].copy_from_slice(&[3, 2, 1]);
        assert!(in_texture_desc(&shape, &uav, 2, true));
        uav[2] = 4;
        assert!(!in_texture_desc(&shape, &uav, 2, true));
        shape.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert!(!fits(&shape, Some(&mut format), false, &[]));
    }

    #[test]
    fn recycling_only_takes_resources_from_allocated_slots() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        let mut slots = DynamicSlots::new(66, 0);
        slots.next = 63;
        assert_eq!(slots.take(3), Some(63));
        assert_eq!(slots.clear_range_count(64, 65), 1);
        let kept: Vec<_> = (0..67).map(|i| Mutex::new(Some(i))).collect();
        let bits = [AtomicU64::new(1 << 63), AtomicU64::new(0b11)];
        assert_eq!(slots.take_kept(63, 66, 1, &bits, &kept), [64, 66]);
        assert_eq!(slots.clear_range_count(63, 66), 2);
        assert_eq!(bits[1].load(Relaxed), 1);
        assert_eq!(*kept[65].lock().unwrap(), Some(65));
        assert!(slots.take_kept(63, 66, 1, &bits, &kept).is_empty());
    }

    #[test]
    fn typed_buffer_views_require_device_format_support() {
        if host().is_none() {
            eprintln!("no host GPU; skipped");
            return;
        }
        for format in [DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_D32_FLOAT] {
            assert!(!buffer_view_ok(format, 0, 16, 0, false, 4096, false));
            assert!(!buffer_view_ok(format, 0, 16, 0, false, 4096, true));
        }
        for format in [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT] {
            for uav in [false, true] {
                assert!(buffer_view_ok(format, 2, 16, 0, false, 4096, uav));
                assert!(!buffer_view_ok(format, 1020, 16, 0, false, 4096, uav));
            }
        }
        let format = DXGI_FORMAT_R32G32B32_FLOAT;
        let uav = format_support(format).contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
        assert!(buffer_view_ok(format, 0, 16, 0, false, 4096, false));
        assert_eq!(buffer_view_ok(format, 0, 16, 0, false, 4096, true), uav);
    }

    #[test]
    fn promoted_bundles_pack_without_tails_and_shader_slots_stay_fixed() {
        for (size, clamp) in [(PORTABLE_VIEWS, 606_782), (UNCAPPED_VIEWS, 1_703_934)] {
            assert_eq!(title_end(size), clamp);
            assert_eq!(clamp + 1 + SINGLES + STAGED, size - 1);
        }
        // Keep the fixed views and a permanent memory run live throughout.
        // 48-slot bundles take exactly 48 slots, no 64-slot batch tails, so
        // the single slots fill completely before a bundle is refused.
        let mut slots = DynamicSlots::new(SINGLES, 2);
        assert_eq!(slots.take(1024), Some(2));
        let fit = (SINGLES - 1026) / 48;
        for i in 0..fit {
            assert_eq!(slots.take_batch(48, 64), Some((1026 + i * 48, 48)));
        }
        assert_eq!(slots.free, SINGLES - 1026 - fit * 48);
        assert!(slots.free < 48);
        assert_eq!(slots.take_batch(48, 64), None);
        assert_eq!(slots.clear_range_count(1026, 1026 + fit as usize * 48), fit * 48);
        assert_eq!(slots.take(slots.free as usize), Some(1026));
        assert_eq!(slots.take(1), None);
    }

    #[test]
    fn default_split_keeps_the_long_standing_staged_region() {
        assert_eq!((SINGLES, STAGED), (131_072, 262_144));
        assert_eq!(SINGLES + STAGED, LIST_SLOTS);
    }

    #[test]
    fn singles_peak_only_rises() {
        // Process-wide: other tests may raise it concurrently, never lower it.
        let (before, capacity) = singles_peak();
        assert_eq!(capacity, SINGLES);
        note_singles_peak(before.saturating_sub(1), SINGLES);
        assert!(singles_peak().0 >= before);
        note_singles_peak(SINGLES / 2 + 1, SINGLES);
        assert!(singles_peak().0 >= SINGLES / 2 + 1);
        assert!(SINGLES_PEAK_EIGHTH.load(std::sync::atomic::Ordering::Relaxed) >= 4);
    }

    #[test]
    fn fragmented_bundle_retries_only_after_adjacent_slots_are_returned() {
        let mut slots = DynamicSlots::new(130, 2);
        assert_eq!(slots.take(128), Some(2));
        for _ in 0..100 {
            assert_eq!(slots.clear_range_count(2, 34), 32);
            assert_eq!(slots.clear_range_count(66, 98), 32);
            assert_eq!(slots.free, 64);
            assert_eq!(slots.take_batch(48, 64), None);
            assert_eq!(slots.too_long, 48);
            // Neither hole can span a still-live range. Return only the
            // neighboring allocation and reuse the newly joined run.
            assert_eq!(slots.clear_range_count(34, 50), 16);
            assert_eq!(slots.clear_range_count(34, 50), 0);
            assert_eq!(slots.take_batch(48, 64), Some((2, 48)));
            assert_eq!(slots.take(32), Some(66));
            assert_eq!(slots.free, 0);
            assert_eq!(slots.take(1), None);
        }
    }

    #[test]
    fn speculative_batch_failure_still_takes_a_smaller_free_run() {
        let mut slots = DynamicSlots::new(128, 0);
        assert_eq!(slots.take(128), Some(0));
        for first in [0, 48, 96] {
            slots.clear_range_count(first, first + 32);
        }
        assert_eq!(slots.take_batch(16, 64), Some((0, 16)));
        assert_eq!(slots.too_long, 64);
        assert_eq!(slots.free, 80);
    }

    #[test]
    fn dynamic_slots_single_and_runs_across_words() {
        let mut s = DynamicSlots::new(130, 2);
        // Fixed slots 0..2 are reserved; first allocation starts at 2.
        assert_eq!(s.take(1), Some(2));
        assert_eq!(s.take(62), Some(3)); // fills through bit 64 (word 0 + bit 0 of word 1)
        assert_eq!(s.take(65), Some(65)); // fills 65..130 exactly
        assert_eq!(s.take(1), None); // completely full (tail padding bits must not be allocated)

        // Release a non-contiguous middle run and check non-wrapping + wrap-around.
        assert_eq!(s.clear_range_count(60, 70), 10);
        assert_eq!(s.clear_range_count(60, 70), 0); // double release reports 0
        assert_eq!(s.take(11), None);
        assert_eq!(s.take(10), Some(60));
        assert_eq!(s.take(1), None);

        // Release tail [126, 130) and head [2, 6): a run of 5 must NOT wrap across 130->0.
        assert_eq!(s.clear_range_count(126, 130), 4);
        assert_eq!(s.clear_range_count(2, 6), 4);
        assert_eq!(s.take(5), None);
        assert_eq!(s.take(4), Some(126));
        assert_eq!(s.take(4), Some(2));
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn dynamic_slots_wrap_single() {
        let mut s = DynamicSlots::new(70, 1);
        for expected in 1..70 {
            assert_eq!(s.take(1), Some(expected));
        }
        assert_eq!(s.take(1), None);
        // Advance next to 0, free slot 35, allocate -> 35; free slot 10, allocate -> 10 (wrap in same/earlier word).
        assert_eq!(s.clear_range_count(35, 36), 1);
        assert_eq!(s.take(1), Some(35));
        assert_eq!(s.clear_range_count(10, 11), 1);
        assert_eq!(s.take(1), Some(10));
        // Free slot 3 within word 0 while next == 11 (same word, lower bit).
        assert_eq!(s.clear_range_count(3, 4), 1);
        assert_eq!(s.take(1), Some(3));
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn portable_layout_on_wine_and_radeon() {
        assert!(super::probe_large_heap(false, false, None));
        assert!(!super::probe_large_heap(false, true, None));
        assert!(super::probe_large_heap(false, true, Some("1")));
        assert!(!super::probe_large_heap(true, false, None));
        assert!(!super::probe_large_heap(true, true, Some("1")));
    }

    #[test]
    fn dynamic_slots_find_a_run_across_next() {
        let mut s = DynamicSlots::new(128, 0);
        assert_eq!(s.take(128), Some(0));
        // [60, 70) free, given back in two parts, the search starting at 64.
        assert_eq!(s.clear_range_count(60, 64), 4);
        assert_eq!(s.clear_range_count(64, 70), 6);
        s.next = 64;
        assert_eq!(s.take(11), None);
        assert_eq!(s.take(10), Some(60));
        assert_eq!(s.next, 70);
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn drain_buffer_changes_drains_and_clears_summary_bits() {
        let changed = AtomicChangeSet::new(10_000);
        for i in [0u32, 31, 63, 64, 4095, 4096, 9999] {
            changed.insert(i);
            assert!(changed.contains(i));
        }
        assert!(!changed.contains(1));
        assert!(!changed.contains(10_000));
        let drained = drain_buffer_changes(&changed);
        assert_eq!(drained, [0, 31, 63, 64, 4095, 4096, 9999]);
        assert!(!changed.contains(4096));
        assert!(changed.is_empty());
        assert!(drain_buffer_changes(&changed).is_empty());
    }

    #[test]
    fn mirror_tracks_rewrites_and_reuse_without_losing_adjacent_slots() {
        let buffers = AtomicSlotSet::new(64);
        let changed = AtomicChangeSet::new(64);
        let mirror = crate::renderopt::Mirror::allocate(0, 64);
        let write = |slot, buffer, by| {
            update_buffer_membership(&buffers, &changed, Some(&mirror), slot, buffer, by);
        };
        write(7, true, Some(By::Write));
        write(8, true, Some(By::Write));
        assert_eq!(drain_buffer_changes(&changed), [7, 8]);
        write(7, true, Some(By::HeapPass));
        assert!(changed.is_empty());
        write(7, true, Some(By::Write));
        assert_eq!(drain_buffer_changes(&changed), [7]);
        write(7, false, None);
        assert!(!mirror.is_buffer(7) && mirror.is_buffer(8));
        assert_eq!(drain_buffer_changes(&changed), [7]);
        write(7, false, None);
        assert!(changed.is_empty());
        write(7, true, Some(By::Write));
        assert!(mirror.is_buffer(7) && mirror.is_buffer(8));
        assert_eq!(buffers.collect_all(), [7, 8]);
        assert_eq!(drain_buffer_changes(&changed), [7]);
    }

    #[test]
    fn update_buffer_membership_tracks_transitions_and_heap_pass_without_nesting() {
        let buffers = AtomicSlotSet::new(64);
        let changed = AtomicChangeSet::new(64);
        // Non-buffer write on empty slot: no change queued.
        update_buffer_membership(&buffers, &changed, None, 7, false, Some(By::Write));
        assert!(buffers.is_empty());
        assert!(changed.is_empty());

        // Buffer write inserts and queues.
        update_buffer_membership(&buffers, &changed, None, 7, true, Some(By::Write));
        assert!(buffers.contains(7));
        assert_eq!(drain_buffer_changes(&changed), [7]);

        // HeapPass live buffer refresh keeps membership without re-queueing.
        update_buffer_membership(&buffers, &changed, None, 7, true, Some(By::HeapPass));
        assert!(buffers.contains(7));
        assert!(changed.is_empty());

        // Removal removes from buffers and queues change even when `by` is None.
        update_buffer_membership(&buffers, &changed, None, 7, false, None);
        assert!(!buffers.contains(7));
        assert_eq!(drain_buffer_changes(&changed), [7]);

        // Second removal is a no-op.
        update_buffer_membership(&buffers, &changed, None, 7, false, None);
        assert!(changed.is_empty());
    }

    #[test]
    fn lock_free_buffer_and_changed_bitsets_are_lossless_under_multithreaded_updates() {
        use std::sync::atomic::{AtomicBool, Ordering};

        const SLOTS: u32 = 10_000;
        const THREADS: u32 = 8;
        const PER_THREAD: u32 = 1_024;
        let buffers = AtomicSlotSet::new(SLOTS);
        let changed = AtomicChangeSet::new(SLOTS);
        let writers_done = AtomicBool::new(false);

        let start = std::sync::Barrier::new(THREADS as usize);
        let mut drained_total = vec![false; SLOTS as usize];
        std::thread::scope(|scope| {
            let drain_handle = scope.spawn(|| {
                let mut seen = vec![false; SLOTS as usize];
                while !writers_done.load(Ordering::Acquire) {
                    for idx in drain_buffer_changes(&changed) {
                        seen[idx as usize] = true;
                    }
                    std::thread::yield_now();
                }
                // Final drain after all writers complete must observe every remaining slot.
                for idx in drain_buffer_changes(&changed) {
                    seen[idx as usize] = true;
                }
                seen
            });

            let mut handles = Vec::new();
            for tid in 0..THREADS {
                let buffers = &buffers;
                let changed = &changed;
                let start = &start;
                handles.push(scope.spawn(move || {
                    start.wait();
                    for k in 0..PER_THREAD {
                        // Interleave threads within the same 64-bit words AND across
                        // multiple 4096-slot summary words to maximize word-level contention.
                        let slot = (k * THREADS + tid) % SLOTS;
                        update_buffer_membership(buffers, changed, None, slot, true, Some(By::Write));
                        if k % 4 == 0 {
                            update_buffer_membership(buffers, changed, None, slot, false, None);
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            writers_done.store(true, Ordering::Release);
            drained_total = drain_handle.join().unwrap();
        });

        let mut expected_live = Vec::new();
        for tid in 0..THREADS {
            for k in 0..PER_THREAD {
                let slot = (k * THREADS + tid) % SLOTS;
                assert!(drained_total[slot as usize], "lost change notification for slot {slot}");
                if k % 4 != 0 {
                    expected_live.push(slot);
                }
            }
        }
        expected_live.sort_unstable();
        expected_live.dedup();
        assert_eq!(buffers.collect_all(), expected_live);
        assert_eq!(buffers.count(), expected_live.len());
        assert_eq!(buffers.collect_from(4096, 16), expected_live.iter().copied().filter(|&s| s >= 4096).take(16).collect::<Vec<_>>());
        assert!(changed.is_empty());
        assert!(drain_buffer_changes(&changed).is_empty());
    }
}
