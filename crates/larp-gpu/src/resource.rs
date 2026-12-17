//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use larp_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

mod texture_at_cache;

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

impl ResourceDesc {
    /// Diagnostics: width, height, depth or slices, levels and format.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief(&self) -> (u64, u32, u32, u32, u32) {
        (self.width, self.height, u32::from(self.depth_or_array_size), u32::from(self.mip_levels), self.format)
    }

    /// Diagnostics: [`ResourceDesc::brief`] of a description as words.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief_of(desc: &[u32; 14]) -> (u64, u32, u32, u32, u32) {
        // SAFETY: 56 bytes in the description's layout.
        unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() }.brief()
    }

    /// The bind flags (target 0x1, depth 0x2, unordered access 0x4).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn samples(&self) -> u32 {
        self.sample_count
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`larp-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The console also renders to and writes R9G9B9E5 (67): the output of
/// the title's FidelityFX path is such a texture, and no pass of its
/// other path made one (one run: the host refused the texture, so the
/// upscaler had nothing to write). There 16-bit float RGBA stands in:
/// every value of the format is a 16-bit float exactly (nine bits of
/// mantissa, from 2^-24 to 65408).
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    use windows::Win32::Graphics::Direct3D12::*;
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let refused = REFUSED.get_or_init(|| {
        STAND_INS.map(|(f, stand_in)| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            };
            let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
            let refused = asked.is_err() || support.Support1.0 & both != both;
            if refused {
                tracing::debug!(
                    format = f,
                    stand_in,
                    "formats: the host does not render to this one: another stands in (28: 8-bit RGBA, 10: 16-bit float RGBA)"
                );
            }
            refused
        })
    });
    if refused[i] {
        return STAND_INS[i].1;
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
    /// Diagnostics: `colour` and `plane` were handed out for an unordered
    /// access view or an unordered access barrier ([`twin_resource`],
    /// [`twin_plane_resource`]) since they were made: what shaders write a
    /// twin through. For the memory line ([`census`]): twins made with
    /// their depth texture that nothing ever asked for.
    #[cfg(feature = "diagnostics")]
    asked: [std::sync::atomic::AtomicBool; 2],
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn ensure_twin(this: This) -> Option<std::sync::Arc<Twin>> {
    let (host, _) = hosted(this, true)?;
    let r = resource(this);
    r.host.lazy_twin.get_or_init(|| twin_texture(&r.desc, &host.texture)).clone()
}

/// The twin's texture, for the unordered access views of `this`.
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = ensure_twin(this);
    #[cfg(feature = "diagnostics")]
    if let Some(t) = &twin {
        t.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = ensure_twin(this)?;
    #[cfg(feature = "diagnostics")]
    if twin.plane.is_some() {
        twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. Without a twin such views stay null.
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(crate::hostmem::Pool::Textures, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    let plane = if stencil {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS)),
        through,
        plane,
        #[cfg(feature = "diagnostics")]
        asked: Default::default(),
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let (mip, slice) = (index % mips, index / mips);
    if slice >= slices {
        return None;
    }
    let (element, block) = element(desc.format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format: desc.format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(PITCH)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::trace!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heaps: the title makes one"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// No memory: an object at a loaded handle (`crate::mips`), whose
    /// texture is the handle's ([`create_at_address`]). The handle stands
    /// where an address would be.
    Handle(u64),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// For a title texture's host copy: the layout the title's barriers in
    /// the lists submitted so far left each subresource in, as the host
    /// has it (`crate::barriers`; applied as each list is submitted,
    /// `HostList::layouts_submitted`, under the submission lock). What the
    /// layer records of its own on the texture at a submission brackets
    /// from it (`crate::barriers::bracket`).
    layouts: std::sync::Mutex<Layouts>,
    /// Its mips, array slices (one for a volume) and planes.
    shape: [u32; 3],
    /// The bytes the host gives it.
    bytes: u64,
    /// The host texture's resource flags, as made (a description never
    /// changes): what the list's moves and [`HostTexture::title_written`]
    /// read in place of asking the texture (`GetDesc`) at every use.
    flags: u32,
    /// Whether its contents come from title memory ([`fills`]), for the
    /// memory line ([`census`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    filled: bool,
    /// Its contents went up at one of the title's events (`crate::texevents`,
    /// the video write-back) since it was made.
    fed: std::sync::atomic::AtomicBool,
    /// Diagnostics: a list recorded it in a write state since its last
    /// upload at a lock of a texture the host writes (`crate::texevents`
    /// `lock_written`; set in `HostList::uses`).
    #[cfg(feature = "diagnostics")]
    list_wrote: std::sync::atomic::AtomicBool,
    /// The formats outside its family it was made castable to
    /// (`crate::formatviews`): views in them are made of it
    /// (`crate::descriptor::host` `fits`). Empty for most.
    casts: Box<[u32]>,
    /// A view in one of [`HostTexture::casts`] was made of it
    /// ([`cast_at`]): counted while it lives.
    cast_viewed: std::sync::atomic::AtomicBool,
    /// For a texture of the layer's own, which no barrier of the title's
    /// is passed to: the legacy state it is in whenever no command of a
    /// list is using it otherwise. A list that needs another state for a
    /// use moves it there and back before it closes
    /// (`HostList::own_use`), so every list finds it there with no word
    /// from another. A depth texture's twins (unordered access), and the
    /// texture of a loaded handle (`crate::mips`) whose object this is
    /// ([`HostTexture::at_handle`]: the state its uploads' drains leave it
    /// in, which holds the views' reads and the copies out of it). None
    /// for a title texture's host copy.
    rest: Option<u32>,
}

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
struct Layouts {
    all: u32,
    each: Vec<u32>,
}

impl Layouts {
    fn state(&mut self, shape: [u32; 3], sub: [u32; 6], layout: u32) {
        let [mips, slices, planes] = shape;
        if sub[1] == 0 && sub[0] == u32::MAX {
            self.all = layout;
            self.each.clear();
            return;
        }
        if self.each.is_empty() {
            if self.all == layout {
                return;
            }
            self.each = vec![self.all; (mips * slices * planes) as usize];
        }
        if sub[1] == 0 {
            if let Some(l) = self.each.get_mut(sub[0] as usize) {
                *l = layout;
            }
        } else {
            // MAX counts extend to the edge, even at a nonzero start
            // (MrEikka, jaxe 7f9a303 via ByBogdy).
            for plane in sub[4]..sub[4].saturating_add(sub[5]).min(planes) {
                for slice in sub[2]..sub[2].saturating_add(sub[3]).min(slices) {
                    for mip in sub[0]..sub[0].saturating_add(sub[1]).min(mips) {
                        self.each[(mip + slice * mips + plane * mips * slices) as usize] = layout;
                    }
                }
            }
        }
        if self.each.iter().all(|&l| l == layout) {
            self.all = layout;
            self.each.clear();
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::Layouts;
    use crate::barriers::{WHOLE, subresource_in_range};

    #[test]
    fn stated_ranges_match_barrier_membership_even_when_ends_overflow() {
        const M: u32 = u32::MAX;
        let shape = [4, 3, 2];
        for sub in [
            [2, M, 1, M, 1, M],
            [2, M, 0, 1, 0, 1],
            [0, 1, 1, M, 0, 1],
            [0, 1, 0, 1, 1, M],
            [3, M - 1, 2, M - 1, 0, 2],
            [M, 2, 0, 3, 0, 2],
            [0, 4, M, 2, 0, 2],
            [0, 4, 0, 3, M, 2],
            [0, 4, 0, 0, 0, 2],
            [0, 4, 0, 3, 0, 0],
            [23, 0, M, M, M, M],
            [24, 0, 0, 0, 0, 0],
            [0, M, 0, M, 0, M],
            WHOLE,
        ] {
            let mut layouts = Layouts {
                all: 3,
                each: Vec::new(),
            };
            layouts.state(shape, sub, 7);
            for i in 0..24 {
                let changed = layouts.each.get(i as usize).copied().unwrap_or(layouts.all) == 7;
                assert_eq!(
                    changed,
                    subresource_in_range(shape, sub, i),
                    "{sub:?} at {i}"
                );
                if sub == [2, M, 1, M, 1, M] {
                    assert_eq!(changed, [18, 19, 22, 23].contains(&i));
                }
            }
        }
    }

    #[test]
    fn flat_and_whole_updates_return_to_a_single_layout() {
        let mut layouts = Layouts {
            all: 0,
            each: Vec::new(),
        };
        let shape = [4, 3, 2];
        layouts.state(shape, [7, 0, 0, 0, 0, 0], 1);
        assert_eq!(layouts.each[7], 1);
        layouts.state(shape, WHOLE, 2);
        assert!(layouts.each.is_empty());
        assert_eq!(layouts.all, 2);
        layouts.state(shape, [0, 4, 0, 3, 0, 2], 3);
        assert!(layouts.each.is_empty());
        assert_eq!(layouts.all, 3);
    }
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
struct Hosted {
    /// The host copy (and twin) once made (write-once; lock-free reads).
    /// Taken out again only when the title releases the resource.
    made: std::sync::OnceLock<Made>,
    lazy_twin: std::sync::OnceLock<Option<std::sync::Arc<Twin>>>,
    /// Serializes one-time creation of `made` (never acquired on hot steady-state reads).
    make_lock: std::sync::Mutex<()>,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with.
    layout: u32,
    clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    locked: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    casts: Box<[u32]>,
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => Creation::PlacedView,
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null() && resource(this).host.evented.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_)) && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
fn evented_from_creation(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &p)| p)
        .collect();
    for p in placed {
        let p = p as This;
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            crate::texevents::object_made(p, &host);
        }
    }
}

/// Whether placed texture `placed` lies within `size` bytes of its start.
fn within(placed: This, size: u64) -> bool {
    footprint(&resource(placed).desc).is_some_and(|f| f.size <= size)
}

/// For the memory line: host copies of title textures made since the
/// start.
pub(crate) static COPIES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every title texture alive (not buffers), by address: for the statements
/// that find a texture by address after the fact ([`host_copy_stated`]) and
/// the memory line. A texture leaves the table before it is freed.
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other's contents are the title memory's, which
/// nothing writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light.
/// With `crate::formatviews` such a view of a pair its table casts is a
/// view of the written texture itself ([`cast_at`]), and has no texture of
/// its own.
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one_texture(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    same_shape(&resource(other).desc, &r.desc).then_some(other)
}

/// Whether `d` describes a texture of a counted level chain and layers
/// and one sample (a level count of 0 asks for a full chain: not counted
/// here).
fn one_texture(d: &ResourceDesc) -> bool {
    d.dimension != BUFFER && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1
}

/// Whether a texture the host writes, described by `written`, and a view's
/// texture placed in its memory, described by `read`, have the same
/// dimension, size, levels and layers and uncompressed texels of one width
/// ([`alias_of`], [`cast_at`]).
fn same_shape(written: &ResourceDesc, read: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    one_texture(written)
        && written.dimension == read.dimension
        && written.width == read.width
        && written.height == read.height
        && written.mip_levels == read.mip_levels
        && written.depth_or_array_size == read.depth_or_array_size
        && written.flags & DEPTH == 0
        && target_format(written.format) == written.format
        && element(written.format).is_some_and(|e| e.1 == 1 && Some(e) == element(read.format))
}

/// Why a shader view placed in the memory of a texture the host writes, in
/// a format the pair table casts that texture's format to
/// (`crate::formatviews`), is left to the copy ([`cast_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// A shape [`alias_of`] would not take either.
    Shape,
    /// The texture's host copy is not castable to the format (made before
    /// the rule, without the host's answer, or refused).
    NotCastable,
}

/// For a shader view placed at `address` with the resource description
/// `desc` (words), in `format` (the view's): the title texture the host
/// writes there, if the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok`: that texture and its host copy (made now
/// if it is not: whether it is castable is known only once it is made),
/// castable to `format`, of the shape [`alias_of`] takes: the view is a
/// view of it. `Err`: why the view is left to the copy. `None`: no such
/// pair at that address.
pub(crate) fn cast_at(
    address: u64,
    desc: &[u32; 14],
    format: u32,
) -> Option<Result<(This, std::sync::Arc<HostTexture>), Left>> {
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let written = {
        // Under the table's lock: a texture leaves it before it is freed.
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        let written = *targets.get(&address)? as This;
        let w = &resource(written).desc;
        if !crate::formatviews::pair(w.format, format) {
            return None;
        }
        if !fills(&read) || !one_texture(&read) || !same_shape(w, &read) {
            return Some(Err(Left::Shape));
        }
        written
    };
    // shortcut: as for `alias_of`'s answer, the texture is used after the
    // table's lock is let go: the title releases a texture only after the
    // lists that name it ran, and rewrites the views placed at it.
    match hosted(written, true) {
        Some((copy, _)) if copy.casts().contains(&format) => Some(Ok((written, copy))),
        _ => Some(Err(Left::NotCastable)),
    }
}

/// Whether `this` is a texture [`texture_at`] made for views placed in
/// memory (not a title object).
pub(crate) fn made_for_views(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The title wrote texture `this`, one the host writes or wrote, by a lock:
/// its lock writes are its content events from now on ([`Hosted::locked`]).
/// Whether this is the first.
pub(crate) fn follow_locks(this: This) -> bool {
    !this.is_null() && !resource(this).host.locked.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Why a lock's write of texture `this` cannot go into its host copy, if
/// it cannot: a depth texture (the host copies whole subresources of depth
/// only, and one shaders also write has a colour twin the copy would miss;
/// the title locks none for writing) or one of several samples (no copy
/// from a buffer reaches it).
pub(crate) fn lock_excluded(this: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let d = &resource(this).desc;
    if d.flags & DEPTH != 0 {
        Some("depth")
    } else if d.sample_count > 1 {
        Some("multisampled")
    } else {
        None
    }
}

/// Texture `this`'s description as a line names it: dimension, width x
/// height x depth or layers, levels, format, flags, samples.
pub(crate) fn shape(this: This) -> String {
    let d = &resource(this).desc;
    let dimension = match d.dimension {
        2 => "1D",
        3 => "2D",
        TEXTURE_3D => "3D",
        _ => "?",
    };
    format!(
        "{dimension} {}x{}x{} levels {} format {} flags {:#x} samples {}",
        d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count
    )
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be; host copies are made on first use): a descriptor slot written
/// with a view of it waits (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.get().is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    if let Some((h, _)) = r.host.made.get() {
        return Some((h.clone(), r.host.lazy_twin.get().cloned().flatten()));
    }
    if !make || r.host.refused.load(Relaxed) {
        return None;
    }
    let _guard = r.host.make_lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((h, _)) = r.host.made.get() {
        return Some((h.clone(), r.host.lazy_twin.get().cloned().flatten()));
    }
    if r.host.refused.load(Relaxed) {
        return None;
    }
    let clear = r
        .host
        .clear
        .as_ref()
        .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
    // In the layout the title created it with, as the host has that
    // layout (`crate::barriers`): the title's barriers of it start
    // there.
    let layout = crate::barriers::made_in(r.host.layout, r.desc.flags & 6 == 6);
    // A title's object at an address may be a member of the alias
    // pool, placed in its heap (`crate::poolheap`).
    let at = match r.backing {
        Backing::Address(at) if !r.host.placed.load(Relaxed) => at as usize,
        _ => 0,
    };
    let Some((texture, casts)) = host_texture(&r.desc, layout, clear, Some(&r.host.casts), at, None) else {
        r.host.refused.store(true, Relaxed);
        return None;
    };
    // Over the name `host_texture` gave it: the title's object, and the
    // name the title gave that, for a report of a fault on the card.
    crate::host::name(&texture, || {
        format!(
            "title texture {this:p} {}x{} f{} flags {:#x}{}",
            r.desc.width,
            r.desc.height,
            r.desc.format,
            r.desc.flags,
            crate::object::title_name(this).map(|n| format!(" \"{n}\"")).unwrap_or_default()
        )
    });
    // Allocate depth-UAV twin lazily on first UAV view request (`ensure_twin`).
    let twin: Option<std::sync::Arc<Twin>> = None;
    // One line per depth texture with unordered access: its address is
    // the one target dumps and the captured frame's list of commands
    // name.
    if r.desc.flags & 6 == 6 {
        tracing::debug!(
            resource = ?this,
            desc = ?r.desc,
            twin = twin.is_some(),
            "depth textures: one with unordered access made"
        );
    }
    let mut host = HostTexture::new(texture, layout);
    host.filled = fills(&r.desc);
    if !casts.is_empty() {
        use crate::formatviews::{N, add};
        add(N::Made, 1);
        add(N::Alive, 1);
        add(N::AliveBytes, host.bytes);
        host.casts = casts;
    }
    COPIES_MADE.fetch_add(1, Relaxed);
    let host = std::sync::Arc::new(host);
    // A texture of the title's events: filled whole from title memory
    // now (what its last event left there), ahead of the next
    // submission, and fed from then on. Under the lock: a thread that
    // asks for the host copy finds it fed once its upload is queued.
    // So is one the host writes that the title wrote by a lock.
    if r.host.evented.load(Relaxed) || r.host.locked.load(Relaxed) {
        crate::texevents::object_made(this, &host);
    }
    let made: Made = (host, twin);
    let _ = r.host.made.set(made.clone());
    // Slots the title wrote with views of it while it had no host copy
    // are made before the next submission runs.
    crate::descriptor::texture_made(this as usize);
    Some(made)
}

/// A statement of the title's said the memory of texture `resource` written
/// while it had no host copy (`crate::texevents` `feed`), or a slot made
/// inside a submission's drain found it so (`crate::descriptor`
/// `stated_late`): if slots wait for its copy, the copy is made now, and its
/// making fills it from the statement. Whether it was. `resource` may be
/// gone by now (whoever found it holds nothing of it): it is looked up
/// under the table's lock, which a texture leaves before it is freed.
pub(crate) fn host_copy_stated(resource: This) -> bool {
    let all = textures();
    all.contains(&(resource as usize))
        && crate::descriptor::waits(resource as usize)
        && host_waits(resource)
        && hosted(resource, true).is_some()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// For the memory line ([`Census::by`]): the kinds of title textures by
/// the bind flags the title gave them (depth; else render target; else
/// unordered access; else none of these).
#[cfg(feature = "diagnostics")]
pub(crate) const KINDS: [&str; 4] = ["depth", "render target", "unordered access only", "none of these"];

/// For the memory line ([`Census::by`]): the size classes of host copies,
/// by their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) const SIZES: [&str; 5] = ["under 1 MiB", "1 to 4 MiB", "4 to 16 MiB", "16 to 64 MiB", "64 MiB and over"];

/// What [`census`] finds.
#[cfg(feature = "diagnostics")]
pub(crate) struct Census {
    /// Title textures with a host copy the host renders to or writes and
    /// those copies' bytes (colour twins included); title textures without
    /// a host copy and the bytes of title memory they are; host copies of
    /// textures the title fills and their bytes; of all title textures,
    /// the placed ones with a host copy; the bytes of the colour twins
    /// alone (the layer's own: the console has no second texture for a
    /// depth texture shaders write); and, of the host copies of placed
    /// textures the title fills, the bytes of those whose title memory is
    /// not mapped any more and of those a descriptor slot still shows (the
    /// card holds a texture the title has given up for as long as a slot
    /// shows it). The last two are estimates from every 16th such texture:
    /// asking Windows about the memory of all 16,000 takes too long.
    pub(crate) counts: [u64; 10],
    /// Title textures with a host copy, by where the title's object lies
    /// (0: in the alias pool's reservation, `crate::regions::pool_ranges`;
    /// 1: elsewhere), by [`KINDS`] and by the [`SIZES`] of the host copy:
    /// how many, and the host copies' bytes (twins not included).
    pub(crate) by: [[[[u64; 2]; SIZES.len()]; KINDS.len()]; 2],
    /// Title textures with no host copy yet, by the same place: how many,
    /// and the bytes of title memory they are.
    pub(crate) unmade: [[u64; 2]; 2],
    /// The largest host copies, largest first: their bytes and what they
    /// are.
    pub(crate) largest: Vec<(u64, String)>,
    /// Depth textures' twins ([`Twin`]): colour twins, depth plane twins
    /// and through buffers, how many and their bytes (0 to 5); the colour
    /// twins and the plane twins ever asked for ([`Twin::asked`]), how many
    /// and their bytes (6 to 9); the depth textures none of whose twins was
    /// ever asked for, and the bytes of all their twins and through
    /// buffers (10, 11).
    pub(crate) twins: [u64; 12],
    /// The textures with a host copy whose object lies in the alias pool:
    /// their title memory (start, end) and their host copies' bytes.
    pub(crate) in_pool: Vec<(usize, usize, u64)>,
    /// Every texture whose object lies in the alias pool, with a host copy
    /// or not: its title memory (start, end), its host copy's bytes (0:
    /// none yet) and its kind (an index of [`KINDS`]).
    pub(crate) pool_all: Vec<(usize, usize, u64, usize)>,
}

/// For the memory lines: the title textures alive and their host copies
/// ([`Census`]), in one walk of the table.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> Census {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 16;
    const LARGEST: usize = 10;
    const MIB: u64 = 1 << 20;
    let mut c = Census {
        counts: [0; 10],
        by: [[[[0; 2]; SIZES.len()]; KINDS.len()]; 2],
        unmade: [[0; 2]; 2],
        largest: Vec::new(),
        twins: [0; 12],
        in_pool: Vec::new(),
        pool_all: Vec::new(),
    };
    let count = &mut c.counts;
    let mut placed_filled = 0u64;
    // Asked before the table is locked: no lock of the reservations' is
    // held with it.
    let pool = crate::regions::pool_ranges();
    let mut sizes: Vec<(u64, usize)> = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let start = r.data() as usize;
        let place = usize::from(!(matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e)));
        let made = r.host.made.get();
        let lazy_twin = r.host.lazy_twin.get().and_then(|t| t.as_ref());
        if place == 0 {
            let kind = match r.desc.flags {
                f if f & 2 != 0 => 0,
                f if f & 1 != 0 => 1,
                f if f & 4 != 0 => 2,
                _ => 3,
            };
            let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
            c.pool_all.push((start, start + title, made.map_or(0, |(host, _)| host.bytes), kind));
        }
        match made {
            Some((host, _)) => {
                let twin = lazy_twin;
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
                let kind = match r.desc.flags {
                    f if f & 2 != 0 => 0,
                    f if f & 1 != 0 => 1,
                    f if f & 4 != 0 => 2,
                    _ => 3,
                };
                let size = match host.bytes {
                    b if b < MIB => 0,
                    b if b < 4 * MIB => 1,
                    b if b < 16 * MIB => 2,
                    b if b < 64 * MIB => 3,
                    _ => 4,
                };
                let cell = &mut c.by[place][kind][size];
                cell[0] += 1;
                cell[1] += host.bytes;
                sizes.push((host.bytes, at));
                if place == 0 {
                    let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
                    c.in_pool.push((start, start + title, host.bytes));
                }
                if let Some(t) = twin {
                    let mut all_bytes = t.colour.bytes;
                    c.twins[0] += 1;
                    c.twins[1] += t.colour.bytes;
                    let colour_asked = t.asked[0].load(Relaxed);
                    if colour_asked {
                        c.twins[6] += 1;
                        c.twins[7] += t.colour.bytes;
                    }
                    let mut plane_asked = false;
                    if let Some(p) = &t.plane {
                        all_bytes += p.bytes;
                        c.twins[2] += 1;
                        c.twins[3] += p.bytes;
                        plane_asked = t.asked[1].load(Relaxed);
                        if plane_asked {
                            c.twins[8] += 1;
                            c.twins[9] += p.bytes;
                        }
                    }
                    if let Some(through) = &t.through {
                        // As `crate::hostmem` counts a buffer.
                        // SAFETY: a plain query of a live resource.
                        let bytes = unsafe { through.GetDesc() }.Width.next_multiple_of(KIB_64);
                        all_bytes += bytes;
                        c.twins[4] += 1;
                        c.twins[5] += bytes;
                    }
                    if !colour_asked && !plane_asked {
                        c.twins[10] += 1;
                        c.twins[11] += all_bytes;
                    }
                }
            }
            None => {
                let bytes = footprint(&r.desc).map_or(0, |f| f.size);
                count[2] += 1;
                count[3] += bytes;
                c.unmade[place][0] += 1;
                c.unmade[place][1] += bytes;
            }
        }
    }
    sizes.sort_unstable_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
    for &(bytes, at) in sizes.iter().take(LARGEST) {
        // SAFETY: as above, under the same lock.
        let r = unsafe { &*(at as *const Resource) };
        let (width, height, slices, mips, format) = r.desc.brief();
        let start = r.data() as usize;
        let in_pool = matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e);
        let twin = r
            .host
            .made
            .get()
            .and_then(|(_, t)| t.as_ref().map(|t| t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes)));
        c.largest.push((
            bytes,
            format!(
                "{width}x{height}x{slices} {mips} mips f{format}{} flags {:#x}, {:.1} MiB{} ({:.1} MiB of title memory), {}, \
                 {} at {start:#x}",
                if r.desc.sample_count > 1 { format!(" {} samples", r.desc.sample_count) } else { String::new() },
                r.desc.flags,
                bytes as f64 / MIB as f64,
                twin.map_or(String::new(), |t| format!(" and twins {:.1} MiB", t as f64 / MIB as f64)),
                footprint(&r.desc).map_or(0, |f| f.size) as f64 / MIB as f64,
                creation(at as This).name(),
                if in_pool { "in the alias pool" } else { "outside the alias pool" },
            ),
        ));
    }
    c
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for a texture described by `desc`.
fn host_bytes(desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: a plain query on a live device.
    unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
}

impl HostTexture {
    /// The host copy of a title texture, made in host layout `layout`.
    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = host_bytes(desc);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            layouts: std::sync::Mutex::new(Layouts { all: layout, each: Vec::new() }),
            shape: shape_of(&texture, &desc),
            texture,
            bytes,
            flags: desc.Flags.0 as u32,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
        }
    }

    /// A texture of the layer's own that rests in legacy state `rest`
    /// ([`HostTexture::rest`]).
    pub(crate) fn own(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        let mut own = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    /// The host copy of a resource object at a loaded handle
    /// (`crate::mips`): the handle's own texture, which rests in `rest`
    /// ([`HostTexture::rest`]). Its bytes on the card are counted with the
    /// handle's texture (`crate::texevents`), not here.
    fn at_handle(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own
    }

    /// The state it rests in, if it is a texture of the layer's own
    /// ([`HostTexture::rest`]).
    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if layouts.each.is_empty() {
            vec![(crate::barriers::WHOLE, layouts.all)]
        } else {
            layouts.each.iter().enumerate().map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout)).collect()
        }
    }

    /// A barrier of the title's in a list now submitted leaves the
    /// subresources `sub` (a barrier's range) in host layout `layout`.
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32) {
        let mut layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        layouts.state(self.shape, sub, layout);
    }

    /// The layout of flattened subresource `subresource` after the lists
    /// submitted so far, or `None` if out of range for `self.shape`.
    pub(crate) fn layout_of(&self, subresource: u32) -> Option<u32> {
        let [mips, slices, planes] = self.shape;
        let total = mips.checked_mul(slices)?.checked_mul(planes)?;
        if subresource >= total {
            return None;
        }
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if layouts.each.is_empty() {
            Some(layouts.all)
        } else {
            layouts.each.get(subresource as usize).copied()
        }
    }

    /// Its mips, array slices and planes.
    pub(crate) fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self.cast_viewed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote.swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        crate::host::invalidate_target_views();
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
    }
}

/// The mips, array slices (one for a volume) and planes of host texture
/// `texture`, of description `desc`.
fn shape_of(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> [u32; 3] {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_RESOURCE_DIMENSION_TEXTURE3D, ID3D12Device,
    };
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 1 };
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain queries: the texture's device, and a format's planes
    // into a structure of the given size.
    unsafe {
        if texture.GetDevice(&mut device).is_ok()
            && let Some(device) = &device
        {
            let asked =
                device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut info).cast(), size_of_val(&info) as u32);
            if asked.is_err() {
                info.PlaneCount = 1;
            }
        }
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    [u32::from(desc.MipLevels).max(1), slices.max(1), u32::from(info.PlaneCount).max(1)]
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// Keeps a title texture referenced until dropped.
pub(crate) struct Held(This);

// SAFETY: `This` is a synchronized refcounted title resource address.
unsafe impl Send for Held {}

impl Held {
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// Pins a live title texture at `address` if it is still registered in [`TEXTURES`].
pub(crate) fn held_texture(address: usize) -> Option<Held> {
    if address == 0 {
        return None;
    }
    let all = textures();
    let this = address as This;
    // SAFETY: a registered texture cannot finish dropping while this table is locked.
    (all.contains(&address) && unsafe { object::add_ref_alive(this) }).then(|| Held(this))
}

/// Like [`host_side`], also ensuring the depth-UAV twin exists when the
/// texture has `DEPTH | UNORDERED_ACCESS` flags (used when a barrier
/// transitions the texture into or out of `UNORDERED_ACCESS` before a UAV
/// view has been created).
pub(crate) fn host_side_with_twin(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    let twin = ensure_twin(this);
    Some((host, twin))
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    !this.is_null() && !resource(this).host.host_written.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    resource(this).host.made.get().map(|(h, _)| h.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
    placed_bytes: Option<&mut u64>,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Box<[u32]>)> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let d = host_desc(desc);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() { "texture" } else { "placed texture" };
    let name = |t: &ID3D12Resource, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                d.flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = larp_tracy::zone!("host texture: placed in a heap");
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32);
        let (texture, bytes) = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        name(&texture, false);
        crate::host::note_texture(what, &texture);
        if let Some(out) = placed_bytes {
            *out = bytes;
        }
        return Some((texture, Box::default()));
    };
    let device = host.device10()?;
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let pooled = std::cell::Cell::new(false);
    let in_pool = if at != 0 { crate::poolheap::texture(at, &plain) } else { None };
    // A read-only texture (no target, depth or unordered flag) is created
    // not resident and handed to the paging queue, the host queues waiting
    // for it (`crate::residency`, `LARP_ASYNC_RESIDENT`): its creation then
    // does not wait for the paging on the title's thread.
    let heap_flags = std::cell::Cell::new(if d.flags & (TARGET | DEPTH | UNORDERED) == 0 {
        crate::residency::texture_heap_flag(&host.device)
    } else {
        D3D12_HEAP_FLAG_NONE
    });
    let make = |casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> =
            casts.iter().map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32)).collect();
        let mut texture: Option<ID3D12Resource> = None;
        if let Some(place) = &in_pool {
            let offset = match place {
                crate::poolheap::Where::Placed(_, offset) => *offset,
                crate::poolheap::Where::Tiled(..) => 0,
            };
            let made = match place {
                crate::poolheap::Where::Placed(pool_heap, offset) => {
                    let _zone = larp_tracy::zone!("host texture: CreatePlacedResource2");
                    // SAFETY: as the committed creation below, in a live heap at
                    // an offset of its layout's.
                    unsafe {
                        device.CreatePlacedResource2(
                            pool_heap,
                            *offset,
                            &desc1,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
                crate::poolheap::Where::Tiled(..) => {
                    let _zone = larp_tracy::zone!("host texture: CreateReservedResource2");
                    let reserved = crate::poolheap::reserved_desc(&plain);
                    // SAFETY: as the committed creation below, a texture
                    // in 64 KiB tiles; its tiles are mapped before any list
                    // that uses it runs (`crate::poolheap::map`).
                    unsafe {
                        device.CreateReservedResource2(
                            &reserved,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            None::<&ID3D12ProtectedResourceSession>,
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
            };
            let held = |t: &ID3D12Resource| match place {
                crate::poolheap::Where::Placed(pool_heap, _) => crate::poolheap::hold(t, pool_heap),
                crate::poolheap::Where::Tiled(pool_heap, tiles) => crate::poolheap::map(t, pool_heap, tiles),
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if held(&t) => {
                    pooled.set(true);
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        let _zone = larp_tracy::zone!("host texture: CreateCommittedResource3");
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                heap_flags.get(),
                &desc1,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                (!formats.is_empty()).then_some(formats.as_slice()),
                &mut texture,
            )
        };
        made.map(|()| texture)
    };
    let mut made = make(&casts);
    // A host that refuses a texture not resident makes it resident, as before.
    if heap_flags.get() != D3D12_HEAP_FLAG_NONE && !matches!(made, Ok(Some(_))) {
        heap_flags.set(D3D12_HEAP_FLAG_NONE);
        made = make(&casts);
    }
    if !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        made = make(&casts);
    }
    // Not resident: to the paging queue before anything else sees it; if
    // that is refused, made again resident, as before.
    if heap_flags.get() != D3D12_HEAP_FLAG_NONE
        && !pooled.get()
        && let Ok(Some(t)) = &made
        && !crate::residency::enqueue(&host.device, t)
    {
        drop(made);
        heap_flags.set(D3D12_HEAP_FLAG_NONE);
        made = make(&casts);
    }
    match made {
        Ok(Some(t)) => {
            // (One placed in the alias pool's heap is counted with the heap.)
            if !pooled.get() {
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
            }
            name(&t, !casts.is_empty());
            crate::host::note_texture(what, &t);
            Some((t, casts.into_boxed_slice()))
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            // Not memory: what the object's GPU address answers.
            Backing::Handle(handle) => handle as *mut u8,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let resource = new_resource(desc, heap, heap_flags, backing, state, clear, casts);
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        if !fills(&desc) {
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
            object_changed(resource.data() as u64);
        }
    }
    // A buffer at a piece's address (`crate::pieces`) is no title buffer:
    // binds there are the piece's buffer's.
    if desc.dimension == BUFFER && !crate::pieces::holds(resource.data() as u64, desc.width) {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// A resource of the layer's, not yet in any table and not handed out.
fn new_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
) -> Box<Resource> {
    Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            made: std::sync::OnceLock::new(),
            lazy_twin: std::sync::OnceLock::new(),
            make_lock: std::sync::Mutex::new(()),
            layout,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            refused: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            evented: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            locked: std::sync::atomic::AtomicBool::new(false),
            casts: casts.into(),
        },
    })
}

impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: whoever looks at the ones in
        // it does so under its lock.
        if self.desc.dimension != BUFFER {
            textures().remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            crate::texevents::object_released(std::ptr::from_ref::<Resource>(self).cast());
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                    object_changed(at);
                }
            }
            // One the title created at an address ([`ADDRESSED`]; those
            // `texture_at` makes are marked placed).
            if let Backing::Address(at) = self.backing
                && self.desc.dimension != BUFFER
                && !self.host.placed.load(std::sync::atomic::Ordering::Relaxed)
            {
                let mut addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(objects) = addressed.get_mut(&(at as u64)) {
                    let this = std::ptr::from_ref::<Resource>(self) as usize;
                    objects.retain(|&o| o != this);
                    if objects.is_empty() {
                        addressed.remove(&(at as u64));
                        object_changed(at as u64);
                    }
                }
            }
        }
        let made = self.host.made.take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault). (A staged
            // view of the texture not yet let go holds it too,
            // `crate::descriptor::stage`'s `Kept::texture`.)
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::debug!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset, or a staged view not yet let go, \
                     holds its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        let lazy_twin = self.host.lazy_twin.take().flatten();
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin.or(lazy_twin) {
                crate::host::retire(twin);
            }
        } else if let Some(twin) = lazy_twin {
            crate::host::retire(twin);
        }
        if let Backing::Address(at) = self.backing {
            crate::poolheap::gone(std::ptr::from_ref::<Resource>(self) as usize, at as usize);
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::copyback::buffers::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // The title's last Release of an object at a loaded handle: the
        // object names the handle no longer (its host copy, the handle's
        // texture, was retired above with the lists that hold it).
        if let Backing::Handle(handle) = self.backing {
            crate::mips::object_gone(handle);
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(heap, heap_flags, desc, crate::barriers::state_layout(state), clear, &[], iid, out)
}

/// [`create_committed`] with the title's castable formats (`casts`), a
/// texture in `layout` (a `D3D12_BARRIER_LAYOUT`).
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn committed(
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let made = hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        layout,
        clear,
        casts,
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Committed);
    }
    made
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked. The
/// castable formats are kept for the host copy (`crate::formatviews`;
/// the title's calls read pass none: counted, the first said).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let casts: &[u32] = if castable_count == 0 || castable.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }
    };
    if !casts.is_empty() {
        crate::formatviews::add(crate::formatviews::N::TitleLists, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            // SAFETY: the title passes a description (null is tolerated).
            let desc = unsafe { desc.as_ref() }.copied();
            tracing::debug!(?desc, ?casts, "format views: the title made a committed resource with a castable list (said once; counted)");
        });
    }
    committed(heap, heap_flags, desc, layout, clear, casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    if crate::mips::is_handle(address) {
        return at_handle(address, desc, layout, clear, iid, out);
    }
    // A texture object of the title's in the streaming arena: in a
    // resource's chunk, where a loaded texture's object is at its handle,
    // it is counted (`crate::mips::arena_texture`).
    if !this.is_null() && desc.dimension != BUFFER && crate::pager::in_arena(address as usize, 1) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        crate::mips::arena_texture(address, false, &words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let made = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        layout,
        clear,
        &[],
        iid,
        out,
    );
    // A member of the alias pool, if it lies there (`crate::poolheap`):
    // with its host copy's description, a buffer's as
    // `crate::shadow` makes the copy of memory the GPU owns.
    if made == S_OK && !this.is_null() && !out.is_null() {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        if desc.dimension == BUFFER {
            let size = desc.width.next_multiple_of(1 << 16);
            crate::poolheap::member(
                object,
                address as usize,
                (address + desc.width) as usize,
                crate::poolheap::buffer_desc(size),
                Box::default(),
            );
        } else if let Some(title) = footprint(&desc) {
            let d = host_desc(&desc);
            // SAFETY: the description has the host layout (as in
            // `host_texture`).
            let plain = unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() };
            // (The title gives an object at an address no castable list.)
            let casts = if crate::formatviews::casting().is_some() {
                crate::formatviews::casts_for(d.format, d.flags, d.sample_count, &[])
            } else {
                Vec::new()
            };
            crate::poolheap::member(object, address as usize, (address + title.size) as usize, plain, casts.into_boxed_slice());
        }
    }
    // The title's own texture objects at addresses (not those `texture_at`
    // makes, which pass no device): placed views of their memory are
    // theirs ([`object_at`]).
    if made == S_OK && !this.is_null() && desc.dimension != BUFFER {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        ADDRESSED.lock().unwrap_or_else(|e| e.into_inner()).entry(address).or_default().push(object);
        object_changed(address);
        evented_from_creation(object as This, Creation::Address);
    }
    made
}

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
fn at_handle(handle: u64, desc: ResourceDesc, layout: u32, clear: *const c_void, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let (texture, rest) = match crate::mips::object_asked(handle, &words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest) => (texture, rest),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let resource = new_resource(desc, DEFAULT, 0, Backing::Handle(handle), COMMON, clear, &[]);
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest));
    let _ = resource.host.made.set((host, None));
    resource.host.host_written.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
static ADDRESSED: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A title texture whose memory starts at an address ([`textures_at`]).
pub(crate) struct AtAddress {
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there); a key only once the
    /// lock that found it is let go.
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    let at = |this: This, placed: bool| {
        let r = resource(this);
        let host = r.host.made.get().map(|(h, _)| h.clone());
        AtAddress { resource: this, placed, desc: r.desc, host }
    };
    // Kept for the run ([`PLACED_TEXTURES`]).
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &r)| r)
        .collect();
    let mut found: Vec<AtAddress> = placed.into_iter().map(|r| at(r as This, true)).collect();
    // Under the table's lock: a texture leaves it before it is freed.
    let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
    found.extend(addressed.get(&address).into_iter().flatten().map(|&r| at(r as This, false)));
    drop(addressed);
    found.retain(|t| fills(&t.desc));
    found
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&address) {
        return Some(ObjectAt::HostWritten);
    }
    ADDRESSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&address)
        .then_some(ObjectAt::Created)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let fed = r.host.made.get().map(|(h, _)| h.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) { "the title fills it" } else { "the host writes it" },
            if evented(this) { "from the title's events" } else { "not from the title's events" },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed); the textures for placed
    // views are kept for the run.
    if let Some(v) = viewed {
        let all = textures();
        if all.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        for &o in addressed.get(&address).into_iter().flatten().filter(|&&o| Some(o as This) != viewed) {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &p)| p)
        .collect();
    for p in placed.into_iter().filter(|&p| Some(p as This) != viewed) {
        let _ = write!(out, "; for placed views {}", one(p as This));
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): a staged view of a placed texture there
/// (`crate::descriptor::stage`) is made again at its next use.
fn object_changed(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture. Each spatial
/// extent halves down to 1. Array layers (including cube faces) stay fixed.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // Keep the other words intact, including ResourceDesc's padding. Word 7
    // packs DepthOrArraySize below MipLevels.
    let mut out = *desc;
    let width = u64::from(desc[4]) | (u64::from(desc[5]) << 32);
    let width = (width >> first.min(63)).max(1);
    out[4] = width as u32;
    out[5] = (width >> 32) as u32;
    out[6] = (desc[6] >> first.min(31)).max(1);
    let mut depth_or_array = desc[7] & 0xffff;
    if desc[0] == TEXTURE_3D {
        depth_or_array = (depth_or_array >> first.min(31)).max(1);
    }
    let levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX));
    out[7] = depth_or_array | (levels << 16);
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&d)?;
    Some(t.planes.first()?.layout.clone())
}

/// The description [`placed_host_texture`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d = host_desc(&d);
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    Some(unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() })
}

/// A host texture for a texture the title placed in memory, with the
/// resource description `desc` (words), made in the copy destination state.
pub(crate) fn placed_host_texture(desc: &[u32; 14]) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    const COPY_DEST: u32 = 0x400;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let mut bytes = 0;
    host_texture(&d, COPY_DEST, std::ptr::null(), None, 0, Some(&mut bytes)).map(|(t, _)| (t, bytes))
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address),
/// and so is its host texture once made.
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description), counted only in diagnostics builds.
#[cfg(feature = "diagnostics")]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if first == 0 || d.dimension == BUFFER {
        return placed_bytes(desc);
    }
    let whole = placed_bytes(desc)?;
    let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
        return Some(whole);
    };
    let bytes = t.planes[0].layout.bytes_from(first);
    Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC510) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [_, TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY, _, _, first, ..] => {
            first.min(15)
        }
        _ => 0,
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Count even on a thread-local hit.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if texture_at_cache::enabled() {
        texture_at_cache::lookup(address, &key, texture_at_table)
    } else {
        texture_at_table(address, &key)
    }
}

/// Look up or create the placed resource under the shared table's lock.
/// The description has already been canonicalized by [`placed_desc_key`].
fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = ADDRESSED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| evented(o as This) && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size)));
        if covered {
            resource(out).host.evented.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    let made = hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        crate::barriers::state_layout(state),
        clear,
        &[],
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Heap);
    }
    made
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    // An object at a loaded handle has no memory: the title's use of the
    // pointer faults at the instruction that names the reader (said here
    // first, counted).
    if let Backing::Handle(handle) = resource(this).backing {
        crate::mips::object_mapped(handle);
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(handle as *mut u8) };
        }
        return S_OK;
    }
    if !out.is_null() {
        // A buffer at a piece's address (`crate::pieces`): its system copy.
        let data = resource(this).data();
        let data = if resource(this).desc.dimension == BUFFER && crate::pieces::holds(data as u64, 1) {
            crate::pieces::readable(data as u64, resource(this).desc.width, crate::pieces::Reader::Map) as *mut u8
        } else {
            data
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
        // A texture's map opens (its Unmap is the event, `crate::texevents`).
        if resource(this).desc.dimension != BUFFER {
            crate::texevents::object_mapped(this);
        }
        // A read lock of a texture the GPU writes: answered with its
        // readback buffer (`crate::copyback::mapped`).
        if resource(this).desc.dimension != BUFFER
            && let Some(buffer) = crate::copyback::mapped(this, read, out)
        {
            // SAFETY: as above.
            unsafe { out.write(buffer) };
        }
    }
    S_OK
}
/// A texture's Unmap after a lock that may have written it is the title's
/// statement that its memory holds new contents (`crate::texevents`); the
/// written range is not used (the title passes none for textures).
extern "system" fn unmap(this: This, _sub: u32, _written: *const c_void) {
    if resource(this).desc.dimension != BUFFER && !matches!(resource(this).backing, Backing::Handle(_)) {
        crate::texevents::object_unmapped(this);
    }
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    // (An object at a loaded handle answers with the handle: no title code
    // left standing asks a loaded texture's object for it, and one not found
    // faults on the value.)
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 && !matches!(r.backing, Backing::Handle(_)) {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            Backing::Handle(_) => "at a loaded handle".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod placed_mip_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;

    fn volume(width: u32, height: u32, depth: u32) -> [u32; 14] {
        // RGBA8, implicit full chain, SW_64KB_S.
        [
            TEXTURE_3D, 0, 0, 0, width, 0, height, depth, 28, 1, 0, 0x109, 0, 0,
        ]
    }

    fn streamed(key: &[u32; 14], first: u32) -> D3D12_RESOURCE_DESC {
        let shape = crate::texevents::handle_shape(key, first).unwrap();
        let (base, held) = shape.levels();
        assert_eq!((base, held), (first, first));
        let words = placed_desc_from(key, base, shape.layout().desc.mips);
        placed_host_desc(&words).unwrap()
    }

    #[test]
    fn volume_upload_fills_exactly_the_rebased_depth() {
        let key = volume(64, 64, 32);
        let layout = placed_layout(&key).unwrap();
        let host = streamed(&key, 1);
        assert_eq!(host.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE3D);
        assert_eq!((host.Width, host.Height), (32, 32));
        assert_eq!((host.DepthOrArraySize, host.MipLevels), (16, 6));

        // The read still holds the full tiled image. Mark the first texel
        // in each source slice and detile into a simulated host footprint.
        let mut tiled = vec![0; layout.size as usize];
        for z in 0..layout.subresource_depth(1) {
            tiled[layout.offset(1, 0, 0, z).unwrap() as usize] = (z + 1) as u8;
        }
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: host.Format,
                Width: host.Width as u32,
                Height: host.Height,
                Depth: u32::from(host.DepthOrArraySize),
                RowPitch: 256,
            },
        };
        let part = crate::texture::Part {
            mip: 1,
            slice: 0,
            footprint,
            rows: host.Height,
        };
        let stride = 256 * host.Height as usize;
        let mut upload = vec![0; stride * usize::from(host.DepthOrArraySize)];
        assert!(crate::texture::detile_into(
            &layout,
            &tiled,
            upload.as_mut_ptr(),
            &[part]
        ));
        for (z, slice) in upload.chunks_exact(stride).enumerate() {
            assert_eq!(slice[0], (z + 1) as u8);
        }
    }

    #[test]
    fn retained_volume_levels_match_in_both_streaming_directions() {
        for key in [volume(61, 53, 31), volume(4, 4, 64), volume(64, 32, 3)] {
            let layout = placed_layout(&key).unwrap();
            let mips = layout.desc.mips;
            let extent = |host: &D3D12_RESOURCE_DESC, level: u32| {
                (
                    (host.Width >> level).max(1),
                    (host.Height >> level).max(1),
                    (u32::from(host.DepthOrArraySize) >> level).max(1),
                )
            };
            for (before, after) in [(0, 1), (1, 3), (3, 1), (1, 0), (0, mips - 1)] {
                let from = streamed(&key, before);
                let to = streamed(&key, after);
                assert_eq!(u32::from(to.MipLevels), mips - after);
                for level in before.max(after)..mips {
                    let mip = &layout.mips[level as usize];
                    let expected = (u64::from(mip.width), mip.height, mip.depth);
                    assert_eq!(extent(&from, level - before), expected);
                    assert_eq!(extent(&to, level - after), expected);
                }
            }
        }
    }

    #[test]
    fn explicit_full_chain_and_array_layers_survive_rebasing() {
        for (dimension, height, layers) in [(2, 1, 7), (3, 32, 12), (TEXTURE_3D, 32, 15)] {
            let packed = (7 << 16) | layers;
            let key = [dimension, 0, 0, 0, 64, 0, height, packed, 28, 1, 0, 1, 0, 0];
            assert_eq!(placed_desc_from(&key, 0, 7), key);
            let host = streamed(&key, 3);
            let expected = if dimension == TEXTURE_3D { 1 } else { layers };
            assert_eq!(u32::from(host.DepthOrArraySize), expected);
            assert_eq!(
                (host.Width, host.Height, host.MipLevels),
                (8, (height >> 3).max(1), 4)
            );
        }
    }
}
