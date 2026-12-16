//! DLSS-G bidirectional distortion field for a rotation about the camera center.
//! Adapted from tomk134/vodka-fw, fw4 (02792df2492a711c77b4903384f251dcb30741f6).
//! With no translation, the two clip transforms give both mappings directly at
//! any depth. There is no depth SRV, inverse search or per-frame descriptor edit.

use std::mem::ManuallyDrop;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use super::{View, to_f32_16, transition};
use crate::host;

pub(crate) const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

// Streamline v2.14.16 ProgrammingGuideDLSS_G sections 5.1 and 5.4 specify
// signed offsets in normalized UV space. Follow the SDK's UV example directly.
// Whether the plugin also applies mvecScale to this input at non-unit scales is
// an open question in NVIDIA-RTX/Streamline#63.
const SOURCE: &str = r#"
cbuffer Constants : register(b0) {
    row_major float4x4 target_to_rendered;
    row_major float4x4 rendered_to_target;
    uint2 size;
    uint identity;
    uint padding;
};
RWTexture2D<float4> field : register(u0);

float2 offsetUV(float4 clip, float2 uv) {
    return (clip.xy / clip.w) * float2(0.5, -0.5) + 0.5 - uv;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= size.x || id.y >= size.y) return;
    if (identity != 0u) {
        field[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(size);
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    float2 rg = offsetUV(mul(clip, target_to_rendered), uv);
    float2 ba = offsetUV(mul(clip, rendered_to_target), uv);
    field[id.xy] = float4(rg, ba);
}
"#;

#[repr(C)]
struct Constants {
    target_to_rendered: [f32; 16],
    rendered_to_target: [f32; 16],
    size: [u32; 2],
    identity: u32,
    padding: u32,
}

const WORDS: u32 = (size_of::<Constants>() / 4) as u32;

fn projection(from: &View, to: &View) -> Option<[f32; 16]> {
    let m = to_f32_16(&from.clip_to_clip_of(to));
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    // w is affine over the screen. With positive w the extrema of x/w
    // and y/w also lie at corners. Reject a pole or an FP16 overflow for
    // the entire frame instead of making individual texels inconsistent.
    for x in [-1.0_f32, 1.0] {
        for y in [-1.0_f32, 1.0] {
            let component = |i: usize| x * m[i] + y * m[i + 4] + m[i + 12];
            let w = component(3);
            if !w.is_finite()
                || w <= 1e-6
                || ![0, 1]
                    .into_iter()
                    .all(|i| (component(i) / w).abs() <= 65504.0)
            {
                return None;
            }
        }
    }
    Some(m)
}

fn constants(
    rendered: &View,
    target: &View,
    size: [u32; 2],
    mvec_scale: [f32; 2],
) -> Option<Constants> {
    if rendered.to_world[3] != target.to_world[3]
        || rendered.to_clip != target.to_clip
        || rendered.from_clip != target.from_clip
        || !mvec_scale.into_iter().all(f32::is_normal)
    {
        return None;
    }
    Some(Constants {
        target_to_rendered: projection(target, rendered)?,
        rendered_to_target: projection(rendered, target)?,
        size,
        identity: u32::from(rendered.to_world == target.to_world),
        padding: 0,
    })
}

fn field_size(window: [u32; 2]) -> Option<[u32; 2]> {
    window
        .iter()
        .all(|n| (1..=D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION).contains(n))
        .then(|| window.map(|n| n.div_ceil(2)))
}

/// Each presenter owns a texture and its immutable descriptor. The same
/// graphics queue writes it each frame after the preceding Present. Each
/// recorded list keeps a clone until its fence passes, including on resize.
#[derive(Clone)]
pub(crate) struct Field {
    pub(crate) texture: ID3D12Resource,
    pub(crate) size: [u32; 2],
    heap: ID3D12DescriptorHeap,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

impl Field {
    pub(crate) fn ensure(
        slot: &mut Option<Self>,
        device: &ID3D12Device,
        window: [u32; 2],
    ) -> Result<(), String> {
        let size = field_size(window).ok_or_else(|| format!("invalid window {window:?}"))?;
        if slot.as_ref().is_some_and(|field| field.size == size) {
            return Ok(());
        }
        *slot = Some(Self::new(device, size)?);
        Ok(())
    }

    fn new(device: &ID3D12Device, size: [u32; 2]) -> Result<Self, String> {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: FORMAT,
            ..Default::default()
        };
        // SAFETY: the output buffer is the format support structure of the requested size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .map_err(|e| format!("query RGBA16F support: {e}"))?;
        if !support.Support1.contains(
            D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        ) || !support
            .Support2
            .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
        {
            return Err("RGBA16F field sampling or typed stores unsupported".into());
        }

        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            ..Default::default()
        };
        let table = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let root = host::root_signature_from_params(
            device,
            &[host::root_param_constants(0, WORDS), table],
        )
        .map_err(|e| format!("field root signature: {e}"))?;
        let code = host::compile(SOURCE, s!("main"), s!("cs_5_1"))
            .map_err(|e| format!("field shader: {e}"))?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        // SAFETY: the shader and signature are live for the call.
        let pipeline = unsafe { device.CreateComputePipelineState(&desc) };
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        let pipeline = pipeline.map_err(|e| format!("field pipeline: {e}"))?;

        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: a single-sampled, typed texture and a private shader-visible
        // heap. The one descriptor matches the texture and is written only here.
        unsafe {
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    REST,
                    None,
                    &mut texture,
                )
                .map_err(|e| format!("field texture {size:?}: {e}"))?;
            let texture = texture.ok_or("missing field texture")?;
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &props, &texture);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("field descriptor heap: {e}"))?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: FORMAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV::default(),
                },
            };
            device.CreateUnorderedAccessView(
                &texture,
                None,
                Some(&uav),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            Ok(Self {
                texture,
                size,
                heap,
                root,
                pipeline,
            })
        }
    }

    /// Only tag a field when this returns true. Invalid input records no commands.
    pub(crate) fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        rendered: &View,
        target: &View,
        mvec_scale: [f32; 2],
    ) -> bool {
        let Some(cb) = constants(rendered, target, self.size, mvec_scale) else {
            return false;
        };
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        // SAFETY: the presenter's open list and live, immutable views. Root
        // constants are copied by value. The resource returns to its tagged state.
        unsafe {
            list.ResourceBarrier(&[transition(&self.texture, REST, uav)]);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRoot32BitConstants(0, WORDS, (&raw const cb).cast(), 0);
            list.SetComputeRootDescriptorTable(1, self.heap.GetGPUDescriptorHandleForHeapStart());
            list.SetPipelineState(&self.pipeline);
            list.Dispatch(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
            list.ResourceBarrier(&[transition(&self.texture, uav, REST)]);
        }
        true
    }
}

#[cfg(test)]
mod tests;
