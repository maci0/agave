// Fused SiLU-multiply: o[i] = silu(a[i]) * b[i]

struct Params {
    n: u32,
    elem_offset: u32,
    _pad2: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + params.elem_offset;
    if (i >= params.n) {
        return;
    }
    let x = a[i];
    o[i] = (x / (1.0 + exp(-x))) * b[i];
}
