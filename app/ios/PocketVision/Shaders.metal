#include <metal_stdlib>
using namespace metal;

// Same overlay as the Android GLSL shader: turbo depth colormap, class palette, walkable-floor tint.
struct Uniforms {
    float2 scale;   // quad half-size in NDC so the overlay lands on the model's centre crop
    float alpha;
    float warn;
    int mode;       // 0 depth, 1 classes, 2 floor
};

struct VOut {
    float4 pos [[position]];
    float2 uv;
};

vertex VOut overlay_vertex(uint vid [[vertex_id]], constant Uniforms &u [[buffer(0)]]) {
    const float2 p[4] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };
    const float2 t[4] = { float2(0, 1), float2(1, 1), float2(0, 0), float2(1, 0) };
    VOut o;
    o.pos = float4(p[vid] * u.scale, 0, 1);
    o.uv = t[vid];
    return o;
}

static float3 turbo(float x) {
    const float4 r4 = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const float4 g4 = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const float4 b4 = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const float2 r2 = float2(-152.94239396, 59.28637943);
    const float2 g2 = float2(4.27729857, 2.82956604);
    const float2 b2 = float2(-89.90310912, 27.34824973);
    x = clamp(x, 0.0, 1.0);
    float4 v4 = float4(1.0, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return float3(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2));
}

constant float3 palette[12] = {
    float3(76, 175, 80) / 255.0, float3(158, 158, 158) / 255.0, float3(224, 224, 224) / 255.0,
    float3(121, 85, 72) / 255.0, float3(3, 169, 244) / 255.0, float3(255, 152, 0) / 255.0,
    float3(255, 235, 59) / 255.0, float3(156, 39, 176) / 255.0, float3(233, 30, 99) / 255.0,
    float3(244, 67, 54) / 255.0, float3(0, 188, 212) / 255.0, float3(96, 125, 139) / 255.0,
};

fragment float4 overlay_fragment(VOut in [[stage_in]],
                                 texture2d<float> depth [[texture(0)]],
                                 texture2d<float> seg [[texture(1)]],
                                 constant Uniforms &u [[buffer(0)]]) {
    constexpr sampler lin(filter::linear, address::clamp_to_edge);
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    int cls = clamp(int(seg.sample(nearest, in.uv).r * 255.0 + 0.5), 0, 11);
    float3 c;
    if (u.mode == 0) {
        c = turbo(depth.sample(lin, in.uv).r);           // disparity: near = warm
    } else if (u.mode == 1) {
        c = palette[cls];
    } else {
        if (cls != 0) { return float4(0); }
        c = mix(float3(0.30, 0.69, 0.31), float3(0.86, 0.24, 0.24), u.warn);
    }
    return float4(c * u.alpha, u.alpha);                  // premultiplied for the transparent layer
}
