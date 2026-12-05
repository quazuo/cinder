#version 450

#include "utils/bindless.glsl"
#include "utils/ubo.glsl"

layout (location = 0) in vec2 texCoords;

layout (location = 0) out vec4 outColor;

layout (push_constant) uniform PushResourceIDs {
    uint general_ubo_id;
    uint g_depth_tex_id;
    uint g_normal_tex_id;
    uint g_pos_tex_id;
} constants;

layout (set = BINDLESS_SET, binding = BINDLESS_UBO_BINDING) uniform UniformBufferObject {
    WindowRes window;
    Matrices matrices;
    LightData light;
    MiscData misc;
} ubos[];

#define GENERAL_UBO ubos[constants.general_ubo_id]

#define KERNEL_SIZE 32

const vec3 ssao_kernel[KERNEL_SIZE] = vec3[KERNEL_SIZE](
    vec3( 0.0497709,   -0.0447092,   0.0499634),
    vec3( 0.0145746,    0.0165311,   0.00223862),
    vec3(-0.0406477,   -0.0193748,   0.0319336),
    vec3( 0.0137781,   -0.091582,    0.0409242),
    vec3( 0.055989,     0.0597915,   0.0576589),
    vec3( 0.0922659,    0.0442787,   0.0154511),
    vec3(-0.00203926,  -0.054402,    0.066735),
    vec3(-0.00033053,  -0.000187337, 0.000369319),
    vec3( 0.0500445,   -0.0466499,   0.0253849),
    vec3( 0.0381279,    0.0314015,   0.032868),
    vec3(-0.0318827,    0.0204588,   0.0225149),
    vec3( 0.0557025,   -0.0369742,   0.0544923),
    vec3( 0.0573717,   -0.0225403,   0.0755416),
    vec3(-0.0160901,   -0.00376843,  0.0554733),
    vec3(-0.0250329,   -0.024829,    0.0249512),
    vec3(-0.0336879,    0.0213913,   0.0254024),
    vec3(-0.0175298,    0.0143856,   0.00534829),
    vec3( 0.0733586,    0.112052,    0.0110145),
    vec3(-0.0440559,   -0.0902836,   0.083683),
    vec3(-0.0832772,   -0.00168341,  0.0849867),
    vec3(-0.0104057,   -0.0328669,   0.019273),
    vec3( 0.00321131,  -0.00488206,  0.00416381),
    vec3(-0.00738321,  -0.0658346,   0.067398),
    vec3( 0.0941413,   -0.00799846,  0.14335),
    vec3( 0.0768329,    0.126968,    0.106999),
    vec3( 0.000392719,  0.000449695, 0.00030161),
    vec3(-0.104793,     0.0654448,   0.101737),
    vec3(-0.00445152,  -0.119638,    0.161901),
    vec3(-0.0745526,    0.0344493,   0.224138),
    vec3(-0.0027583,    0.00307776,  0.00292255),
    vec3(-0.108512,     0.142337,    0.166435),
    vec3( 0.046882,     0.103636,    0.0595757)
);

void main() {
    const float radius = 0.2;

    vec3 normal = normalize(texture(bindless_samplers[constants.g_normal_tex_id], texCoords).xyz);
    vec3 frag_pos = texture(bindless_samplers[constants.g_pos_tex_id], texCoords).xyz;

    normal.y *= -1;
    frag_pos.y *= -1;

    const vec2 noise_scale = vec2(GENERAL_UBO.window.width, GENERAL_UBO.window.height) / 4.0;
    vec3 random_vec = vec3(1.0); // texture(noiseSampler, texCoords * noise_scale).xyz;
    random_vec = normalize(random_vec);

    vec3 tangent = normalize(random_vec - normal * dot(random_vec, normal)); // gramm-schmidt
    vec3 bitangent = cross(normal, tangent);
    mat3 tbn = mat3(tangent, bitangent, normal);

    float occlusion = 0.0;
    for (int i = 0; i < KERNEL_SIZE; i++) {
        vec3 sample_vec = tbn * ssao_kernel[i];
        vec3 sample_view_pos = frag_pos + sample_vec * radius;

        vec4 sample_clip_pos = GENERAL_UBO.matrices.proj * vec4(sample_view_pos, 1.0);
        sample_clip_pos.xyz /= sample_clip_pos.w;
        sample_clip_pos.xyz = sample_clip_pos.xyz * 0.5 + 0.5;

        float sample_depth = texture(bindless_samplers[constants.g_pos_tex_id], sample_clip_pos.xy).z;

        float range_check = smoothstep(0.0, 1.0, radius / abs(frag_pos.z - sample_depth));

        const float bias = 0.025;
        occlusion += (sample_depth >= sample_view_pos.z + bias) ? range_check : 0.0;
    }

    occlusion /= KERNEL_SIZE;

    outColor = vec4(vec3(1.0 - occlusion), 1.0);
}
