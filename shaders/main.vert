#version 450

#include "utils/bindless.glsl"
#include "utils/ubo.glsl"

layout (location = 0) in vec3 inPosition;
layout (location = 1) in vec2 inTexCoord;
layout (location = 2) in vec3 inNormal;
layout (location = 3) in vec3 inTangent;
layout (location = 4) in vec3 inBitangent;
layout (location = 5) in mat4 inInstanceTransform;

layout (location = 0) out vec4 worldPosition;
layout (location = 1) out vec2 fragTexCoord;
layout (location = 2) out mat3 TBN;

layout (push_constant) uniform PushResourceIDs {
    uint general_ubo_id;
    uint mesh_desc_ubo_id;
    uint ssao_tex_id;
    uint shadowmap_id;
} constants;

layout (set = BINDLESS_SET, binding = BINDLESS_UBO_BINDING) uniform UniformBufferObject {
    WindowRes window;
    Matrices matrices;
    LightData light;
    MiscData misc;
} ubos[];

#define GENERAL_UBO ubos[constants.general_ubo_id]

void main() {
    const mat4 model = GENERAL_UBO.matrices.model * inInstanceTransform;
    const mat4 mvp = GENERAL_UBO.matrices.proj * GENERAL_UBO.matrices.view * model;

    gl_Position = mvp * vec4(inPosition, 1.0);

    worldPosition = model * vec4(inPosition, 1.0);
    fragTexCoord = inTexCoord;

    const mat3 normal_matrix = transpose(inverse(mat3(model)));
    const vec3 T = normalize(normal_matrix * inTangent);
    const vec3 B = normalize(normal_matrix * inBitangent);
    const vec3 N = normalize(normal_matrix * inNormal);
    TBN = mat3(T, B, N);
}