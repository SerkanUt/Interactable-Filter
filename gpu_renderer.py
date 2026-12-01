import glfw
import moderngl
import numpy as np

EFFECT_IDS = {"invert": 0, "thermal": 1, "edges": 2, "sandevistan": 3}

PALETTE_BGR = [(160, 40, 90), (220, 80, 40), (240, 150, 70), (230, 210, 60), (190, 235, 120)]
TINT_BGR = (90, 140, 30)

VERTEX_SHADER = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = vec2(in_pos.x * 0.5 + 0.5, 0.5 - in_pos.y * 0.5);
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_cam;
uniform sampler2D u_frozen;
uniform sampler2D u_conf;
uniform sampler2D u_hud;
uniform sampler2DArray u_trail;

uniform vec2 u_res;
uniform vec2 u_corners[4];
uniform int u_effect;
uniform bool u_freeze;
uniform int u_head;
uniform int u_count;
uniform int u_trail_len;
uniform vec3 u_palette[5];
uniform vec3 u_tint;

in vec2 v_uv;
out vec4 f_color;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

vec3 jet(float x) {
    return clamp(vec3(1.5) - abs(4.0 * x - vec3(3.0, 2.0, 1.0)), 0.0, 1.0);
}

vec3 ramp(float t) {
    float pos = clamp(t, 0.0, 1.0) * 4.0;
    int i = min(int(pos), 3);
    return mix(u_palette[i], u_palette[i + 1], pos - float(i));
}

float polygon_mask(vec2 p) {
    bool inside = false;
    float dmin = 1e9;
    for (int i = 0; i < 4; i++) {
        vec2 a = u_corners[i];
        vec2 b = u_corners[(i + 1) % 4];
        if (((a.y > p.y) != (b.y > p.y)) &&
            (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)) {
            inside = !inside;
        }
        vec2 pa = p - a, ba = b - a;
        float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
        dmin = min(dmin, length(pa - ba * h));
    }
    return clamp((inside ? dmin : -dmin) + 0.5, 0.0, 1.0);
}

vec3 fx_edges(vec2 uv) {
    vec2 t = 1.0 / u_res;
    float s[9];
    int n = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            s[n++] = luma(textureLod(u_cam, uv + vec2(x, y) * t, 0.6).rgb);
    float gx = (s[2] + 2.0 * s[5] + s[8]) - (s[0] + 2.0 * s[3] + s[6]);
    float gy = (s[6] + 2.0 * s[7] + s[8]) - (s[0] + 2.0 * s[1] + s[2]);
    return vec3(smoothstep(0.35, 0.5, length(vec2(gx, gy))));
}

vec3 fx_sandevistan(vec2 uv, vec3 live) {
    vec3 bg = textureLod(u_cam, uv, 1.5).rgb;
    bg = (floor(bg * 4.0) + 0.5) / 4.0;
    vec3 col = mix(bg, u_tint, 0.4);

    for (int k = 0; k < u_count; k++) {
        int layer = (u_head - k + u_trail_len) % u_trail_len;
        vec2 s = texture(u_trail, vec3(uv, float(layer))).rg;
        if (s.r > 0.5) {
            float t = (u_count > 1) ? 1.0 - float(k) / float(u_count - 1) : 1.0;
            float wide = textureLod(u_trail, vec3(uv, float(layer)), 3.0).r;
            float near = textureLod(u_trail, vec3(uv, float(layer)), 1.0).r;
            float bevel = smoothstep(0.5, 1.0, wide);
            float rim = 1.0 - smoothstep(0.55, 0.9, near);
            float shade = 0.35 + 0.55 * bevel + 0.1 * s.g;
            col = ramp(t) * shade * (1.0 - 0.75 * rim);
            break;
        }
    }

    float a = smoothstep(0.3, 0.7, texture(u_conf, uv).r);
    return mix(col, live, a);
}

void main() {
    vec2 uv = v_uv;
    vec3 live = texture(u_cam, uv).rgb;

    vec3 fx;
    if (u_effect == 0)      fx = 1.0 - live;
    else if (u_effect == 1) fx = jet(luma(live));
    else if (u_effect == 2) fx = fx_edges(uv);
    else                    fx = fx_sandevistan(uv, live);

    vec3 outside = u_freeze ? texture(u_frozen, uv).rgb : live;
    vec3 col = mix(outside, fx, polygon_mask(uv * u_res));

    vec4 hud = texture(u_hud, uv);
    f_color = vec4(mix(col, hud.rgb, hud.a), 1.0);
}
"""


def _rgb01(bgr):
    return (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)


class GPURenderer:

    def __init__(self, ctx, size=(1280, 720), proc_size=(640, 360), trail_len=14):
        self.ctx = ctx
        self.size = size
        self.proc_size = proc_size
        self.trail_len = trail_len
        self.head = -1
        self.count = 0

        w, h = size
        pw, ph = proc_size
        mip = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        self.cam = ctx.texture(size, 3, alignment=1)
        self.cam.swizzle = 'BGR1'
        self.cam.filter = mip
        self.cam.repeat_x = self.cam.repeat_y = False

        self.frozen = ctx.texture(size, 3, alignment=1)
        self.frozen.swizzle = 'BGR1'
        self.frozen.repeat_x = self.frozen.repeat_y = False

        self.conf = ctx.texture(proc_size, 1, alignment=1)
        self.conf.repeat_x = self.conf.repeat_y = False

        self.hud = ctx.texture(size, 4, alignment=1)
        self.hud.swizzle = 'BGRA'
        self.hud.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.trail = ctx.texture_array((pw, ph, trail_len), 2, alignment=1)
        self.trail.filter = mip
        self.trail.repeat_x = self.trail.repeat_y = False

        self.cam.write(bytes(w * h * 3))
        self.cam.build_mipmaps()
        self.frozen.write(bytes(w * h * 3))
        self.conf.write(bytes(pw * ph))
        self.hud.write(bytes(w * h * 4))
        self.trail.write(bytes(pw * ph * 2 * trail_len))
        self.trail.build_mipmaps()

        self.prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4')
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, '2f', 'in_pos')])

        units = {'u_cam': 0, 'u_frozen': 1, 'u_conf': 2, 'u_hud': 3, 'u_trail': 4}
        for name, unit in units.items():
            self.prog[name].value = unit
        self.prog['u_res'].value = (float(w), float(h))
        self.prog['u_trail_len'].value = trail_len
        self.prog['u_palette'].write(np.array([_rgb01(c) for c in PALETTE_BGR], dtype='f4').tobytes())
        self.prog['u_tint'].value = _rgb01(TINT_BGR)

    def upload_frame(self, frame_bgr):
        self.cam.write(np.ascontiguousarray(frame_bgr))
        self.cam.build_mipmaps()

    def upload_conf(self, conf_u8):
        self.conf.write(np.ascontiguousarray(conf_u8))

    def set_frozen(self, frame_bgr):
        self.frozen.write(np.ascontiguousarray(frame_bgr))

    def upload_hud(self, hud_bgra):
        self.hud.write(np.ascontiguousarray(hud_bgra))

    def push_echo(self, layer_rg):
        pw, ph = self.proc_size
        self.head = (self.head + 1) % self.trail_len
        self.trail.write(np.ascontiguousarray(layer_rg), viewport=(0, 0, self.head, pw, ph, 1))
        self.trail.build_mipmaps()
        self.count = min(self.count + 1, self.trail_len)

    def pop_oldest_echo(self):
        self.count = max(self.count - 1, 0)

    def clear_trail(self):
        self.count = 0

    def render(self, corners, effect_name, freeze, fbo, viewport):
        fbo.use()
        self.ctx.viewport = viewport
        self.prog['u_corners'].write(np.array(corners, dtype='f4').reshape(4, 2).tobytes())
        self.prog['u_effect'].value = EFFECT_IDS[effect_name]
        self.prog['u_freeze'].value = bool(freeze)
        self.prog['u_head'].value = max(self.head, 0)
        self.prog['u_count'].value = self.count
        self.cam.use(0)
        self.frozen.use(1)
        self.conf.use(2)
        self.hud.use(3)
        self.trail.use(4)
        self.vao.render(moderngl.TRIANGLE_STRIP)


class Window:

    def __init__(self, width, height, title):
        if not glfw.init():
            raise RuntimeError("Could not initialise glfw")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.RESIZABLE, False)
        self.handle = glfw.create_window(width, height, title, None, None)
        if not self.handle:
            glfw.terminate()
            raise RuntimeError("Could not create window")
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1)
        self.ctx = moderngl.create_context()
        self.keys = []
        glfw.set_key_callback(self.handle, self._on_key)

    def _on_key(self, _win, key, _scancode, action, _mods):
        if action == glfw.PRESS:
            self.keys.append(key)

    def poll_keys(self):
        glfw.poll_events()
        keys, self.keys = self.keys, []
        return keys

    def should_close(self):
        return glfw.window_should_close(self.handle)

    def viewport(self):
        fw, fh = glfw.get_framebuffer_size(self.handle)
        return (0, 0, fw, fh)

    def swap(self):
        glfw.swap_buffers(self.handle)

    def close(self):
        glfw.terminate()
