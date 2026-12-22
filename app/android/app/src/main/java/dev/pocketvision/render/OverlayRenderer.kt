package dev.pocketvision.render

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.os.SystemClock
import dev.pocketvision.core.Classes
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

enum class OverlayMode(val id: Int) { DEPTH(0), SEGMENTATION(1), FLOOR(2) }

/**
 * Draws the model outputs over the camera preview. All per-pixel work happens in the fragment
 * shader: depth colormap (turbo), class palette, walkable-floor tint, blending, and bilinear
 * upsampling of the stride-4 outputs. The CPU only copies the small output maps (e.g. 64x64).
 *
 * Thread model: submit() is called from the inference thread and copies into a back buffer;
 * the GL thread swaps and uploads on the next frame. No allocation after the first frame.
 */
class OverlayRenderer(private val onDrawn: (frameStartNanos: Long, drawnNanos: Long) -> Unit) : GLSurfaceView.Renderer {
    @Volatile var mode: OverlayMode = OverlayMode.DEPTH
    @Volatile var alpha: Float = 0.6f
    @Volatile var floorWarning: Boolean = false

    private val lock = Any()
    private var w = 0
    private var h = 0
    private var backDepth = ByteArray(0)
    private var backSeg = ByteArray(0)
    private var backStart = 0L
    private var dirty = false
    private var depthBuf: ByteBuffer = ByteBuffer.allocateDirect(1)
    private var segBuf: ByteBuffer = ByteBuffer.allocateDirect(1)
    private var texW = 0
    private var texH = 0
    private var halfW = 1f
    private var halfH = 1f

    private var program = 0
    private val tex = IntArray(2)
    private var vbo = 0
    private var uMode = 0
    private var uAlpha = 0
    private var uWarn = 0
    private var uScale = 0
    private var uPalette = 0

    /** Normalised quad half-size in NDC so the overlay lands exactly on the model's crop. */
    fun setCrop(halfWidth: Float, halfHeight: Float) {
        halfW = halfWidth
        halfH = halfHeight
    }

    /**
     * Copy model outputs for drawing. Depth is normalised to 8 bits with a robust range so the
     * colormap is stable frame to frame (near = warm).
     */
    fun submit(depth: FloatArray, seg: ByteArray, width: Int, height: Int, frameStartNanos: Long) {
        synchronized(lock) {
            if (backDepth.size != width * height) {
                backDepth = ByteArray(width * height)
                backSeg = ByteArray(width * height)
            }
            var lo = Float.MAX_VALUE
            var hi = -Float.MAX_VALUE
            for (v in depth) {
                if (v < lo) lo = v
                if (v > hi) hi = v
            }
            val range = if (hi - lo < 1e-6f) 1f else hi - lo
            for (i in depth.indices) backDepth[i] = (((depth[i] - lo) / range) * 255f).toInt().coerceIn(0, 255).toByte()
            System.arraycopy(seg, 0, backSeg, 0, seg.size)
            w = width
            h = height
            backStart = frameStartNanos
            dirty = true
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0f, 0f, 0f, 0f)
        program = link(VERTEX, FRAGMENT)
        uMode = GLES30.glGetUniformLocation(program, "uMode")
        uAlpha = GLES30.glGetUniformLocation(program, "uAlpha")
        uWarn = GLES30.glGetUniformLocation(program, "uWarn")
        uScale = GLES30.glGetUniformLocation(program, "uScale")
        uPalette = GLES30.glGetUniformLocation(program, "uPalette")
        GLES30.glGenTextures(2, tex, 0)
        for ((i, filter) in listOf(GLES30.GL_LINEAR, GLES30.GL_NEAREST).withIndex()) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex[i])
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, filter)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, filter)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        }
        val quad = floatArrayOf(-1f, -1f, 0f, 1f, 1f, -1f, 1f, 1f, -1f, 1f, 0f, 0f, 1f, 1f, 1f, 0f)
        val vb = ByteBuffer.allocateDirect(quad.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(quad)
        vb.position(0)
        val ids = IntArray(1)
        GLES30.glGenBuffers(1, ids, 0)
        vbo = ids[0]
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, quad.size * 4, vb, GLES30.GL_STATIC_DRAW)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES30.glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        var start = 0L
        synchronized(lock) {
            if (dirty) {
                if (texW != w || texH != h) {
                    depthBuf = ByteBuffer.allocateDirect(w * h)
                    segBuf = ByteBuffer.allocateDirect(w * h)
                }
                depthBuf.position(0); depthBuf.put(backDepth, 0, w * h); depthBuf.position(0)
                segBuf.position(0); segBuf.put(backSeg, 0, w * h); segBuf.position(0)
                upload(tex[0], depthBuf, w, h, texW != w || texH != h)
                upload(tex[1], segBuf, w, h, texW != w || texH != h)
                texW = w; texH = h
                start = backStart
                dirty = false
            }
        }
        if (texW == 0) return
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        GLES30.glUseProgram(program)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uDepth"), 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uSeg"), 1)
        GLES30.glUniform1i(uMode, mode.id)
        GLES30.glUniform1f(uAlpha, alpha)
        GLES30.glUniform1f(uWarn, if (floorWarning) 1f else 0f)
        GLES30.glUniform2f(uScale, halfW, halfH)
        GLES30.glUniform3fv(uPalette, Classes.COUNT, PALETTE_F, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex[0])
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex[1])
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, 8)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        if (start != 0L) {
            GLES30.glFinish() // so "drawn" means drawn; costs little at this size
            onDrawn(start, SystemClock.elapsedRealtimeNanos())
        }
    }

    private fun upload(id: Int, data: ByteBuffer, width: Int, height: Int, realloc: Boolean) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, id)
        if (realloc) {
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R8, width, height, 0, GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, data)
        } else {
            GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, width, height, GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, data)
        }
    }

    companion object {
        private val PALETTE_F = FloatArray(Classes.COUNT * 3) { Classes.PALETTE[it] / 255f }

        private const val VERTEX = """#version 300 es
            layout(location = 0) in vec2 aPos;
            layout(location = 1) in vec2 aUv;
            uniform vec2 uScale;
            out vec2 vUv;
            void main() { vUv = aUv; gl_Position = vec4(aPos * uScale, 0.0, 1.0); }
        """

        private const val FRAGMENT = """#version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform sampler2D uDepth;
            uniform sampler2D uSeg;
            uniform int uMode;
            uniform float uAlpha;
            uniform float uWarn;
            uniform vec3 uPalette[12];
            out vec4 fragColor;

            vec3 turbo(float x) {
                const vec4 r4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
                const vec4 g4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
                const vec4 b4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
                const vec2 r2 = vec2(-152.94239396, 59.28637943);
                const vec2 g2 = vec2(4.27729857, 2.82956604);
                const vec2 b2 = vec2(-89.90310912, 27.34824973);
                x = clamp(x, 0.0, 1.0);
                vec4 v4 = vec4(1.0, x, x * x, x * x * x);
                vec2 v2 = v4.zw * v4.z;
                return vec3(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2));
            }

            void main() {
                int cls = int(texture(uSeg, vUv).r * 255.0 + 0.5);
                cls = clamp(cls, 0, 11);
                bool floorPx = cls == 0;
                if (uMode == 0) {
                    // disparity: larger = nearer = warmer
                    fragColor = vec4(turbo(texture(uDepth, vUv).r), uAlpha);
                } else if (uMode == 1) {
                    fragColor = vec4(uPalette[cls], uAlpha);
                } else {
                    // Walkable floor: green floor, red tint when the floor ahead ends.
                    vec3 c = mix(vec3(0.30, 0.69, 0.31), vec3(0.86, 0.24, 0.24), uWarn);
                    fragColor = floorPx ? vec4(c, uAlpha) : vec4(0.0);
                }
            }
        """

        private fun compile(type: Int, src: String): Int {
            val s = GLES30.glCreateShader(type)
            GLES30.glShaderSource(s, src)
            GLES30.glCompileShader(s)
            val ok = IntArray(1)
            GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { "shader compile failed: " + GLES30.glGetShaderInfoLog(s) }
            return s
        }

        private fun link(vs: String, fs: String): Int {
            val p = GLES30.glCreateProgram()
            GLES30.glAttachShader(p, compile(GLES30.GL_VERTEX_SHADER, vs))
            GLES30.glAttachShader(p, compile(GLES30.GL_FRAGMENT_SHADER, fs))
            GLES30.glLinkProgram(p)
            val ok = IntArray(1)
            GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0)
            check(ok[0] != 0) { "program link failed: " + GLES30.glGetProgramInfoLog(p) }
            return p
        }
    }
}
