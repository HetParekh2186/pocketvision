package dev.pocketvision.ml

import java.nio.ByteBuffer

/**
 * Centre-crop + resize an RGBA_8888 camera plane into the model's float input buffer.
 *
 * Bilinear sampling with precomputed source offsets/weights: no allocation per frame. The crop is
 * the centre square-ish region matching the model aspect, so the overlay maps back with a single
 * scale + offset (see OverlayRenderer.setCrop).
 * Moving this to a GPU shader is a stage-6 tuning step; on recent phones it is ~1 ms at 256x256.
 */
class Preprocessor(private val outW: Int, private val outH: Int) {
    private var srcW = -1
    private var srcH = -1
    private var srcStride = -1
    private var rotation = -1
    private val x0 = IntArray(outW * outH)
    private val x1 = IntArray(outW * outH)
    private val fx = FloatArray(outW * outH)
    private val y0 = IntArray(outW * outH)
    private val y1 = IntArray(outW * outH)
    private val fy = FloatArray(outW * outH)

    /** Fraction of the (rotated) frame covered by the crop, for overlay alignment. */
    var cropFracW = 1f
        private set
    var cropFracH = 1f
        private set

    private fun prepare(w: Int, h: Int, stride: Int, rot: Int) {
        if (w == srcW && h == srcH && stride == srcStride && rot == rotation) return
        srcW = w; srcH = h; srcStride = stride; rotation = rot
        // Work in the upright (rotated) frame; map back to sensor coordinates per sample.
        val uprightW = if (rot % 180 == 0) w else h
        val uprightH = if (rot % 180 == 0) h else w
        val targetAspect = outW.toFloat() / outH
        var cw = uprightW.toFloat()
        var ch = cw / targetAspect
        if (ch > uprightH) { ch = uprightH.toFloat(); cw = ch * targetAspect }
        cropFracW = cw / uprightW
        cropFracH = ch / uprightH
        val left = (uprightW - cw) / 2f
        val top = (uprightH - ch) / 2f
        for (oy in 0 until outH) for (ox in 0 until outW) {
            val ux = left + (ox + 0.5f) * cw / outW - 0.5f
            val uy = top + (oy + 0.5f) * ch / outH - 0.5f
            // upright -> sensor coordinates
            val (sx, sy) = when (rot) {
                90 -> uy to (h - 1 - ux)
                180 -> (w - 1 - ux) to (h - 1 - uy)
                270 -> (w - 1 - uy) to ux
                else -> ux to uy
            }
            val i = oy * outW + ox
            val cx = sx.coerceIn(0f, (w - 1).toFloat())
            val cy = sy.coerceIn(0f, (h - 1).toFloat())
            x0[i] = cx.toInt(); x1[i] = minOf(x0[i] + 1, w - 1); fx[i] = cx - x0[i]
            y0[i] = cy.toInt(); y1[i] = minOf(y0[i] + 1, h - 1); fy[i] = cy - y0[i]
        }
    }

    private var plane = ByteArray(0)
    private val pixels = FloatArray(outW * outH * 3)

    /**
     * [rgba] is the camera plane (4 bytes/pixel, rowStride bytes per row). One bulk copy out of the
     * direct buffer, array math, one bulk put: per-element ByteBuffer access is ~50x slower.
     */
    fun process(rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotationDegrees: Int, out: ByteBuffer) {
        prepare(w, h, rowStride, rotationDegrees)
        val n = minOf(rgba.capacity(), rowStride * h)
        if (plane.size < n) plane = ByteArray(n)
        rgba.rewind()
        rgba.get(plane, 0, n)
        val src = plane
        var o = 0
        for (i in 0 until outW * outH) {
            val a = y0[i] * rowStride + x0[i] * 4
            val b = y0[i] * rowStride + x1[i] * 4
            val c = y1[i] * rowStride + x0[i] * 4
            val d = y1[i] * rowStride + x1[i] * 4
            val wx = fx[i]
            val wy = fy[i]
            for (k in 0 until 3) {
                val top = (src[a + k].toInt() and 0xFF) * (1 - wx) + (src[b + k].toInt() and 0xFF) * wx
                val bot = (src[c + k].toInt() and 0xFF) * (1 - wx) + (src[d + k].toInt() and 0xFF) * wx
                pixels[o++] = top * (1 - wy) + bot * wy
            }
        }
        out.rewind()
        out.asFloatBuffer().put(pixels)
        out.rewind()
    }
}
