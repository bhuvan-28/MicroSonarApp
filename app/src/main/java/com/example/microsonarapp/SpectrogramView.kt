package com.example.microsonarapp

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

import java.util.Locale

/**
 * A custom View to render a 2D FloatArray as a heatmap.
 */
class SpectrogramView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null, defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private var spectrogramData: FloatArray? = null
    private var nFrames = 0
    private var nBins = 0
    private var isMel = false
    private var durationSec = 0.6f
    
    private val paint = Paint().apply {
        style = Paint.Style.FILL
    }

    private val labelPaint = Paint().apply {
        color = Color.YELLOW
        textSize = 24f
        isAntiAlias = true
        setShadowLayer(4f, 1f, 1f, Color.BLACK)
    }

    fun setSpectrogram(data: FloatArray, frames: Int, bins: Int, melColorMap: Boolean, durationSec: Float = 0.6f) {
        if (data.size == bins * frames) {
            spectrogramData = data
            nFrames = frames
            nBins = bins
            isMel = melColorMap
            this.durationSec = durationSec
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val data = spectrogramData ?: return

        val cellWidth = width.toFloat() / nFrames
        val cellHeight = height.toFloat() / nBins

        var p = 0
        for (m in 0 until nBins) {
            for (f in 0 until nFrames) {
                val value = data[p++]
                
                val intensity = if (isMel) {
                    ((value + 1f) / 2f * 255f).toInt().coerceIn(0, 255)
                } else {
                    ((value + 80f) / 80f * 255f).toInt().coerceIn(0, 255) // Maps -80dB..0dB to 0..255
                }
                
                if (isMel) {
                    paint.color = Color.rgb(0, intensity, intensity) // Cyan for ML input
                } else {
                    paint.color = Color.rgb(intensity, (intensity * 0.5).toInt(), 0) // Orange/Red for Raw Mic
                }

                val left = f * cellWidth
                val right = left + cellWidth
                val bottom = height - (m * cellHeight)
                val top = bottom - cellHeight

                canvas.drawRect(left, top, right, bottom, paint)
            }
        }

        // Draw compact axis labels overlay
        val yMaxLabel = if (isMel) "23 kHz (Mel)" else "23.8 kHz"
        val yMinLabel = if (isMel) "17 kHz (Mel)" else "0 kHz"
        val xMaxLabel = String.format(Locale.US, "%.1fs", durationSec)

        // Top-left: Max Frequency
        canvas.drawText(yMaxLabel, 8f, 28f, labelPaint)

        // Bottom-left: Min Frequency
        canvas.drawText(yMinLabel, 8f, height - 10f, labelPaint)

        // Bottom-right: Max Time
        val textWidth = labelPaint.measureText(xMaxLabel)
        canvas.drawText(xMaxLabel, width - textWidth - 8f, height - 10f, labelPaint)
    }
}
