package com.grid.gridocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.exp

data class MeterReadingResult(
    val detections: List<Detection>,
    val readingText: String,
    val unitText: String?,
    val debug: String
)

class MeterReadingHelper(context: Context) {
    private val interpreter: Interpreter
    private val inputHeight: Int
    private val inputWidth: Int
    private val inputChannelsFirst: Boolean
    private val inputType: DataType
    private val outputShape: IntArray
    private val outputType: DataType
    private val inputShape: IntArray

    init {
        val model = loadModelFile(context, MODEL_ASSET_NAME)
        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        interpreter = Interpreter(model, options)

        val inputTensor = interpreter.getInputTensor(0)
        inputShape = inputTensor.shape()
        inputType = inputTensor.dataType()
        inputChannelsFirst = inputShape.size == 4 && inputShape[1] == 3
        inputHeight = if (inputChannelsFirst) inputShape[2] else inputShape[1]
        inputWidth = if (inputChannelsFirst) inputShape[3] else inputShape[2]

        val outputTensor = interpreter.getOutputTensor(0)
        outputShape = outputTensor.shape()
        outputType = outputTensor.dataType()

        Log.d(TAG, "Input shape=${inputShape.contentToString()} type=$inputType")
        Log.d(TAG, "Output shape=${outputShape.contentToString()} type=$outputType")
    }

    fun close() {
        interpreter.close()
    }

    fun detect(bitmap: Bitmap): MeterReadingResult {
        val startMs = System.currentTimeMillis()
        val (resized, letterbox) = letterboxResize(bitmap, inputWidth, inputHeight)
        val inputBuffer = createInputBuffer(resized)

        val outputBuffer = ByteBuffer.allocateDirect(
            outputElementCount(outputShape) * bytesPerElement(outputType)
        ).order(ByteOrder.nativeOrder())
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), mapOf(0 to outputBuffer))
        outputBuffer.rewind()

        val outputValues = readOutput(outputBuffer, outputType, outputShape)
        val candidates = decodeDetections(
            outputValues,
            outputShape,
            bitmap.width,
            bitmap.height,
            letterbox
        )
        val filtered = candidates.filter { it.score >= MIN_SCORE }
        val digitDetections = filtered.filter { it.label in DIGIT_LABELS }
        val unitDetections = filtered.filter { it.label == "kw" || it.label == "kwh" }
        val digitsNms = nonMaxSuppression(digitDetections, IOU_THRESHOLD)
        val unitsNms = nonMaxSuppression(unitDetections, IOU_THRESHOLD)
        val readingText = buildReadingText(digitsNms)
        val unitText = unitsNms.maxByOrNull { it.score }?.label
        val elapsed = System.currentTimeMillis() - startMs

        val debug = "Input=${inputShape.contentToString()} $inputType, " +
            "Output=${outputShape.contentToString()} $outputType, " +
            "candidates=${candidates.size}, kept=${filtered.size}, " +
            "digits=${digitsNms.size}, units=${unitsNms.size}, " +
            "time=${elapsed}ms"
//        Log.d(TAG, debug)
//        for (det in candidates) {
//            Log.d(
//                TAG,
//                "RAW label=${det.label} score=${"%.4f".format(det.score)} " +
//                    "box=[${"%.1f".format(det.box.left)},${"%.1f".format(det.box.top)}," +
//                    "${"%.1f".format(det.box.right)},${"%.1f".format(det.box.bottom)}]"
//            )
//        }
//        Log.d(TAG, "Reading='$readingText' unit='${unitText ?: ""}'")
        val filteredForUi = digitsNms + unitsNms
        return MeterReadingResult(filteredForUi, readingText, unitText, debug)
    }

    private fun buildReadingText(detections: List<Detection>): String {
        val digits = detections.filter { it.label in DIGIT_LABELS }
            .sortedBy { it.box.left }
            .map { it.label }
        return digits.joinToString(separator = "")
    }

    private fun createInputBuffer(resized: Bitmap): ByteBuffer {
        val elementCount = inputWidth * inputHeight * 3
        val buffer = ByteBuffer.allocateDirect(elementCount * bytesPerElement(inputType))
            .order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputWidth * inputHeight)
        resized.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        if (inputChannelsFirst) {
            writePixelsNchw(pixels, buffer)
        } else {
            writePixelsNhwc(pixels, buffer)
        }

        buffer.rewind()
        return buffer
    }

    private fun writePixelsNhwc(pixels: IntArray, buffer: ByteBuffer) {
        for (pixel in pixels) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF
            writeColor(buffer, r, g, b)
        }
    }

    private fun writePixelsNchw(pixels: IntArray, buffer: ByteBuffer) {
        val rValues = IntArray(pixels.size)
        val gValues = IntArray(pixels.size)
        val bValues = IntArray(pixels.size)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            rValues[i] = (pixel shr 16) and 0xFF
            gValues[i] = (pixel shr 8) and 0xFF
            bValues[i] = pixel and 0xFF
        }
        for (i in pixels.indices) {
            writeSingle(buffer, rValues[i])
        }
        for (i in pixels.indices) {
            writeSingle(buffer, gValues[i])
        }
        for (i in pixels.indices) {
            writeSingle(buffer, bValues[i])
        }
    }

    private fun writeColor(buffer: ByteBuffer, r: Int, g: Int, b: Int) {
        writeSingle(buffer, r)
        writeSingle(buffer, g)
        writeSingle(buffer, b)
    }

    private fun writeSingle(buffer: ByteBuffer, value: Int) {
        when (inputType) {
            DataType.FLOAT32 -> buffer.putFloat(value / 255f)
            DataType.UINT8 -> buffer.put(value.toByte())
            else -> throw IllegalStateException("Unsupported input type: $inputType")
        }
    }

    private fun readOutput(
        buffer: ByteBuffer,
        type: DataType,
        shape: IntArray
    ): FloatArray {
        val total = outputElementCount(shape)
        val output = FloatArray(total)
        when (type) {
            DataType.FLOAT32 -> {
                for (i in 0 until total) {
                    output[i] = buffer.float
                }
            }
            else -> throw IllegalStateException("Unsupported output type: $type")
        }
        return output
    }

    private fun decodeDetections(
        values: FloatArray,
        shape: IntArray,
        originalWidth: Int,
        originalHeight: Int,
        letterbox: LetterboxInfo
    ): List<Detection> {
        if (shape.size != 3) return emptyList()

        val dim1 = shape[1]
        val dim2 = shape[2]
        val candidates = mutableListOf<Detection>()

        if (dim2 == 6) {
            for (i in 0 until dim1) {
                val offset = i * dim2
                val v0 = values[offset]
                val v1 = values[offset + 1]
                val v2 = values[offset + 2]
                val v3 = values[offset + 3]
                val rawScore = values[offset + 4]
                val score = if (rawScore < 0f || rawScore > 1f) sigmoid(rawScore) else rawScore
                val classId = values[offset + 5].roundToInt()

                if (classId < 0) continue
                val rect = if (v2 >= v0 && v3 >= v1) {
                    toRectFromCorners(v0, v1, v2, v3, originalWidth, originalHeight, letterbox)
                } else {
                    toRect(v0, v1, v2, v3, originalWidth, originalHeight, letterbox)
                }
                val label = labelForClass(classId)
                candidates.add(Detection(label, score, rect))
            }
            return candidates
        }

        return candidates
    }

    private fun toRect(
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        originalWidth: Int,
        originalHeight: Int,
        letterbox: LetterboxInfo
    ): RectF {
        val isNormalized = max(max(cx, cy), max(w, h)) <= 1.5f
        val inputW = letterbox.inputW.toFloat()
        val inputH = letterbox.inputH.toFloat()

        val boxW = if (isNormalized) w * inputW else w
        val boxH = if (isNormalized) h * inputH else h
        val centerX = if (isNormalized) cx * inputW else cx
        val centerY = if (isNormalized) cy * inputH else cy

        val left = centerX - boxW / 2f
        val top = centerY - boxH / 2f
        val right = centerX + boxW / 2f
        val bottom = centerY + boxH / 2f

        return RectF(
            mapFromInputX(left, originalWidth, letterbox),
            mapFromInputY(top, originalHeight, letterbox),
            mapFromInputX(right, originalWidth, letterbox),
            mapFromInputY(bottom, originalHeight, letterbox)
        )
    }

    private fun toRectFromCorners(
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        originalWidth: Int,
        originalHeight: Int,
        letterbox: LetterboxInfo
    ): RectF {
        val isNormalized = max(max(x1, y1), max(x2, y2)) <= 1.5f
        val inputW = letterbox.inputW.toFloat()
        val inputH = letterbox.inputH.toFloat()

        val left = if (isNormalized) x1 * inputW else x1
        val top = if (isNormalized) y1 * inputH else y1
        val right = if (isNormalized) x2 * inputW else x2
        val bottom = if (isNormalized) y2 * inputH else y2

        return RectF(
            mapFromInputX(left, originalWidth, letterbox),
            mapFromInputY(top, originalHeight, letterbox),
            mapFromInputX(right, originalWidth, letterbox),
            mapFromInputY(bottom, originalHeight, letterbox)
        )
    }

    private fun labelForClass(classId: Int): String {
        return CLASS_LABELS[classId] ?: "unknown"
    }

    private fun outputElementCount(shape: IntArray): Int {
        var count = 1
        for (d in shape) count *= d
        return count
    }

    private fun bytesPerElement(type: DataType): Int {
        return when (type) {
            DataType.FLOAT32 -> 4
            DataType.UINT8 -> 1
            else -> throw IllegalStateException("Unsupported tensor type: $type")
        }
    }

    private fun clamp(value: Float, minVal: Float, maxVal: Float): Float {
        return min(max(value, minVal), maxVal)
    }

    private fun mapFromInputX(
        x: Float,
        originalWidth: Int,
        info: LetterboxInfo
    ): Float {
        val unpadded = (x - info.padX) / info.scale
        return clamp(unpadded, 0f, originalWidth.toFloat())
    }

    private fun mapFromInputY(
        y: Float,
        originalHeight: Int,
        info: LetterboxInfo
    ): Float {
        val unpadded = (y - info.padY) / info.scale
        return clamp(unpadded, 0f, originalHeight.toFloat())
    }

    private fun letterboxResize(
        bitmap: Bitmap,
        targetW: Int,
        targetH: Int
    ): Pair<Bitmap, LetterboxInfo> {
        val srcW = bitmap.width.toFloat()
        val srcH = bitmap.height.toFloat()
        val scale = min(targetW / srcW, targetH / srcH)
        val newW = (srcW * scale).roundToInt().coerceAtLeast(1)
        val newH = (srcH * scale).roundToInt().coerceAtLeast(1)
        val resized = Bitmap.createScaledBitmap(bitmap, newW, newH, true)

        val output = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val padX = (targetW - newW) / 2f
        val padY = (targetH - newH) / 2f
        val canvas = Canvas(output)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(resized, padX, padY, null)

        return output to LetterboxInfo(scale, padX, padY, targetW, targetH)
    }

    private data class LetterboxInfo(
        val scale: Float,
        val padX: Float,
        val padY: Float,
        val inputW: Int,
        val inputH: Int
    )

    private fun nonMaxSuppression(
        detections: List<Detection>,
        iouThreshold: Float
    ): List<Detection> {
        val sorted = detections.sortedByDescending { it.score }.toMutableList()
        val selected = mutableListOf<Detection>()
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            selected.add(best)
            val iter = sorted.iterator()
            while (iter.hasNext()) {
                val candidate = iter.next()
                if (iou(best.box, candidate.box) > iouThreshold) {
                    iter.remove()
                }
            }
        }
        return selected
    }

    private fun iou(a: RectF, b: RectF): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val interW = max(0f, right - left)
        val interH = max(0f, bottom - top)
        val interArea = interW * interH
        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        val union = areaA + areaB - interArea
        return if (union <= 0f) 0f else interArea / union
    }

    private fun sigmoid(x: Float): Float {
        return 1f / (1f + exp(-x))
    }

    private fun loadModelFile(context: Context, assetName: String): ByteBuffer {
        val fileDescriptor = context.assets.openFd(assetName)
        FileInputStream(fileDescriptor.fileDescriptor).channel.use { channel ->
            return channel.map(
                FileChannel.MapMode.READ_ONLY,
                fileDescriptor.startOffset,
                fileDescriptor.declaredLength
            )
        }
    }

    companion object {
        private const val MODEL_ASSET_NAME = "meter_reading_float16.tflite"
        private const val MIN_SCORE = 0.10f
        private const val IOU_THRESHOLD = 0.45f
        private const val TAG = "MeterReadingHelper"
        private val CLASS_LABELS = mapOf(
            0 to ".",
            1 to "0",
            2 to "1",
            3 to "2",
            4 to "3",
            5 to "4",
            6 to "5",
            7 to "6",
            8 to "7",
            9 to "8",
            10 to "9",
            11 to "kw",
            12 to "kwh"
        )
        private val DIGIT_LABELS = setOf(".", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
    }
}
