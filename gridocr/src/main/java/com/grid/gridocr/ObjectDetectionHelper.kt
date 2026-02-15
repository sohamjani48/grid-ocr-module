package com.grid.gridocr

import android.content.Context
import android.graphics.Bitmap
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

data class Detection(
    val label: String,
    val score: Float,
    val box: RectF
)

data class DetectionResult(
    val detections: List<Detection>,
    val debug: String
)

class ObjectDetectionHelper(context: Context) {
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

    fun detect(bitmap: Bitmap): DetectionResult {
        val startMs = System.currentTimeMillis()
        val resized = Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
        val inputBuffer = createInputBuffer(resized)

        val outputBuffer = ByteBuffer.allocateDirect(
            outputElementCount(outputShape) * bytesPerElement(outputType)
        ).order(ByteOrder.nativeOrder())
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), mapOf(0 to outputBuffer))
        outputBuffer.rewind()

        val outputValues = readOutput(outputBuffer, outputType, outputShape)
        val candidates = decodeYolo(outputValues, outputShape, bitmap.width, bitmap.height)
        val top = selectTopPerGroup(candidates, MIN_SCORE)
        val elapsed = System.currentTimeMillis() - startMs

        val debug = "Input=${inputShape.contentToString()} $inputType, " +
            "Output=${outputShape.contentToString()} $outputType, " +
            "candidates=${candidates.size}, kept=${top.size}, " +
            "time=${elapsed}ms"
        Log.d(TAG, debug)
        return DetectionResult(top, debug)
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

    private fun decodeYolo(
        values: FloatArray,
        shape: IntArray,
        originalWidth: Int,
        originalHeight: Int
    ): List<Detection> {
        if (shape.size != 3) return emptyList()

        val dim1 = shape[1]
        val dim2 = shape[2]
        val numClasses = NUM_CLASSES
        val hasObjectness = dim2 == 5 + numClasses

        val candidates = mutableListOf<Detection>()
        if (dim2 == 6) {
            for (i in 0 until dim1) {
                val offset = i * dim2
                val v0 = values[offset]
                val v1 = values[offset + 1]
                val v2 = values[offset + 2]
                val v3 = values[offset + 3]
                val score = values[offset + 4]
                val classId = values[offset + 5].toInt()

                if (classId < 0) continue
                val rect = if (v2 >= v0 && v3 >= v1) {
                    toRectFromCorners(v0, v1, v2, v3, originalWidth, originalHeight)
                } else {
                    toRect(v0, v1, v2, v3, originalWidth, originalHeight)
                }
                val label = labelForClass(classId)
                candidates.add(Detection(label, score, rect))
            }
            return candidates
        }
        if (dim2 == 4 + numClasses || dim2 == 5 + numClasses) {
            for (i in 0 until dim1) {
                val offset = i * dim2
                val cx = values[offset]
                val cy = values[offset + 1]
                val w = values[offset + 2]
                val h = values[offset + 3]
                val obj = if (hasObjectness) values[offset + 4] else 1f
                val classStart = if (hasObjectness) offset + 5 else offset + 4

                var bestClass = -1
                var bestScore = 0f
                for (c in 0 until numClasses) {
                    val score = values[classStart + c] * obj
                    if (score > bestScore) {
                        bestScore = score
                        bestClass = c
                    }
                }
                if (bestClass >= 0) {
                    val rect = toRect(cx, cy, w, h, originalWidth, originalHeight)
                    val label = labelForClass(bestClass)
                    candidates.add(Detection(label, bestScore, rect))
                }
            }
        } else if (dim1 == 4 + numClasses || dim1 == 5 + numClasses) {
            val hasObj = dim1 == 5 + numClasses
            val numBoxes = dim2
            for (i in 0 until numBoxes) {
                val cx = values[i + 0 * numBoxes]
                val cy = values[i + 1 * numBoxes]
                val w = values[i + 2 * numBoxes]
                val h = values[i + 3 * numBoxes]
                val obj = if (hasObj) values[i + 4 * numBoxes] else 1f
                val classStart = if (hasObj) 5 else 4

                var bestClass = -1
                var bestScore = 0f
                for (c in 0 until numClasses) {
                    val score = values[i + (classStart + c) * numBoxes] * obj
                    if (score > bestScore) {
                        bestScore = score
                        bestClass = c
                    }
                }
                if (bestClass >= 0) {
                    val rect = toRect(cx, cy, w, h, originalWidth, originalHeight)
                    val label = labelForClass(bestClass)
                    candidates.add(Detection(label, bestScore, rect))
                }
            }
        }

        return candidates
    }

    private fun toRect(
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        originalWidth: Int,
        originalHeight: Int
    ): RectF {
        val isNormalized = max(max(cx, cy), max(w, h)) <= 1.5f
        val inputW = inputWidth.toFloat()
        val inputH = inputHeight.toFloat()

        val boxW = if (isNormalized) w * inputW else w
        val boxH = if (isNormalized) h * inputH else h
        val centerX = if (isNormalized) cx * inputW else cx
        val centerY = if (isNormalized) cy * inputH else cy

        val left = centerX - boxW / 2f
        val top = centerY - boxH / 2f
        val right = centerX + boxW / 2f
        val bottom = centerY + boxH / 2f

        val scaleX = originalWidth / inputW
        val scaleY = originalHeight / inputH

        return RectF(
            clamp(left * scaleX, 0f, originalWidth.toFloat()),
            clamp(top * scaleY, 0f, originalHeight.toFloat()),
            clamp(right * scaleX, 0f, originalWidth.toFloat()),
            clamp(bottom * scaleY, 0f, originalHeight.toFloat())
        )
    }

    private fun toRectFromCorners(
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        originalWidth: Int,
        originalHeight: Int
    ): RectF {
        val isNormalized = max(max(x1, y1), max(x2, y2)) <= 1.5f
        val inputW = inputWidth.toFloat()
        val inputH = inputHeight.toFloat()

        val left = if (isNormalized) x1 * inputW else x1
        val top = if (isNormalized) y1 * inputH else y1
        val right = if (isNormalized) x2 * inputW else x2
        val bottom = if (isNormalized) y2 * inputH else y2

        val scaleX = originalWidth / inputW
        val scaleY = originalHeight / inputH

        return RectF(
            clamp(left * scaleX, 0f, originalWidth.toFloat()),
            clamp(top * scaleY, 0f, originalHeight.toFloat()),
            clamp(right * scaleX, 0f, originalWidth.toFloat()),
            clamp(bottom * scaleY, 0f, originalHeight.toFloat())
        )
    }

    private fun selectTopPerGroup(
        candidates: List<Detection>,
        minScore: Float
    ): List<Detection> {
        val bestByLabel = mutableMapOf<String, Detection>()
        for (det in candidates) {
            if (det.score < minScore) continue
            val existing = bestByLabel[det.label]
            if (existing == null || det.score > existing.score) {
                bestByLabel[det.label] = det
            }
        }
        return bestByLabel.values.toList()
    }

    private fun labelForClass(classId: Int): String {
        return when (classId) {
            0 -> "meter_reading"
            1 -> "meter_number"
            2 -> "unit_type"
            3 -> "manufacturer_Allied"
            4 -> "manufacturer_Avon"
            5 -> "manufacturer_Bentec"
            6 -> "manufacturer_Capital"
            7 -> "manufacturer_Eppeltone"
            8 -> "manufacturer_Flash"
            9 -> "manufacturer_Genus"
            10 -> "manufacturer_HPL"
            11 -> "manufacturer_Indotech"
            12 -> "manufacturer_Linkwell"
            13 -> "manufacturer_LNG"
            14 -> "manufacturer_LNT"
            15 -> "manufacturer_Powertech"
            16 -> "manufacturer_Schnieder"
            17 -> "manufacturer_Secure"
            18 -> "manufacturer_MT"
            else -> "unknown"
        }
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
        private const val MODEL_ASSET_NAME = "OD_model_float16.tflite"
        private const val NUM_CLASSES = 19
        private const val MIN_SCORE = 0.20f
        private const val TAG = "ObjectDetectionHelper"
    }
}
