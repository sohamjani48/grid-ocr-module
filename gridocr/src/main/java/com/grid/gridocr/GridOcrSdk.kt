// File: your_project_root/gridocr/src/main/java/com/grid/gridocr/GridOcrSdk.kt
package com.grid.gridocr // Make sure this package name matches your folder structure

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log // For logging, useful for debugging the SDK itself
import com.grid.gridocr.Detection
import com.grid.gridocr.DetectionResult
import com.grid.gridocr.MeterReadingResult
import com.grid.gridocr.MeterReadingHelper
import com.grid.gridocr.ObjectDetectionHelper
import com.grid.gridocr.cropBitmap
import com.grid.gridocr.loadBitmapFromUri
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import kotlinx.coroutines.cancel

class GridOcrSdk(private val context: Context) {

    // These helpers perform the actual ML inference
    private var objectDetector: ObjectDetectionHelper? = null
    private var meterReadingHelper: MeterReadingHelper? = null

    // Coroutine scope for all asynchronous operations in the SDK
    // SupervisorJob ensures that if one child coroutine fails, others continue.
    private val sdkScope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    init {
        // Initialize the ML helpers when the SDK instance is created
        // They are lightweight to initialize and heavy to recreate, so keep them for SDK lifecycle
        Log.d(TAG, "Initializing GridOcrSdk components.")
        objectDetector = ObjectDetectionHelper(context)
        meterReadingHelper = MeterReadingHelper(context)
    }

    /**
     * Processes an image URI to perform object detection and meter reading.
     * Results are returned via the provided callback.
     *
     * @param imageUri The URI of the image to process.
     * @param callback An implementation of GridOcrResultCallback to receive results or errors.
     */
    fun processImage(imageUri: Uri, callback: GridOcrResultCallback) {
        sdkScope.launch(Dispatchers.IO) { // Perform heavy operations on an I/O thread
            try {
                val originalBitmap = loadBitmapFromUri(context, imageUri)
                    ?: throw IllegalArgumentException("Failed to load bitmap from URI: $imageUri")

                // First stage: Overall object detection
                val firstDetectionResult = objectDetector?.detect(originalBitmap)
                    ?: throw IllegalStateException("ObjectDetector is not initialized. Call init() first if this is unexpected.")

                var readingText: String? = null
                var unitText: String? = null
                var meterDetections: List<Detection> = emptyList()
                var manufacturerText: String? = null

                // Find the meter_reading box for the second stage
                val meterBox = firstDetectionResult.detections.firstOrNull { it.label == "meter_reading" }?.box

                if (meterBox != null) {
                    // Crop the bitmap to the detected meter reading area
                    val croppedMeterBitmap = cropBitmap(originalBitmap, meterBox)
                    if (croppedMeterBitmap != null) {
                        // Second stage: Meter digit and unit detection on the cropped image
                        val meterReadingResult = meterReadingHelper?.detect(croppedMeterBitmap)
                            ?: throw IllegalStateException("MeterReadingHelper is not initialized. Call init() first if this is unexpected.")
                        readingText = meterReadingResult.readingText
                        unitText = meterReadingResult.unitText
                        meterDetections = meterReadingResult.detections
                    } else {
                        Log.w(TAG, "Failed to crop meter bitmap, skipping meter reading detection.")
                    }
                } else {
                    Log.w(TAG, "No 'meter_reading' box detected in the first stage.")
                }

                // Extract manufacturer information
                manufacturerText = firstDetectionResult.detections
                    .filter { it.label.startsWith("manufacturer") }
                    .maxByOrNull { it.score }
                    ?.let { "Manufacturer: ${it.label.replace("manufacturer_", "")} (${String.format("%.2f", it.score)})" }

                // Build the JSON result string
                val resultJson = buildResultJson(
                    overallDetections = firstDetectionResult.detections,
                    meterDetections = meterDetections,
                    meterReading = readingText,
                    meterUnit = unitText,
                    manufacturer = manufacturerText,
                    debugInfo = firstDetectionResult.debug // You can add meterReadingResult.debug here too if needed
                )

                // Return the result on the main thread
                withContext(Dispatchers.Main) {
                    callback.onResult(resultJson)
                }

            } catch (e: Exception) {
                Log.e(TAG, "Error during image processing: ${e.message}", e)
                // Return the error on the main thread
                withContext(Dispatchers.Main) {
                    callback.onError(e.message ?: "Unknown error occurred during processing.")
                }
            }
            // Important: Do NOT close interpreters here. They should stay open for potential
            // subsequent processImage calls until the SDK itself is explicitly closed.
        }
    }

    /**
     * Releases resources held by the SDK, specifically the TFLite interpreters.
     * This MUST be called when the SDK is no longer needed (e.g., when the host app component is destroyed).
     */
    fun close() {
        Log.d(TAG, "Closing GridOcrSdk components.")
        objectDetector?.close()
        meterReadingHelper?.close()
        objectDetector = null
        meterReadingHelper = null
        sdkScope.coroutineContext.cancel() // Cancel any ongoing coroutines
    }

    // Helper function to build a structured JSON string from the detection results
    private fun buildResultJson(
        overallDetections: List<Detection>,
        meterDetections: List<Detection>,
        meterReading: String?,
        meterUnit: String?,
        manufacturer: String?,
        debugInfo: String?
    ): String {
        val jsonObject = JSONObject()

        // Main results
        jsonObject.put("meterReading", meterReading ?: "")
        jsonObject.put("meterUnit", meterUnit ?: "")
        jsonObject.put("manufacturer", manufacturer ?: "")
        jsonObject.put("debugInfo", debugInfo ?: "") // Optionally include debug info

        // Overall detections (e.g., meter_reading box, meter_number, manufacturer_...)
        val overallDetectionsArray = JSONArray()
        overallDetections.forEach { det ->
            val detObject = JSONObject()
            detObject.put("label", det.label)
            detObject.put("score", det.score)
            val boxObject = JSONObject()
            boxObject.put("left", det.box.left)
            boxObject.put("top", det.box.top)
            boxObject.put("right", det.box.right)
            boxObject.put("bottom", det.box.bottom)
            detObject.put("box", boxObject)
            overallDetectionsArray.put(detObject)
        }
        jsonObject.put("overallDetections", overallDetectionsArray)

        // Detections within the cropped meter reading area (digits, dot, kw/kwh)
        val meterDigitDetectionsArray = JSONArray()
        meterDetections.forEach { det ->
            val detObject = JSONObject()
            detObject.put("label", det.label)
            detObject.put("score", det.score)
            val boxObject = JSONObject()
            boxObject.put("left", det.box.left)
            boxObject.put("top", det.box.top)
            boxObject.put("right", det.box.right)
            boxObject.put("bottom", det.box.bottom)
            detObject.put("box", boxObject)
            meterDigitDetectionsArray.put(detObject)
        }
        jsonObject.put("meterDigitDetections", meterDigitDetectionsArray)

        return jsonObject.toString()
    }

    companion object {
        private const val TAG = "GridOcrSdk"
    }
}