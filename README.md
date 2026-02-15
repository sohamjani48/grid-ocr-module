# GridOCR SDK

Android SDK for meter reading OCR detection.

## Installation

Add JitPack repository in your `settings.gradle` or root `build.gradle`:

```gradle
repositories {
    maven { url 'https://jitpack.io' }
}
```

Add dependency:

```gradle
dependencies {
    implementation 'com.github.sohamjani48:grid-ocr-module:1.0.0'
}
```

## Usage

```kotlin
import com.grid.gridocr.GridOcrSdk
import com.grid.gridocr.GridOcrResultCallback

val gridOcrSdk = GridOcrSdk(context)

gridOcrSdk.processImage(imageUri, object : GridOcrResultCallback {
    override fun onResult(resultJson: String) {
        val data = JSONObject(resultJson)
        val reading = data.getString("meterReading")
        val unit = data.getString("meterUnit")
        Log.d("OCR", "Reading: $reading $unit")
    }

    override fun onError(errorMessage: String) {
        Log.e("OCR", "Error: $errorMessage")
    }
})

// Don't forget to close when done
gridOcrSdk.close()
```

## Requirements

- Min SDK: 24
- Target SDK: 36
- TensorFlow Lite models included
