package com.grid.gridocr

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import android.net.Uri
import kotlin.math.max
import kotlin.math.min

fun loadBitmapFromUri(context: Context, uri: Uri): Bitmap? {
    return decodeBitmap(context.contentResolver, uri)
}

fun cropBitmap(bitmap: Bitmap, rect: RectF): Bitmap? {
    val left = clamp(rect.left, 0f, bitmap.width.toFloat())
    val top = clamp(rect.top, 0f, bitmap.height.toFloat())
    val right = clamp(rect.right, 0f, bitmap.width.toFloat())
    val bottom = clamp(rect.bottom, 0f, bitmap.height.toFloat())
    if (right <= left || bottom <= top) return null

    val width = (right - left).toInt()
    val height = (bottom - top).toInt()
    if (width <= 1 || height <= 1) return null
    return Bitmap.createBitmap(bitmap, left.toInt(), top.toInt(), width, height)
}

private fun decodeBitmap(resolver: ContentResolver, uri: Uri): Bitmap? {
    return try {
        resolver.openInputStream(uri)?.use { input ->
            BitmapFactory.decodeStream(input)
        }
    } catch (_: Exception) {
        null
    }
}

private fun clamp(value: Float, minVal: Float, maxVal: Float): Float {
    return min(max(value, minVal), maxVal)
}
