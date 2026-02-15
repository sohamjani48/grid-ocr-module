package com.grid.gridocr

interface GridOcrResultCallback {
    fun onResult(resultJson: String)
    fun onError(errorMessage: String)
}