// On-device latency benchmark for the paper's ONNX models (revision step 4). Debug build only; nothing is published.
plugins {
    id("com.android.application")
}

android {
    namespace = "in.kalyanbrat.plantbench"
    compileSdk = 36

    defaultConfig {
        applicationId = "in.kalyanbrat.plantbench"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}
