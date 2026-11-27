plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.microsonarapp"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.microsonarapp"
        minSdk = 28
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters.addAll(listOf("arm64-v8a", "armeabi-v7a"))
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }

    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)

    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    // ONNX Runtime Mobile for on-device inference
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")
    // Google Oboe for ultra low-latency audio capture and chirp emission
    implementation("com.google.oboe:oboe:1.9.0")
    
    // MPAndroidChart for Waveform Visualization
    implementation("com.github.PhilJay:MPAndroidChart:v3.1.0")
    
    // JTransforms for proper FFT calculation
    implementation("com.github.wendykierp:JTransforms:3.1")
}
