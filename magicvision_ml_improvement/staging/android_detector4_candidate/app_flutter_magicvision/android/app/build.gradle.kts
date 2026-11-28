plugins {
    id("com.android.application")
    id("kotlin-android")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.example.mi_app"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    kotlinOptions {
        jvmTarget = JavaVersion.VERSION_11.toString()
    }

    defaultConfig {
        applicationId = "com.example.mi_app.dualmode"
        minSdk = 24
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    buildTypes {
        release {
            // Override Flutter's build-type defaults to match this ARM64 APK.
            ndk {
                abiFilters.clear()
                abiFilters.add("arm64-v8a")
            }
            // Para probar con un amigo usamos la firma debug.
            // Para Play Store luego necesitarás una firma release real.
            signingConfig = signingConfigs.getByName("debug")

            // Esto evita el error de R8 / ML Kit al generar APK release.
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }
}

flutter {
    source = "../.."
}

dependencies {
    testImplementation("junit:junit:4.12")
    implementation("com.herohan:UVCAndroid:1.0.13")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
}
