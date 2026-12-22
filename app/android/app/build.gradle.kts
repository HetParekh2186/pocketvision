import java.net.URI

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.pocketvision"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.pocketvision"
        minSdk = 29 // thermal status API + MediaMetadataRetriever.getFrameAtIndex
        targetSdk = 35
        versionCode = (project.findProperty("versionCode") as String?)?.toInt() ?: 1
        versionName = (project.findProperty("versionName") as String?) ?: "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    val releaseKeystore = rootProject.file("release.jks")
    signingConfigs {
        if (releaseKeystore.exists()) {
            create("release") {
                storeFile = releaseKeystore
                storePassword = System.getenv("PV_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("PV_KEY_ALIAS")
                keyPassword = System.getenv("PV_KEY_PASSWORD")
            }
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            // Real key if CI decoded one (secrets ANDROID_KEYSTORE_*), otherwise the debug key.
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { viewBinding = true }
    androidResources { noCompress += "tflite" } // memory-map models straight from the APK
    testOptions { unitTests.isReturnDefaultValues = true }
}

dependencies {
    val camerax = "1.4.1"
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    implementation("com.google.ai.edge.litert:litert:1.0.1")
    implementation("com.google.ai.edge.litert:litert-gpu:1.0.1")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.2")
    testImplementation("junit:junit:4.13.2")
}

// ---------------------------------------------------------------------------------------------
// Models are never committed. They come either from the local pipeline output (runs/export) or,
// with -PmodelsTag=vX.Y.Z, from that GitHub release's assets.
//   ./gradlew assembleDebug                       -> copies ../../runs/export/*.tflite if present
//   ./gradlew assembleDebug -PmodelsTag=v0.1.0    -> downloads the release's .tflite + models.json
// ---------------------------------------------------------------------------------------------
val modelsDir = layout.projectDirectory.dir("src/main/assets/models")

val syncModels by tasks.registering {
    description = "Copy or download .tflite models into assets/models"
    val tag = project.findProperty("modelsTag") as String?
    val repo = (project.findProperty("modelsRepo") as String?) ?: "HetParekh2186/pocketvision"
    val local = rootProject.layout.projectDirectory.dir("../../runs/export").asFile
    outputs.dir(modelsDir)
    outputs.upToDateWhen { false }
    doLast {
        val out = modelsDir.asFile
        out.mkdirs()
        if (tag != null) {
            val api = URI("https://api.github.com/repos/$repo/releases/tags/$tag").toURL()
            val body = api.readText()
            Regex(""""browser_download_url":\s*"([^"]+\.(?:tflite|json))"""").findAll(body).forEach { m ->
                val url = m.groupValues[1]
                val name = url.substringAfterLast('/')
                logger.lifecycle("downloading $name")
                URI(url).toURL().openStream().use { input -> File(out, name).outputStream().use { input.copyTo(it) } }
            }
        } else if (local.isDirectory) {
            local.listFiles { f -> f.name.endsWith(".tflite") || f.name == "models.json" }?.forEach {
                it.copyTo(File(out, it.name), overwrite = true)
            }
        }
        if (out.listFiles { f -> f.name.endsWith(".tflite") }.isNullOrEmpty()) {
            logger.warn("No .tflite models bundled. The app will look in its files dir (adb push) instead.")
        }
    }
}
tasks.named("preBuild") { dependsOn(syncModels) }
