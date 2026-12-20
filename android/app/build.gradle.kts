import java.io.File

plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.waizor.openkor"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.waizor.openkor"
        minSdk = 26
        targetSdk = 36
        versionCode = 2
        versionName = "0.2.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    val releaseStoreFilePath = (findProperty("openkor.keystoreFile") as String?)
        ?: System.getenv("OPENKOR_KEYSTORE_FILE")
    val releaseStorePassword = (findProperty("openkor.keystorePassword") as String?)
        ?: System.getenv("OPENKOR_KEYSTORE_PASSWORD")
    val releaseKeyAlias = (findProperty("openkor.keyAlias") as String?)
        ?: System.getenv("OPENKOR_KEY_ALIAS")
    val releaseKeyPassword = (findProperty("openkor.keyPassword") as String?)
        ?: System.getenv("OPENKOR_KEY_PASSWORD")

    signingConfigs {
        if (
            !releaseStoreFilePath.isNullOrBlank() &&
            !releaseStorePassword.isNullOrBlank() &&
            !releaseKeyAlias.isNullOrBlank() &&
            !releaseKeyPassword.isNullOrBlank()
        ) {
            create("release") {
                storeFile = file(releaseStoreFilePath)
                storePassword = releaseStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
            }
        }
    }

    buildTypes {
        release {
            signingConfigs.findByName("release")?.let {
                signingConfig = it
            }
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    buildFeatures {
        // `android-activity 0.6.1` compiles its own bundled GameActivity C++ glue and statically
        // links `c++_static` + `c++abi`; enabling prefab conflicts with those bundled symbols.
        prefab = false
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    sourceSets {
        getByName("debug") {
            jniLibs.directories.add(layout.buildDirectory.dir("rustJniLibs/debug").get().asFile.path)
        }
        getByName("release") {
            jniLibs.directories.add(layout.buildDirectory.dir("rustJniLibs/release").get().asFile.path)
        }
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.games.activity)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.viewmodel.ktx)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.material)

    testImplementation(libs.junit)
}

val cargoWorkspaceDir: File = rootProject.projectDir.parentFile
val androidSdkDirProvider = androidComponents.sdkComponents.sdkDirectory

fun resolveCargoBinary(): String {
    val envCargo = System.getenv("CARGO")
    if (!envCargo.isNullOrBlank() && File(envCargo).canExecute()) {
        return envCargo
    }
    val userHomeCargo = File(System.getProperty("user.home"), ".cargo/bin/cargo")
    if (userHomeCargo.canExecute()) {
        return userHomeCargo.absolutePath
    }
    return "cargo"
}

fun registerCargoNdkTask(name: String, variantName: String, release: Boolean) =
    tasks.register<Exec>(name) {
        group = "build"
        description = "Builds crates/openkor-android (arm64-v8a) via cargo-ndk ($variantName)"
        workingDir = cargoWorkspaceDir

        val outJniLibsDir: File = layout.buildDirectory.dir("rustJniLibs/$variantName").get().asFile
        val cargoBin = resolveCargoBinary()
        val cargoBinDir = File(cargoBin).parentFile?.absolutePath
        val existingPath = System.getenv("PATH").orEmpty()
        val mergedPath =
            if (!cargoBinDir.isNullOrBlank() && !existingPath.split(File.pathSeparator).contains(cargoBinDir)) {
                "$cargoBinDir${File.pathSeparator}$existingPath"
            } else {
                existingPath
            }
        environment("PATH", mergedPath)

        val args = mutableListOf(
            cargoBin,
            "ndk",
            "--platform",
            "26",
            "-t",
            "arm64-v8a",
            "-o",
            outJniLibsDir.absolutePath,
            "build",
            "-p",
            "openkor-android",
        )
        if (release) {
            args += "--release"
        }
        commandLine(args)

        doFirst {
            val sdkPath = androidSdkDirProvider.orNull?.asFile?.absolutePath
                ?: System.getenv("ANDROID_HOME")
                ?: System.getenv("ANDROID_SDK_ROOT")
            if (!sdkPath.isNullOrBlank()) {
                environment("ANDROID_HOME", sdkPath)
                environment("ANDROID_SDK_ROOT", sdkPath)
            }
            outJniLibsDir.mkdirs()
        }
    }

val buildRustDebug = registerCargoNdkTask("buildRustDebug", variantName = "debug", release = false)
val buildRustRelease = registerCargoNdkTask("buildRustRelease", variantName = "release", release = true)

tasks.matching { it.name == "mergeDebugJniLibFolders" }.configureEach {
    dependsOn(buildRustDebug)
}

tasks.matching { it.name == "mergeReleaseJniLibFolders" }.configureEach {
    dependsOn(buildRustRelease)
}
