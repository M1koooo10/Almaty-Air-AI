plugins {
    id("com.android.application")
}

android {
    namespace = "kz.almatyair.app"
    compileSdk = 36

    defaultConfig {
        applicationId = "kz.almatyair.app"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    // Сайт (web/) кладётся в APK как есть: интерфейс работает без сети, данные приложение берёт свежими,
    // когда опубликованный сайт доступен (см. MainActivity).
    sourceSets {
        getByName("main") {
            assets.directories.add("../../web")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
}
