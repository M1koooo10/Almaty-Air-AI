plugins {
    id("com.android.application") version "9.4.1" apply false
}

// AGP 9.4.1 тянет Kotlin Gradle Plugin 2.2.10; закрепляем 2.3.21 — он уже есть в локальном кэше Gradle,
// поэтому проект собирается с --offline, ничего не скачивая. Сам код приложения на Java.
buildscript {
    dependencies {
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.3.21")
    }
}
