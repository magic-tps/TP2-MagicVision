# MagicVision Android Build Tools

Portable tools prepared with user authorization on 2026-10-01. They do not change
Windows' global PATH and do not download inference models.

| Tool | Version |
|---|---|
| Flutter | 3.35.3, original project framework revision a402d9a437 |
| Dart | 3.9.2 |
| Eclipse Temurin JDK | 21.0.12.1+1 |
| Android platforms | APIs 34, 35 and 36 |
| Android build-tools | 35.0.0 |
| NDK | 27.0.12077973 |
| CMake | 3.22.1 |
| ADB | 37.0.1 |

Download archives are SHA256-verified by `install_build_tools.ps1`. The user
explicitly authorized accepting Android SDK licenses. Android Studio is not
installed or required for this command-line build environment.

From the workspace root:

```powershell
. .\.android_tools\use_build_tools.ps1
flutter doctor -v
adb devices -l
Set-Location .\01_app_magicvision_final\app_flutter_magicvision
flutter analyze
flutter test
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal
```

Flutter's Windows desktop feature is disabled for this Android-only toolchain
to avoid requiring Windows Developer Mode just to generate desktop plugin
symlinks. No app platform directories were deleted. Reenable it when needed
using `flutter config --enable-windows-desktop`.

Java uses Windows' existing trusted ROOT certificates for HTTPS downloads in
this shell. This resolves the observed PKIX errors without disabling certificate
verification, importing new roots, or modifying Java's global trust store.
The app runtime is unaffected by this host-only setting.

Official sources: [Flutter archives](https://docs.flutter.dev/install/archive),
[Android SDK tools](https://developer.android.com/studio#command-line-tools-only),
[Adoptium archive setup](https://adoptium.net/installation/archives),
[Java Windows certificate provider](https://docs.oracle.com/en/java/javase/17/security/oracle-providers.html).

The app's original `android/local.properties` and historical debug APK were
backed up under `respaldo_pre_prueba_s25_20261001/` before replacement.

Verified: clean Flutter analysis, 87 Flutter tests passed / 1 skipped, normal
debug APK built and installed, native Android integration test passed offline.
Two real camera/CERM captures completed; the user confirmed audible TTS offline.
The saved normal APK is `test_artifacts/magicvision_campus22_local_debug_arm64.apk`.
Device evidence and limitations: [S25 validation](../MAGICVISION_S25_VALIDATION.md).
