# This Meson script is experimental and potentially incomplete. It is not part
# of the supported build system for Micro-Manager or mmCoreAndDevices.

catch2_with_main_dep = dependency(
    'catch2-with-main',
    allow_fallback: true,
    include_type: 'system',
    required: get_option('tests'),
    disabler: true,
)

mmdevice_test_sources = files(
    'CameraImageMetadata-Tests.cpp',
    'DeviceUtils-Tests.cpp',
    'FloatPropertyTruncation-Tests.cpp',
    'MMTime-Tests.cpp',
    'RegisteredDeviceCollection-Tests.cpp',
    'XYStageStepsUm-Tests.cpp',
)

mmdevice_test_exe = executable(
    'MMDeviceTests',
    sources: mmdevice_test_sources,
    include_directories: mmdevice_include_dir,
    link_with: mmdevice_lib,
    dependencies: catch2_with_main_dep,
)

test(
    'MMDevice unit tests',
    mmdevice_test_exe,
)

mmdevice_cpp14_test_exe = executable(
    'MMDeviceCpp14Tests',
    sources: files('FromChars-Cpp14-Tests.cpp'),
    include_directories: mmdevice_include_dir,
    link_with: mmdevice_lib,
    dependencies: catch2_with_main_dep,
    override_options: ['cpp_std=c++14'],
)

test(
    'MMDevice C++14 unit tests',
    mmdevice_cpp14_test_exe,
)

mmdevice_cpp17_test_exe = executable(
    'MMDeviceCpp17Tests',
    sources: files('FromChars-Tests.cpp'),
    include_directories: mmdevice_include_dir,
    link_with: mmdevice_lib,
    dependencies: catch2_with_main_dep,
    override_options: ['cpp_std=c++17'],
)

test(
    'MMDevice C++17 unit tests',
    mmdevice_cpp17_test_exe,
)
