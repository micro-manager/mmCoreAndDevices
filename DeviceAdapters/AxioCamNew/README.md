# AxioCamNew device adapter

Micro-Manager device adapter for ZEISS Axiocam USB 3.0 cameras (Axiocam 305, 503, 506, 705, 712, …), using the ZEISS Axiocam SDK. Tested with an Axiocam 305 color.

This is separate from the `AxioCam` adapter in Micro-Manager, which only supports the old FireWire Axiocams (HRm/HRc/MRm/MRc).

Written by Megan Qianhong Loh.

## Devices

| Device | Purpose |
| --- | --- |
| `AxioCam Hub` | Initializes the SDK and lists the connected cameras. Add this in the Hardware Configuration Wizard. |
| `AxioCam0`, `AxioCam1`, … | One camera per connected Axiocam, offered by the hub. |

## Properties

| Property | Description |
| --- | --- |
| `Exposure` | Exposure time in ms. |
| `Binning` | Binning factors supported by the camera. Image size changes accordingly (e.g. 2464 × 2056 at 1, 1232 × 1028 at 2 on the Axiocam 305). |
| `PixelType` | `GRAY8`/`GRAY12`/`GRAY14` (mono) or `RGB24`/`RGB36`/`RGB42` (color), as supported by the camera. Color is always delivered as 8 bit per channel RGB32, the only color format Micro-Manager Studio displays; RGB36/42 are processed at 12/14 bit and then scaled. |
| `Gain` | Analog gain (only if the camera reports a gain range). For the Axiocam 503/506/512, ZEISS recommends 0 (1×), 167 (2×) or 266 (3×). |
| `WhiteBalance_Auto` | Set to **Run now** with a neutral (white/gray) area in view: snaps an image and sets the white balance from the mean color of the central half. Returns to `Idle`. |
| `WhiteBalance_Red/Green/Blue` | SDK white balance values. Only their ratios matter: each channel is divided by its value relative to the smallest one. Save them in a configuration preset to restore a balance. |
| `WhiteBalance_Preset` | ZEISS presets `3200K (Tungsten)` and `5500K (Daylight)`. Can keep showing the last preset after a custom or auto white balance. |
| `ColorProcessing` | On (default): color correction to sRGB. Off: raw sensor color, slightly less noise. |
| `CCDTemperature` | Sensor temperature in °C (read only). |
| `ReadoutTime` | Sensor readout time in ms for the current settings (read only). |
| `CameraName`, `CameraID`, `SensorType` | Model, serial number and color/mono (read only). |

Fixed settings (not properties): high quality color demosaicing, camera buffering on, no frame delay, averaging left at the camera default.

Exposure sequencing (up to 7 exposures) is supported for Multi-D acquisitions where channels differ only in exposure; it has not been tested on hardware yet.

## Image metadata

Sequence images carry the standard camera tags (camera label, image number, binning, `ElapsedTime-ms`) plus `AxioCam-FrameTime`, the camera's own frame time stamp in µs. `ElapsedTime-ms` is derived from this time stamp rather than from when the frame reached Micro-Manager, so it does not depend on processing delays.

## Behavior worth knowing

- **Startup pixel type.** After power-on the camera reports the configured pixel type but delivers 14 bit mono until the type is really changed. The adapter switches to another type and back during initialization to fix this.
- **Wrong-format frames.** Every image's format is read from its header. A snap that arrives in a different format than set is retaken up to 3 times. In sequences such a frame is converted instead (mono shown as gray), and logged.
- **Corrupted frames (transfer/sync errors)** are never passed on as image data. A snap or auto white balance is retaken up to 3 times; if no clean frame is obtained, the snap fails with an image error and the white balance is left unchanged. In sequences the frame is dropped, or, when the acquisition is set to stop on overflow, the acquisition stops with an error.
- **Frame pool overflow.** If processing falls behind the camera, frames are dropped. With stop on overflow set, the acquisition instead stops with a buffer overflow error, after the frames already received have been delivered.
- **Incomplete sequences.** A finite sequence that ends on its own with fewer images than requested (frames dropped or not processed) ends with error 10008. Stopping a sequence yourself does not cause this.
- **Color changes during Live.** Live frames are processed with settings captured when Live started, so changing `ColorProcessing` or the white balance during Live briefly restarts the camera's acquisition. Finite Multi-D sequences are not restarted.
- **Changing binning, pixel type or ROI** is refused with a "camera busy" error while an acquisition is running; stop Live first.
- **The sequence interval** is ignored: the camera runs as fast as exposure and readout allow.

## Diagnostics

`AxioCam0` lines in the CoreLog (`<Micro-Manager folder>\CoreLogs`):

| Message | Meaning |
| --- | --- |
| `Camera settings: buffering …, averaging …` | Camera state at initialization. |
| `Camera delivered X bpp while set to Y bpp` | A frame arrived in another format and was converted. |
| `Snap: unusable frame (…)` | A snap was retaken (wrong format or transfer errors). |
| `Auto white balance: transfer errors (…)` | A white balance image was retaken, or the white balance was not applied. |
| `Sequence: transfer errors at image N (…), dropping frame` / `stopping` | A corrupted sequence frame was dropped, or stopped the acquisition. |
| `Sequence: frame pool exhausted after N images, stopping` | Processing fell behind with stop on overflow set. |
| `Sequence incomplete: inserted N of M images` | A finite sequence ended early (error 10008). |
| `Sequence started …` / `Sequence finished: received N, inserted M, dropped K` | Per acquisition (debug log). |
| `Snap: …, processing […]` | Format and SDK processing steps of each snapped image (debug log). |

Adapter errors are numbered 10001–10008. SDK errors are reported as 10100 + the SDK error code (e.g. 10110 = camera busy).

## Building

Requirements: Visual Studio 2022 (v143 toolset), the `mmCoreAndDevices` repository, and the ZEISS Axiocam SDK 3.13 in the private third-party folder (`MM_3RDPARTYPRIVATE`, the `3rdparty` folder next to `micro-manager`):

```
<parent folder>
├── 3rdparty\Zeiss\AxioCam\axiocam_ng_sdk_3.13_9\AxiocamSDK\api\
│   ├── include\            mcam_zei.h, mcam_zei_ex.h, …
│   └── lib\                axcam64.lib
├── 3rdpartypublic\
└── micro-manager\mmCoreAndDevices\DeviceAdapters\AxioCamNew\
```

The project `AxioCamNew` is part of `micromanager.sln`. Build it (Release, x64) from Visual Studio or with:

```
MSBuild.exe DeviceAdapters\AxioCamNew\AxioCamNew.vcxproj /p:Configuration=Release /p:Platform=x64
```

Output: `mmgr_dal_AxioCamNew.dll` in `build\Release\x64\` next to the solution (or under `DeviceAdapters\AxioCamNew\` when the project file is built on its own). The code builds against device interface 74 and 75.

## Installing

1. Copy `mmgr_dal_AxioCamNew.dll` and `axcam64.dll` (from the ZEISS SDK) into the Micro-Manager folder.
2. The adapter must be built against the same **device interface version** as the Micro-Manager installation (`Help > About Micro-Manager`). Otherwise it is not offered in the Hardware Configuration Wizard. Rebuild after updating `mmCoreAndDevices` to a new interface version.
3. For Python, `pymmcore` must match the same interface version (the fourth number, e.g. `pymmcore 12.5.1.75.0` for interface 75).
4. Close ZEN while using the camera from Micro-Manager.
