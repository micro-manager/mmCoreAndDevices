# openUC2 Micro-Manager device adapter

Micro-Manager device adapter for openUC2 microscopes driven by the UC2 ESP32 firmware
(JSON over USB serial). It provides:

| Device | Type | What it does |
|---|---|---|
| `openUC2-Hub` | Hub | Owns the serial port, checks the firmware, shows `FirmwareName` / `FirmwareVersion` / `EmergencyStop` |
| `openUC2-XYStage` | XY stage | Steppers X (id 1) and Y (id 2), moved together in one command |
| `openUC2-ZStage` | Stage (focus) | Stepper Z (id 3) |
| `openUC2-Laser1` … `Laser4` | Shutter | Firmware laser ids 0–3; open/close switches the laser, `UC2LaserPower` / `PowerPercent` set the power |
| `openUC2-Stage` | Stage | One more axis on any stepper (default 0 = A axis), e.g. a rotator or extra focus |
| `openUC2-ObjectiveSlider` | State device | Objective slider / turret / filter slider on one stepper (default A axis), positions in steps |
| `openUC2-LEDMatrix` | Shutter | LED matrix: open shows `Pattern` (Fill, Left, Right, Top, Bottom, Rings, Circles) in `Red`/`Green`/`Blue` |

`openUC2-LED-Laser`, the single shutter of the first adapter version, still loads (as `openUC2-Laser2`, laser
id 1), so old configuration files keep working.

Tested on firmware `UC2_Feather v2026.0.0-beta.4` (`esp32_UC2_canopen_standalone_v4`) with Micro-Manager 2.0.3
nightly 20260430 (device interface 75).

The camera is not part of this adapter; add your camera's own Micro-Manager adapter
(e.g. Daheng) in the hardware configuration wizard.

Originally developed by Christian Karras (April 2025, tested with Micro-Manager 2.0.3 20250304,
firmware `UC2_Feather V2.0`, Daheng Mercury 2 / MV-CE060-10UC).

## Setting up in Micro-Manager

1. Start Micro-Manager with the "None" configuration.
2. Devices → Hardware Configuration Wizard → Create new configuration.
3. Add `openUC2` → `openUC2-Hub` and select the board's COM port. **Scan** (device detection) sets the port to
   115200 baud with DTR on and checks the firmware; without scanning, set `BaudRate` to `115200` and `DTR` to
   `Enable` yourself.
4. Select the devices the hub offers (it only offers lasers that have an output pin in the firmware and the LED
   matrix if the firmware has one), add your camera, finish the wizard and save the configuration.

**DTR must be `Enable`.** ESP32 boards use DTR/RTS for their auto-reset circuit. With `DTR` set to `Disable`
(the SerialManager default) opening the port holds or pulls the board through a reset, and many boards also drop
off USB while rebooting, so the board never answers. The hub's error message points this out.

If the board does not answer (wrong port, wrong baud rate, DTR, port in use by ImSwitch or a serial monitor),
loading the hub fails after about 5 s with an error saying so.

Example configurations: `UC2_NoCam_Port5.cfg`, `UC2_Daheng_Port5.cfg` (adjust the COM port).

### Lasers
- Pick a laser as the shutter device; open/close switches it on/off (switch "Auto" shutter off if you want manual control).
- Set the power in the Device Property Browser: `openUC2-LaserN` → `UC2LaserPower` (0 … `MaxValue`, read from the
  firmware, usually 1024) or `PowerPercent`.
- `FirmwarePin` shows the output pin the firmware uses (-1: none). Each command waits for the board's confirmation.
- The pre-init property `LaserId` maps a device to another firmware laser id. By default `Laser1` is laser id 0,
  which many boards do not wire; `Laser2`–`Laser4` are ids 1–3 (the firmware's `LASER1`–`LASER3`).
- At start-up the devices take over the laser state the board reports; nothing is switched.

### Objective slider
- Pre-init: `StepperId` (default 0, the A axis) and `NumberOfPositions` (2–10).
- Set the absolute stepper position of each slot in `Position-N-Steps` (all 0 by default, so nothing moves until
  they are set); labels default to `Position-1` … and can be renamed as usual.
- `Home` → `Start` homes the axis with `HomeSpeed`/`HomeDirection` (default `NEG`)/`HomePolarity`/`HomeTimeout`;
  `Speed` and `Acceleration` apply to slot changes.
- The current firmware has no `/objective_act` any more (it answers "unknown task"); this device uses plain
  stepper moves and works with any firmware.

### Extra axis / rotator
`openUC2-Stage` is the Z stage on another stepper: pre-init `StepperId` (default 0) and `StepSizeUm`. For a
rotator set `StepSizeUm` to the angle per step; positions then read in degrees.

### Stage sequencing (hardware-timed stage scans)
With the hub's `StageSequencing` = `On`, the XY stage (steppers 1/2) and the Z stage (stepper 3) report
themselves as sequenceable (max. 150 points; Z also linear sequences). Micro-Manager then hands whole position
lists to the adapter, which sends them as one firmware stage scan: at every point the board moves, waits
`SequenceSettleMs`, fires the camera trigger (`SequenceTriggerMs` pulse), waits `SequenceExposureMs` and moves
on. XY and Z lists started together become one scan. The scan starts `SequenceStartDelayMs` (default 200 ms)
after Micro-Manager starts the sequence, so the camera can arm first.

- The camera must run in external-trigger mode and be wired to the board's camera trigger output
  (`CAMERA_TRIGGER_PIN` in the firmware's pin configuration). Boards without one only send `{"cam":1}`
  notifications, which the hub counts in `SequenceTriggers`.
- `SequenceSpeed`/`SequenceAcceleration` set the moves of the scan; all lights are switched off by the firmware
  during the scan (illumination per point is not used).
- `SequenceStatus` shows `Waiting`, `Running` or `stage scan finished: N frames, complete|aborted ...`.
- Only steppers 1/2/3 can be scanned (fixed in the firmware); with other `StepperId`s the stages are not sequenceable.

### LED matrix
- Open/close switches the pattern on/off; changing `Pattern`, `Radius`, `Red`, `Green` or `Blue` while it is on
  is applied at once.

### Stages
- Use the normal Micro-Manager stage controls. X and Y moves go to the board in one `/motor_act` command.
- Pre-init properties: `StepperIdX`/`Y`/`Z` (firmware stepper 0–9; 0 = A axis), `StepSizeUmX`/`Y`/`Z`
  (default 0.3125 µm/step).
- `SpeedX`/`Y`/`Z` (steps/s) and `AccelerationX`/`Y`/`Z` (steps/s², 0 = no ramp) apply to all moves.
- Soft limits: `SoftLimits` `On`/`Off` (default `Off`) with `SoftLimitMinUm*`/`SoftLimitMaxUm*`, in the firmware's
  coordinates (steps × step size). Moves outside are refused. Without homing, the firmware's position counter
  starts wherever the board was switched on, so enable them only after homing or setting the origin.
- `SetOrigin` (Micro-Manager's "Zero") sets the firmware's position counters to 0; `SetAdapterOrigin` only shifts
  the coordinates in the adapter.
- Homing: `HomeDirection*` (`POS`/`NEG`), `HomePolarity*` (`POS` → endstop polarity 1, `NEG` → 0),
  `HomeSpeed*` and `HomeTimeout*` (firmware homing timeout in ms, default 20000). The firmware homes one axis per
  command; XY homing sends X then Y.
- End of moves: the board reports positions while moving, `isDone:1` per axis and `"state":"done"` per command,
  but for short moves only ~0.5 s late. The adapter polls the position shortly after the expected end of a move
  and finishes the move as soon as the axis is at its target (or has stopped, or after a hard timeout).
- The hub asks for the positions every `PositionRefreshMs` (default 500, 0 = off) while no axis moves, so
  joystick moves are seen, and reports changes through Micro-Manager's stage position callbacks.
- `HardLimitX`/`Y`/`Z` show the endstop state from the board (`OK`, `Triggered`, `Disabled`, `Unknown`); it is read
  at start-up and with every 4th position refresh.
- If the board reports an emergency stop (`EmergencyStop` = `Active`), moves and switching lasers on are refused
  until it is released.

### Protocol notes
Every command carries a `qid`; the firmware echoes it, which is how answers are matched to commands. Older
firmware without qid echo still works (answers without a qid are accepted). A `{"return":0,"error":...}` answer
makes the command fail with the firmware's text; `{"qid":-1,"success":-1}` (task unknown to the firmware) makes
it fail at once with "not supported by this firmware".

## Compile-time settings

Default axis ids, step size, speeds, soft limits, homing settings, laser ids, timeouts and the expected firmware
name (`UC2_Feather`) are in `UC2Defaults.h`.

## Building

The adapter builds inside a checkout of
[micro-manager/mmCoreAndDevices](https://github.com/micro-manager/mmCoreAndDevices). The DLL has to be built
against the same device interface version as the Micro-Manager you load it into (current nightlies: 75).

Visual Studio 2022 (v143 toolset), from anywhere:

```powershell
msbuild openUC2.vcxproj /p:Configuration=Release /p:Platform=x64 /p:MMCoreAndDevicesDir=C:\path\to\mmCoreAndDevices /p:SolutionDir=C:\path\to\output\
```

If this folder sits at `mmCoreAndDevices\DeviceAdapters\OpenUC2`, `MMCoreAndDevicesDir` can be omitted.
The result is `build\Release\x64\mmgr_dal_openUC2.dll` under `SolutionDir`; copy it into the Micro-Manager
installation folder. `Makefile.am` is provided for the Linux/macOS autotools build inside mmCoreAndDevices.

GitHub Actions (`.github/workflows/build.yml`) builds the adapter against mmCoreAndDevices `main`,
runs the simulator tests and uploads the DLL as an artifact.

## Bringing a new version into Micro-Manager

Micro-Manager ships the adapter from
[micro-manager/mmCoreAndDevices](https://github.com/micro-manager/mmCoreAndDevices), folder
`DeviceAdapters/OpenUC2`. This repository is where it is developed and tested; changes reach Micro-Manager
through a pull request from the fork [openUC2/mmCoreAndDevices](https://github.com/openUC2/mmCoreAndDevices).

`tools/sync_to_mmcoreanddevices.py` copies the adapter into a checkout and checks that the build files are
complete (every source listed in `Makefile.am`, `openUC2.vcxproj` and its filters, `#include` names match
the file names exactly, project GUID unchanged, adapter registered in the autotools and Visual Studio builds).
Tests, example configurations and CI files stay here.

```powershell
git clone https://github.com/openUC2/mmCoreAndDevices; cd mmCoreAndDevices
```

```powershell
git remote add upstream https://github.com/micro-manager/mmCoreAndDevices; git fetch upstream; git switch -c openuc2-update upstream/main
```

```powershell
python ..\openUc2MicroManagerDeviceAdapter\tools\sync_to_mmcoreanddevices.py . --stage
```

Then build `DeviceAdapters\OpenUC2\openUC2.vcxproj` in the checkout, commit, push the branch to
`openUC2/mmCoreAndDevices` and open the pull request against `micro-manager/mmCoreAndDevices` `main`.
`--check` only compares the two copies (exit code 1 if they differ). Upstream builds Micro-Manager nightly; the
adapter is in the next nightly after the pull request is merged.

The CI of this repository also runs the script and compiles all sources with gcc, as upstream's Linux build does.

## Testing without hardware

`tests/UC2FirmwareSim` is a Micro-Manager serial port device that emulates the firmware as measured on a real
board (qid echo, move acknowledgements and done messages, setpos, homing, lasers, LED matrix, module list, full
status with hard limits, coordinate stage scans with trigger notifications) and can inject faults (`Mute`,
`DropIsDone`, `LegacyFirmware`, `FirmwareName`, `Emergency`, `ExternalMoveX`, `HardLimitX`, `RejectTask`).
`tests/test_adapter_sim.py` loads it together with the adapter in [pymmcore](https://pypi.org/project/pymmcore/)
and checks initialisation, detection, moves, origin, soft limits, homing, e-stop, position refresh, hard limits,
unsupported tasks, lasers, the LED matrix, the objective slider, the extra axis and stage sequencing (32 tests):

```powershell
msbuild tests\UC2FirmwareSim\UC2FirmwareSim.vcxproj /p:Configuration=Release /p:Platform=x64 /p:MMCoreAndDevicesDir=C:\path\to\mmCoreAndDevices /p:SolutionDir=C:\path\to\output\
```

```powershell
$env:UC2_ADAPTER_DIR = "C:\path\to\output\build\Release\x64"; python tests\test_adapter_sim.py
```

pymmcore's device interface version must match the one the DLLs were built against.

`tests/test_adapter_hardware.py` is a smoke test for a real board (small moves that return to the start, no
homing, lasers and LEDs only switched off). It needs `mmgr_dal_SerialManager.dll` from a Micro-Manager
installation of the same interface version (`MM_DIR`) and the port (`UC2_PORT`).

## Known limitations
- Homing longer than Micro-Manager's `Core-TimeoutMs` (default 5 s) makes `waitForDevice` report a timeout; raise that core property if needed.
- Not supported because the current firmware has no such commands: heater/temperature (`/heat_act`), the
  firmware objective controller (`/objective_act`), the CAN rotator task (`/rotator_act`). Galvo, laser
  despeckle/strobe, single LEDs, motor enable and strobed sweeps are not implemented.
- Lasers and the LED matrix are not sequenceable; stage scans run with all lights off.
- There is no check of a minimum firmware version.
