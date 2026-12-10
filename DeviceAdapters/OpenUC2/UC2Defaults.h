#pragma once
#include <string>

#define ERR_INCORRECT_FIRMWARE 10001
#define ERR_GOAL_POSITION_OUT_OF_BOUNDS 10002
#define ERR_SPEED_TOO_LARGE 10003
#define ERR_SPEED_TOO_SMALL 10004
#define ERR_UC2JSON_ERR  10005
#define ERR_UC2_NO_ANSWER 10006
#define ERR_UC2_NO_HUB 10007
#define ERR_UC2_EMERGENCY 10008
#define ERR_UC2_COMMAND_FAILED 10009
#define ERR_UC2_INVALID_STEPPER 10010


//////////////////////////////////////////////////
///                                            ///
///	Developped by Christian Karras, April 2025 ///
///                                            ///
//////////////////////////////////////////////////

class UC2Defaults {
public:

    // Serial communication
    // With the port's DTR property set to 'Disable' an ESP32 is held in / pulled through reset when the port
    // opens; ports must use DTR 'Enable' (see Readme). /state_get is repeated FirmwareQueryAttempts times,
    // waiting FirmwareAttemptTimeoutMs each.
    static constexpr int FirmwareQueryAttempts = 5;
    static constexpr int FirmwareAttemptTimeoutMs = 1000;
    static constexpr int CommandAnswerTimeoutMs = 2000;    // max. wait for any other answer (e.g. /motor_get)
    static constexpr int SerialPollSleepMs = 5;            // sleep between two reads while waiting for an answer
    static constexpr int ReaderIntervalMs = 25;            // background reader: interval between two reads
    static constexpr int PositionRefreshMs = 500;          // default: ask for positions this often while idle (0 = off)

    // Motion supervision (Busy()):
    // The firmware reports {"isDone":1} per axis and {"qid":N,"state":"done"} at the end of a move command,
    // but for short moves only ~0.5 s after the motor stopped. Once a move has taken longer than expected
    // (distance / speed + MotionGraceMs) the
    // adapter polls the position every PositionPollIntervalMs and treats the move as finished when the axis
    // is at its target or has not moved for MotionStableChecks consecutive polls. After expected +
    // MotionHardTimeoutMs the move is considered finished in any case (and a warning is logged).
    static constexpr int MotionGraceMs = 100;
    static constexpr int PositionPollIntervalMs = 200;
    static constexpr int MotionStableChecks = 2;
    static constexpr int MotionHardTimeoutMs = 10000;
    static constexpr int HomingMinDurationMs = 500;       // homing has no known target; don't check stability before this

    // Axes. Firmware stepper ids: 0 = A, 1 = X, 2 = Y, 3 = Z (4..9: further axes, e.g. on the CAN bus).
    // The ids, step sizes and soft limits can be changed with pre-init properties of the stage devices.
    static constexpr int XAxID = 1;
    static constexpr int YAxID = 2;
    static constexpr int ZAxID = 3;
    static constexpr double StepSizeUm = 0.3125;     // 1 mm = 3200 steps

    static constexpr int AxSpeed = 5000;             // steps/s
    static constexpr int AxMinSpeed = 1;
    static constexpr int AxMaxSpeed = 40000;
    static constexpr int AxMaxAcceleration = 1000000; // steps/s^2 (0 = no ramp)

    // Soft limits (um); only enforced if the stage's SoftLimits property is "On".
    // Without homing, the firmware's position counter starts wherever the board was switched on.
    static constexpr double SoftLimitMinUm = -100000.0;
    static constexpr double SoftLimitMaxUm = 100000.0;

    // Homing: direction POS/NEG, endstop polarity sent to the firmware as 1 (POS) or 0 (NEG),
    // timeout = firmware homing timeout in ms.
    static constexpr int HomingTimeOut = 20000;
    static constexpr int HomingEndStopPolarity = 1;
    static constexpr int HomingSpeed = 1000;
    static constexpr int HomingDirection = 1;
    static constexpr int MinHomingTimeOut = 0;
    static constexpr int MaxHomingTimeOut = 120000;

    // State info for confirming firmware -> currently only checking for UC2_Feather
    static constexpr const char* StateIdentName = "UC2_Feather";

    // Lasers: device openUC2-LaserN drives firmware LASERid laserId_N by default (pre-init property LaserId)
    static constexpr int laserId_1 = 0;
    static constexpr int laserId_2 = 1;
    static constexpr int laserId_3 = 2;
    static constexpr int laserId_4 = 3;
    static constexpr const char* laserName1 = "UC2Laser1";
    static constexpr const char* laserName2 = "UC2Laser2";
    static constexpr const char* laserName3 = "UC2Laser3";
    static constexpr const char* laserName4 = "UC2Laser4";
    static constexpr int maxLaserPower = 1024;       // used if the firmware does not report LASERmax
    static constexpr int minLaserPower = 0;
};
