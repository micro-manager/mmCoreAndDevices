#pragma once
#include <string>
#include <vector>
#include <utility>
#include <chrono>
#include <map>


//////////////////////////////////////////////////
///                                            ///
///	Developped by Christian Karras, April 2025 ///
///                                            ///
//////////////////////////////////////////////////

/// <summary>
/// State of one stepper as reported by the firmware, plus the adapter's motion supervision
/// </summary>
struct Stepper {
    int stepperid = 0;
    long position = 0;
    unsigned long positionUpdates = 0;   // incremented whenever the firmware reports a position
    bool isActivated = false;
    // hard limit (endstop) state from the full /motor_get status
    bool hardLimitKnown = false;
    bool hardLimitEnabled = false;
    bool hardLimitTriggered = false;

    // Motion supervision (see UC2Hub::UpdateMotion)
    bool isMoving = false;
    int moveQid = -1;                    // qid of the command that started the current move
    bool hasTarget = false;              // false while homing
    long target = 0;
    double expectedMs = 0;               // expected duration of the current move
    double hardTimeoutMs = 0;            // move is given up after this time
    std::chrono::steady_clock::time_point moveStart{};
    std::chrono::steady_clock::time_point lastPoll{};
    unsigned long updatesAtStart = 0;
    long lastPolledPos = 0;
    unsigned long lastPolledUpdates = 0;
    int stableCount = 0;
};

/// <summary>
/// One laser channel as reported by /laser_get
/// </summary>
struct LaserInfo {
    int id = 0;
    bool known = false;   // reported by the firmware
    int pin = -1;         // -1: no output configured on the board
    int val = 0;
    int max = 1024;
};

/// <summary>
/// One point of a firmware stage scan (absolute steps; X/Y/Z are firmware steppers 1/2/3)
/// </summary>
struct ScanPoint {
    long x = 0;
    long y = 0;
    bool hasZ = false;
    long z = 0;
};

/// <summary>
/// One axis of a /motor_act command
/// </summary>
struct MoveSpec {
    int stepperId = 0;
    long value = 0;       // absolute position or relative distance (steps)
    bool isAbs = true;
    int speed = 1000;     // steps/s
    int acceleration = 0; // steps/s^2, 0 = no acceleration ramp
    long target = 0;      // absolute target (for supervision)
};

enum returnState
{
    UNKNOWN,
    EMPTY,
    JSON_CORRUPT,
    FIRMWARE_INVALID,
    FIRMWARE_VALID,
    LASER,
    MOTOR,
    HOME,
    MESSAGE_SUCCESS,
    DONE,         // {"qid":N,"state":"done"} (also "error" / "timeout")
    RETURN,       // {"qid":N,"return":1} or {"return":0,"error":"..."}
    EMERGENCY,    // {"emergency":{"active":1,...}}
    MODULES,      // {"modules":{"led":1,"motor":1,...}}
    STAGESCAN,    // {"stagescan":true,"frames":N,"moveTimeouts":k,"aborted":0|1,"qid":q,"success":0|1}
    CAM           // {"cam":1,"frame":n} (camera trigger fired during a stage scan)
};

class UC2Tools {
public:
    static constexpr int NumSteppers = 10;   // firmware stepper ids 0..9 (A, X, Y, Z, then CAN axes)
    static constexpr int NumLasers = 8;
    static constexpr int NoQid = -1000;

    UC2Tools();

    // ---- commands (without qid; UC2Hub tags them) ----
    static std::string cmdFirmWareInfo();
    static std::string cmdGetPos();
    static std::string cmdGetStatus();   // full /motor_get (positions, running, hard limits)
    /// Coordinate stage scan: move to each point, tPre ms -> trigger (tTrig ms) -> tPost ms
    static std::string cmdStageScan(const std::vector<ScanPoint>& points, int tPre, int tPost, int tTrig, int speed, int acceleration);
    static std::string cmdStopStageScan();
    static std::string cmdMove(const std::vector<MoveSpec>& moves);
    static std::string cmdStopMotor(int stepperId);
    static std::string cmdSetPosition(const std::vector<std::pair<int, long>>& positions);
    /// direction >= 0: positive, < 0: negative; polarity > 0 -> 1, otherwise 0
    static std::string cmdHome(int stepperId, int timeOut, int speed, int direction, int polarity);
    static std::string cmdLaserInfo();
    static std::string cmdModules();
    static std::string cmdSetLaser(int laserId, int value, int maxValue);
    static std::string cmdLedOff();
    static std::string cmdLedFill(int r, int g, int b);
    static std::string cmdLedHalves(const std::string& region, int r, int g, int b);
    static std::string cmdLedRadius(const std::string& action, int radius, int r, int g, int b);   // "rings" / "circles"

    /// Adds "qid":N to a command
    static std::string TagQid(const std::string& cmd, int qid);

    /// <summary>
    /// Analyses one message from the firmware and updates steppers, lasers, firmware info, ...
    /// Never throws.
    /// </summary>
    returnState parseJSon(const std::string& JsonString);

    static std::string returnStateToString(returnState state);
    static bool IsValidStepper(int idx) { return idx >= 0 && idx < NumSteppers; }
    static bool IsValidLaser(int idx) { return idx >= 0 && idx < NumLasers; }

    // Getter
    const Stepper& GetStepper(int idx) const { return steppers_[idx]; }
    Stepper& GetStepperMutable(int idx) { return steppers_[idx]; }
    long GetPos(int idx) const { return steppers_[idx].position; }
    const LaserInfo& GetLaser(int idx) const { return lasers_[idx]; }
    LaserInfo& GetLaserMutable(int idx) { return lasers_[idx]; }
    int GetLastQid() const { return lastQid_; }
    const std::string& GetLastError() const { return lastError_; }
    const std::string& GetLastDoneState() const { return lastDoneState_; }
    int GetLastReturn() const { return lastReturn_; }
    bool IsEmergencyActive() const { return emergency_; }
    int GetLastSuccess() const { return lastSuccess_; }
    // stage scan
    bool IsScanRunning() const { return scanRunning_; }
    void SetScanRunning(bool running) { scanRunning_ = running; if (running) { camFrames_ = 0; scanFrames_ = -1; scanSuccess_ = -1; } }
    int GetCamFrames() const { return camFrames_; }
    int GetScanFrames() const { return scanFrames_; }
    int GetScanSuccess() const { return scanSuccess_; }
    const std::string& GetFirmwareName() const { return fwName_; }
    const std::string& GetFirmwareVersion() const { return fwVersion_; }
    /// -1: firmware did not report the module list, 0: not present, 1: present
    int HasModule(const std::string& name) const;
    bool ModulesKnown() const { return !modules_.empty(); }

private:
    std::vector<Stepper> steppers_;
    std::vector<LaserInfo> lasers_;

    int lastQid_;
    int lastReturn_;
    int lastSuccess_ = 0;
    bool scanRunning_ = false;
    int camFrames_ = 0;
    int scanFrames_ = -1;
    int scanSuccess_ = -1;
    std::string lastError_;
    std::string lastDoneState_;
    bool emergency_;
    std::string fwName_;
    std::string fwVersion_;
    std::map<std::string, int> modules_;

    static bool extractStringValue(const std::string& text, const std::string& key, std::string& value);
    static bool extractIntValue(const std::string& text, const std::string& key, int& value);
    static bool extractLongValue(const std::string& text, const std::string& key, long& value);
    static bool extractFirstKey(const std::string& text, std::string& key);
    static bool extractElementList(const std::string& text, std::vector<std::string>& elements);

    bool updateStepper(const std::string& jsonString);
    bool updateHome(const std::string& jsonString);
    bool updateLaser(const std::string& jsonString);
    returnState updateState(const std::string& jsonString);
    void finishQid(int qid);
};
