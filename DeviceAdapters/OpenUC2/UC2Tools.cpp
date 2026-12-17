#include <string>
#include <vector>
#include <sstream>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include "UC2Tools.h"
#include "UC2Defaults.h"

// Message formats seen on firmware v2026.0.0-beta.4 (UC2_Feather, canopen_standalone_v4):
//
//   answers echo the qid of the request:
//     {"motor":{"steppers":[{"stepperid":0,"position":-2040},{"stepperid":1,"position":80407},...]},"qid":17}
//   a move is acknowledged, then each axis reports its end, then the whole command:
//     {"steppers":[{"stepperid":1,"isDone":0},{"stepperid":2,"isDone":0}],"qid":22}
//     {"steppers":[{"stepperid":1,"position":80507,"isDone":1}],"qid":22}
//     {"qid":22,"state":"done"}
//   generic results:            {"qid":21,"return":1}     {"return":0,"error":"device is on remote node ..."}
//   homing end (notification):  {"home":{"steppers":{"axis":2,"pos":0,"isDone":1}},"qid":0}
//                               {"steppers":[{"stepperid":2,"position":0,"isDone":1}],"qid":-1}
//   lasers:  {"laser":{"LASER1pin":12,...,"lasers":[{"LASERid":0,"LASERpin":-1,"LASERval":0,"LASERmax":1024,...},...]}}
//            {"laser":{"LASERid":1,"LASERval":512,"isDone":1},"qid":2}
//   state:   {"state":{"identifier_name":"UC2_Feather","identifier_id":"V2.0","identifier_version":"v2026...",...},"qid":0}
//   e-stop:  {"emergency":{"active":1,"reason":"estop","msg":"..."},"qid":0}

UC2Tools::UC2Tools() :
    lastQid_(NoQid),
    lastReturn_(0),
    emergency_(false)
{
    for (int i = 0; i < NumSteppers; ++i)
    {
        Stepper s;
        s.stepperid = i;
        steppers_.push_back(s);
    }
    for (int i = 0; i < NumLasers; ++i)
    {
        LaserInfo l;
        l.id = i;
        lasers_.push_back(l);
    }
}

returnState UC2Tools::parseJSon(const std::string& json)
{
    if (json.empty()) return EMPTY;

    std::string firstKey;
    if (!extractFirstKey(json, firstKey)) return JSON_CORRUPT;

    int iVal = 0;
    lastQid_ = extractIntValue(json, "qid", iVal) ? iVal : NoQid;

    // end of a command: {"qid":22,"state":"done"} (the firmware state object is not a string)
    std::string sVal;
    if (extractStringValue(json, "state", sVal))
    {
        lastDoneState_ = sVal;
        finishQid(lastQid_);
        return DONE;
    }

    if (firstKey == "stagescan")
    {
        // completion of a stage scan
        if (extractIntValue(json, "frames", iVal)) scanFrames_ = iVal;
        scanSuccess_ = extractIntValue(json, "success", iVal) ? iVal : 0;
        scanRunning_ = false;
        return STAGESCAN;
    }

    if (firstKey == "cam")
    {
        ++camFrames_;
        return CAM;
    }

    if (firstKey == "emergency")
    {
        emergency_ = extractIntValue(json, "active", iVal) && iVal == 1;
        if (emergency_)
        {
            for (Stepper& s : steppers_) s.isMoving = false;
        }
        return EMERGENCY;
    }

    if (firstKey == "laser")
    {
        updateLaser(json);
        return LASER;
    }

    if (firstKey == "motor" || firstKey == "steppers")
    {
        std::vector<std::string> stepperEls;
        if (!extractElementList(json, stepperEls)) return JSON_CORRUPT;
        for (const std::string& s : stepperEls)
            updateStepper(s);
        return MOTOR;
    }

    if (firstKey == "home")
    {
        updateHome(json);
        return HOME;
    }

    if (firstKey == "state")
        return updateState(json);

    if (firstKey == "modules")
    {
        // {"modules":{"led":1,"motor":1,...}}
        size_t pos = json.find('{', json.find("modules"));
        while (pos != std::string::npos)
        {
            size_t ks = json.find('"', pos);
            if (ks == std::string::npos) break;
            size_t ke = json.find('"', ks + 1);
            if (ke == std::string::npos) break;
            std::string key = json.substr(ks + 1, ke - ks - 1);
            if (key == "qid") break;
            int v = 0;
            if (extractIntValue(json.substr(ks), key, v)) modules_[key] = v;
            pos = json.find_first_of(",}", ke);
            if (pos == std::string::npos || json[pos] == '}') break;
        }
        return MODULES;
    }

    if (extractIntValue(json, "return", iVal))
    {
        lastReturn_ = iVal;
        if (!extractStringValue(json, "error", lastError_))
            lastError_.clear();
        return RETURN;
    }

    if (extractIntValue(json, "success", iVal))
    {
        lastSuccess_ = iVal;   // -1: the firmware does not know the task
        return MESSAGE_SUCCESS;
    }

    return UNKNOWN;
}

void UC2Tools::finishQid(int qid)
{
    if (qid <= 0) return;
    for (Stepper& s : steppers_)
    {
        if (s.isMoving && s.moveQid == qid)
            s.isMoving = false;
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

std::string UC2Tools::TagQid(const std::string& cmd, int qid)
{
    size_t end = cmd.find_last_of('}');
    if (end == std::string::npos) return cmd;
    std::ostringstream oss;
    oss << cmd.substr(0, end) << ",\"qid\":" << qid << cmd.substr(end);
    return oss.str();
}

std::string UC2Tools::cmdFirmWareInfo() { return "{\"task\":\"/state_get\"}"; }
std::string UC2Tools::cmdGetPos() { return "{\"task\":\"/motor_get\",\"position\":1}"; }
std::string UC2Tools::cmdGetStatus() { return "{\"task\":\"/motor_get\"}"; }

std::string UC2Tools::cmdStageScan(const std::vector<ScanPoint>& points, int tPre, int tPost, int tTrig, int speed, int acceleration)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/motor_act\",\"stagescan\":{\"coordinates\":[";
    for (size_t i = 0; i < points.size(); ++i)
    {
        const ScanPoint& p = points[i];
        if (i) oss << ",";
        oss << "{\"x\":" << p.x << ",\"y\":" << p.y;
        if (p.hasZ) oss << ",\"z\":" << p.z;
        oss << "}";
    }
    oss << "],\"tPre\":" << tPre << ",\"tPost\":" << tPost << ",\"tTrig\":" << tTrig
        << ",\"speed\":" << std::abs(speed);
    if (acceleration > 0) oss << ",\"acceleration\":" << acceleration;
    oss << ",\"led\":0,\"illumination\":[0,0,0,0,0],\"stopped\":0}}";
    return oss.str();
}

std::string UC2Tools::cmdStopStageScan() { return "{\"task\":\"/motor_act\",\"stagescan\":{\"stopped\":1}}"; }

std::string UC2Tools::cmdLaserInfo() { return "{\"task\":\"/laser_get\"}"; }
std::string UC2Tools::cmdModules() { return "{\"task\":\"/modules_get\"}"; }

int UC2Tools::HasModule(const std::string& name) const
{
    if (modules_.empty()) return -1;
    auto it = modules_.find(name);
    return (it != modules_.end() && it->second != 0) ? 1 : 0;
}

std::string UC2Tools::cmdMove(const std::vector<MoveSpec>& moves)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/motor_act\",\"motor\":{\"steppers\":[";
    for (size_t i = 0; i < moves.size(); ++i)
    {
        const MoveSpec& m = moves[i];
        if (i) oss << ",";
        oss << "{\"stepperid\":" << m.stepperId << ",\"position\":" << m.value
            << ",\"speed\":" << std::abs(m.speed) << ",\"isabs\":" << (m.isAbs ? 1 : 0);
        if (m.acceleration > 0)
            oss << ",\"isaccel\":1,\"acceleration\":" << m.acceleration;
        else
            oss << ",\"isaccel\":0";
        oss << "}";
    }
    oss << "]}}";
    return oss.str();
}

std::string UC2Tools::cmdStopMotor(int stepperId)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/motor_act\",\"motor\":{\"steppers\":[{\"stepperid\":" << stepperId << ",\"isstop\":1}]}}";
    return oss.str();
}

std::string UC2Tools::cmdSetPosition(const std::vector<std::pair<int, long>>& positions)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/motor_act\",\"setpos\":{\"steppers\":[";
    for (size_t i = 0; i < positions.size(); ++i)
    {
        if (i) oss << ",";
        oss << "{\"stepperid\":" << positions[i].first << ",\"posval\":" << positions[i].second << "}";
    }
    oss << "]}}";
    return oss.str();
}

std::string UC2Tools::cmdHome(int stepperId, int timeOut, int speed, int direction, int polarity)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/home_act\",\"home\":{\"steppers\":[{"
        << "\"stepperid\":" << stepperId << ","
        << "\"timeout\":" << timeOut << ","
        << "\"speed\":" << std::abs(speed) << ","
        << "\"direction\":" << ((direction >= 0) ? 1 : -1) << ","
        << "\"endstoppolarity\":" << ((polarity > 0) ? 1 : 0) << "}]}}";
    return oss.str();
}

std::string UC2Tools::cmdSetLaser(int laserId, int value, int maxValue)
{
    if (value < 0) value = 0;
    if (value > maxValue) value = maxValue;
    std::ostringstream oss;
    oss << "{\"task\":\"/laser_act\",\"LASERid\":" << laserId << ",\"LASERval\":" << value << "}";
    return oss.str();
}

std::string UC2Tools::cmdLedOff()
{
    return "{\"task\":\"/ledarr_act\",\"led\":{\"action\":\"off\"}}";
}

std::string UC2Tools::cmdLedFill(int r, int g, int b)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/ledarr_act\",\"led\":{\"action\":\"fill\",\"LEDArrMode\":1,\"r\":" << r << ",\"g\":" << g << ",\"b\":" << b << "}}";
    return oss.str();
}

std::string UC2Tools::cmdLedHalves(const std::string& region, int r, int g, int b)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/ledarr_act\",\"led\":{\"action\":\"halves\",\"region\":\"" << region << "\",\"r\":" << r << ",\"g\":" << g << ",\"b\":" << b << "}}";
    return oss.str();
}

std::string UC2Tools::cmdLedRadius(const std::string& action, int radius, int r, int g, int b)
{
    std::ostringstream oss;
    oss << "{\"task\":\"/ledarr_act\",\"led\":{\"action\":\"" << action << "\",\"radius\":" << radius << ",\"r\":" << r << ",\"g\":" << g << ",\"b\":" << b << "}}";
    return oss.str();
}

std::string UC2Tools::returnStateToString(returnState state)
{
    switch (state) {
    case UNKNOWN:           return "UNKNOWN";
    case EMPTY:             return "EMPTY";
    case JSON_CORRUPT:      return "JSON_CORRUPT";
    case FIRMWARE_INVALID:  return "FIRMWARE_INVALID";
    case FIRMWARE_VALID:    return "FIRMWARE_VALID";
    case LASER:             return "LASER";
    case MOTOR:             return "MOTOR";
    case HOME:              return "HOME";
    case MESSAGE_SUCCESS:   return "MESSAGE_SUCCESS";
    case DONE:              return "DONE";
    case RETURN:            return "RETURN";
    case EMERGENCY:         return "EMERGENCY";
    case MODULES:           return "MODULES";
    case STAGESCAN:         return "STAGESCAN";
    case CAM:               return "CAM";
    default:                return "INVALID_STATE";
    }
}

// ---------------------------------------------------------------------------
// Minimal JSON helpers (the firmware's messages are flat enough for key search)
// ---------------------------------------------------------------------------

bool UC2Tools::extractStringValue(const std::string& text, const std::string& key, std::string& value)
{
    size_t pos = text.find("\"" + key + "\"");
    if (pos == std::string::npos) return false;
    pos = text.find(':', pos + key.length() + 2);
    if (pos == std::string::npos) return false;
    size_t start = text.find_first_not_of(" \t", pos + 1);
    if (start == std::string::npos || text[start] != '"') return false;   // value is not a string
    size_t end = text.find('"', start + 1);
    if (end == std::string::npos) return false;
    value = text.substr(start + 1, end - start - 1);
    return true;
}

bool UC2Tools::extractLongValue(const std::string& text, const std::string& key, long& value)
{
    size_t pos = text.find("\"" + key + "\"");
    if (pos == std::string::npos) return false;
    pos = text.find(':', pos + key.length() + 2);
    if (pos == std::string::npos) return false;
    size_t start = text.find_first_not_of(" \t", pos + 1);
    if (start == std::string::npos) return false;

    const char* begin = text.c_str() + start;
    char* end = nullptr;
    errno = 0;
    long v = std::strtol(begin, &end, 10);
    if (end == begin || errno == ERANGE) return false;
    value = v;
    return true;
}

bool UC2Tools::extractIntValue(const std::string& text, const std::string& key, int& value)
{
    long v = 0;
    if (!extractLongValue(text, key, v)) return false;
    if (v < INT_MIN || v > INT_MAX) return false;
    value = static_cast<int>(v);
    return true;
}

bool UC2Tools::extractFirstKey(const std::string& text, std::string& key)
{
    size_t pos = text.find('"');
    if (pos == std::string::npos) return false;
    size_t start = pos + 1;
    size_t end = text.find('"', start);
    if (end == std::string::npos) return false;
    key = text.substr(start, end - start);
    return true;
}

/// Extracts the {...} elements of the first [] list (no nested lists)
bool UC2Tools::extractElementList(const std::string& text, std::vector<std::string>& elements)
{
    size_t start = text.find('[');
    if (start == std::string::npos) return false;
    size_t end = text.find(']', start);
    if (end == std::string::npos || end <= start + 1) return false;
    std::string listPart = text.substr(start + 1, end - start - 1);
    elements.clear();
    size_t pos = 0;
    while (pos < listPart.length())
    {
        pos = listPart.find('{', pos);
        if (pos == std::string::npos) break;
        size_t posE = listPart.find('}', pos);
        if (posE == std::string::npos) break;
        elements.push_back(listPart.substr(pos, posE - pos + 1));
        pos = posE + 1;
    }
    return true;
}

bool UC2Tools::updateStepper(const std::string& jsonString)
{
    int id = -1;
    int ival = -1;
    long lval = -1;
    if (!extractIntValue(jsonString, "stepperid", id)) return false;
    if (!IsValidStepper(id)) return false;

    Stepper& s = steppers_[id];
    if (extractLongValue(jsonString, "position", lval)) { s.position = lval; ++s.positionUpdates; }
    if (extractIntValue(jsonString, "isActivated", ival)) s.isActivated = ival == 1;
    if (extractIntValue(jsonString, "hardLimitTriggered", ival))
    {
        s.hardLimitKnown = true;
        s.hardLimitTriggered = ival == 1;
        if (extractIntValue(jsonString, "hardLimitEnabled", ival)) s.hardLimitEnabled = ival == 1;
    }
    // isDone:0 is only the acknowledgement of a new move; only isDone:1 ends it
    if (extractIntValue(jsonString, "isDone", ival) && ival == 1) s.isMoving = false;
    return true;
}

bool UC2Tools::updateHome(const std::string& jsonString)
{
    int id = -1;
    int ival = -1;
    long lval = 0;
    if (!extractIntValue(jsonString, "axis", id)) return false;
    if (!IsValidStepper(id)) return false;
    Stepper& s = steppers_[id];
    if (extractLongValue(jsonString, "pos", lval)) { s.position = lval; ++s.positionUpdates; }
    if (extractIntValue(jsonString, "isDone", ival) && ival == 1) s.isMoving = false;
    return true;
}

bool UC2Tools::updateLaser(const std::string& jsonString)
{
    bool updated = false;
    int ival = 0;

    // full list from /laser_get
    std::vector<std::string> elements;
    if (jsonString.find("\"lasers\"") != std::string::npos && extractElementList(jsonString, elements))
    {
        for (const std::string& e : elements)
        {
            int id = -1;
            if (!extractIntValue(e, "LASERid", id) || !IsValidLaser(id)) continue;
            LaserInfo& l = lasers_[id];
            l.known = true;
            if (extractIntValue(e, "LASERpin", ival)) l.pin = ival;
            if (extractIntValue(e, "LASERval", ival)) l.val = ival;
            if (extractIntValue(e, "LASERmax", ival) && ival > 0) l.max = ival;
            updated = true;
        }
        return updated;
    }

    // answer to /laser_act: {"laser":{"LASERid":1,"LASERval":512,"isDone":1}}
    int id = -1;
    if (extractIntValue(jsonString, "LASERid", id) && IsValidLaser(id))
    {
        if (extractIntValue(jsonString, "LASERval", ival)) { lasers_[id].val = ival; updated = true; }
        return updated;
    }

    // older firmware: {"laser":{"LASER1pin":12,...,"LASER1val":0,...}} (LASERn = laser id n)
    for (int n = 1; n < NumLasers; ++n)
    {
        std::string base = "LASER" + std::to_string(n);
        if (extractIntValue(jsonString, base + "pin", ival)) { lasers_[n].pin = ival; lasers_[n].known = true; updated = true; }
        if (extractIntValue(jsonString, base + "val", ival)) { lasers_[n].val = ival; updated = true; }
    }
    return updated;
}

returnState UC2Tools::updateState(const std::string& jsonString)
{
    std::string sVal;
    if (!extractStringValue(jsonString, "identifier_name", sVal)) return UNKNOWN;
    fwName_ = sVal;
    std::string version;
    if (extractStringValue(jsonString, "identifier_version", version) ||
        extractStringValue(jsonString, "identifier_id", version))
    {
        fwVersion_ = version;
    }
    if (fwName_ != UC2Defaults::StateIdentName) return FIRMWARE_INVALID;
    return FIRMWARE_VALID;
}
