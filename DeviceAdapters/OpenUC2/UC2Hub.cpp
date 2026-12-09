
#include "openUC2.h"
#include "UC2Hub.h"
#include "ModuleInterface.h"
#include "UC2SerialResponseParser.h"
#include "UC2Tools.h"
#include "UC2Defaults.h"
#include "UC2PropertyHelpers.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <sstream>

namespace {
   double MsSince(std::chrono::steady_clock::time_point t, std::chrono::steady_clock::time_point now)
   {
      return std::chrono::duration<double, std::milli>(now - t).count();
   }
}

UC2Hub::UC2Hub() :
   initialized_(false),
   port_("Undefined"),
   nextQid_(1),
   positionRefreshMs_(UC2Defaults::PositionRefreshMs),
   stopReader_(false),
   refreshCount_(0),
   sequencingEnabled_(false),
   seqSettleMs_(20),
   seqExposureMs_(20),
   seqTriggerMs_(1),
   seqStartDelayMs_(200),
   seqSpeed_(UC2Defaults::AxSpeed),
   seqAcceleration_(0),
   seqScheduled_(false),
   seqHasXY_(false),
   seqHasZ_(false),
   seqStatus_("Idle")
{
   SetErrorText(ERR_NO_PORT_SET, "openUC2 hub: no serial port selected");
   SetErrorText(ERR_UC2_NO_ANSWER, "No answer from the openUC2 board");
   SetErrorText(ERR_INCORRECT_FIRMWARE, "Unsupported openUC2 firmware");
   SetErrorText(ERR_UC2_EMERGENCY, "Emergency stop active on the openUC2 board");
   SetErrorText(ERR_UC2_COMMAND_FAILED, "The openUC2 firmware rejected a command");
   SetErrorText(ERR_UC2_INVALID_STEPPER, "Invalid stepper id");

   // Pre-initialization property: the serial port
   CPropertyAction* pAct = new CPropertyAction(this, &UC2Hub::OnPort);
   CreateProperty(MM::g_Keyword_Port, "Undefined", MM::String, false, pAct, true);
}

UC2Hub::~UC2Hub()
{
   Shutdown();
}

void UC2Hub::GetName(char* pszName) const
{
   CDeviceUtils::CopyLimitedString(pszName, g_HubName);
}

bool UC2Hub::Busy()
{
   return false;
}

bool UC2Hub::SupportsDeviceDetection(void)
{
   return true;
}

/// <summary>
/// Hardware wizard: sets the port to the board's settings and asks the board for its identification.
/// </summary>
MM::DeviceDetectionStatus UC2Hub::DetectDevice(void)
{
   if (initialized_)
      return MM::CanCommunicate;

   std::string lower = port_;
   std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char)std::tolower(c); });
   if (lower.empty() || lower == "undefined" || lower == "unknown")
      return MM::Misconfigured;

   MM::DeviceDetectionStatus result = MM::CanNotCommunicate;
   try
   {
      char answerTO[MM::MaxStrLength] = { 0 };
      GetCoreCallback()->GetDeviceProperty(port_.c_str(), "AnswerTimeout", answerTO);
      GetCoreCallback()->SetDeviceProperty(port_.c_str(), MM::g_Keyword_BaudRate, "115200");
      GetCoreCallback()->SetDeviceProperty(port_.c_str(), MM::g_Keyword_Handshaking, "Off");
      GetCoreCallback()->SetDeviceProperty(port_.c_str(), MM::g_Keyword_StopBits, "1");
      // DTR Disable holds / resets ESP32 boards (see Readme)
      GetCoreCallback()->SetDeviceProperty(port_.c_str(), "DTR", "Enable");
      MM::Device* pS = GetCoreCallback()->GetDevice(this, port_.c_str());
      if (!pS)
         return MM::CanNotCommunicate;
      pS->Initialize();

      PurgeComPort(port_.c_str());
      serParser_.clear();
      returnState got = UNKNOWN;
      for (int attempt = 0; attempt < 3; ++attempt)
      {
         int ret = SendJsonCommandAndWait(UC2Tools::cmdFirmWareInfo(), { FIRMWARE_VALID, FIRMWARE_INVALID },
                                          UC2Defaults::FirmwareAttemptTimeoutMs, &got);
         if (ret == DEVICE_OK)
            break;
         if (ret != ERR_UC2_NO_ANSWER)
            break;
      }
      if (got == FIRMWARE_VALID)
         result = MM::CanCommunicate;
      else if (got == FIRMWARE_INVALID)
         LogMessage("Board on " + port_ + " answers, but its firmware is '" + uctool_.GetFirmwareName() + "'");

      if (answerTO[0])
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), "AnswerTimeout", answerTO);
   }
   catch (...)
   {
      LogMessage("Exception in DetectDevice");
   }
   return result;
}

int UC2Hub::DetectInstalledDevices()
{
   ClearInstalledDevices();

   std::vector<const char*> names;
   if (HasModule("motor") != 0)
   {
      names.push_back(g_XYStageName);
      names.push_back(g_ZStageName);
   }

   const char* laserNames[] = { g_LaserName1, g_LaserName2, g_LaserName3, g_LaserName4 };
   const int laserIds[] = { UC2Defaults::laserId_1, UC2Defaults::laserId_2, UC2Defaults::laserId_3, UC2Defaults::laserId_4 };
   for (int i = 0; i < 4; ++i)
   {
      LaserInfo li = GetLaserInfo(laserIds[i]);
      // lasers the firmware reports without an output pin are not wired on this board
      if (!li.known || li.pin >= 0)
         names.push_back(laserNames[i]);
   }

   if (HasModule("led") == 1)
      names.push_back(g_LEDMatrixName);

   for (const char* name : names)
   {
      MM::Device* pDev = CreateDevice(name);
      if (pDev) AddInstalledDevice(pDev);
   }
   return DEVICE_OK;
}

int UC2Hub::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   char portBuffer[MM::MaxStrLength] = { 0 };
   if (GetProperty(MM::g_Keyword_Port, portBuffer) == DEVICE_OK)
      port_ = portBuffer;
   if (port_ == "Undefined" || port_.empty())
      return ERR_NO_PORT_SET;

   if (GetPortDtr() == "Disable")
      LogMessage("Warning: port " + port_ + " has DTR=Disable, which resets / holds ESP32 boards; set it to Enable");

   int ret = PurgeComPort(port_.c_str());
   if (ret != DEVICE_OK)
   {
      LogMessage("Error purging COM port " + port_);
      return ret;
   }
   serParser_.clear();

   ret = CheckFirmware();
   if (ret != DEVICE_OK)
      return ret;

   QueryOptionalInfo();

   CreateProperty("FirmwareName", uctool_.GetFirmwareName().c_str(), MM::String, true);
   CreateProperty("FirmwareVersion", uctool_.GetFirmwareVersion().c_str(), MM::String, true);
   CreateProperty("EmergencyStop", "Off", MM::String, true, new CPropertyAction(this, &UC2Hub::OnEmergency));
   CreateProperty("PositionRefreshMs", std::to_string(positionRefreshMs_).c_str(), MM::Integer, false,
                  new CPropertyAction(this, &UC2Hub::OnPositionRefresh));
   SetPropertyLimits("PositionRefreshMs", 0, 10000);
   CreateSequencingProperties();

   stopReader_ = false;
   reader_ = std::thread(&UC2Hub::ReaderLoop, this);

   initialized_ = true;
   return DEVICE_OK;
}

int UC2Hub::Shutdown()
{
   stopReader_ = true;
   if (reader_.joinable())
      reader_.join();
   initialized_ = false;
   return DEVICE_OK;
}


int UC2Hub::OnPort(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(port_.c_str());
   }
   else if (eAct == MM::AfterSet)
   {
      if (initialized_)
      {
         // Once initialized, port changes are not allowed
         pProp->Set(port_.c_str());
      }
      else
      {
         pProp->Get(port_);
      }
   }
   return DEVICE_OK;
}

int UC2Hub::OnPositionRefresh(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(static_cast<long>(positionRefreshMs_));
   }
   else if (eAct == MM::AfterSet)
   {
      long v = 0;
      pProp->Get(v);
      positionRefreshMs_ = static_cast<int>(v);
   }
   return DEVICE_OK;
}

int UC2Hub::OnEmergency(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      std::lock_guard<std::recursive_mutex> guard(ioMutex_);
      PollSerial();
      pProp->Set(uctool_.IsEmergencyActive() ? "Active" : "Off");
   }
   return DEVICE_OK;
}


/// <summary>
/// Returns the port's DTR setting ("Enable" / "Disable"), or "" if the port has no such property.
/// </summary>
std::string UC2Hub::GetPortDtr()
{
   MM::Device* portDev = GetCoreCallback() ? GetCoreCallback()->GetDevice(this, port_.c_str()) : nullptr;
   if (!portDev || !portDev->HasProperty("DTR"))
      return "";
   char value[MM::MaxStrLength] = { 0 };
   if (portDev->GetProperty("DTR", value) != DEVICE_OK)
      return "";
   return value;
}

/// <summary>
/// Asks the board for its identification (repeated a few times in case the board is still booting).
/// Never blocks longer than FirmwareQueryAttempts * FirmwareAttemptTimeoutMs.
/// </summary>
int UC2Hub::CheckFirmware()
{
   returnState got = UNKNOWN;
   int ret = ERR_UC2_NO_ANSWER;
   for (int attempt = 0; attempt < UC2Defaults::FirmwareQueryAttempts; ++attempt)
   {
      ret = SendJsonCommandAndWait(UC2Tools::cmdFirmWareInfo(), { FIRMWARE_VALID, FIRMWARE_INVALID },
                                   UC2Defaults::FirmwareAttemptTimeoutMs, &got);
      if (ret != ERR_UC2_NO_ANSWER)
         break;
      LogMessage("No answer to /state_get yet, retrying", true);
   }

   if (ret == ERR_UC2_NO_ANSWER)
   {
      std::ostringstream oss;
      oss << "No answer from the openUC2 board on " << port_ << " within "
          << UC2Defaults::FirmwareQueryAttempts * UC2Defaults::FirmwareAttemptTimeoutMs / 1000.0 << " s. "
          << "Check the port, set its BaudRate to 115200, and make sure no other program (ImSwitch, a serial monitor) is using it.";
      if (GetPortDtr() == "Disable")
         oss << " The port's DTR property is 'Disable': set it to 'Enable'. With DTR disabled, opening the port resets "
                "ESP32 boards, and many boards drop their USB connection while rebooting.";
      SetErrorText(ERR_UC2_NO_ANSWER, oss.str().c_str());
      return ERR_UC2_NO_ANSWER;
   }
   if (ret != DEVICE_OK)
      return ret;

   if (got == FIRMWARE_INVALID)
   {
      std::string msg = "Unsupported openUC2 firmware '" + uctool_.GetFirmwareName() +
                        "' (expected '" + UC2Defaults::StateIdentName + "')";
      SetErrorText(ERR_INCORRECT_FIRMWARE, msg.c_str());
      LogMessage(msg);
      return ERR_INCORRECT_FIRMWARE;
   }

   LogMessage("openUC2 firmware: " + uctool_.GetFirmwareName() + " " + uctool_.GetFirmwareVersion());
   return DEVICE_OK;
}

/// <summary>
/// Module list, laser configuration and positions. Older firmware may not answer all of these.
/// </summary>
int UC2Hub::QueryOptionalInfo()
{
   if (SendJsonCommandAndWait(UC2Tools::cmdModules(), { MODULES }, UC2Defaults::FirmwareAttemptTimeoutMs) != DEVICE_OK)
      LogMessage("Firmware did not report its modules (/modules_get)");
   if (SendJsonCommandAndWait(UC2Tools::cmdLaserInfo(), { LASER }, UC2Defaults::FirmwareAttemptTimeoutMs) != DEVICE_OK)
      LogMessage("Firmware did not report its lasers (/laser_get)");
   // full status: positions plus hard limit state
   if (SendJsonCommandAndWait(UC2Tools::cmdGetStatus(), { MOTOR }, UC2Defaults::CommandAnswerTimeoutMs) != DEVICE_OK)
      QueryPositions();
   return DEVICE_OK;
}

int UC2Hub::NewQid()
{
   int q = nextQid_++;
   if (nextQid_ > 1000000) nextQid_ = 1;
   return q;
}

/// <summary>
/// No response expected
/// </summary>
int UC2Hub::SendJsonCommand(const std::string& jsonCmd, int* qid)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);

   const int q = NewQid();
   if (qid) *qid = q;
   const std::string cmd = UC2Tools::TagQid(jsonCmd, q);
   // don't purge com ports, since it will delete read and write buffer. Could loose data
   LogMessage("UC2 >> " + cmd, true);
   int ret = SendSerialCommand(port_.c_str(), cmd.c_str(), "\n");
   if (ret != DEVICE_OK)
   {
      LogMessage("Error sending to COM port: " + cmd);
      return ret;
   }
   return DEVICE_OK;
}

int UC2Hub::SendJsonCommandAndWait(const std::string& jsonCmd, std::initializer_list<returnState> expected,
                                   int timeoutMs, returnState* received)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);

   int qid = 0;
   int ret = SendJsonCommand(jsonCmd, &qid);
   if (ret != DEVICE_OK)
      return ret;

   returnState localReceived = UNKNOWN;
   if (!received) received = &localReceived;
   const auto start = std::chrono::steady_clock::now();
   while (true)
   {
      ret = ReadAvailable();
      if (ret != DEVICE_OK)
         return ret;
      bool failed = false;
      if (ProcessMessages(qid, expected, received, &failed))
      {
         if (!failed)
            return DEVICE_OK;
         std::string err = (received && *received == MESSAGE_SUCCESS) ? std::string("not supported by this firmware")
                                                                       : uctool_.GetLastError();
         if (err.empty()) err = uctool_.GetLastDoneState();
         std::string msg = "openUC2 firmware rejected " + jsonCmd + ": " + err;
         LogMessage(msg);
         SetErrorText(ERR_UC2_COMMAND_FAILED, msg.c_str());
         return ERR_UC2_COMMAND_FAILED;
      }
      if (MsSince(start, std::chrono::steady_clock::now()) >= timeoutMs)
      {
         LogMessage("Timeout waiting for an answer to " + jsonCmd, true);
         return ERR_UC2_NO_ANSWER;
      }
      CDeviceUtils::SleepMs(UC2Defaults::SerialPollSleepMs);
   }
}

/// <summary>
/// Reads everything currently in the port buffer (non blocking)
/// </summary>
int UC2Hub::ReadAvailable()
{
   unsigned char buffer[1024];
   for (int i = 0; i < 64; ++i)
   {
      unsigned long bytesRead = 0;
      int ret = ReadFromComPort(port_.c_str(), buffer, sizeof(buffer), bytesRead);
      if (ret != DEVICE_OK)
         return ret;
      if (bytesRead == 0)
         break;
      serParser_.addInput(std::string(reinterpret_cast<const char*>(buffer), bytesRead));
      if (bytesRead < sizeof(buffer))
         break;
   }
   return DEVICE_OK;
}

bool UC2Hub::ProcessMessages(int qid, std::initializer_list<returnState> expected, returnState* received, bool* failed)
{
   bool matched = false;
   while (true)
   {
      std::string msg = serParser_.getFirstReady();
      if (msg.empty())
         break;
      const bool wasEmergency = uctool_.IsEmergencyActive();
      returnState st = uctool_.parseJSon(msg);
      const int msgQid = uctool_.GetLastQid();
      LogMessage("UC2 << " + msg + "  [" + UC2Tools::returnStateToString(st) + "]", true);

      if (st == EMERGENCY && wasEmergency != uctool_.IsEmergencyActive())
      {
         LogMessage(std::string("openUC2 emergency stop ") + (uctool_.IsEmergencyActive() ? "ACTIVE: " : "released: ") + msg);
      }

      if (st == STAGESCAN)
      {
         std::ostringstream oss;
         oss << "stage scan finished: " << uctool_.GetScanFrames() << " frames, "
             << (uctool_.GetScanSuccess() == 1 ? "complete" : "aborted or move timeouts");
         seqStatus_ = oss.str();
         LogMessage("openUC2 " + seqStatus_);
         RequestPositions();   // the scan moved the stage without position reports
      }

      if (qid <= 0 || matched)
         continue;

      // {"qid":-1,"success":-1}: the firmware does not know the task it was just sent
      if (st == MESSAGE_SUCCESS && msgQid == -1 && uctool_.GetLastSuccess() == -1)
      {
         matched = true;
         if (failed) *failed = true;
         if (received) *received = st;
         continue;
      }

      // answer to our command: same qid; firmware that does not echo qids sends none (or 0)
      const bool ours = (msgQid == qid);
      const bool legacy = (msgQid == UC2Tools::NoQid || msgQid == 0);
      if (ours)
      {
         if (st == RETURN && uctool_.GetLastReturn() == 0 && !uctool_.GetLastError().empty())
         {
            matched = true;
            if (failed) *failed = true;
            if (received) *received = st;
            continue;
         }
         if (st == DONE && uctool_.GetLastDoneState() != "done")
         {
            matched = true;
            if (failed) *failed = true;
            if (received) *received = st;
            continue;
         }
      }
      if (ours || legacy)
      {
         for (returnState e : expected)
         {
            if (st == e)
            {
               matched = true;
               if (received) *received = st;
            }
         }
      }
   }
   return matched;
}

int UC2Hub::PollSerial()
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   int ret = ReadAvailable();
   ProcessMessages(0, {}, nullptr, nullptr);
   return ret;
}

int UC2Hub::RequestPositions()
{
   return SendJsonCommand(UC2Tools::cmdGetPos());
}

int UC2Hub::QueryPositions()
{
   return SendJsonCommandAndWait(UC2Tools::cmdGetPos(), { MOTOR }, UC2Defaults::CommandAnswerTimeoutMs);
}

int UC2Hub::CheckEmergency()
{
   if (!uctool_.IsEmergencyActive())
      return DEVICE_OK;
   SetErrorText(ERR_UC2_EMERGENCY, "Emergency stop active on the openUC2 board: release it before moving");
   return ERR_UC2_EMERGENCY;
}

bool UC2Hub::IsEmergencyActive()
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   PollSerial();
   return uctool_.IsEmergencyActive();
}

void UC2Hub::StartMotion(int stepperId, int qid, bool hasTarget, long target, int speed)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   if (!UC2Tools::IsValidStepper(stepperId)) return;
   Stepper& s = uctool_.GetStepperMutable(stepperId);
   const auto now = std::chrono::steady_clock::now();
   const long distance = hasTarget ? std::labs(target - s.position) : 0;
   s.isMoving = true;
   s.moveQid = qid;
   s.hasTarget = hasTarget;
   s.target = target;
   s.expectedMs = (speed > 0) ? 1000.0 * static_cast<double>(distance) / speed : 0.0;
   s.hardTimeoutMs = s.expectedMs + UC2Defaults::MotionHardTimeoutMs;
   s.moveStart = now;
   s.lastPoll = now;
   s.updatesAtStart = s.positionUpdates;
   s.lastPolledPos = s.position;
   s.lastPolledUpdates = s.positionUpdates;
   s.stableCount = 0;
}

int UC2Hub::Move(const std::vector<MoveSpec>& moves)
{
   if (moves.empty())
      return DEVICE_OK;
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   PollSerial();
   int ret = CheckEmergency();
   if (ret != DEVICE_OK)
      return ret;
   for (const MoveSpec& m : moves)
   {
      if (!UC2Tools::IsValidStepper(m.stepperId))
         return ERR_UC2_INVALID_STEPPER;
   }

   int qid = 0;
   ret = SendJsonCommand(UC2Tools::cmdMove(moves), &qid);
   if (ret != DEVICE_OK)
      return ret;
   for (const MoveSpec& m : moves)
      StartMotion(m.stepperId, qid, true, m.target, m.speed);
   return DEVICE_OK;
}

int UC2Hub::Home(int stepperId, int timeoutMs, int speed, int direction, int polarity)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   PollSerial();
   int ret = CheckEmergency();
   if (ret != DEVICE_OK)
      return ret;
   if (!UC2Tools::IsValidStepper(stepperId))
      return ERR_UC2_INVALID_STEPPER;

   ret = SendJsonCommand(UC2Tools::cmdHome(stepperId, timeoutMs, speed, direction, polarity));
   if (ret != DEVICE_OK)
      return ret;
   // Homing ends with the firmware's "home" message / isDone:1 for the axis, not with the command's
   // "state":"done" (which may come as soon as the command is accepted), so no qid is bound.
   StartMotion(stepperId, -1, false, 0, 0);
   Stepper& s = uctool_.GetStepperMutable(stepperId);
   s.expectedMs = UC2Defaults::HomingMinDurationMs;
   s.hardTimeoutMs = static_cast<double>(timeoutMs) + UC2Defaults::MotionHardTimeoutMs;
   return DEVICE_OK;
}

int UC2Hub::Stop(const std::vector<int>& stepperIds)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   int result = DEVICE_OK;
   for (int id : stepperIds)
   {
      if (!UC2Tools::IsValidStepper(id)) continue;
      int ret = SendJsonCommand(UC2Tools::cmdStopMotor(id));
      if (ret != DEVICE_OK && result == DEVICE_OK) result = ret;
      Stepper& s = uctool_.GetStepperMutable(id);
      s.isMoving = false;
      s.hasTarget = false;
   }
   RequestPositions();
   return result;
}

int UC2Hub::SetPositions(const std::vector<std::pair<int, long>>& positions)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   for (const auto& p : positions)
   {
      if (!UC2Tools::IsValidStepper(p.first))
         return ERR_UC2_INVALID_STEPPER;
      if (uctool_.GetStepper(p.first).isMoving)
      {
         SetErrorText(ERR_UC2_COMMAND_FAILED, "Cannot set the position of a moving axis");
         return ERR_UC2_COMMAND_FAILED;
      }
   }

   const std::string cmd = UC2Tools::cmdSetPosition(positions);
   returnState got = UNKNOWN;
   int ret = SendJsonCommandAndWait(cmd, { RETURN, DONE }, UC2Defaults::CommandAnswerTimeoutMs, &got);
   if (ret != DEVICE_OK)
      return ret;
   if (got == RETURN && uctool_.GetLastReturn() == 0)
   {
      SetErrorText(ERR_UC2_COMMAND_FAILED, ("openUC2 firmware did not accept " + cmd).c_str());
      return ERR_UC2_COMMAND_FAILED;
   }
   // read back what the firmware now reports
   return QueryPositions();
}

bool UC2Hub::UpdateMotion(const std::vector<int>& stepperIds)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   PollSerial();

   const auto now = std::chrono::steady_clock::now();
   bool anyMoving = false;
   bool needPoll = false;
   for (int id : stepperIds)
   {
      if (!UC2Tools::IsValidStepper(id)) continue;
      Stepper& s = uctool_.GetStepperMutable(id);
      if (!s.isMoving) continue;

      const double elapsed = MsSince(s.moveStart, now);
      if (elapsed > s.hardTimeoutMs)
      {
         std::ostringstream oss;
         oss << "Axis " << id << ": no end-of-move from the firmware after " << elapsed
             << " ms, treating the move as finished (position " << s.position << ")";
         LogMessage(oss.str());
         s.isMoving = false;
         continue;
      }

      // The firmware reports live positions, so a position report at the target (received after the move
      // started) ends the move. The firmware's own isDone:1 comes up to ~0.5 s late for short moves.
      if (s.hasTarget && s.positionUpdates != s.updatesAtStart && s.position == s.target)
      {
         s.isMoving = false;
         continue;
      }

      // Fallback when the firmware does not report the end of the move: poll the position
      if (elapsed > s.expectedMs + UC2Defaults::MotionGraceMs &&
          MsSince(s.lastPoll, now) >= UC2Defaults::PositionPollIntervalMs)
      {
         if (s.positionUpdates != s.lastPolledUpdates)
         {
            bool done = false;
            if (s.hasTarget && s.position == s.target)
               done = true;
            else if (s.position == s.lastPolledPos)
               done = (++s.stableCount >= UC2Defaults::MotionStableChecks);
            else
               s.stableCount = 0;
            s.lastPolledPos = s.position;
            s.lastPolledUpdates = s.positionUpdates;

            if (done)
            {
               std::ostringstream oss;
               oss << "Axis " << id << ": move finished by position polling (position " << s.position << ")";
               LogMessage(oss.str(), true);
               s.isMoving = false;
               continue;
            }
         }
         s.lastPoll = now;
         needPoll = true;
      }
      anyMoving = true;
   }

   if (needPoll)
      RequestPositions();
   return anyMoving;
}

long UC2Hub::GetPositionSteps(int stepperId)
{
   if (!UC2Tools::IsValidStepper(stepperId)) return 0;
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   PollSerial();
   return uctool_.GetPos(stepperId);
}

LaserInfo UC2Hub::GetLaserInfo(int laserId)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   if (!UC2Tools::IsValidLaser(laserId))
      return LaserInfo();
   return uctool_.GetLaser(laserId);
}

int UC2Hub::SetLaser(int laserId, int value)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   if (!UC2Tools::IsValidLaser(laserId))
      return DEVICE_INVALID_PROPERTY_VALUE;
   PollSerial();
   if (value > 0)
   {
      int ret = CheckEmergency();
      if (ret != DEVICE_OK)
         return ret;
   }
   const LaserInfo li = uctool_.GetLaser(laserId);
   int ret = SendJsonCommandAndWait(UC2Tools::cmdSetLaser(laserId, value, li.max), { DONE, LASER, RETURN },
                                    UC2Defaults::CommandAnswerTimeoutMs);
   if (ret == DEVICE_OK)
      uctool_.GetLaserMutable(laserId).val = std::min(std::max(value, 0), li.max);
   return ret;
}

int UC2Hub::HasModule(const std::string& name)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   return uctool_.HasModule(name);
}

void UC2Hub::AddPositionListener(UC2PositionListener* listener)
{
   std::lock_guard<std::mutex> guard(listenerMutex_);
   if (std::find(listeners_.begin(), listeners_.end(), listener) == listeners_.end())
      listeners_.push_back(listener);
}

void UC2Hub::RemovePositionListener(UC2PositionListener* listener)
{
   std::lock_guard<std::mutex> guard(listenerMutex_);
   listeners_.erase(std::remove(listeners_.begin(), listeners_.end(), listener), listeners_.end());
}

/// <summary>
/// Background thread: processes messages the board sends on its own (end of moves, homing, e-stop, joystick
/// moves), refreshes the positions while idle and tells the stages when positions change.
/// </summary>
void UC2Hub::ReaderLoop()
{
   auto lastRefresh = std::chrono::steady_clock::now();
   while (!stopReader_)
   {
      CDeviceUtils::SleepMs(UC2Defaults::ReaderIntervalMs);
      {
         std::unique_lock<std::recursive_mutex> lock(ioMutex_, std::try_to_lock);
         if (!lock.owns_lock())
            continue;
         ReadAvailable();
         ProcessMessages(0, {}, nullptr, nullptr);

         const auto now = std::chrono::steady_clock::now();
         if (positionRefreshMs_ > 0 && MsSince(lastRefresh, now) >= positionRefreshMs_)
         {
            lastRefresh = now;
            bool anyMoving = false;
            for (int i = 0; i < UC2Tools::NumSteppers; ++i)
               anyMoving = anyMoving || uctool_.GetStepper(i).isMoving;
            if (!anyMoving)
            {
               // every 4th refresh asks for the full status (hard limits)
               if (++refreshCount_ % 4 == 0)
                  SendJsonCommand(UC2Tools::cmdGetStatus());
               else
                  RequestPositions();
            }
         }
         if (seqScheduled_ && now >= seqSendAt_)
            SendScheduledSequence();
      }
      NotifyPositionListeners();
   }
}

void UC2Hub::NotifyPositionListeners()
{
   std::vector<long> positions;
   {
      std::lock_guard<std::recursive_mutex> guard(ioMutex_);
      for (int i = 0; i < UC2Tools::NumSteppers; ++i)
         positions.push_back(uctool_.GetPos(i));
   }
   if (positions == notifiedPositions_)
      return;
   notifiedPositions_ = positions;

   std::lock_guard<std::mutex> guard(listenerMutex_);
   for (UC2PositionListener* l : listeners_)
      l->OnUC2PositionsChanged();
}

std::string UC2Hub::GetHardLimitState(int stepperId)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   if (!UC2Tools::IsValidStepper(stepperId)) return "Unknown";
   PollSerial();
   const Stepper& s = uctool_.GetStepper(stepperId);
   if (!s.hardLimitKnown) return "Unknown";
   if (!s.hardLimitEnabled) return "Disabled";
   return s.hardLimitTriggered ? "Triggered" : "OK";
}

// ---------------------------------------------------------------------------------------------
// Stage sequencing
// ---------------------------------------------------------------------------------------------

void UC2Hub::CreateSequencingProperties()
{
   CreateProperty("StageSequencing", sequencingEnabled_ ? "On" : "Off", MM::String, false,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) { return UC2Props::HandleOnOff(p, e, sequencingEnabled_); }));
   AddAllowedValue("StageSequencing", "On");
   AddAllowedValue("StageSequencing", "Off");

   struct IntProp { const char* name; int* value; int max; };
   const IntProp props[] = {
      { "SequenceSettleMs", &seqSettleMs_, 60000 },        // firmware tPre: after the move, before the trigger
      { "SequenceExposureMs", &seqExposureMs_, 60000 },    // firmware tPost: after the trigger, before the next move
      { "SequenceTriggerMs", &seqTriggerMs_, 1000 },       // trigger pulse width (firmware minimum 1 ms)
      { "SequenceStartDelayMs", &seqStartDelayMs_, 10000 },// time for the camera to arm before the scan starts
      { "SequenceSpeed", &seqSpeed_, UC2Defaults::AxMaxSpeed },
      { "SequenceAcceleration", &seqAcceleration_, UC2Defaults::AxMaxAcceleration } };
   for (const IntProp& ip : props)
   {
      int* v = ip.value;
      CreateProperty(ip.name, std::to_string(*v).c_str(), MM::Integer, false,
         new MM::ActionLambda([v](MM::PropertyBase* p, MM::ActionType e) { return UC2Props::HandleInt(p, e, *v); }));
      SetPropertyLimits(ip.name, 0, ip.max);
   }

   CreateProperty("SequenceStatus", seqStatus_.c_str(), MM::String, true,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) {
         if (e == MM::BeforeGet)
         {
            std::lock_guard<std::recursive_mutex> guard(ioMutex_);
            PollSerial();
            p->Set(seqStatus_.c_str());
         }
         return DEVICE_OK;
      }));
   CreateProperty("SequenceTriggers", "0", MM::Integer, true,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) {
         if (e == MM::BeforeGet)
         {
            std::lock_guard<std::recursive_mutex> guard(ioMutex_);
            PollSerial();
            p->Set(static_cast<long>(uctool_.GetCamFrames()));
         }
         return DEVICE_OK;
      }));
}

int UC2Hub::StartXYSequence(const std::vector<std::pair<long, long>>& points)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   if (points.empty()) return DEVICE_OK;
   PollSerial();
   int ret = CheckEmergency();
   if (ret != DEVICE_OK) return ret;
   seqXY_ = points;
   seqHasXY_ = true;
   if (!seqScheduled_)
   {
      seqScheduled_ = true;
      seqSendAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(seqStartDelayMs_);
      seqStatus_ = "Waiting";
   }
   return DEVICE_OK;
}

int UC2Hub::StartZSequence(const std::vector<long>& points)
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   if (points.empty()) return DEVICE_OK;
   PollSerial();
   int ret = CheckEmergency();
   if (ret != DEVICE_OK) return ret;
   seqZ_ = points;
   seqHasZ_ = true;
   if (!seqScheduled_)
   {
      seqScheduled_ = true;
      seqSendAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(seqStartDelayMs_);
      seqStatus_ = "Waiting";
   }
   return DEVICE_OK;
}

void UC2Hub::SendScheduledSequence()
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   seqScheduled_ = false;
   if (!seqHasXY_ && !seqHasZ_)
      return;

   size_t n = 0;
   if (seqHasXY_) n = seqXY_.size();
   if (seqHasZ_)
   {
      if (seqHasXY_ && seqZ_.size() != n)
      {
         std::ostringstream oss;
         oss << "stage sequence not started: XY has " << seqXY_.size() << " points, Z has " << seqZ_.size();
         seqStatus_ = oss.str();
         LogMessage(seqStatus_);
         seqHasXY_ = seqHasZ_ = false;
         return;
      }
      n = seqZ_.size();
   }

   const long x0 = uctool_.GetPos(UC2Defaults::XAxID);
   const long y0 = uctool_.GetPos(UC2Defaults::YAxID);
   std::vector<ScanPoint> points(n);
   for (size_t i = 0; i < n; ++i)
   {
      points[i].x = seqHasXY_ ? seqXY_[i].first : x0;
      points[i].y = seqHasXY_ ? seqXY_[i].second : y0;
      points[i].hasZ = seqHasZ_;
      points[i].z = seqHasZ_ ? seqZ_[i] : 0;
   }
   seqHasXY_ = seqHasZ_ = false;

   uctool_.SetScanRunning(true);
   int ret = SendJsonCommand(UC2Tools::cmdStageScan(points, seqSettleMs_, seqExposureMs_, seqTriggerMs_, seqSpeed_, seqAcceleration_));
   if (ret != DEVICE_OK)
   {
      uctool_.SetScanRunning(false);
      seqStatus_ = "Error sending the stage scan";
      LogMessage(seqStatus_);
      return;
   }
   seqStatus_ = "Running";
}

int UC2Hub::StopSequence()
{
   std::lock_guard<std::recursive_mutex> guard(ioMutex_);
   PollSerial();
   seqHasXY_ = seqHasZ_ = false;
   if (seqScheduled_)
   {
      seqScheduled_ = false;
      seqStatus_ = "Idle";
      return DEVICE_OK;
   }
   if (!uctool_.IsScanRunning())
      return DEVICE_OK;
   int ret = SendJsonCommand(UC2Tools::cmdStopStageScan());
   RequestPositions();
   return ret;
}
