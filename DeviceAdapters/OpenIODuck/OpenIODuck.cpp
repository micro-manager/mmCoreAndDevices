///////////////////////////////////////////////////////////////////////////////
// FILE:          OpenIODuck.cpp
// PROJECT:       Micro-Manager
// SUBSYSTEM:     DeviceAdapters
//-----------------------------------------------------------------------------
// DESCRIPTION:   Device adapter for the open-io-duck digital and analog IO
//                board (Teensy 4.1 with LTC2666 DAC).
//                Module API and Hub.
//
// AUTHOR:        Nico Stuurman, Dec. 2026
//
// COPYRIGHT:     Regents of the University of California (2026)
//
// LICENSE:       This file is distributed under the LGPL license.
//
//                This file is distributed in the hope that it will be useful,
//                but WITHOUT ANY WARRANTY; without even the implied warranty
//                of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
//
//                IN NO EVENT SHALL THE COPYRIGHT OWNER OR
//                CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
//                INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES.
//

#include "OpenIODuck.h"
#include "ModuleInterface.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <sstream>

const char* g_OpenIODuckHubName = "OpenIODuck-Hub";
const char* g_OpenIODuckDACDeviceName = "IOD_DAC00";
const char* g_OpenIODuckTTLDeviceName = "IOD_TTL1-10";
const char* g_OpenIODuckInputDeviceName = "IOD_Input";
const char* g_Off = "Off";
const char* g_On = "On";
const char* g_High = "High";
const char* g_Low = "Low";
const char* g_Rising = "Rising";
const char* g_Falling = "Falling";

namespace
{
   const char* g_SerialTerminator = "\n";
   const char* g_AnswerTerminator = "\r\n";
   const char* g_SoftwareVersion = "v1.1, 12/18/2026";
   // Start of the reply to @GetVersion of firmware this adapter knows about
   const char* g_FirmwareId = "dac-io-board";
   const char* g_OK = "OK:";

   /**
    * Finds "key=<number>" in text.  Returns false when not found.
    */
   bool FindValue(const std::string& text, const std::string& key, long& value)
   {
      size_t idx = text.find(key + "=");
      if (idx == std::string::npos)
         return false;
      const char* start = text.c_str() + idx + key.length() + 1;
      char* end;
      long v = strtol(start, &end, 10);
      if (end == start)
         return false;
      value = v;
      return true;
   }

   // Length of the DAC device name without the two digits at the end
   size_t DACBaseNameLength() { return strlen(g_OpenIODuckDACDeviceName) - 2; }
}

// static lock
MMThreadLock COpenIODuckHub::lock_;


///////////////////////////////////////////////////////////////////////////////
// Exported MMDevice API
///////////////////////////////////////////////////////////////////////////////

MODULE_API void InitializeModuleData()
{
   RegisterDevice(g_OpenIODuckHubName, MM::HubDevice, "Hub (required)");
   RegisterDevice(g_OpenIODuckTTLDeviceName, MM::StateDevice, "TTL outputs 1-10");
   RegisterDevice(g_OpenIODuckInputDeviceName, MM::GenericDevice, "TTL inputs 1-6");

   std::string deviceName = g_OpenIODuckDACDeviceName;
   std::string shortName = "DAC00";
   char number[3];
   for (int c = 1; c <= g_NrDACChannels; c++)
   {
      snprintf(number, 3, "%02d", c);
      deviceName.replace(deviceName.length() - 2, 2, number);
      shortName.replace(shortName.length() - 2, 2, number);
      RegisterDevice(deviceName.c_str(), MM::SignalIODevice, shortName.c_str());
   }
}

MODULE_API MM::Device* CreateDevice(const char* deviceName)
{
   if (deviceName == 0)
      return 0;

   if (strcmp(deviceName, g_OpenIODuckHubName) == 0)
   {
      return new COpenIODuckHub();
   }
   else if (strcmp(deviceName, g_OpenIODuckTTLDeviceName) == 0)
   {
      return new COpenIODuckTTL();
   }
   else if (strcmp(deviceName, g_OpenIODuckInputDeviceName) == 0)
   {
      return new COpenIODuckInput();
   }
   else if (strlen(deviceName) == strlen(g_OpenIODuckDACDeviceName) &&
      strncmp(deviceName, g_OpenIODuckDACDeviceName, DACBaseNameLength()) == 0)
   {
      int nr = atoi(deviceName + DACBaseNameLength());
      if (nr >= 1 && nr <= g_NrDACChannels)
         return new COpenIODuckDAC(nr);
   }

   // ...supplied name not recognized
   return 0;
}

MODULE_API void DeleteDevice(MM::Device* pDevice)
{
   delete pDevice;
}


///////////////////////////////////////////////////////////////////////////////
// COpenIODuckHub implementation
///////////////////////////////////////////////////////////////////////////////

COpenIODuckHub::COpenIODuckHub() :
   initialized_(false),
   mmInterfaceVersion_(0),
   maxTtlSequence_(0),
   maxDacSequence_(0),
   triggerInput_(1)
{
   InitializeDefaultErrorMessages();
   SetErrorText(ERR_FIRMWARE_NOT_RECOGNIZED,
      "The device did not identify itself as an open-io-duck (dac-io-board) board");
   SetErrorText(ERR_COMMUNICATION,
      "The device reported an error or sent an unexpected reply. See the log for details");

   CPropertyAction* pAct = new CPropertyAction(this, &COpenIODuckHub::OnCOMPort);
   CreateProperty(MM::g_Keyword_Port, "Undefined", MM::String, false, pAct, true);
}

COpenIODuckHub::~COpenIODuckHub()
{
   Shutdown();
}

void COpenIODuckHub::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, g_OpenIODuckHubName);
}

int COpenIODuckHub::DetectInstalledDevices()
{
   ClearInstalledDevices();

   // make sure this method is called before we look for available devices
   InitializeModuleData();

   char hubName[MM::MaxStrLength];
   GetName(hubName);
   for (unsigned i = 0; i < GetNumberOfDevices(); i++)
   {
      char deviceName[MM::MaxStrLength];
      bool success = GetDeviceName(i, deviceName, MM::MaxStrLength);
      if (success && (strcmp(hubName, deviceName) != 0))
      {
         MM::Device* pDev = CreateDevice(deviceName);
         AddInstalledDevice(pDev);
      }
   }
   return DEVICE_OK;
}

MM::DeviceDetectionStatus COpenIODuckHub::DetectDevice(void)
{
   if (initialized_)
      return MM::CanCommunicate;

   MM::DeviceDetectionStatus result = MM::Misconfigured;
   char answerTO[MM::MaxStrLength];

   try
   {
      std::string portLowerCase = port_;
      for (std::string::iterator its = portLowerCase.begin(); its != portLowerCase.end(); ++its)
      {
         *its = (char)tolower(*its);
      }
      if (0 < portLowerCase.length() && 0 != portLowerCase.compare("undefined") &&
         0 != portLowerCase.compare("unknown"))
      {
         result = MM::CanNotCommunicate;
         // record the default answer time out
         GetCoreCallback()->GetDeviceProperty(port_.c_str(), "AnswerTimeout", answerTO);

         // The Teensy uses native USB, so baud rate etc. are ignored by the device
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), MM::g_Keyword_Handshaking, g_Off);
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), MM::g_Keyword_BaudRate, "115200");
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), MM::g_Keyword_StopBits, "1");
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), "AnswerTimeout", "500.0");
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), "DelayBetweenCharsMs", "0");
         MM::Device* pS = GetCoreCallback()->GetDevice(this, port_.c_str());
         pS->Initialize();
         CDeviceUtils::SleepMs(200);
         PurgeComPort(port_.c_str());

         std::string version;
         int ret = GetVersion(version);
         if (ret == DEVICE_OK)
         {
            result = MM::CanCommunicate;
         }
         else
         {
            LogMessageCode(ret, true);
         }
         pS->Shutdown();
         // always restore the AnswerTimeout to the default
         GetCoreCallback()->SetDeviceProperty(port_.c_str(), "AnswerTimeout", answerTO);
      }
   }
   catch (...)
   {
      LogMessage("Exception in DetectDevice!", false);
   }

   return result;
}

int COpenIODuckHub::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   int ret = CreateProperty(MM::g_Keyword_Name, g_OpenIODuckHubName, MM::String, true);
   if (DEVICE_OK != ret)
      return ret;

   ret = CreateProperty(MM::g_Keyword_Description, "open-io-duck IO board", MM::String, true);
   if (DEVICE_OK != ret)
      return ret;

   // The board prints a lot of text when it boots; get rid of it
   CDeviceUtils::SleepMs(200);
   ret = PurgeComPort(port_.c_str());
   if (ret != DEVICE_OK)
      return ret;

   // get firmware version, retry since stray bytes in the device's input
   // buffer can cause the first command to fail
   std::string version;
   ret = GetVersion(version);
   int attempts = 1;
   while (ret != DEVICE_OK && attempts < 5)
   {
      CDeviceUtils::SleepMs(500);
      PurgeComPort(port_.c_str());
      ret = GetVersion(version);
      attempts++;
   }
   if (ret != DEVICE_OK)
      return ret;

   ret = CreateProperty("Firmware Version", version.c_str(), MM::String, true);
   if (DEVICE_OK != ret)
      return ret;

   ret = CreateProperty("Software Version", g_SoftwareVersion, MM::String, true);
   if (DEVICE_OK != ret)
      return ret;

   // Find out if the firmware can do sequencing and blanking
   ret = GetMMInfo();
   if (DEVICE_OK != ret)
      return ret;

   ret = CreateIntegerProperty("MM Interface Version", mmInterfaceVersion_, true);
   if (DEVICE_OK != ret)
      return ret;

   if (SupportsSequencing())
   {
      CPropertyAction* pActTrigger = new CPropertyAction(this, &COpenIODuckHub::OnTriggerInput);
      ret = CreateIntegerProperty("Trigger Input", triggerInput_, false, pActTrigger);
      if (DEVICE_OK != ret)
         return ret;
      for (int i = 1; i <= g_NrInputs; i++)
      {
         AddAllowedValue("Trigger Input", CDeviceUtils::ConvertToString(i));
      }
   }

   ret = CreateProperty("COM Port", port_.c_str(), MM::String, true);
   if (DEVICE_OK != ret)
      return ret;

   CPropertyAction* pAct = new CPropertyAction(this, &COpenIODuckHub::OnSendSerialCmd);
   ret = CreateProperty("Serial Send", "", MM::String, false, pAct);
   if (DEVICE_OK != ret)
      return ret;

   pAct = new CPropertyAction(this, &COpenIODuckHub::OnRecvSerialCmd);
   ret = CreateProperty("Serial Receive", "", MM::String, true, pAct);
   if (DEVICE_OK != ret)
      return ret;

   ret = UpdateStatus();
   if (ret != DEVICE_OK)
      return ret;

   initialized_ = true;
   return DEVICE_OK;
}

int COpenIODuckHub::Shutdown()
{
   initialized_ = false;
   return DEVICE_OK;
}

/**
 * Asks for the firmware version and checks that this is firmware we know.
 * version will contain the reply without the leading "OK: "
 */
int COpenIODuckHub::GetVersion(std::string& version)
{
   std::string answer;
   {
      MMThreadGuard myLock(lock_);
      int ret = SendSerialCommand(port_.c_str(), "@GetVersion", g_SerialTerminator);
      if (ret != DEVICE_OK)
         return ret;
      ret = GetSerialAnswer(port_.c_str(), g_AnswerTerminator, answer);
      if (ret != DEVICE_OK)
         return ret;
   }
   size_t idx = answer.find(g_FirmwareId);
   if (answer.compare(0, strlen(g_OK), g_OK) != 0 || idx == std::string::npos)
   {
      LogMessage(("Unexpected reply to @GetVersion: " + answer).c_str(), false);
      return ERR_FIRMWARE_NOT_RECOGNIZED;
   }
   version = answer.substr(idx);
   return DEVICE_OK;
}

/**
 * Asks the firmware which version of the sequencing/blanking interface it
 * has.  Firmware without sequencing and blanking does not know the command
 * and replies with an error, which is not an error for us.
 */
int COpenIODuckHub::GetMMInfo()
{
   mmInterfaceVersion_ = 0;
   maxTtlSequence_ = 0;
   maxDacSequence_ = 0;

   std::string answer;
   int ret = SendAndReceive("@GetMMInfo", answer);
   if (ret == ERR_COMMUNICATION)
   {
      LogMessage("Firmware does not support sequencing and blanking", false);
      return DEVICE_OK;
   }
   if (ret != DEVICE_OK)
      return ret;

   long version = 0;
   long maxTtl = 0;
   long maxDac = 0;
   if (!FindValue(answer, "MMInterface", version) || version < 1 ||
      !FindValue(answer, "MaxTtlSequence", maxTtl) ||
      !FindValue(answer, "MaxDacSequence", maxDac))
   {
      LogMessage(("Could not interpret reply to @GetMMInfo: " + answer).c_str(), false);
      return DEVICE_OK;
   }
   mmInterfaceVersion_ = (int) version;
   maxTtlSequence_ = maxTtl;
   maxDacSequence_ = maxDac;
   long triggerInput = 1;
   if (FindValue(answer, "TriggerInput", triggerInput) &&
      triggerInput >= 1 && triggerInput <= g_NrInputs)
   {
      triggerInput_ = triggerInput;
   }
   return DEVICE_OK;
}

int COpenIODuckHub::SendSequence(const std::string& clearCmd, const std::string& addCmd,
   const std::vector<long>& values)
{
   int ret = SendAndReceive(clearCmd);
   if (ret != DEVICE_OK)
      return ret;

   size_t i = 0;
   while (i < values.size())
   {
      std::ostringstream os;
      os << addCmd;
      for (unsigned n = 0; n < g_SequenceChunkSize && i < values.size(); n++, i++)
      {
         if (n > 0)
            os << ",";
         os << values[i];
      }
      std::string answer;
      ret = SendAndReceive(os.str(), answer);
      if (ret != DEVICE_OK)
         return ret;
      // The firmware replies with the number of values it now has
      long length = strtol(answer.c_str() + strlen(g_OK), 0, 10);
      if (length != (long) i)
      {
         LogMessage(("Unexpected sequence length reported: " + answer).c_str(), false);
         return ERR_COMMUNICATION;
      }
   }
   return DEVICE_OK;
}

int COpenIODuckHub::OnTriggerInput(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(triggerInput_);
   }
   else if (eAct == MM::AfterSet)
   {
      long input;
      pProp->Get(input);
      std::ostringstream os;
      os << "@SetTriggerInput:" << input;
      int ret = SendAndReceive(os.str());
      if (ret != DEVICE_OK)
      {
         pProp->Set(triggerInput_); // revert
         return ret;
      }
      triggerInput_ = input;
   }
   return DEVICE_OK;
}

/**
 * Call with the lock held.  Replies from the firmware start with either
 * "OK:" or "ERROR:".  Error replies can consist of more than one line,
 * so remove whatever else is left in the buffer.
 */
int COpenIODuckHub::CheckAnswer(const std::string& cmd, const std::string& answer)
{
   if (answer.compare(0, strlen(g_OK), g_OK) == 0)
      return DEVICE_OK;

   LogMessage(("Command: " + cmd + " resulted in: " + answer).c_str(), false);
   CDeviceUtils::SleepMs(20);
   PurgeComPort(port_.c_str());
   return ERR_COMMUNICATION;
}

int COpenIODuckHub::SendAndReceive(const std::string& cmd)
{
   std::string answer;
   return SendAndReceive(cmd, answer);
}

int COpenIODuckHub::SendAndReceive(const std::string& cmd, std::string& answer)
{
   MMThreadGuard myLock(lock_);
   int ret = SendSerialCommand(port_.c_str(), cmd.c_str(), g_SerialTerminator);
   if (ret != DEVICE_OK)
      return ret;
   ret = GetSerialAnswer(port_.c_str(), g_AnswerTerminator, answer);
   if (ret != DEVICE_OK)
      return ret;
   return CheckAnswer(cmd, answer);
}

int COpenIODuckHub::SendAndReceiveLines(const std::string& cmd, unsigned nrLines,
   std::vector<std::string>& lines)
{
   lines.clear();
   MMThreadGuard myLock(lock_);
   int ret = SendSerialCommand(port_.c_str(), cmd.c_str(), g_SerialTerminator);
   if (ret != DEVICE_OK)
      return ret;
   for (unsigned i = 0; i < nrLines; i++)
   {
      std::string answer;
      ret = GetSerialAnswer(port_.c_str(), g_AnswerTerminator, answer);
      if (ret != DEVICE_OK)
         return ret;
      if (i == 0)
      {
         ret = CheckAnswer(cmd, answer);
         if (ret != DEVICE_OK)
            return ret;
      }
      lines.push_back(answer);
   }
   return DEVICE_OK;
}

int COpenIODuckHub::OnCOMPort(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(port_.c_str());
   }
   else if (eAct == MM::AfterSet)
   {
      if (initialized_)
      {
         // revert
         pProp->Set(port_.c_str());
         return DEVICE_OK;
      }
      pProp->Get(port_);
   }
   return DEVICE_OK;
}

/**
 * Sends whatever was typed to the device and stores the first line of
 * the reply, which can be read from the "Serial Receive" property.
 */
int COpenIODuckHub::OnSendSerialCmd(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(sendSerialCmd_.c_str());
   }
   else if (eAct == MM::AfterSet)
   {
      pProp->Get(sendSerialCmd_);
      recvSerialCmd_ = "";
      if (sendSerialCmd_.empty())
         return DEVICE_OK;

      MMThreadGuard myLock(lock_);
      int ret = SendSerialCommand(port_.c_str(), sendSerialCmd_.c_str(), g_SerialTerminator);
      if (ret != DEVICE_OK)
         return ret;
      ret = GetSerialAnswer(port_.c_str(), g_AnswerTerminator, recvSerialCmd_);
      if (ret != DEVICE_OK)
         return ret;

      // Some commands generate more than one line, discard the remainder
      CDeviceUtils::SleepMs(20);
      return PurgeComPort(port_.c_str());
   }
   return DEVICE_OK;
}

int COpenIODuckHub::OnRecvSerialCmd(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(recvSerialCmd_.c_str());
   }
   return DEVICE_OK;
}
