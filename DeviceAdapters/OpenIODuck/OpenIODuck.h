///////////////////////////////////////////////////////////////////////////////
// FILE:          OpenIODuck.h
// PROJECT:       Micro-Manager
// SUBSYSTEM:     DeviceAdapters
//-----------------------------------------------------------------------------
// DESCRIPTION:   Device adapter for the open-io-duck digital and analog IO
//                board (Teensy 4.1 with LTC2666 DAC).
//                Modelled on the TriggerScopeMM device adapter.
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

#pragma once

#ifndef _OpenIODuck_H_
#define _OpenIODuck_H_

#include "DeviceBase.h"
#include <string>
#include <vector>

//////////////////////////////////////////////////////////////////////////////
// Error codes
//
#define ERR_UNKNOWN_POSITION 101
#define ERR_COMMUNICATION 107
#define ERR_NO_PORT_SET 108
#define ERR_INVALID_VALUE 110
#define ERR_FIRMWARE_NOT_RECOGNIZED 111

extern const char* g_OpenIODuckHubName;
extern const char* g_OpenIODuckDACDeviceName;   // ends in 2 digits that are replaced by the channel nr
extern const char* g_OpenIODuckTTLDeviceName;
extern const char* g_OpenIODuckInputDeviceName;
extern const char* g_Off;
extern const char* g_On;
extern const char* g_High;
extern const char* g_Low;
extern const char* g_Rising;
extern const char* g_Falling;

const int g_NrDACChannels = 8;
const int g_NrTTLOutputs = 10;
const int g_NrInputs = 6;
// Number of values send to the device in a single command when uploading a sequence
const unsigned g_SequenceChunkSize = 50;


class COpenIODuckHub : public HubBase<COpenIODuckHub>
{
public:
   COpenIODuckHub();
   ~COpenIODuckHub();

   bool Busy() { return false; }
   void GetName(char* pszName) const;

   int Initialize();
   int Shutdown();

   bool SupportsDeviceDetection(void) { return true; }
   MM::DeviceDetectionStatus DetectDevice(void);
   int DetectInstalledDevices();

   bool IsInitialized() { return initialized_; }

   int OnCOMPort(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnSendSerialCmd(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnRecvSerialCmd(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnTriggerInput(MM::PropertyBase* pProp, MM::ActionType eAct);

   /**
    * Version of the sequencing/blanking interface of the firmware.
    * 0: firmware has no sequencing and blanking
    */
   int GetMMInterfaceVersion() const { return mmInterfaceVersion_; }
   bool SupportsSequencing() const { return mmInterfaceVersion_ >= 1; }
   long GetMaxTtlSequence() const { return maxTtlSequence_; }
   long GetMaxDacSequence() const { return maxDacSequence_; }

   /**
    * Uploads a sequence in several commands.  The values are appended
    * (comma separated) to addCmd, which should end with a colon.
    */
   int SendSequence(const std::string& clearCmd, const std::string& addCmd,
      const std::vector<long>& values);

   /**
    * Sends a command and reads the single line reply.
    * Returns DEVICE_OK only when the reply starts with "OK:".
    */
   int SendAndReceive(const std::string& cmd);
   int SendAndReceive(const std::string& cmd, std::string& answer);

   /**
    * Sends a command and reads nrLines reply lines.
    * The first line has to start with "OK:".
    */
   int SendAndReceiveLines(const std::string& cmd, unsigned nrLines,
      std::vector<std::string>& lines);

private:
   int GetVersion(std::string& version);
   int GetMMInfo();
   int CheckAnswer(const std::string& cmd, const std::string& answer);

   std::string port_;
   std::string sendSerialCmd_;
   std::string recvSerialCmd_;
   bool initialized_;
   int mmInterfaceVersion_;
   long maxTtlSequence_;
   long maxDacSequence_;
   long triggerInput_;

   static MMThreadLock lock_;
};


class COpenIODuckDAC : public CSignalIOBase<COpenIODuckDAC>
{
public:
   COpenIODuckDAC(int dacNr);
   ~COpenIODuckDAC() {}

   int Initialize();
   int Shutdown() { initialized_ = false; return DEVICE_OK; }

   void GetName(char* pszName) const;
   bool Busy() { return false; }

   // DA API
   int SetGateOpen(bool open);
   int GetGateOpen(bool& open);
   int SetSignal(double volts);
   int GetSignal(double& volts) { volts = volts_; return DEVICE_OK; }
   int GetLimits(double& minVolts, double& maxVolts)
   {
      minVolts = minV_; maxVolts = maxV_; return DEVICE_OK;
   }

   // Sequences, only available with firmware that supports them
   int IsDASequenceable(bool& isSequenceable) const
   {
      isSequenceable = canSequence_ && sequenceOn_; return DEVICE_OK;
   }
   int GetDASequenceMaxLength(long& nrEvents) const
   {
      nrEvents = maxSequenceLength_; return DEVICE_OK;
   }
   int StartDASequence();
   int StopDASequence();
   int SendDASequence();
   int ClearDASequence();
   int AddToDASequence(double voltage);

   int OnState(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnVolts(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnVoltRange(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnSequence(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnSequenceTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnBlanking(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnBlankingTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct);

private:
   int WriteSignal(double volts);
   long VoltsToCode(double volts) const;
   int SendBlankingCommand();

   COpenIODuckHub* pHub_;
   int dacNr_;          // 1-based
   bool initialized_;
   bool gateOpen_;
   unsigned rangeIdx_;  // index into the table of voltage ranges
   double volts_;
   double minV_;
   double maxV_;
   bool canSequence_;   // firmware supports sequencing and blanking
   long maxSequenceLength_;
   bool sequenceOn_;
   bool sequenceTransitionOnRising_;
   bool blanking_;
   bool blankOnLow_;
   std::vector<double> sequence_;
};


class COpenIODuckTTL : public CStateDeviceBase<COpenIODuckTTL>
{
public:
   COpenIODuckTTL();
   ~COpenIODuckTTL() { Shutdown(); }

   int Initialize();
   int Shutdown() { initialized_ = false; return DEVICE_OK; }

   void GetName(char* pszName) const;
   bool Busy() { return false; }

   unsigned long GetNumberOfPositions() const { return numPos_; }

   int OnState(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnTTL(MM::PropertyBase* pProp, MM::ActionType eAct, long ttlNr);
   int OnSequence(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnSequenceTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnBlanking(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnBlankingTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct);

   int SetGateOpen(bool open);
   int GetGateOpen(bool& open);

private:
   int SendStateCommand(long value);
   int SendBlankingCommand();

   COpenIODuckHub* pHub_;
   bool initialized_;
   const unsigned long numPos_;
   bool gateOpen_;
   long curPos_;
   bool canSequence_;   // firmware supports sequencing and blanking
   long maxSequenceLength_;
   bool sequenceOn_;
   bool sequenceTransitionOnRising_;
   bool blanking_;
   bool blankOnLow_;
};


class COpenIODuckInput : public CGenericBase<COpenIODuckInput>
{
public:
   COpenIODuckInput();
   ~COpenIODuckInput() { Shutdown(); }

   int Initialize();
   int Shutdown() { initialized_ = false; return DEVICE_OK; }

   void GetName(char* pszName) const;
   bool Busy() { return false; }

   int OnDigitalInput(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnInput(MM::PropertyBase* pProp, MM::ActionType eAct, long inputNr);

private:
   int ReadInputs(long& state);

   COpenIODuckHub* pHub_;
   bool initialized_;
};

#endif
