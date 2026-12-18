///////////////////////////////////////////////////////////////////////////////
// FILE:          OpenIODuckTTL.cpp
// PROJECT:       Micro-Manager
// SUBSYSTEM:     DeviceAdapters
//-----------------------------------------------------------------------------
// DESCRIPTION:   Device adapter for the open-io-duck digital and analog IO
//                board.  Digital outputs (10) and digital inputs (6).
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
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace
{
   const char* g_CommunicationErrorText =
      "The device reported an error or sent an unexpected reply. See the log for details";
   const char* g_NoHubText = "Hub device not found or not initialized";
   const char* g_PropDigitalInput = "DigitalInput";
   const char* g_PropSequence = "Sequence";
   const char* g_PropSequenceEdge = "Sequence Trigger Edge";
   const char* g_PropBlanking = "Blanking";
   const char* g_PropBlankOn = "Blank On";
}


///////////////////////////////////////////////////////////////////////////////
// COpenIODuckTTL: the 10 digital outputs as a single state device
///////////////////////////////////////////////////////////////////////////////

COpenIODuckTTL::COpenIODuckTTL() :
   pHub_(0),
   initialized_(false),
   numPos_(1ul << g_NrTTLOutputs),
   gateOpen_(true),
   curPos_(0),
   canSequence_(false),
   maxSequenceLength_(0),
   sequenceOn_(false),
   sequenceTransitionOnRising_(true),
   blanking_(false),
   blankOnLow_(true)
{
   InitializeDefaultErrorMessages();
   SetErrorText(ERR_NO_PORT_SET, g_NoHubText);
   SetErrorText(ERR_COMMUNICATION, g_CommunicationErrorText);
   SetErrorText(ERR_UNKNOWN_POSITION, "Requested state is out of range");
   SetErrorText(ERR_INVALID_VALUE, "Sequence contains a value that is out of range");
}

void COpenIODuckTTL::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, g_OpenIODuckTTLDeviceName);
}

int COpenIODuckTTL::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   pHub_ = static_cast<COpenIODuckHub*>(GetParentHub());
   if (!pHub_ || !pHub_->IsInitialized())
      return ERR_NO_PORT_SET;

   char hubLabel[MM::MaxStrLength];
   pHub_->GetLabel(hubLabel);
   SetParentID(hubLabel); // for backward comp.

   int nRet = DEVICE_OK;
   canSequence_ = pHub_->SupportsSequencing();
   maxSequenceLength_ = canSequence_ ? pHub_->GetMaxTtlSequence() : 0;
   if (canSequence_)
   {
      // The device may still be sequencing or blanking from a previous session
      nRet = pHub_->SendAndReceive("@StopTtlSequence");
      if (nRet != DEVICE_OK)
         return nRet;
      nRet = SendBlankingCommand();
      if (nRet != DEVICE_OK)
         return nRet;
   }

   // The firmware can not report the state of the outputs, so set all
   // outputs low to make sure we know what the state is.
   curPos_ = 0;
   nRet = SendStateCommand(curPos_);
   if (nRet != DEVICE_OK)
      return nRet;

   if (canSequence_)
   {
      CPropertyAction* pActSeq = new CPropertyAction(this, &COpenIODuckTTL::OnSequence);
      nRet = CreateProperty(g_PropSequence, g_Off, MM::String, false, pActSeq);
      if (nRet != DEVICE_OK)
         return nRet;
      AddAllowedValue(g_PropSequence, g_On);
      AddAllowedValue(g_PropSequence, g_Off);

      pActSeq = new CPropertyAction(this, &COpenIODuckTTL::OnSequenceTriggerDirection);
      nRet = CreateProperty(g_PropSequenceEdge, g_Rising, MM::String, false, pActSeq);
      if (nRet != DEVICE_OK)
         return nRet;
      AddAllowedValue(g_PropSequenceEdge, g_Falling);
      AddAllowedValue(g_PropSequenceEdge, g_Rising);

      pActSeq = new CPropertyAction(this, &COpenIODuckTTL::OnBlanking);
      nRet = CreateProperty(g_PropBlanking, g_Off, MM::String, false, pActSeq);
      if (nRet != DEVICE_OK)
         return nRet;
      AddAllowedValue(g_PropBlanking, g_Off);
      AddAllowedValue(g_PropBlanking, g_On);

      pActSeq = new CPropertyAction(this, &COpenIODuckTTL::OnBlankingTriggerDirection);
      nRet = CreateProperty(g_PropBlankOn, g_Low, MM::String, false, pActSeq);
      if (nRet != DEVICE_OK)
         return nRet;
      AddAllowedValue(g_PropBlankOn, g_Low);
      AddAllowedValue(g_PropBlankOn, g_High);
   }

   CPropertyAction* pAct = new CPropertyAction(this, &COpenIODuckTTL::OnState);
   nRet = CreateProperty(MM::g_Keyword_State, "0", MM::Integer, false, pAct);
   if (nRet != DEVICE_OK)
      return nRet;
   SetPropertyLimits(MM::g_Keyword_State, 0, numPos_ - 1);

   for (long ttlNr = 1; ttlNr <= g_NrTTLOutputs; ttlNr++)
   {
      std::ostringstream oss;
      oss << "TTL-" << std::setfill('0') << std::setw(2) << ttlNr;
      std::string propName = oss.str();
      CPropertyActionEx* pActEx = new CPropertyActionEx(this, &COpenIODuckTTL::OnTTL, ttlNr - 1);
      nRet = CreateProperty(propName.c_str(), "0", MM::Integer, false, pActEx, false);
      if (nRet != DEVICE_OK)
         return nRet;
      SetPropertyLimits(propName.c_str(), 0, 1);
   }

   initialized_ = true;
   return DEVICE_OK;
}

/**
 * Implements a gate, i.e. a way to switch all outputs low without
 * changing the state of the device.
 */
int COpenIODuckTTL::SetGateOpen(bool open)
{
   if (gateOpen_ != open)
   {
      int ret = SendStateCommand(open ? curPos_ : 0);
      if (ret != DEVICE_OK)
         return ret;
      gateOpen_ = open;
   }
   return DEVICE_OK;
}

int COpenIODuckTTL::GetGateOpen(bool& open)
{
   open = gateOpen_;
   return DEVICE_OK;
}

int COpenIODuckTTL::OnState(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(curPos_);
   }
   else if (eAct == MM::AfterSet)
   {
      long pos;
      pProp->Get(pos);

      if (pos >= (long) numPos_ || pos < 0)
      {
         pProp->Set(curPos_); // revert
         return ERR_UNKNOWN_POSITION;
      }

      if (gateOpen_)
      {
         int ret = SendStateCommand(pos);
         if (ret != DEVICE_OK)
         {
            pProp->Set(curPos_); // revert
            return ret;
         }
      }
      curPos_ = pos;
   }
   else if (eAct == MM::IsSequenceable)
   {
      // Only with firmware that supports sequences
      if (canSequence_ && sequenceOn_)
         pProp->SetSequenceable(maxSequenceLength_);
      else
         pProp->SetSequenceable(0);
   }
   else if (eAct == MM::AfterLoadSequence)
   {
      if (!canSequence_)
         return DEVICE_UNSUPPORTED_COMMAND;
      std::vector<std::string> sequence = pProp->GetSequence();
      if ((long) sequence.size() > maxSequenceLength_)
         return DEVICE_SEQUENCE_TOO_LARGE;

      std::vector<long> values;
      for (size_t i = 0; i < sequence.size(); i++)
      {
         std::istringstream is(sequence[i]);
         long val = -1;
         is >> val;
         if (is.fail() || val < 0 || val >= (long) numPos_)
            return ERR_INVALID_VALUE;
         values.push_back(val);
      }
      return pHub_->SendSequence("@ClearTtlSequence", "@AddTtlSequence:", values);
   }
   else if (eAct == MM::StartSequence)
   {
      if (!canSequence_)
         return DEVICE_UNSUPPORTED_COMMAND;
      return pHub_->SendAndReceive(sequenceTransitionOnRising_ ?
         "@StartTtlSequence:1" : "@StartTtlSequence:0");
   }
   else if (eAct == MM::StopSequence)
   {
      if (!canSequence_)
         return DEVICE_UNSUPPORTED_COMMAND;
      return pHub_->SendAndReceive("@StopTtlSequence");
   }
   return DEVICE_OK;
}

/**
 * level send to the device is the level of the trigger input at which
 * the outputs are blanked (low)
 */
int COpenIODuckTTL::SendBlankingCommand()
{
   std::ostringstream os;
   os << "@SetTtlBlanking:" << (blanking_ ? 1 : 0) << ":" << (blankOnLow_ ? 0 : 1);
   return pHub_->SendAndReceive(os.str());
}

int COpenIODuckTTL::OnSequence(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(sequenceOn_ ? g_On : g_Off);
   }
   else if (eAct == MM::AfterSet)
   {
      std::string state;
      pProp->Get(state);
      sequenceOn_ = (state == g_On);
   }
   return DEVICE_OK;
}

int COpenIODuckTTL::OnSequenceTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(sequenceTransitionOnRising_ ? g_Rising : g_Falling);
   }
   else if (eAct == MM::AfterSet)
   {
      std::string val;
      pProp->Get(val);
      sequenceTransitionOnRising_ = (val == g_Rising);
   }
   return DEVICE_OK;
}

int COpenIODuckTTL::OnBlanking(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(blanking_ ? g_On : g_Off);
   }
   else if (eAct == MM::AfterSet)
   {
      std::string state;
      pProp->Get(state);
      bool previous = blanking_;
      blanking_ = (state == g_On);
      int ret = SendBlankingCommand();
      if (ret != DEVICE_OK)
      {
         blanking_ = previous;
         return ret;
      }
   }
   return DEVICE_OK;
}

int COpenIODuckTTL::OnBlankingTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(blankOnLow_ ? g_Low : g_High);
   }
   else if (eAct == MM::AfterSet)
   {
      std::string state;
      pProp->Get(state);
      bool previous = blankOnLow_;
      blankOnLow_ = (state == g_Low);
      int ret = SendBlankingCommand();
      if (ret != DEVICE_OK)
      {
         blankOnLow_ = previous;
         return ret;
      }
   }
   return DEVICE_OK;
}

int COpenIODuckTTL::OnTTL(MM::PropertyBase* pProp, MM::ActionType eAct, long ttlNr)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set((curPos_ >> ttlNr) & 1L);
   }
   else if (eAct == MM::AfterSet)
   {
      long prop;
      pProp->Get(prop);
      long pos = curPos_;
      if (prop)
         pos |= 1L << ttlNr;
      else
         pos &= ~(1L << ttlNr);

      std::ostringstream os;
      os << pos;
      return SetProperty(MM::g_Keyword_State, os.str().c_str());
   }
   return DEVICE_OK;
}

/**
 * The firmware expects the state as a binary string, output 10 first and
 * output 1 last.  An 11th bit would set the DAC toggle pin, we never send it.
 */
int COpenIODuckTTL::SendStateCommand(long value)
{
   std::string cmd = "@SetOutputPins:";
   for (int bit = g_NrTTLOutputs - 1; bit >= 0; bit--)
   {
      cmd += ((value >> bit) & 1L) ? '1' : '0';
   }
   return pHub_->SendAndReceive(cmd);
}


///////////////////////////////////////////////////////////////////////////////
// COpenIODuckInput: the 6 digital inputs
///////////////////////////////////////////////////////////////////////////////

COpenIODuckInput::COpenIODuckInput() :
   pHub_(0),
   initialized_(false)
{
   InitializeDefaultErrorMessages();
   SetErrorText(ERR_NO_PORT_SET, g_NoHubText);
   SetErrorText(ERR_COMMUNICATION, g_CommunicationErrorText);
}

void COpenIODuckInput::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, g_OpenIODuckInputDeviceName);
}

int COpenIODuckInput::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   pHub_ = static_cast<COpenIODuckHub*>(GetParentHub());
   if (!pHub_ || !pHub_->IsInitialized())
      return ERR_NO_PORT_SET;

   char hubLabel[MM::MaxStrLength];
   pHub_->GetLabel(hubLabel);
   SetParentID(hubLabel); // for backward comp.

   // make sure that we can read the inputs
   long state;
   int nRet = ReadInputs(state);
   if (nRet != DEVICE_OK)
      return nRet;

   CPropertyAction* pAct = new CPropertyAction(this, &COpenIODuckInput::OnDigitalInput);
   nRet = CreateProperty(g_PropDigitalInput, "0", MM::Integer, true, pAct);
   if (nRet != DEVICE_OK)
      return nRet;

   for (long inputNr = 1; inputNr <= g_NrInputs; inputNr++)
   {
      std::ostringstream oss;
      oss << "Input-" << inputNr;
      CPropertyActionEx* pActEx = new CPropertyActionEx(this, &COpenIODuckInput::OnInput, inputNr - 1);
      nRet = CreateProperty(oss.str().c_str(), "0", MM::Integer, true, pActEx);
      if (nRet != DEVICE_OK)
         return nRet;
   }

   initialized_ = true;
   return DEVICE_OK;
}

/**
 * The reply to @ReadInputs consists of 3 lines:
 *   OK: Reading input pins ...
 *   Input pin states as binary: (J11 to J6) 101
 *   Duration for reading all input pins: 0.00 microseconds.
 * Bit 0 of state is input 1 (J6), bit 5 is input 6 (J11)
 */
int COpenIODuckInput::ReadInputs(long& state)
{
   std::vector<std::string> lines;
   int ret = pHub_->SendAndReceiveLines("@ReadInputs", 3, lines);
   if (ret != DEVICE_OK)
      return ret;

   const std::string& line = lines[1];
   size_t idx = line.find_last_of(' ');
   if (idx == std::string::npos || idx + 1 >= line.size())
   {
      LogMessage(("Unexpected reply to @ReadInputs: " + line).c_str(), false);
      return ERR_COMMUNICATION;
   }
   std::string bits = line.substr(idx + 1);
   if (bits.find_first_not_of("01") != std::string::npos)
   {
      LogMessage(("Unexpected reply to @ReadInputs: " + line).c_str(), false);
      return ERR_COMMUNICATION;
   }
   state = strtol(bits.c_str(), 0, 2);
   return DEVICE_OK;
}

int COpenIODuckInput::OnDigitalInput(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      long state;
      int ret = ReadInputs(state);
      if (ret != DEVICE_OK)
         return ret;
      pProp->Set(state);
   }
   return DEVICE_OK;
}

int COpenIODuckInput::OnInput(MM::PropertyBase* pProp, MM::ActionType eAct, long inputNr)
{
   if (eAct == MM::BeforeGet)
   {
      long state;
      int ret = ReadInputs(state);
      if (ret != DEVICE_OK)
         return ret;
      pProp->Set((state >> inputNr) & 1L);
   }
   return DEVICE_OK;
}
