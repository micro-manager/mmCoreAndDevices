///////////////////////////////////////////////////////////////////////////////
// FILE:          OpenIODuckDAC.cpp
// PROJECT:       Micro-Manager
// SUBSYSTEM:     DeviceAdapters
//-----------------------------------------------------------------------------
// DESCRIPTION:   Device adapter for the open-io-duck digital and analog IO
//                board.  Analog outputs (16-bit LTC2666 DAC, 8 channels)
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
#include <cstdio>
#include <cstring>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace
{
   struct VoltRange
   {
      const char* label;    // as shown in the UI
      const char* spanName; // as used by the firmware in @SetDacSpan
      double minV;
      double maxV;
   };

   const VoltRange g_VoltRanges[] = {
      { "0 - 5V",       "0to5V",      0.0,  5.0 },
      { "0 - 10V",      "0to10V",     0.0, 10.0 },
      { "-5 - 5V",      "-5to5V",    -5.0,  5.0 },
      { "-10 - 10V",    "-10to10V", -10.0, 10.0 },
      { "-2.5 - 2.5V",  "-2.5to2.5V", -2.5, 2.5 },
   };
   const unsigned g_NrVoltRanges = sizeof(g_VoltRanges) / sizeof(g_VoltRanges[0]);
   const unsigned g_DefaultVoltRange = 3; // -10 - 10V, the firmware's default

   const char* g_PropVoltRange = "Voltage Range";
   const char* g_PropVolts = "Volts";
   const char* g_PropSequence = "Sequence";
   const char* g_PropSequenceEdge = "Sequence Trigger Edge";
   const char* g_PropBlanking = "Blanking";
   const char* g_PropBlankOn = "Blank On";
   const double g_MaxDACCode = 65535.0;
}


COpenIODuckDAC::COpenIODuckDAC(int dacNr) :
   pHub_(0),
   dacNr_(dacNr),
   initialized_(false),
   gateOpen_(true),
   rangeIdx_(g_DefaultVoltRange),
   volts_(0.0),
   minV_(g_VoltRanges[g_DefaultVoltRange].minV),
   maxV_(g_VoltRanges[g_DefaultVoltRange].maxV),
   canSequence_(false),
   maxSequenceLength_(0),
   sequenceOn_(false),
   sequenceTransitionOnRising_(true),
   blanking_(false),
   blankOnLow_(true)
{
   InitializeDefaultErrorMessages();
   SetErrorText(ERR_NO_PORT_SET, "Hub device not found or not initialized");
   SetErrorText(ERR_COMMUNICATION,
      "The device reported an error or sent an unexpected reply. See the log for details");

   CPropertyAction* pAct = new CPropertyAction(this, &COpenIODuckDAC::OnVoltRange);
   CreateProperty(g_PropVoltRange, g_VoltRanges[g_DefaultVoltRange].label,
      MM::String, false, pAct, true);
   for (unsigned i = 0; i < g_NrVoltRanges; i++)
   {
      AddAllowedValue(g_PropVoltRange, g_VoltRanges[i].label);
   }
}

void COpenIODuckDAC::GetName(char* name) const
{
   char buf[MM::MaxStrLength];
   CDeviceUtils::CopyLimitedString(buf, g_OpenIODuckDACDeviceName);
   snprintf(&buf[strlen(buf) - 2], 3, "%02d", dacNr_);
   CDeviceUtils::CopyLimitedString(name, buf);
}

int COpenIODuckDAC::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   pHub_ = static_cast<COpenIODuckHub*>(GetParentHub());
   if (!pHub_ || !pHub_->IsInitialized())
      return ERR_NO_PORT_SET;

   char hubLabel[MM::MaxStrLength];
   pHub_->GetLabel(hubLabel);
   SetParentID(hubLabel); // for backward comp.

   minV_ = g_VoltRanges[rangeIdx_].minV;
   maxV_ = g_VoltRanges[rangeIdx_].maxV;

   canSequence_ = pHub_->SupportsSequencing();
   maxSequenceLength_ = canSequence_ ? pHub_->GetMaxDacSequence() : 0;
   if (canSequence_)
   {
      // The device may still be sequencing or blanking from a previous session
      std::ostringstream stopCmd;
      stopCmd << "@StopDacSequence:" << dacNr_;
      int nRet = pHub_->SendAndReceive(stopCmd.str());
      if (nRet != DEVICE_OK)
         return nRet;
      nRet = SendBlankingCommand();
      if (nRet != DEVICE_OK)
         return nRet;
   }

   // Setting the span also sets the output of this channel to 0V
   std::ostringstream os;
   os << "@SetDacSpan:" << dacNr_ << ":" << g_VoltRanges[rangeIdx_].spanName;
   int ret = pHub_->SendAndReceive(os.str());
   if (ret != DEVICE_OK)
      return ret;
   volts_ = 0.0;

   CPropertyAction* pAct = new CPropertyAction(this, &COpenIODuckDAC::OnState);
   ret = CreateProperty(MM::g_Keyword_State, "1", MM::Integer, false, pAct);
   if (ret != DEVICE_OK)
      return ret;
   AddAllowedValue(MM::g_Keyword_State, "0"); // Closed
   AddAllowedValue(MM::g_Keyword_State, "1"); // Open

   pAct = new CPropertyAction(this, &COpenIODuckDAC::OnVolts);
   ret = CreateProperty(g_PropVolts, "0", MM::Float, false, pAct);
   if (ret != DEVICE_OK)
      return ret;
   ret = SetPropertyLimits(g_PropVolts, minV_, maxV_);
   if (ret != DEVICE_OK)
      return ret;

   if (canSequence_)
   {
      pAct = new CPropertyAction(this, &COpenIODuckDAC::OnSequence);
      ret = CreateProperty(g_PropSequence, g_Off, MM::String, false, pAct);
      if (ret != DEVICE_OK)
         return ret;
      AddAllowedValue(g_PropSequence, g_On);
      AddAllowedValue(g_PropSequence, g_Off);

      pAct = new CPropertyAction(this, &COpenIODuckDAC::OnSequenceTriggerDirection);
      ret = CreateProperty(g_PropSequenceEdge, g_Rising, MM::String, false, pAct);
      if (ret != DEVICE_OK)
         return ret;
      AddAllowedValue(g_PropSequenceEdge, g_Falling);
      AddAllowedValue(g_PropSequenceEdge, g_Rising);

      pAct = new CPropertyAction(this, &COpenIODuckDAC::OnBlanking);
      ret = CreateProperty(g_PropBlanking, g_Off, MM::String, false, pAct);
      if (ret != DEVICE_OK)
         return ret;
      AddAllowedValue(g_PropBlanking, g_Off);
      AddAllowedValue(g_PropBlanking, g_On);

      pAct = new CPropertyAction(this, &COpenIODuckDAC::OnBlankingTriggerDirection);
      ret = CreateProperty(g_PropBlankOn, g_Low, MM::String, false, pAct);
      if (ret != DEVICE_OK)
         return ret;
      AddAllowedValue(g_PropBlankOn, g_Low);
      AddAllowedValue(g_PropBlankOn, g_High);
   }

   initialized_ = true;
   return DEVICE_OK;
}

int COpenIODuckDAC::SetGateOpen(bool open)
{
   gateOpen_ = open;
   return WriteSignal(gateOpen_ ? volts_ : 0.0);
}

int COpenIODuckDAC::GetGateOpen(bool& open)
{
   open = gateOpen_;
   return DEVICE_OK;
}

int COpenIODuckDAC::SetSignal(double volts)
{
   if (volts < minV_)
      volts = minV_;
   if (volts > maxV_)
      volts = maxV_;
   volts_ = volts;
   return WriteSignal(gateOpen_ ? volts_ : 0.0);
}

/**
 * Converts a voltage to a DAC code for the current voltage range.
 * The firmware can also convert volts to codes, but does not check for
 * values that are out of range, so do the conversion here.
 */
long COpenIODuckDAC::VoltsToCode(double volts) const
{
   if (volts < minV_)
      volts = minV_;
   if (volts > maxV_)
      volts = maxV_;

   long code = (long) floor((volts - minV_) / (maxV_ - minV_) * g_MaxDACCode + 0.5);
   if (code < 0)
      code = 0;
   if (code > (long) g_MaxDACCode)
      code = (long) g_MaxDACCode;
   return code;
}

int COpenIODuckDAC::WriteSignal(double volts)
{
   // Load the value into the DAC
   std::ostringstream os;
   os << "@SetDacChannel:" << dacNr_ << ":" << VoltsToCode(volts);
   int ret = pHub_->SendAndReceive(os.str());
   if (ret != DEVICE_OK)
      return ret;

   // The output only changes after an update
   return pHub_->SendAndReceive("@UpdateDacChannel");
}

int COpenIODuckDAC::OnState(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(gateOpen_ ? 1L : 0L);
   }
   else if (eAct == MM::AfterSet)
   {
      long pos;
      pProp->Get(pos);
      return SetGateOpen(pos == 1L);
   }
   return DEVICE_OK;
}

int COpenIODuckDAC::OnVolts(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(volts_);
   }
   else if (eAct == MM::AfterSet)
   {
      double volts;
      pProp->Get(volts);
      return SetSignal(volts);
   }
   else if (eAct == MM::IsSequenceable)
   {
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

      sequence_.clear();
      for (size_t i = 0; i < sequence.size(); i++)
      {
         std::istringstream is(sequence[i]);
         double val;
         is >> val;
         if (is.fail())
            return ERR_INVALID_VALUE;
         sequence_.push_back(val);
      }
      return SendDASequence();
   }
   else if (eAct == MM::StartSequence)
   {
      return StartDASequence();
   }
   else if (eAct == MM::StopSequence)
   {
      return StopDASequence();
   }
   return DEVICE_OK;
}

int COpenIODuckDAC::StartDASequence()
{
   if (!canSequence_)
      return DEVICE_UNSUPPORTED_COMMAND;
   std::ostringstream os;
   os << "@StartDacSequence:" << dacNr_ << ":" << (sequenceTransitionOnRising_ ? 1 : 0);
   return pHub_->SendAndReceive(os.str());
}

int COpenIODuckDAC::StopDASequence()
{
   if (!canSequence_)
      return DEVICE_UNSUPPORTED_COMMAND;
   std::ostringstream os;
   os << "@StopDacSequence:" << dacNr_;
   return pHub_->SendAndReceive(os.str());
}

int COpenIODuckDAC::SendDASequence()
{
   if (!canSequence_)
      return DEVICE_UNSUPPORTED_COMMAND;
   std::vector<long> codes;
   for (size_t i = 0; i < sequence_.size(); i++)
   {
      codes.push_back(VoltsToCode(sequence_[i]));
   }
   std::ostringstream clearCmd;
   clearCmd << "@ClearDacSequence:" << dacNr_;
   std::ostringstream addCmd;
   addCmd << "@AddDacSequence:" << dacNr_ << ":";
   return pHub_->SendSequence(clearCmd.str(), addCmd.str(), codes);
}

int COpenIODuckDAC::ClearDASequence()
{
   if (!canSequence_)
      return DEVICE_UNSUPPORTED_COMMAND;
   sequence_.clear();
   std::ostringstream os;
   os << "@ClearDacSequence:" << dacNr_;
   return pHub_->SendAndReceive(os.str());
}

int COpenIODuckDAC::AddToDASequence(double voltage)
{
   if (!canSequence_)
      return DEVICE_UNSUPPORTED_COMMAND;
   if ((long) sequence_.size() >= maxSequenceLength_)
      return DEVICE_SEQUENCE_TOO_LARGE;
   sequence_.push_back(voltage);
   return DEVICE_OK;
}

/**
 * level send to the device is the level of the trigger input at which
 * the output is blanked (0V)
 */
int COpenIODuckDAC::SendBlankingCommand()
{
   std::ostringstream os;
   os << "@SetDacBlanking:" << dacNr_ << ":" << (blanking_ ? 1 : 0) << ":" <<
      (blankOnLow_ ? 0 : 1);
   return pHub_->SendAndReceive(os.str());
}

int COpenIODuckDAC::OnSequence(MM::PropertyBase* pProp, MM::ActionType eAct)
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

int COpenIODuckDAC::OnSequenceTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct)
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

int COpenIODuckDAC::OnBlanking(MM::PropertyBase* pProp, MM::ActionType eAct)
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

int COpenIODuckDAC::OnBlankingTriggerDirection(MM::PropertyBase* pProp, MM::ActionType eAct)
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

int COpenIODuckDAC::OnVoltRange(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(g_VoltRanges[rangeIdx_].label);
   }
   else if (eAct == MM::AfterSet)
   {
      std::string voltR;
      pProp->Get(voltR);
      for (unsigned i = 0; i < g_NrVoltRanges; i++)
      {
         if (voltR == g_VoltRanges[i].label)
         {
            rangeIdx_ = i;
            return DEVICE_OK;
         }
      }
      return DEVICE_INVALID_PROPERTY_VALUE;
   }
   return DEVICE_OK;
}
