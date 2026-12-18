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
}


///////////////////////////////////////////////////////////////////////////////
// COpenIODuckTTL: the 10 digital outputs as a single state device
///////////////////////////////////////////////////////////////////////////////

COpenIODuckTTL::COpenIODuckTTL() :
   pHub_(0),
   initialized_(false),
   numPos_(1ul << g_NrTTLOutputs),
   gateOpen_(true),
   curPos_(0)
{
   InitializeDefaultErrorMessages();
   SetErrorText(ERR_NO_PORT_SET, g_NoHubText);
   SetErrorText(ERR_COMMUNICATION, g_CommunicationErrorText);
   SetErrorText(ERR_UNKNOWN_POSITION, "Requested state is out of range");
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

   // The firmware can not report the state of the outputs, so set all
   // outputs low to make sure we know what the state is.
   curPos_ = 0;
   int nRet = SendStateCommand(curPos_);
   if (nRet != DEVICE_OK)
      return nRet;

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
      // Not supported by the current firmware
      pProp->SetSequenceable(0);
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
