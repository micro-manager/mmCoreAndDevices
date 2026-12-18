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
   maxV_(g_VoltRanges[g_DefaultVoltRange].maxV)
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
 * Converts the voltage to a DAC code and sends it to the device.
 * The firmware can also convert volts to codes, but does not check for
 * values that are out of range, so do the conversion here.
 */
int COpenIODuckDAC::WriteSignal(double volts)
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

   // Load the value into the DAC
   std::ostringstream os;
   os << "@SetDacChannel:" << dacNr_ << ":" << code;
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
