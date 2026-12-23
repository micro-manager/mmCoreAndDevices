///////////////////////////////////////////////////////////////////////////////
// FILE:          PureFocusPiezo.cpp
// PROJECT:       Micro-Manager
// SUBSYSTEM:     DeviceAdapters
//-----------------------------------------------------------------------------
// DESCRIPTION:   Stage device for the piezo controlled by the Prior PureFocus
//
// AUTHOR:        Nico Stuurman
//
// COPYRIGHT:     Regents of the University of California, 2025
//
// LICENSE:       This file is distributed under the BSD license.
//

#include "PureFocus.h"
#include <cmath>


const char* g_PureFocusPiezoDeviceName = "PureFocusPiezo";
const char* g_PureFocusPiezoDescription = "PureFocus Piezo Drive";
const char* g_WhenLocked = "WhenLocked";
const char* g_ReturnError = "Return error";
const char* g_UnlockAndMove = "Unlock and move";

PureFocusPiezo::PureFocusPiezo() :
   initialized_(false),
   pHub_(0)
{
   InitializeDefaultErrorMessages();
   SetErrorText(ERR_DEVICE_NOT_FOUND, "PureFocus hub not found, or it does not control a piezo drive");
   SetErrorText(ERR_AUTOFOCUS_LOCKED, g_MsgAutofocusLocked);
   SetErrorText(ERR_PIEZO_OUT_OF_RANGE, g_MsgPiezoOutOfRange);
   SetErrorText(ERR_UNEXPECTED_RESPONSE, "Unexpected response from the PureFocus controller");
   SetErrorText(ERR_COMMUNICATION, "Communication error with the PureFocus controller");
}


PureFocusPiezo::~PureFocusPiezo()
{
   if (initialized_)
      Shutdown();
}


PureFocusHub* PureFocusPiezo::Hub()
{
   if (pHub_ == 0)
      pHub_ = static_cast<PureFocusHub*>(GetParentHub());
   return pHub_;
}


double PureFocusPiezo::StepSizeUm()
{
   // The controller addresses the piezo with a 12-bit number
   PureFocusHub* hub = Hub();
   if (hub == 0 || hub->GetPiezoRange() <= 0)
      return 0.0;
   return hub->GetPiezoRange() / 4095.0;
}


bool PureFocusPiezo::Busy()
{
   // The controller offers no way to ask whether the piezo is still moving
   return false;
}

void PureFocusPiezo::GetName(char* pszName) const
{
   CDeviceUtils::CopyLimitedString(pszName, g_PureFocusPiezoDeviceName);
}

int PureFocusPiezo::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   pHub_ = static_cast<PureFocusHub*>(GetParentHub());
   if (pHub_ == 0 || !pHub_->IsPiezoDrive())
      return ERR_DEVICE_NOT_FOUND;

   int ret = CreateProperty(MM::g_Keyword_Name, g_PureFocusPiezoDeviceName, MM::String, true);
   if (ret != DEVICE_OK)
      return ret;

   ret = CreateProperty(MM::g_Keyword_Description, g_PureFocusPiezoDescription, MM::String, true);
   if (ret != DEVICE_OK)
      return ret;

   // What to do when asked to move while the servo is locked
   CPropertyAction* pAct = new CPropertyAction(this, &PureFocusPiezo::OnWhenLocked);
   ret = CreateProperty(g_WhenLocked, g_ReturnError, MM::String, false, pAct);
   if (ret != DEVICE_OK)
      return ret;
   AddAllowedValue(g_WhenLocked, g_ReturnError);
   AddAllowedValue(g_WhenLocked, g_UnlockAndMove);

   pHub_->SetPiezoDevice(this);

   initialized_ = true;

   return DEVICE_OK;
}

int PureFocusPiezo::Shutdown()
{
   if (initialized_)
   {
      if (pHub_ != 0)
         pHub_->SetPiezoDevice(0);

      initialized_ = false;
      pHub_ = 0;
   }
   return DEVICE_OK;
}

// Stage API

int PureFocusPiezo::SetPositionUm(double pos)
{
   PureFocusHub* hub = Hub();
   if (hub == 0)
      return ERR_DEVICE_NOT_FOUND;

   return hub->SetPiezoPosition(pos);
}

int PureFocusPiezo::GetPositionUm(double& pos)
{
   PureFocusHub* hub = Hub();
   if (hub == 0)
      return ERR_DEVICE_NOT_FOUND;

   return hub->GetPiezoPosition(pos);
}

int PureFocusPiezo::SetPositionSteps(long steps)
{
   double stepSize = StepSizeUm();
   if (stepSize <= 0.0)
      return ERR_DEVICE_NOT_FOUND;

   return SetPositionUm(steps * stepSize);
}

int PureFocusPiezo::GetPositionSteps(long& steps)
{
   double stepSize = StepSizeUm();
   if (stepSize <= 0.0)
      return ERR_DEVICE_NOT_FOUND;

   double pos;
   int ret = GetPositionUm(pos);
   if (ret != DEVICE_OK)
      return ret;

   steps = std::lround(pos / stepSize);
   return DEVICE_OK;
}

int PureFocusPiezo::GetLimits(double& lower, double& upper)
{
   PureFocusHub* hub = Hub();
   if (hub == 0)
      return ERR_DEVICE_NOT_FOUND;

   lower = 0.0;
   upper = hub->GetPiezoRange();
   return DEVICE_OK;
}

int PureFocusPiezo::OnWhenLocked(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   PureFocusHub* hub = Hub();
   if (hub == 0)
      return ERR_DEVICE_NOT_FOUND;

   if (eAct == MM::BeforeGet)
   {
      pProp->Set(hub->GetUnlockOnPiezoMove() ? g_UnlockAndMove : g_ReturnError);
   }
   else if (eAct == MM::AfterSet)
   {
      std::string value;
      pProp->Get(value);
      hub->SetUnlockOnPiezoMove(value == g_UnlockAndMove);
   }
   return DEVICE_OK;
}

void PureFocusPiezo::CallbackPositionUm(double um)
{
   GetCoreCallback()->OnStagePositionChanged(this, um);
}
