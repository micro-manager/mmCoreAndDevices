#pragma once
#include "MMDevice.h"
#include "DeviceBase.h"
#include "UC2Defaults.h"
#include "UC2Tools.h"
#include <cmath>
#include <string>

// Small helpers for property action handlers shared by the openUC2 devices.
namespace UC2Props {

   // Integer property backed by an int member
   inline int HandleInt(MM::PropertyBase* pProp, MM::ActionType eAct, int& value)
   {
      if (eAct == MM::BeforeGet)
      {
         pProp->Set(static_cast<long>(value));
      }
      else if (eAct == MM::AfterSet)
      {
         long val;
         pProp->Get(val);
         value = static_cast<int>(val);
      }
      return DEVICE_OK;
   }

   // Float property backed by a double member
   inline int HandleDouble(MM::PropertyBase* pProp, MM::ActionType eAct, double& value)
   {
      if (eAct == MM::BeforeGet)
      {
         pProp->Set(value);
      }
      else if (eAct == MM::AfterSet)
      {
         pProp->Get(value);
      }
      return DEVICE_OK;
   }

   // "POS" / "NEG" property backed by an int member (POS <-> 1, NEG <-> -1)
   inline int HandleSign(MM::PropertyBase* pProp, MM::ActionType eAct, int& value)
   {
      if (eAct == MM::BeforeGet)
      {
         pProp->Set(value >= 0 ? "POS" : "NEG");
      }
      else if (eAct == MM::AfterSet)
      {
         std::string val;
         pProp->Get(val);
         value = (val == "POS") ? 1 : -1;
      }
      return DEVICE_OK;
   }

   // "On" / "Off" property backed by a bool member
   inline int HandleOnOff(MM::PropertyBase* pProp, MM::ActionType eAct, bool& value)
   {
      if (eAct == MM::BeforeGet)
      {
         pProp->Set(value ? "On" : "Off");
      }
      else if (eAct == MM::AfterSet)
      {
         std::string val;
         pProp->Get(val);
         value = (val == "On");
      }
      return DEVICE_OK;
   }
}

/// <summary>
/// Settings of one stage axis (one firmware stepper)
/// </summary>
struct UC2AxisSettings
{
   int stepperId;
   double stepUm = UC2Defaults::StepSizeUm;
   int speed = UC2Defaults::AxSpeed;
   int acceleration = 0;
   double minUm = UC2Defaults::SoftLimitMinUm;
   double maxUm = UC2Defaults::SoftLimitMaxUm;
   int homeSpeed = UC2Defaults::HomingSpeed;
   int homeTimeout = UC2Defaults::HomingTimeOut;
   int homeDirection = UC2Defaults::HomingDirection >= 0 ? 1 : -1;
   int homePolarity = UC2Defaults::HomingEndStopPolarity > 0 ? 1 : -1;

   explicit UC2AxisSettings(int id) : stepperId(id) {}

   long MinSteps() const { return static_cast<long>(std::ceil(minUm / stepUm)); }
   long MaxSteps() const { return static_cast<long>(std::floor(maxUm / stepUm)); }

   /// Move spec to an absolute target (steps)
   MoveSpec Abs(long target) const
   {
      MoveSpec m;
      m.stepperId = stepperId; m.value = target; m.isAbs = true; m.speed = speed;
      m.acceleration = acceleration; m.target = target;
      return m;
   }
   /// Move spec by a distance (steps) from 'from'
   MoveSpec Rel(long distance, long from) const
   {
      MoveSpec m;
      m.stepperId = stepperId; m.value = distance; m.isAbs = false; m.speed = speed;
      m.acceleration = acceleration; m.target = from + distance;
      return m;
   }
};

namespace UC2Props {

   /// Pre-init properties of an axis: StepperId<sfx>, StepSizeUm<sfx>
   template <class Dev>
   void CreateAxisPreInitProperties(Dev* dev, UC2AxisSettings& a, const std::string& sfx)
   {
      std::string name = "StepperId" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.stepperId).c_str(), MM::Integer, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleInt(p, e, a.stepperId); }), true);
      dev->SetPropertyLimits(name.c_str(), 0, UC2Tools::NumSteppers - 1);

      name = "StepSizeUm" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.stepUm).c_str(), MM::Float, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) {
            if (e == MM::AfterSet)
            {
               double v = 0;
               p->Get(v);
               if (v <= 0) return DEVICE_INVALID_PROPERTY_VALUE;
            }
            return HandleDouble(p, e, a.stepUm);
         }), true);
   }

   /// Run-time properties of an axis: Speed, Acceleration, soft limits, homing parameters
   template <class Dev>
   void CreateAxisProperties(Dev* dev, UC2AxisSettings& a, const std::string& sfx)
   {
      std::string name = "Speed" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.speed).c_str(), MM::Integer, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleInt(p, e, a.speed); }));
      dev->SetPropertyLimits(name.c_str(), UC2Defaults::AxMinSpeed, UC2Defaults::AxMaxSpeed);

      name = "Acceleration" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.acceleration).c_str(), MM::Integer, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleInt(p, e, a.acceleration); }));
      dev->SetPropertyLimits(name.c_str(), 0, UC2Defaults::AxMaxAcceleration);

      name = "SoftLimitMinUm" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.minUm).c_str(), MM::Float, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleDouble(p, e, a.minUm); }));
      name = "SoftLimitMaxUm" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.maxUm).c_str(), MM::Float, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleDouble(p, e, a.maxUm); }));

      name = "HomeSpeed" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.homeSpeed).c_str(), MM::Integer, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleInt(p, e, a.homeSpeed); }));
      dev->SetPropertyLimits(name.c_str(), UC2Defaults::AxMinSpeed, UC2Defaults::AxMaxSpeed);

      name = "HomeTimeout" + sfx;
      dev->CreateProperty(name.c_str(), std::to_string(a.homeTimeout).c_str(), MM::Integer, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleInt(p, e, a.homeTimeout); }));
      dev->SetPropertyLimits(name.c_str(), UC2Defaults::MinHomingTimeOut, UC2Defaults::MaxHomingTimeOut);

      name = "HomePolarity" + sfx;
      dev->CreateProperty(name.c_str(), a.homePolarity > 0 ? "POS" : "NEG", MM::String, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleSign(p, e, a.homePolarity); }));
      dev->AddAllowedValue(name.c_str(), "POS");
      dev->AddAllowedValue(name.c_str(), "NEG");

      name = "HomeDirection" + sfx;
      dev->CreateProperty(name.c_str(), a.homeDirection >= 0 ? "POS" : "NEG", MM::String, false,
         new MM::ActionLambda([&a](MM::PropertyBase* p, MM::ActionType e) { return HandleSign(p, e, a.homeDirection); }));
      dev->AddAllowedValue(name.c_str(), "POS");
      dev->AddAllowedValue(name.c_str(), "NEG");
   }

   /// Read-only HardLimit<sfx>: "OK", "Triggered", "Disabled" or "Unknown" (hub = UC2Hub)
   template <class Dev, class Hub>
   void CreateHardLimitProperty(Dev* dev, Hub* hub, UC2AxisSettings& a, const std::string& sfx)
   {
      const std::string name = "HardLimit" + sfx;
      dev->CreateProperty(name.c_str(), "Unknown", MM::String, true,
         new MM::ActionLambda([hub, &a](MM::PropertyBase* p, MM::ActionType e) {
            if (e == MM::BeforeGet) p->Set(hub->GetHardLimitState(a.stepperId).c_str());
            return DEVICE_OK;
         }));
   }

   template <class Dev>
   void CreateOnOffProperty(Dev* dev, const char* name, bool& value)
   {
      dev->CreateProperty(name, value ? "On" : "Off", MM::String, false,
         new MM::ActionLambda([&value](MM::PropertyBase* p, MM::ActionType e) { return HandleOnOff(p, e, value); }));
      dev->AddAllowedValue(name, "On");
      dev->AddAllowedValue(name, "Off");
   }
}
