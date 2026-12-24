
#include "Laser.h"
#include "UC2Hub.h"
#include <sstream>
#include <cmath>
#include "UC2Defaults.h"
#include "UC2PropertyHelpers.h"

UC2Laser::UC2Laser(int index, const char* name) :
   initialized_(false),
   hub_(nullptr),
   open_(false),
   power_(0),
   max_(UC2Defaults::maxLaserPower),
   index_(index),
   name_(name ? name : "")
{
   const int ids[] = { UC2Defaults::laserId_1, UC2Defaults::laserId_2, UC2Defaults::laserId_3, UC2Defaults::laserId_4 };
   laserId_ = (index >= 1 && index <= 4) ? ids[index - 1] : 0;
   SetErrorText(ERR_UC2_NO_HUB, "openUC2 hub not found: load openUC2-Hub and make it the parent of this device");

   CreateProperty("LaserId", std::to_string(laserId_).c_str(), MM::Integer, false,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) { return UC2Props::HandleInt(p, e, laserId_); }), true);
   SetPropertyLimits("LaserId", 0, UC2Tools::NumLasers - 1);
}

UC2Laser::~UC2Laser()
{
   Shutdown();
}

void UC2Laser::GetName(char* name) const
{
   const char* names[] = { g_LaserName1, g_LaserName2, g_LaserName3, g_LaserName4 };
   if (!name_.empty())
      CDeviceUtils::CopyLimitedString(name, name_.c_str());
   else
      CDeviceUtils::CopyLimitedString(name, (index_ >= 1 && index_ <= 4) ? names[index_ - 1] : g_LaserName1);
}

int UC2Laser::Forward(int ret)
{
   char text[MM::MaxStrLength] = { 0 };
   if (ret != DEVICE_OK && hub_ && hub_->GetErrorText(ret, text))
      SetErrorText(ret, text);
   return ret;
}

int UC2Laser::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   hub_ = dynamic_cast<UC2Hub*>(GetParentHub());
   if (!hub_)
      return ERR_UC2_NO_HUB;

   // take over what the firmware reports; the output is not changed here
   const LaserInfo li = hub_->GetLaserInfo(laserId_);
   if (li.known)
   {
      max_ = li.max;
      power_ = li.val;
      open_ = li.val > 0;
      if (li.pin < 0)
         LogMessage("Laser " + std::to_string(laserId_) + " has no output pin configured in the firmware");
   }

   CreateProperty("UC2LaserPower", std::to_string(power_).c_str(), MM::Integer, false, new CPropertyAction(this, &UC2Laser::OnPower));
   SetPropertyLimits("UC2LaserPower", UC2Defaults::minLaserPower, max_);
   CreateProperty("PowerPercent", "0", MM::Float, false, new CPropertyAction(this, &UC2Laser::OnPowerPercent));
   SetPropertyLimits("PowerPercent", 0, 100);
   CreateProperty("FirmwarePin", li.known ? std::to_string(li.pin).c_str() : "unknown", MM::String, true);
   CreateProperty("MaxValue", std::to_string(max_).c_str(), MM::Integer, true);

   initialized_ = true;
   return DEVICE_OK;
}

int UC2Laser::Shutdown()
{
   initialized_ = false;
   return DEVICE_OK;
}

bool UC2Laser::Busy()
{
   return false;
}

int UC2Laser::Apply()
{
   if (!initialized_)
      return DEVICE_NOT_CONNECTED;
   return Forward(hub_->SetLaser(laserId_, open_ ? power_ : 0));
}

int UC2Laser::SetOpen(bool open)
{
   const bool previous = open_;
   open_ = open;
   int ret = Apply();
   if (ret != DEVICE_OK && open)
      open_ = previous;
   return ret;
}

int UC2Laser::GetOpen(bool& open)
{
   open = open_;
   return DEVICE_OK;
}

int UC2Laser::OnPower(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(static_cast<long>(power_));
   }
   else if (eAct == MM::AfterSet)
   {
      long val;
      pProp->Get(val);
      power_ = static_cast<int>(val);
      if (open_ && initialized_)
         return Apply();
   }
   return DEVICE_OK;
}

int UC2Laser::OnPowerPercent(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      pProp->Set(max_ > 0 ? 100.0 * power_ / max_ : 0.0);
   }
   else if (eAct == MM::AfterSet)
   {
      double val;
      pProp->Get(val);
      power_ = static_cast<int>(std::lround(val * max_ / 100.0));
      if (open_ && initialized_)
         return Apply();
   }
   return DEVICE_OK;
}
