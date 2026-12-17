#include "LEDMatrix.h"
#include "UC2Hub.h"
#include "UC2Defaults.h"
#include "UC2PropertyHelpers.h"
#include <algorithm>
#include <cctype>

namespace {
   const char* const g_Patterns[] = { "Fill", "Left", "Right", "Top", "Bottom", "Rings", "Circles" };
}

UC2LEDMatrix::UC2LEDMatrix() :
   initialized_(false),
   hub_(nullptr),
   open_(false),
   pattern_("Fill"),
   radius_(4),
   red_(255),
   green_(255),
   blue_(255)
{
   SetErrorText(ERR_UC2_NO_HUB, "openUC2 hub not found: load openUC2-Hub and make it the parent of this device");
}

UC2LEDMatrix::~UC2LEDMatrix()
{
   Shutdown();
}

void UC2LEDMatrix::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, g_LEDMatrixName);
}

int UC2LEDMatrix::Forward(int ret)
{
   char text[MM::MaxStrLength] = { 0 };
   if (ret != DEVICE_OK && hub_ && hub_->GetErrorText(ret, text))
      SetErrorText(ret, text);
   return ret;
}

int UC2LEDMatrix::Initialize()
{
   if (initialized_)
      return DEVICE_OK;
   hub_ = dynamic_cast<UC2Hub*>(GetParentHub());
   if (!hub_)
      return ERR_UC2_NO_HUB;

   // a property change while the matrix is on is shown at once
   auto reapply = [this](MM::PropertyBase*, MM::ActionType e) {
      return (e == MM::AfterSet && open_ && initialized_) ? Apply() : DEVICE_OK;
   };

   CreateProperty("Pattern", pattern_.c_str(), MM::String, false,
      new MM::ActionLambda([this, reapply](MM::PropertyBase* p, MM::ActionType e) {
         if (e == MM::BeforeGet) p->Set(pattern_.c_str());
         else if (e == MM::AfterSet) p->Get(pattern_);
         return reapply(p, e);
      }));
   for (const char* pat : g_Patterns)
      AddAllowedValue("Pattern", pat);

   struct IntProp { const char* name; int* value; int max; };
   const IntProp props[] = { { "Radius", &radius_, 16 }, { "Red", &red_, 255 }, { "Green", &green_, 255 }, { "Blue", &blue_, 255 } };
   for (const IntProp& ip : props)
   {
      int* v = ip.value;
      CreateProperty(ip.name, std::to_string(*v).c_str(), MM::Integer, false,
         new MM::ActionLambda([v, reapply](MM::PropertyBase* p, MM::ActionType e) {
            UC2Props::HandleInt(p, e, *v);
            return reapply(p, e);
         }));
      SetPropertyLimits(ip.name, 0, ip.max);
   }

   initialized_ = true;
   return DEVICE_OK;
}

int UC2LEDMatrix::Shutdown()
{
   initialized_ = false;
   return DEVICE_OK;
}

int UC2LEDMatrix::Apply()
{
   if (!initialized_)
      return DEVICE_NOT_CONNECTED;
   std::string cmd;
   if (!open_)
      cmd = UC2Tools::cmdLedOff();
   else if (pattern_ == "Fill")
      cmd = UC2Tools::cmdLedFill(red_, green_, blue_);
   else if (pattern_ == "Rings" || pattern_ == "Circles")
   {
      std::string action = pattern_;
      std::transform(action.begin(), action.end(), action.begin(), [](unsigned char c) { return (char)std::tolower(c); });
      cmd = UC2Tools::cmdLedRadius(action, radius_, red_, green_, blue_);
   }
   else
   {
      std::string region = pattern_;
      std::transform(region.begin(), region.end(), region.begin(), [](unsigned char c) { return (char)std::tolower(c); });
      cmd = UC2Tools::cmdLedHalves(region, red_, green_, blue_);
   }
   return Forward(hub_->SendJsonCommandAndWait(cmd, { DONE, RETURN }, UC2Defaults::CommandAnswerTimeoutMs));
}

int UC2LEDMatrix::SetOpen(bool open)
{
   const bool previous = open_;
   open_ = open;
   int ret = Apply();
   if (ret != DEVICE_OK)
      open_ = previous;
   return ret;
}

int UC2LEDMatrix::GetOpen(bool& open)
{
   open = open_;
   return DEVICE_OK;
}
