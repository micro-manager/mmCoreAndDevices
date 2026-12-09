#include "ObjectiveSlider.h"
#include "UC2Hub.h"
#include "UC2Defaults.h"
#include <sstream>

UC2ObjectiveSlider::UC2ObjectiveSlider() :
   initialized_(false),
   hub_(nullptr),
   axis_(0),               // A axis
   numPositions_(2),
   state_(0)
{
   SetErrorText(ERR_UC2_NO_HUB, "openUC2 hub not found: load openUC2-Hub and make it the parent of this device");
   axis_.homeDirection = -1;

   CreateProperty("StepperId", std::to_string(axis_.stepperId).c_str(), MM::Integer, false,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) { return UC2Props::HandleInt(p, e, axis_.stepperId); }), true);
   SetPropertyLimits("StepperId", 0, UC2Tools::NumSteppers - 1);
   CreateProperty("NumberOfPositions", "2", MM::Integer, false,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) { return UC2Props::HandleInt(p, e, numPositions_); }), true);
   SetPropertyLimits("NumberOfPositions", 2, 10);
}

UC2ObjectiveSlider::~UC2ObjectiveSlider()
{
   Shutdown();
}

void UC2ObjectiveSlider::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, g_ObjectiveSliderName);
}

int UC2ObjectiveSlider::Forward(int ret)
{
   char text[MM::MaxStrLength] = { 0 };
   if (ret != DEVICE_OK && hub_ && hub_->GetErrorText(ret, text))
      SetErrorText(ret, text);
   return ret;
}

int UC2ObjectiveSlider::Initialize()
{
   if (initialized_)
      return DEVICE_OK;
   hub_ = dynamic_cast<UC2Hub*>(GetParentHub());
   if (!hub_)
      return ERR_UC2_NO_HUB;

   int ret = hub_->QueryPositions();
   if (ret != DEVICE_OK)
      return Forward(ret);

   positions_.assign(numPositions_, 0);
   for (int i = 0; i < numPositions_; ++i)
   {
      const std::string name = "Position-" + std::to_string(i) + "-Steps";
      int* v = &positions_[i];
      CreateProperty(name.c_str(), "0", MM::Integer, false,
         new MM::ActionLambda([v](MM::PropertyBase* p, MM::ActionType e) { return UC2Props::HandleInt(p, e, *v); }));
      SetPositionLabel(i, ("Position-" + std::to_string(i + 1)).c_str());
   }

   // speed, acceleration and homing settings of the slider axis
   UC2Props::CreateAxisProperties(this, axis_, "");

   CreateProperty("Home", "Idle", MM::String, false,
      new MM::ActionLambda([this](MM::PropertyBase* p, MM::ActionType e) {
         if (e == MM::BeforeGet)
            p->Set("Idle");
         else if (e == MM::AfterSet)
         {
            std::string v;
            p->Get(v);
            if (v == "Start")
            {
               p->Set("Idle");
               return Forward(hub_->Home(axis_.stepperId, axis_.homeTimeout, axis_.homeSpeed, axis_.homeDirection, axis_.homePolarity));
            }
         }
         return DEVICE_OK;
      }));
   AddAllowedValue("Home", "Idle");
   AddAllowedValue("Home", "Start");

   CreateProperty(MM::g_Keyword_State, "0", MM::Integer, false, new CPropertyAction(this, &UC2ObjectiveSlider::OnState));
   for (int i = 0; i < numPositions_; ++i)
      AddAllowedValue(MM::g_Keyword_State, std::to_string(i).c_str());
   CreateProperty(MM::g_Keyword_Label, "", MM::String, false, new CPropertyAction(this, &CStateBase::OnLabel));

   std::ostringstream oss;
   oss << "openUC2 objective slider on stepper " << axis_.stepperId << ", position " << hub_->GetPositionSteps(axis_.stepperId)
       << " steps; set Position-N-Steps before use";
   LogMessage(oss.str());
   initialized_ = true;
   return DEVICE_OK;
}

int UC2ObjectiveSlider::Shutdown()
{
   initialized_ = false;
   return DEVICE_OK;
}

bool UC2ObjectiveSlider::Busy()
{
   if (!initialized_) return false;
   return hub_->UpdateMotion({ axis_.stepperId });
}

int UC2ObjectiveSlider::MoveToState(long state)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   if (state < 0 || state >= numPositions_) return DEVICE_UNKNOWN_POSITION;
   const long target = positions_[state];
   if (hub_->GetPositionSteps(axis_.stepperId) == target)
      return DEVICE_OK;
   return Forward(hub_->Move({ axis_.Abs(target) }));
}

int UC2ObjectiveSlider::OnState(MM::PropertyBase* pProp, MM::ActionType eAct)
{
   if (eAct == MM::BeforeGet)
   {
      // report the position the axis is at, if it matches one
      if (initialized_)
      {
         const long pos = hub_->GetPositionSteps(axis_.stepperId);
         for (int i = 0; i < numPositions_; ++i)
            if (positions_[i] == pos) { state_ = i; break; }
      }
      pProp->Set(state_);
   }
   else if (eAct == MM::AfterSet)
   {
      long s;
      pProp->Get(s);
      int ret = MoveToState(s);
      if (ret != DEVICE_OK)
         return ret;
      state_ = s;
   }
   return DEVICE_OK;
}
