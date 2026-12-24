#include "ZStage.h"
#include "UC2Hub.h"
#include <sstream>
#include <cmath>
#include "UC2Defaults.h"
#include "UC2PropertyHelpers.h"

ZStage::ZStage(const char* name, int defaultStepper, const char* sfx) :
   initialized_(false),
   hub_(nullptr),
   z_(defaultStepper),
   softLimits_(false),
   originUm_(0.0),
   name_(name),
   sfx_(sfx)
{
   SetErrorText(ERR_UC2_NO_HUB, "openUC2 hub not found: load openUC2-Hub and make it the parent of this device");
   UC2Props::CreateAxisPreInitProperties(this, z_, sfx_);
}

ZStage::~ZStage()
{
   Shutdown();
}

int ZStage::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   hub_ = dynamic_cast<UC2Hub*>(GetParentHub());
   if (!hub_)
      return ERR_UC2_NO_HUB;

   UC2Props::CreateAxisProperties(this, z_, sfx_);
   UC2Props::CreateOnOffProperty(this, "SoftLimits", softLimits_);
   UC2Props::CreateHardLimitProperty(this, hub_, z_, sfx_);

   int ret = hub_->QueryPositions();
   if (ret != DEVICE_OK)
   {
      SetErrorText(ERR_UC2JSON_ERR, "openUC2 Z stage: no answer to the position request");
      return ret == ERR_UC2_NO_ANSWER ? ERR_UC2JSON_ERR : Forward(ret);
   }

   std::ostringstream oss;
   oss << name_ << ": stepper " << z_.stepperId << ", initial position z = " << hub_->GetPositionSteps(z_.stepperId) << " steps";
   LogMessage(oss.str(), true);
   hub_->AddPositionListener(this);
   initialized_ = true;
   return DEVICE_OK;
}

int ZStage::Shutdown()
{
   if (hub_)
      hub_->RemovePositionListener(this);
   initialized_ = false;
   return DEVICE_OK;
}

void ZStage::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, name_.c_str());
}

int ZStage::Forward(int ret)
{
   char text[MM::MaxStrLength] = { 0 };
   if (ret != DEVICE_OK && hub_ && hub_->GetErrorText(ret, text))
      SetErrorText(ret, text);
   return ret;
}

bool ZStage::Busy()
{
   if (!initialized_) return false;
   return hub_->UpdateMotion({ z_.stepperId });
}

int ZStage::MoveTo(long steps)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   std::ostringstream msg;
   msg << "Moving to steps z = " << steps;
   LogMessage(msg.str(), true);

   if (softLimits_ && (steps < z_.MinSteps() || steps > z_.MaxSteps()))
   {
      std::ostringstream oss;
      oss << "Z target " << steps * z_.stepUm << " um is outside the soft limits [" << z_.minUm << ", " << z_.maxUm << "] um";
      SetErrorText(ERR_GOAL_POSITION_OUT_OF_BOUNDS, oss.str().c_str());
      return ERR_GOAL_POSITION_OUT_OF_BOUNDS;
   }
   if (hub_->GetPositionSteps(z_.stepperId) == steps)
      return DEVICE_OK;
   return Forward(hub_->Move({ z_.Abs(steps) }));
}

int ZStage::SetPositionSteps(long steps)
{
   return MoveTo(steps);
}

int ZStage::GetPositionSteps(long& steps)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   steps = hub_->GetPositionSteps(z_.stepperId);
   return DEVICE_OK;
}

int ZStage::SetPositionUm(double z)
{
   return MoveTo(std::lround((z + originUm_) / z_.stepUm));
}

int ZStage::GetPositionUm(double& z)
{
   long steps = 0;
   int ret = GetPositionSteps(steps);
   if (ret != DEVICE_OK)
      return ret;
   z = steps * z_.stepUm - originUm_;
   return DEVICE_OK;
}

int ZStage::SetRelativePositionUm(double dz)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   const long d = std::lround(dz / z_.stepUm);
   if (d == 0) return DEVICE_OK;
   return MoveTo(hub_->GetPositionSteps(z_.stepperId) + d);
}

int ZStage::SetAdapterOriginUm(double z)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   originUm_ = hub_->GetPositionSteps(z_.stepperId) * z_.stepUm - z;
   return DEVICE_OK;
}

int ZStage::Home()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->Home(z_.stepperId, z_.homeTimeout, z_.homeSpeed, z_.homeDirection, z_.homePolarity));
}

int ZStage::Stop()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->Stop({ z_.stepperId }));
}

int ZStage::GetLimits(double& min, double& max)
{
   min = z_.minUm - originUm_;
   max = z_.maxUm - originUm_;
   return DEVICE_OK;
}

/// Sets the firmware's position counter to 0
int ZStage::SetOrigin()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   int ret = Forward(hub_->SetPositions({ { z_.stepperId, 0L } }));
   if (ret == DEVICE_OK)
      originUm_ = 0.0;
   return ret;
}

// ---- sequencing (firmware stage scan; only for stepper 3, the firmware's scan Z axis) ----

bool ZStage::CanSequence() const
{
   return hub_ && hub_->IsStageSequencingEnabled() && z_.stepperId == UC2Defaults::ZAxID;
}

int ZStage::IsStageSequenceable(bool& isSequenceable) const
{
   isSequenceable = CanSequence();
   return DEVICE_OK;
}

int ZStage::IsStageLinearSequenceable(bool& isSequenceable) const
{
   isSequenceable = CanSequence();
   return DEVICE_OK;
}

int ZStage::GetStageSequenceMaxLength(long& nrEvents) const
{
   nrEvents = UC2Hub::MaxSequenceLength();
   return DEVICE_OK;
}

int ZStage::ClearStageSequence()
{
   sequence_.clear();
   return DEVICE_OK;
}

int ZStage::AddToStageSequence(double position)
{
   if ((long)sequence_.size() >= UC2Hub::MaxSequenceLength())
      return DEVICE_SEQUENCE_TOO_LARGE;
   sequence_.push_back(std::lround((position + originUm_) / z_.stepUm));
   return DEVICE_OK;
}

int ZStage::SendStageSequence()
{
   return DEVICE_OK;   // the points go to the board with the scan command
}

int ZStage::SetStageLinearSequence(double dZ_um, long nSlices)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   if (nSlices < 1 || nSlices > UC2Hub::MaxSequenceLength())
      return DEVICE_SEQUENCE_TOO_LARGE;
   double z = 0;
   int ret = GetPositionUm(z);
   if (ret != DEVICE_OK) return ret;
   sequence_.clear();
   for (long i = 0; i < nSlices; ++i)
      sequence_.push_back(std::lround((z + i * dZ_um + originUm_) / z_.stepUm));
   return DEVICE_OK;
}

int ZStage::StartStageSequence()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   if (!CanSequence()) return DEVICE_UNSUPPORTED_COMMAND;
   if (softLimits_)
   {
      for (long st : sequence_)
         if (st < z_.MinSteps() || st > z_.MaxSteps())
         {
            SetErrorText(ERR_GOAL_POSITION_OUT_OF_BOUNDS, "Z sequence leaves the soft limits");
            return ERR_GOAL_POSITION_OUT_OF_BOUNDS;
         }
   }
   return Forward(hub_->StartZSequence(sequence_));
}

int ZStage::StopStageSequence()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->StopSequence());
}

bool ZStage::IsContinuousFocusDrive() const
{
   return false;
}

void ZStage::OnUC2PositionsChanged()
{
   if (!initialized_ || !hub_) return;
   OnStagePositionChanged(hub_->GetPositionSteps(z_.stepperId) * z_.stepUm - originUm_);
}
