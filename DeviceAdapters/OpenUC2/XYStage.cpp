#include "XYStage.h"
#include "UC2Hub.h"
#include <sstream>
#include "UC2Defaults.h"
#include "UC2PropertyHelpers.h"


XYStage::XYStage() :
   initialized_(false),
   hub_(nullptr),
   x_(UC2Defaults::XAxID),
   y_(UC2Defaults::YAxID),
   softLimits_(false)
{
   SetErrorText(ERR_UC2_NO_HUB, "openUC2 hub not found: load openUC2-Hub and make it the parent of this device");
   SetErrorText(ERR_UC2_INVALID_STEPPER, "StepperIdX and StepperIdY must differ");

   UC2Props::CreateAxisPreInitProperties(this, x_, "X");
   UC2Props::CreateAxisPreInitProperties(this, y_, "Y");
}

XYStage::~XYStage()
{
   Shutdown();
}

int XYStage::Initialize()
{
   if (initialized_)
      return DEVICE_OK;

   hub_ = dynamic_cast<UC2Hub*>(GetParentHub());
   if (!hub_)
      return ERR_UC2_NO_HUB;
   if (x_.stepperId == y_.stepperId)
      return ERR_UC2_INVALID_STEPPER;

   UC2Props::CreateAxisProperties(this, x_, "X");
   UC2Props::CreateAxisProperties(this, y_, "Y");
   UC2Props::CreateOnOffProperty(this, "SoftLimits", softLimits_);
   UC2Props::CreateHardLimitProperty(this, hub_, x_, "X");
   UC2Props::CreateHardLimitProperty(this, hub_, y_, "Y");

   int ret = hub_->QueryPositions();
   if (ret != DEVICE_OK)
   {
      SetErrorText(ERR_UC2JSON_ERR, "openUC2 XY stage: no answer to the position request");
      return ret == ERR_UC2_NO_ANSWER ? ERR_UC2JSON_ERR : Forward(ret);
   }

   std::ostringstream oss;
   oss << "UC2 XY Stage: steppers " << x_.stepperId << "/" << y_.stepperId << ", initial position x = "
       << hub_->GetPositionSteps(x_.stepperId) << ", y = " << hub_->GetPositionSteps(y_.stepperId) << " steps";
   LogMessage(oss.str(), true);
   hub_->AddPositionListener(this);
   initialized_ = true;
   return DEVICE_OK;
}

int XYStage::Shutdown()
{
   if (hub_)
      hub_->RemovePositionListener(this);
   initialized_ = false;
   return DEVICE_OK;
}

void XYStage::GetName(char* name) const
{
   CDeviceUtils::CopyLimitedString(name, g_XYStageName);
}

/// Copies the hub's text for an error code, so that Micro-Manager shows it for this device
int XYStage::Forward(int ret)
{
   char text[MM::MaxStrLength] = { 0 };
   if (ret != DEVICE_OK && hub_ && hub_->GetErrorText(ret, text))
      SetErrorText(ret, text);
   return ret;
}

bool XYStage::Busy()
{
   if (!initialized_) return false;
   return hub_->UpdateMotion({ x_.stepperId, y_.stepperId });
}

int XYStage::CheckLimits(long x, long y)
{
   if (!softLimits_)
      return DEVICE_OK;
   std::ostringstream oss;
   if (x < x_.MinSteps() || x > x_.MaxSteps())
      oss << "X target " << x * x_.stepUm << " um is outside the soft limits [" << x_.minUm << ", " << x_.maxUm << "] um";
   else if (y < y_.MinSteps() || y > y_.MaxSteps())
      oss << "Y target " << y * y_.stepUm << " um is outside the soft limits [" << y_.minUm << ", " << y_.maxUm << "] um";
   else
      return DEVICE_OK;
   SetErrorText(ERR_GOAL_POSITION_OUT_OF_BOUNDS, oss.str().c_str());
   return ERR_GOAL_POSITION_OUT_OF_BOUNDS;
}

int XYStage::SetPositionSteps(long x, long y)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   std::ostringstream msg;
   msg << "Moving to steps (x = " << x << " ; y = " << y << ")";
   LogMessage(msg.str(), true);

   int ret = CheckLimits(x, y);
   if (ret != DEVICE_OK)
      return ret;

   std::vector<MoveSpec> moves;
   if (hub_->GetPositionSteps(x_.stepperId) != x) moves.push_back(x_.Abs(x));
   if (hub_->GetPositionSteps(y_.stepperId) != y) moves.push_back(y_.Abs(y));
   return Forward(hub_->Move(moves));
}

int XYStage::GetPositionSteps(long& x, long& y)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   x = hub_->GetPositionSteps(x_.stepperId);
   y = hub_->GetPositionSteps(y_.stepperId);
   return DEVICE_OK;
}

int XYStage::SetRelativePositionSteps(long x, long y)
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   std::ostringstream msg;
   msg << "Moving relative by steps (x = " << x << " ; y = " << y << ")";
   LogMessage(msg.str(), true);

   const long startX = hub_->GetPositionSteps(x_.stepperId);
   const long startY = hub_->GetPositionSteps(y_.stepperId);
   int ret = CheckLimits(startX + x, startY + y);
   if (ret != DEVICE_OK)
      return ret;

   std::vector<MoveSpec> moves;
   if (x != 0) moves.push_back(x_.Rel(x, startX));
   if (y != 0) moves.push_back(y_.Rel(y, startY));
   return Forward(hub_->Move(moves));
}

int XYStage::Home()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   int ret = hub_->Home(x_.stepperId, x_.homeTimeout, x_.homeSpeed, x_.homeDirection, x_.homePolarity);
   if (ret != DEVICE_OK) return Forward(ret);
   return Forward(hub_->Home(y_.stepperId, y_.homeTimeout, y_.homeSpeed, y_.homeDirection, y_.homePolarity));
}

int XYStage::Stop()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->Stop({ x_.stepperId, y_.stepperId }));
}

int XYStage::GetStepLimits(long& xMin, long& xMax, long& yMin, long& yMax)
{
   xMin = x_.MinSteps();
   xMax = x_.MaxSteps();
   yMin = y_.MinSteps();
   yMax = y_.MaxSteps();
   return DEVICE_OK;
}

int XYStage::GetLimitsUm(double& xMin, double& xMax, double& yMin, double& yMax)
{
   xMin = x_.minUm;
   xMax = x_.maxUm;
   yMin = y_.minUm;
   yMax = y_.maxUm;
   return DEVICE_OK;
}

/// Sets the firmware's position counters of both axes to 0
int XYStage::SetOrigin()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->SetPositions({ { x_.stepperId, 0L }, { y_.stepperId, 0L } }));
}

int XYStage::SetXOrigin()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->SetPositions({ { x_.stepperId, 0L } }));
}

int XYStage::SetYOrigin()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->SetPositions({ { y_.stepperId, 0L } }));
}

// ---- sequencing (firmware stage scan; the firmware scans steppers 1 and 2) ----

int XYStage::IsXYStageSequenceable(bool& isSequenceable) const
{
   isSequenceable = hub_ && hub_->IsStageSequencingEnabled() &&
                    x_.stepperId == UC2Defaults::XAxID && y_.stepperId == UC2Defaults::YAxID;
   return DEVICE_OK;
}

int XYStage::GetXYStageSequenceMaxLength(long& nrEvents) const
{
   nrEvents = UC2Hub::MaxSequenceLength();
   return DEVICE_OK;
}

int XYStage::ClearXYStageSequence()
{
   sequence_.clear();
   return DEVICE_OK;
}

int XYStage::AddToXYStageSequence(double positionX, double positionY)
{
   if ((long)sequence_.size() >= UC2Hub::MaxSequenceLength())
      return DEVICE_SEQUENCE_TOO_LARGE;
   sequence_.push_back(ConvertPositionUmToSteps(positionX, positionY));
   return DEVICE_OK;
}

int XYStage::SendXYStageSequence()
{
   return DEVICE_OK;   // the points go to the board with the scan command
}

int XYStage::StartXYStageSequence()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   bool ok = false;
   IsXYStageSequenceable(ok);
   if (!ok) return DEVICE_UNSUPPORTED_COMMAND;
   for (const auto& p : sequence_)
   {
      int ret = CheckLimits(p.first, p.second);
      if (ret != DEVICE_OK) return ret;
   }
   return Forward(hub_->StartXYSequence(sequence_));
}

int XYStage::StopXYStageSequence()
{
   if (!initialized_) return DEVICE_NOT_CONNECTED;
   return Forward(hub_->StopSequence());
}

void XYStage::OnUC2PositionsChanged()
{
   if (!initialized_ || !hub_) return;
   auto um = ConvertPositionStepsToUm(hub_->GetPositionSteps(x_.stepperId), hub_->GetPositionSteps(y_.stepperId));
   OnXYStagePositionChanged(um.first, um.second);
}
