#ifndef _OPENUC2_OBJECTIVESLIDER_H_
#define _OPENUC2_OBJECTIVESLIDER_H_

#include "DeviceBase.h"
#include "openUC2.h"
#include "UC2PropertyHelpers.h"
#include <string>
#include <vector>

class UC2Hub;

/// <summary>
/// Objective slider / turret / filter slider driven by one stepper: a state device whose positions are
/// absolute stepper positions (Position-N-Steps). Works with any firmware (plain /motor_act moves).
/// </summary>
class UC2ObjectiveSlider : public CStateDeviceBase<UC2ObjectiveSlider>
{
public:
   UC2ObjectiveSlider();
   ~UC2ObjectiveSlider();

   int  Initialize();
   int  Shutdown();
   void GetName(char* name) const;
   bool Busy();
   unsigned long GetNumberOfPositions() const { return static_cast<unsigned long>(numPositions_); }

   int OnState(MM::PropertyBase* pProp, MM::ActionType eAct);

private:
   bool initialized_;
   UC2Hub* hub_;
   UC2AxisSettings axis_;
   int numPositions_;
   std::vector<int> positions_;
   long state_;

   int MoveToState(long state);
   int Forward(int ret);
};

#endif
