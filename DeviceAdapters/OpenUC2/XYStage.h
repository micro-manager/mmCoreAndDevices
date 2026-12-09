#ifndef _OPENUC2_XYSTAGE_H_
#define _OPENUC2_XYSTAGE_H_

#include "DeviceBase.h"
#include "openUC2.h"
#include <string>
#include "UC2Defaults.h"
#include "UC2Hub.h"
#include "UC2PropertyHelpers.h"
#include <vector>


//////////////////////////////////////////////////
///                                            ///
///	Developped by Christian Karras, April 2025 ///
///                                            ///
//////////////////////////////////////////////////

class XYStage : public CXYStageBase<XYStage>, public UC2PositionListener
{
public:
   XYStage();
   ~XYStage();

   // MMDevice API
   int Initialize() override;
   int Shutdown() override;
   void GetName(char* name) const override;
   bool Busy() override;

   // XYStage API
   double GetStepSizeXUm() override { return x_.stepUm; }
   double GetStepSizeYUm() override { return y_.stepUm; }
   int SetPositionSteps(long x, long y) override;
   int GetPositionSteps(long& x, long& y) override;
   int SetRelativePositionSteps(long x, long y) override;
   int Home() override;
   int Stop() override;
   int GetStepLimits(long& xMin, long& xMax, long& yMin, long& yMax) override;
   int GetLimitsUm(double& xMin, double& xMax, double& yMin, double& yMax) override;
   int SetOrigin() override;
   int SetXOrigin() override;
   int SetYOrigin() override;
   int IsXYStageSequenceable(bool& isSequenceable) const override;
   int GetXYStageSequenceMaxLength(long& nrEvents) const override;
   int StartXYStageSequence() override;
   int StopXYStageSequence() override;
   int ClearXYStageSequence() override;
   int AddToXYStageSequence(double positionX, double positionY) override;
   int SendXYStageSequence() override;

   // UC2PositionListener
   void OnUC2PositionsChanged() override;

private:
   bool     initialized_;
   UC2Hub*  hub_;
   UC2AxisSettings x_;
   UC2AxisSettings y_;
   bool softLimits_;
   std::vector<std::pair<long, long>> sequence_;

   int CheckLimits(long x, long y);
   int Forward(int ret);
};

#endif
