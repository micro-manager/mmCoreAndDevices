#ifndef _OPENUC2_ZSTAGE_H_
#define _OPENUC2_ZSTAGE_H_

#include "DeviceBase.h"
#include "openUC2.h"
#include <string>
#include "UC2Hub.h"
#include "UC2PropertyHelpers.h"
#include "UC2Defaults.h"
#include <vector>


//////////////////////////////////////////////////
///                                            ///
///	Developped by Christian Karras, April 2025 ///
///                                            ///
//////////////////////////////////////////////////

class ZStage : public CStageBase<ZStage>, public UC2PositionListener
{
public:
   /// name: device name; defaultStepper: firmware stepper id; sfx: property suffix ("Z" or "")
   ZStage(const char* name = g_ZStageName, int defaultStepper = UC2Defaults::ZAxID, const char* sfx = "Z");
   ~ZStage();

   // MMDevice API
   int Initialize() override;
   int Shutdown() override;
   void GetName(char* name) const override;
   bool Busy() override;

   // Stage API
   int SetPositionSteps(long steps) override;
   int GetPositionSteps(long& steps) override;
   int SetPositionUm(double z) override;
   int GetPositionUm(double& z) override;
   int SetRelativePositionUm(double dz) override;
   int SetAdapterOriginUm(double z) override;
   int Home() override;
   int Stop() override;
   int GetLimits(double& min, double& max) override;
   int SetOrigin() override;
   int IsStageSequenceable(bool& isSequenceable) const override;
   int IsStageLinearSequenceable(bool& isSequenceable) const override;
   int GetStageSequenceMaxLength(long& nrEvents) const override;
   int StartStageSequence() override;
   int StopStageSequence() override;
   int ClearStageSequence() override;
   int AddToStageSequence(double position) override;
   int SendStageSequence() override;
   int SetStageLinearSequence(double dZ_um, long nSlices) override;
   bool IsContinuousFocusDrive() const override;

   // UC2PositionListener
   void OnUC2PositionsChanged() override;

private:
   bool    initialized_;
   UC2Hub* hub_;
   UC2AxisSettings z_;
   bool softLimits_;
   double originUm_;
   std::string name_;
   std::string sfx_;
   std::vector<long> sequence_;
   bool CanSequence() const;   // adapter (software) origin: reported position = steps * stepUm - originUm_

   int MoveTo(long steps);
   int Forward(int ret);
};

#endif
