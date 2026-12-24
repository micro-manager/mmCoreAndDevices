#ifndef _OPENUC2_LEDMATRIX_H_
#define _OPENUC2_LEDMATRIX_H_

#include "DeviceBase.h"
#include "openUC2.h"
#include <string>

class UC2Hub;

/// <summary>
/// LED matrix (/ledarr_act) as a shutter: open shows the selected pattern in the selected colour, closed = all off.
/// </summary>
class UC2LEDMatrix : public CShutterBase<UC2LEDMatrix>
{
public:
   UC2LEDMatrix();
   ~UC2LEDMatrix();

   int  Initialize();
   int  Shutdown();
   void GetName(char* name) const;
   bool Busy() { return false; }

   int SetOpen(bool open);
   int GetOpen(bool& open);
   int Fire(double /*deltaT*/) { return DEVICE_UNSUPPORTED_COMMAND; }

private:
   bool initialized_;
   UC2Hub* hub_;
   bool open_;
   std::string pattern_;
   int radius_;
   int red_;
   int green_;
   int blue_;

   int Apply();
   int Forward(int ret);
};

#endif
