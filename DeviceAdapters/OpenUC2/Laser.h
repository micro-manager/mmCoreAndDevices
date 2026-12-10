#ifndef _OPENUC2_LASER_H_
#define _OPENUC2_LASER_H_


#include "DeviceBase.h"
#include "openUC2.h"
#include <string>

//////////////////////////////////////////////////
///                                            ///
///	Developped by Christian Karras, April 2025 ///
///                                            ///
//////////////////////////////////////////////////


class UC2Hub;

/// <summary>
/// One laser channel of the board (firmware LASERid), as a shutter: open = output at the set power, closed = 0.
/// </summary>
class UC2Laser : public CShutterBase<UC2Laser>
{
public:
   /// index 1..4 (device openUC2-LaserN); name overrides the device name (old device names)
   UC2Laser(int index, const char* name = nullptr);
   ~UC2Laser();

   // MMDevice API
   int  Initialize();
   int  Shutdown();
   void GetName(char* name) const;
   bool Busy();

   // Shutter API
   int SetOpen(bool open);
   int GetOpen(bool& open);
   int Fire(double /*deltaT*/) { return DEVICE_UNSUPPORTED_COMMAND; }

   int OnPower(MM::PropertyBase* pProp, MM::ActionType eAct);
   int OnPowerPercent(MM::PropertyBase* pProp, MM::ActionType eAct);

private:
   bool     initialized_;
   UC2Hub*  hub_;
   bool     open_;
   int      power_;    // firmware value 0..max_
   int      max_;
   int      index_;
   std::string name_;
   int      laserId_;

   int Apply();
   int Forward(int ret);
};

#endif
