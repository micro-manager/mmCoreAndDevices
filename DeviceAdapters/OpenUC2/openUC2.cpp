#include "openUC2.h"
#include "UC2Hub.h"
#include "XYStage.h"
#include "ZStage.h"
#include "Laser.h"
#include "LEDMatrix.h"
#include "ObjectiveSlider.h"
#include "ModuleInterface.h"
#include <cstring>
#include "UC2Defaults.h"

// Module API: registers devices for Micro-Manager

MODULE_API void InitializeModuleData()
{
   RegisterDevice(g_HubName,     MM::HubDevice,    "openUC2 hub device");
   RegisterDevice(g_XYStageName, MM::XYStageDevice,"XY Stage for openUC2");
   RegisterDevice(g_ZStageName,  MM::StageDevice,  "Z Stage for openUC2");
   // We have several shutter devices
   RegisterDevice(g_LaserName1, MM::ShutterDevice, UC2Defaults::laserName1);
   RegisterDevice(g_LaserName2, MM::ShutterDevice, UC2Defaults::laserName2);
   RegisterDevice(g_LaserName3, MM::ShutterDevice, UC2Defaults::laserName3);
   RegisterDevice(g_LaserName4, MM::ShutterDevice, UC2Defaults::laserName4);
   RegisterDevice(g_LEDMatrixName, MM::ShutterDevice, "openUC2 LED matrix");
   RegisterDevice(g_AxisStageName, MM::StageDevice, "openUC2 single axis (A axis by default; extra axes, rotators)");
   RegisterDevice(g_ObjectiveSliderName, MM::StateDevice, "openUC2 objective slider on one stepper");
   RegisterDevice(g_LegacyShutterName, MM::ShutterDevice, "Old name of openUC2-Laser2 (laser id 1), for old configurations");
}

MODULE_API MM::Device* CreateDevice(const char* deviceName)
{
   if (!deviceName)
      return 0;
   
   
   if (strcmp(deviceName, g_HubName) == 0)
      return new UC2Hub();
   else if (strcmp(deviceName, g_XYStageName) == 0)
      return new XYStage();
   else if (strcmp(deviceName, g_ZStageName) == 0)
      return new ZStage();
   else if (strcmp(deviceName, g_LaserName1) == 0)
      return new UC2Laser(1);
   else if (strcmp(deviceName, g_LaserName2) == 0)
       return new UC2Laser(2);
   else if (strcmp(deviceName, g_LaserName3) == 0)
       return new UC2Laser(3);
   else if (strcmp(deviceName, g_LaserName4) == 0)
       return new UC2Laser(4);
   else if (strcmp(deviceName, g_LEDMatrixName) == 0)
       return new UC2LEDMatrix();
   else if (strcmp(deviceName, g_AxisStageName) == 0)
       return new ZStage(g_AxisStageName, 0, "");
   else if (strcmp(deviceName, g_ObjectiveSliderName) == 0)
       return new UC2ObjectiveSlider();
   else if (strcmp(deviceName, g_LegacyShutterName) == 0)
       return new UC2Laser(2, g_LegacyShutterName);

   return 0;
}

MODULE_API void DeleteDevice(MM::Device* pDevice)
{
   delete pDevice;
}
