///////////////////////////////////////////////////////////////////////////////
// FILE:          CoreCallback.h
// PROJECT:       Micro-Manager
// SUBSYSTEM:     MMCore
//-----------------------------------------------------------------------------
// DESCRIPTION:   Callback object for MMCore device interface. Encapsulates
//                (bottom) internal API for calls going from devices to the 
//                core.
//              
// AUTHOR:        Nenad Amodaj, nenad@amodaj.com, 01/23/2006

// COPYRIGHT:     University of California, San Francisco, 2006-2014
//
// LICENSE:       This file is distributed under the "Lesser GPL" (LGPL) license.
//                License text is included with the source distribution.
//
//                This file is distributed in the hope that it will be useful,
//                but WITHOUT ANY WARRANTY; without even the implied warranty
//                of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
//
//                IN NO EVENT SHALL THE COPYRIGHT OWNER OR
//                CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
//                INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES.

#pragma once

#include "Devices/DeviceInstances.h"
#include "CoreUtils.h"
#include "MMCore.h"

#include "DeviceUtils.h"

#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace mmcore {
namespace internal {

class DeviceManager;
class SerializedMetadata;


///////////////////////////////////////////////////////////////////////////////
// CoreCallback class
// ------------------

class CoreCallback : public MM::Core
{
public:
   CoreCallback(CMMCore* c);
   ~CoreCallback();

   int GetDeviceProperty(const char* deviceName, const char* propName, char* value);
   int SetDeviceProperty(const char* deviceName, const char* propName, const char* value);

   /**
    * Writes a message to the Micro-Manager log file.
    */
   int LogMessage(const MM::Device* caller, const char* msg,
         bool debugOnly) const;

   /**
    * Returns a direct pointer to the device with the specified name.
    */
   MM::Device* GetDevice(const MM::Device* caller, const char* label);

   MM::PortType GetSerialPortType(const char* portName) const;
 
   int SetSerialProperties(const char* portName,
                           const char* answerTimeout,
                           const char* baudRate,
                           const char* delayBetweenCharsMs,
                           const char* handshaking,
                           const char* parity,
                           const char* stopBits);

   int WriteToSerial(const MM::Device* caller, const char* portName, const unsigned char* buf, unsigned long length);
   int ReadFromSerial(const MM::Device* caller, const char* portName, unsigned char* buf, unsigned long bufLength, unsigned long &bytesRead);
   int PurgeSerial(const MM::Device* caller, const char* portName);
   int SetSerialCommand(const MM::Device*, const char* portName, const char* command, const char* term);
   int GetSerialAnswer(const MM::Device*, const char* portName, unsigned long ansLength, char* answerTxt, const char* term);

   /*Deprecated*/ unsigned long GetClockTicksUs(const MM::Device* caller);

   MM::MMTime GetCurrentMMTime();

   void Sleep(const MM::Device* caller, double intervalMs);

   // continuous acquisition support
   int InsertImage(const MM::Device* caller, const unsigned char* buf,
      unsigned width, unsigned height, unsigned bytesPerPixel,
      const char* serializedMetadata);
   int InsertImage(const MM::Device* caller, const unsigned char* buf,
      unsigned width, unsigned height, unsigned bytesPerPixel, unsigned nComponents,
      const char* serializedMetadata);
   bool InitializeImageBuffer(unsigned channels, unsigned slices, unsigned int w, unsigned int h, unsigned int pixDepth);

   int AcqFinished(const MM::Device* caller, int statusCode);
   int PrepareForAcq(const MM::Device* caller);

   // Deprecated
   int GetFocusPosition(double& pos);

   // notification handlers
   int OnPropertiesChanged(const MM::Device* caller);
   int OnPropertyChanged(const MM::Device* device, const char* propName, const char* value);
   int OnStagePositionChanged(const MM::Device* device, double pos);
   int OnXYStagePositionChanged(const MM::Device* device, double xpos, double ypos);
   int OnExposureChanged(const MM::Device* device, double newExposure);
   int OnSLMExposureChanged(const MM::Device* device, double newExposure);
   int OnMagnifierChanged(const MM::Device* device);
   int OnShutterOpenChanged(const MM::Device* device, bool open);

   // Deprecated
   MM::SignalIO* GetSignalIODevice(const MM::Device* caller,
         const char* label);

   MM::Hub* GetParentHub(const MM::Device* caller) const;
   void GetLoadedDeviceOfType(const MM::Device* caller, MM::DeviceType devType,
         char* deviceName, const unsigned int deviceIterator);

   // Reset per-acquisition image-metadata state: per-camera-channel
   // ImageNumber counters and the ElapsedTime-ms reference point.
   void ResetImageInsertionState();

private:
   CMMCore* core_;
   // Serializes OnPropertyChanged calls to reduce (but not eliminate)
   // races between the state cache update and the subsequent config
   // lookups used to determine which notifications to post.
   std::mutex onPropertyChangedLock_;

   // Guards imageNumbers_ and startTime_.
   std::mutex imageInsertionStateMutex_;
   // Key: (camera label, camera channel index)
   std::map<std::pair<std::string, std::string>, long> imageNumbers_;
   std::chrono::time_point<std::chrono::steady_clock> startTime_;

   void AddCameraMetadata(const MM::Device* caller, SerializedMetadata& md);
   SerializedMetadata BuildSequenceImageMetadata(const MM::Device* caller,
         unsigned width, unsigned height,
         unsigned byteDepth, unsigned nComponents,
         const char* origSerializedMd);
   MM::ImageProcessor* GetImageProcessor(const MM::Device* caller);
};

} // namespace internal
} // namespace mmcore
