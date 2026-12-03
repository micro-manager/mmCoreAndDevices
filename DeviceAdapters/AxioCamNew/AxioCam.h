///////////////////////////////////////////////////////////////////////////////
// AxioCam-new: Micro-Manager device adapter for ZEISS Axiocam USB 3.0 cameras
// (e.g. Axiocam 305/503/506/705/712), using the Axiocam SDK (axcam64.dll,
// mcam_zei.h, mcam_zei_ex.h).
//
// Devices:
//   AxioCam Hub        Initializes the SDK and lists the connected cameras.
//   AxioCam0, 1, ...   One camera device per connected Axiocam.
//
// Images:
//   Mono is delivered as 8 or 16 bit gray. Color (RGB24/36/42) is delivered as
//   8 bit per channel RGB32, the only color format Micro-Manager Studio
//   displays; 12/14 bit color is scaled down to 8 bit.
//   Snaps use McammAcquisitionEx. Sequences (Live, Multi-D) use the SDK's
//   continuous acquisition, processing each raw frame with McammExecuteIPFunction.
//
// See README.md for properties, building and installation.
// Code written by Megan Qianhong Loh
///////////////////////////////////////////////////////////////////////////////

#pragma once

#include "MMDevice.h"
#include "MMDeviceConstants.h"
#include "ModuleInterface.h"
#include "DeviceBase.h"
#include "ImgBuffer.h"
#include "DeviceThreads.h"

#include "mcam_zei.h"
#include "mcam_zei_ex.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

///////////////////////////////////////////////////
// Error codes
///////////////////////////////////////////////////

#define ERR_CAMERA_NOT_FOUND 10001
#define ERR_HUB_NOT_FOUND 10003
#define ERR_EXPOSURE_SEQUENCE_EMPTY 10004
#define ERR_EXPOSURE_SEQUENCE_TOO_LONG 10005
#define ERR_UNSUPPORTED_PIXEL_FORMAT 10006
#define ERR_IMAGE_BUFFER_TOO_SMALL 10007
#define ERR_SEQUENCE_INCOMPLETE 10008

// SDK error codes (MCAM_*) are reported to Micro-Manager offset by MMCAM_ERROR_OFFSET
#define MMCAM_ERROR_OFFSET 10100

#define MMCAM_DOWNLOAD_ERROR 10101
#define MMCAM_INIT_ERROR 10102
#define MMCAM_NO_CAMERA 10103
#define MMCAM_ABORT_ERROR 10104
#define MMCAM_WHITE_ERROR 10105
#define MMCAM_IMAGE_SIZE_ERROR 10106
#define MMCAM_OUT_OFF_MEMORY_ERROR 10107
#define MMCAM_PARAM_ERROR 10108
#define MMCAM_PIEZO_CAL_BAD_IMAGE 10109
#define MMCAM_CAMERA_BUSY 10110
#define MMCAM_CAMERA_NOT_STARTED 10111
#define MMCAM_BLACK_REF_TOO_BRIGHT 10112
#define MMCAM_WHITE_REF_TOO_BRIGHT 10113
#define MMCAM_WHITE_REF_TOO_DARK 10114
#define MMCAM_NOT_IMPLEMENTED 10115
#define MMCAM_NO_DEVICE_FOUND 10116
#define MMCAM_HARDWARE_VERSION_CONFLICT 10117
#define MMCAM_FIRMWARE_VERSION_CONFLICT 10118
#define MMCAM_CONTEXT_VERSION_CONFLICT 10119
#define MMCAM_READ_ERROR 10120
#define MMCAM_TRIGGER_ERROR 10121
#define MMCAM_BANDWIDTH_ERROR 10122
#define MMCAM_RESOURCE_ERROR 10123
#define MMCAM_ATTACH_ERROR 10124
#define MMCAM_CHANNEL_ERROR 10125
#define MMCAM_STOP_ERROR 10126
#define MMCAM_WRITE_ERROR 10127
#define MMCAM_EPROM_ERROR 10128
#define MMCAM_BUS_RESET_ERROR 10129
#define MMCAM_MULTI_SHOT_TIMEOUT 10130
#define MMCAM_CAMERA_WRITE_ERROR 10131
#define MMCAM_CAMERA_READ_ERROR 10132
#define MMCAM_CAMERA_2ND_CHANNEL_ERROR 10164
#define MMCAM_CAMERA_COMM_ERROR 10165
#define MMCAM_REGISTER_READ_ERROR 10166
#define MMCAM_REGISTER_WRITE_ERROR 10167
#define MMCAM_PARAM_NOT_SUPPORTED_ERROR 10168
#define MMCAM_INTERNAL_DATA_ERROR 10169
#define MMCAM_PARAM_OUT_OR_RANGE_ERROR 10170
#define MMCAM_NOT_SUPPORTED 10171
#define MMCAM_PREREQ_NOT_SUPPORTED 10172
#define MMCAM_CONTEXT_READ_ERROR 10173
#define MMCAM_CONTEXT_WRITE_ERROR 10174
#define MMCAM_IMAGE_HEADER_ERROR 10175
#define MMCAM_IMAGE_ERROR 10176
#define MMCAM_EEPROM_WRITE_ERROR 10177
#define MMCAM_LOW_JITTER_CANNOT_CHANGE 10178
#define MMCAM_NOT_SUPPORTED_WITH_HDR 10179
#define MMCAM_CANNOT_SET_THREAD_PRIORITY 10180
#define MMCAM_NOT_SUPPORTED_WITH_COLORMATRIX_M0 10181
#define MMCAM_NOT_SUPPORTED_FOR_CCD_CAMERAS 10182
#define MMCAM_NOT_SUPPORTED_FOR_EDGE_TRIGGER 10183
#define MMCAM_NOT_SUPPORTED_FOR_SOFTWARE_TRIGGER 10184
#define MMCAM_WHITE_REF_NOT_YET_CACLULATED 10185
#define MMCAM_PARMETER_SET_BINNING_CONFLICT 10186
#define MMCAM_HARDWARE_TRIGGER_NOT_SUPPORTED 10187
#define MMCAM_NOT_SUPPORTED_FOR_DUAL_PROCESS_MODE 10188
#define MMCAM_PREPROCESSING_BUFFER_REINIT_ERROR 10189
#define MMCAM_PREPROCESSING_INTERNAL_READ_ERROR 10190
#define MMCAM_FORCE_8BIT_SET_CANNOT_CHANGE 10191

class AxioCam;

///////////////////////////////////////////////////
// AxioCamHub class
// Hub for AxioCam cameras
///////////////////////////////////////////////////

class AxioCamHub : public HubBase<AxioCamHub>
{
public:
    AxioCamHub();
    ~AxioCamHub();

    // MMDevice API
    int Initialize();
    int Shutdown();
    void GetName(char* pName) const;
    bool Busy();

    // MMHub api
    int DetectInstalledDevices();

private:
    bool initialized_;
    long availableCameras_;
};

///////////////////////////////////////////////////
// MySequenceThread class
// Pulls processed frames out of the camera's buffer pool and inserts them
// into the MMCore circular buffer.
///////////////////////////////////////////////////

class MySequenceThread : public MMDeviceThreadBase
{
public:
    MySequenceThread(AxioCam* pCam);
    ~MySequenceThread();
    void Start(long numImages);
    void Stop();
    bool IsStopped() const { return !running_; }
    bool StopRequested() const { return stopRequested_; }
    bool OnWorkerThread() const { return std::this_thread::get_id() == workerId_.load(); }
    void Join();
    long GetNumImages() const { return numImages_; }

private:
    int svc(void) throw();
    AxioCam* cam_;
    long numImages_;
    std::atomic<bool> running_;
    std::atomic<bool> stopRequested_;
    std::atomic<std::thread::id> workerId_;  // id of the running (or last) worker thread
};

///////////////////////////////////////////////////
// AxioCam class
///////////////////////////////////////////////////

class AxioCam : public CCameraBase<AxioCam>
{
    friend class MySequenceThread;
public:
    AxioCam(int deviceIdx);
    ~AxioCam();

    // MMDevice API
    int Initialize();
    int Shutdown();
    void GetName(char* name) const;
    bool Busy();

    // MMCamera API
    // ------------
    int SnapImage();
    const unsigned char* GetImageBuffer();
    unsigned GetImageWidth() const;
    unsigned GetImageHeight() const;
    unsigned GetImageBytesPerPixel() const;
    unsigned GetBitDepth() const;
    long GetImageBufferSize() const;
    unsigned GetNumberOfComponents() const;
    double GetExposure() const;
    void SetExposure(double exp);
    int GetBinning() const;
    int SetBinning(int binSize);
    int GetROI(unsigned& x, unsigned& y, unsigned& xSize, unsigned& ySize);
    int SetROI(unsigned x, unsigned y, unsigned xSize, unsigned ySize);
    int ClearROI();
    int StartSequenceAcquisition(double interval_ms);
    int StartSequenceAcquisition(long numImages, double interval_ms, bool stopOnOverflow);
    int StopSequenceAcquisition();
    bool IsCapturing();

    int IsExposureSequenceable(bool& isSequenceable) const;
    int GetExposureSequenceMaxLength(long& nrEvents) const;
    int StartExposureSequence();
    int StopExposureSequence();
    int ClearExposureSequence();
    int AddToExposureSequence(double exposureTime_ms);
    int SendExposureSequence() const;

    // Action handlers
    int OnBinning(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnPixelType(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnExposure(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnGain(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnWhiteBalancePreset(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnWhiteBalanceAuto(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnWhiteBalanceRed(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnWhiteBalanceGreen(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnWhiteBalanceBlue(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnColorProcessing(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnTemp(MM::PropertyBase* pProp, MM::ActionType eAct);
    int OnReadoutTime(MM::PropertyBase* pProp, MM::ActionType eAct);

private:
    static BOOL ContinuousShotCallback(unsigned short* img, long byteSize, long bufferNumber, LONGLONG frameTime, void* userParam);
    void OnFrameReceived(unsigned short* img, long bufferNumber, LONGLONG frameTime);
    int ProcessNextFrame(bool& gotFrame, int timeoutMs);
    int InsertImage(const ImgBuffer& img, const MM::MMTime& acqTime, LONGLONG sdkFrameTime);
    void FinishSequence();
    int RefreshLiveProcessing();
    void OnThreadExiting(int status) throw();

    int InitializeProperties();
    int UpdateImageSize();
    void LogImageHeader(const unsigned short* imageWithHeader);
    static std::string DescribeProcessingFlags(unsigned flags);
    bool HasTransferErrors(const unsigned short* imageWithHeader, std::string& reason) const;
    long SourceBpp(const IMAGE_HEADER* header) const;
    void ConvertMismatched(const unsigned char* src, long srcBpp, unsigned char* dst) const;
    int ConvertImage(const unsigned short* imageWithHeader, size_t bufferBytes, ImgBuffer& dest) const;
    int CreateWhiteBalanceProperties();
    int CreateColorProcessingProperties();
    void SelectHighColorQuality();
    int ForceBitsPerPixel(long bpp);
    int SetAllowedBinning();
    int SetAllowedBPP();
    int SetWhiteBalance(double r, double g, double b);
    const char* GetPixelType(long bitsPerPixel) const;
    long GetBitsPerPixel(const char* pixelType) const;
    bool IsColorBpp(long bitsPerPixel) const;

    bool initialized_;
    long deviceIdx_;
    SMCAMINFO mcamInfo_;

    // Current camera settings, cached from the SDK
    long bitsPerPixel_;
    long binning_;
    long exposureUs_;
    long gain_;
    double wbR_;
    double wbG_;
    double wbB_;
    bool colorProcessing_;

    // Image geometry for the current settings
    unsigned imgWidth_;
    unsigned imgHeight_;
    unsigned imgBytesPerPixel_;
    long snapAllocShorts_;   // McammAcquisitionEx allocation size, shorts
    mutable long lastMismatchBpp_;  // last logged source format that differed from bitsPerPixel_

    ImgBuffer img_;          // last snapped image (header stripped, MM pixel layout)
    std::vector<unsigned short> snapBuffer_;

    // Sequence acquisition
    MySequenceThread* thd_;
    void* ipContext_;
    bool stopOnOverflow_;
    MM::MMTime sequenceStartTime_;
    long imagesInserted_;
    long lastBufferNumber_;
    // Maps SDK frame times (microseconds) onto MM time; only touched by the SDK callback
    // and while the acquisition is stopped
    bool sdkTimeBaseValid_;
    LONGLONG sdkTimeBase_;
    MM::MMTime sdkTimeBaseMM_;
    std::atomic<long> framesDropped_;
    std::atomic<long> framesReceived_;
    ImgBuffer seqImg_;       // only touched by the sequence thread
    std::vector<std::vector<unsigned short>> bufferPool_;
    // Per pool entry: acquisition time (from the SDK frame time) and the raw SDK frame time.
    // Written by the callback while it owns the slot, read by the worker after it pops it.
    std::vector<MM::MMTime> poolAcqTime_;
    std::vector<LONGLONG> poolSdkFrameTime_;
    std::deque<int> freeBuffers_;
    std::deque<int> filledBuffers_;
    bool poolOverflow_;      // pool ran out with stopOnOverflow_ set; guarded by poolMutex_
    std::mutex poolMutex_;
    std::condition_variable frameReady_;
    std::mutex ipMutex_;          // guards ipContext_ while it is replaced
    std::mutex acqControlMutex_;  // serializes camera stop/start during a live refresh

    // Exposure sequencing
    std::vector<unsigned long> expSequence_;

    static const int NUM_BUFFERS = 8;
    static const int MAX_BINNING = 5;
    static const int MAX_SEQUENCE_LENGTH = 7;
};
