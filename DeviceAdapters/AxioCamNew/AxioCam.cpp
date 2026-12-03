// Code written by Megan Qianhong Loh

#include "AxioCam.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <climits>
#include <map>
#include <string>
#include <vector>

// Constants
const char* g_On = "On";
const char* g_Off = "Off";

const char* g_HubName = "AxioCam Hub";
const char* g_CameraName = "AxioCam";

const char* g_SensorType = "SensorType";
const char* g_WBPreset = "WhiteBalance_Preset";
const char* g_WBRed = "WhiteBalance_Red";
const char* g_WBGreen = "WhiteBalance_Green";
const char* g_WBBlue = "WhiteBalance_Blue";
const char* g_ColorProcessing = "ColorProcessing";
const char* g_WBAuto = "WhiteBalance_Auto";
const char* g_WBAutoIdle = "Idle";
const char* g_WBAutoRun = "Run now";
const char* g_WBCustom = "Custom";
const char* g_WB3200K = "3200K (Tungsten)";
const char* g_WB5500K = "5500K (Daylight)";
const char* g_PixelType_GRAY12 = "GRAY12";
const char* g_PixelType_GRAY14 = "GRAY14";
const char* g_PixelType_RGB24 = "RGB24";
const char* g_PixelType_RGB36 = "RGB36";
const char* g_PixelType_RGB42 = "RGB42";

// How long the sequence thread waits for a frame before checking whether the camera stopped
const int SEQUENCE_POLL_MS = 200;

// Convert an SDK status code to a Micro-Manager error code
static int McamToMM(long status)
{
	return status == MCAM_NO_ERROR ? DEVICE_OK : MMCAM_ERROR_OFFSET + static_cast<int>(status);
}

#define RETURN_ON_MCAM_ERROR(expr) do { long s_ = (expr); if (s_ != MCAM_NO_ERROR) return McamToMM(s_); } while (0)
#define RETURN_ON_MM_ERROR(expr) do { int r_ = (expr); if (r_ != DEVICE_OK) return r_; } while (0)

//////////////////////////////////////////////////////
// Exported MMDevice API
//////////////////////////////////////////////////////
MODULE_API void InitializeModuleData()
{
	// Cameras are peripherals discovered through the hub (AxioCam0, AxioCam1, ...)
	RegisterDevice(g_HubName, MM::HubDevice, "Zeiss AxioCam Hub");
}

MODULE_API MM::Device* CreateDevice(const char* deviceName)
{
	if (!deviceName)
		return 0;

	if (strcmp(deviceName, g_HubName) == 0)
		return new AxioCamHub();

	if (strncmp(deviceName, g_CameraName, strlen(g_CameraName)) == 0)
	{
		const char* idxStr = deviceName + strlen(g_CameraName);
		if (*idxStr == '\0')
			return 0;
		for (const char* p = idxStr; *p; ++p)
		{
			if (!isdigit(static_cast<unsigned char>(*p)))
				return 0;
		}
		return new AxioCam(atoi(idxStr));
	}

	return 0;
}

MODULE_API void DeleteDevice(MM::Device* pDevice)
{
	delete pDevice;
}

static const std::map<int, const char*> GetSharedAxioCamErrors()
{
	return {
		{ERR_CAMERA_NOT_FOUND, "No cameras found."},
		{ERR_HUB_NOT_FOUND, "Hub device not found."},
		{ERR_EXPOSURE_SEQUENCE_EMPTY, "Exposure sequence is empty."},
		{ERR_EXPOSURE_SEQUENCE_TOO_LONG, "Exposure sequence is too long (maximum is 7 entries)."},
		{ERR_UNSUPPORTED_PIXEL_FORMAT, "Unsupported bits per pixel setting."},
		{ERR_IMAGE_BUFFER_TOO_SMALL, "Image data from the camera is smaller than expected for the current settings."},
		{ERR_SEQUENCE_INCOMPLETE, "Sequence acquisition ended before all requested images were acquired (frames were dropped or could not be processed)."},
		{MMCAM_DOWNLOAD_ERROR, "Download error."},
		{MMCAM_INIT_ERROR, "Initialization error."},
		{MMCAM_NO_CAMERA, "No camera found."},
		{MMCAM_ABORT_ERROR, "Abort error."},
		{MMCAM_WHITE_ERROR, "White balance error."},
		{MMCAM_IMAGE_SIZE_ERROR, "Image size error."},
		{MMCAM_OUT_OFF_MEMORY_ERROR, "Out of memory error."},
		{MMCAM_PARAM_ERROR, "Parameter error."},
		{MMCAM_PIEZO_CAL_BAD_IMAGE, "Piezo calibration: Bad image."},
		{MMCAM_CAMERA_BUSY, "Camera is busy."},
		{MMCAM_CAMERA_NOT_STARTED, "Camera not started."},
		{MMCAM_BLACK_REF_TOO_BRIGHT, "Black reference image is too bright."},
		{MMCAM_WHITE_REF_TOO_BRIGHT, "White reference image is too bright."},
		{MMCAM_WHITE_REF_TOO_DARK, "White reference image is too dark."},
		{MMCAM_NOT_IMPLEMENTED, "Function not implemented."},
		{MMCAM_NO_DEVICE_FOUND, "No device found."},
		{MMCAM_HARDWARE_VERSION_CONFLICT, "Hardware version conflict."},
		{MMCAM_FIRMWARE_VERSION_CONFLICT, "Firmware version conflict."},
		{MMCAM_CONTEXT_VERSION_CONFLICT, "Context version conflict."},
		{MMCAM_READ_ERROR, "Read error."},
		{MMCAM_TRIGGER_ERROR, "Trigger error."},
		{MMCAM_BANDWIDTH_ERROR, "Bandwidth error."},
		{MMCAM_RESOURCE_ERROR, "Resource error."},
		{MMCAM_ATTACH_ERROR, "Attach error."},
		{MMCAM_CHANNEL_ERROR, "Channel error."},
		{MMCAM_STOP_ERROR, "Stop error."},
		{MMCAM_WRITE_ERROR, "Write error."},
		{MMCAM_EPROM_ERROR, "EPROM error."},
		{MMCAM_BUS_RESET_ERROR, "Bus reset error."},
		{MMCAM_MULTI_SHOT_TIMEOUT, "Multi-shot timeout."},
		{MMCAM_CAMERA_WRITE_ERROR, "Camera write error."},
		{MMCAM_CAMERA_READ_ERROR, "Camera read error."},
		{MMCAM_CAMERA_2ND_CHANNEL_ERROR, "Camera 2nd channel error."},
		{MMCAM_CAMERA_COMM_ERROR, "Camera communication error."},
		{MMCAM_REGISTER_READ_ERROR, "Register read error."},
		{MMCAM_REGISTER_WRITE_ERROR, "Register write error."},
		{MMCAM_PARAM_NOT_SUPPORTED_ERROR, "Parameter not supported."},
		{MMCAM_INTERNAL_DATA_ERROR, "Internal data error."},
		{MMCAM_PARAM_OUT_OR_RANGE_ERROR, "Parameter out of range."},
		{MMCAM_NOT_SUPPORTED, "Feature not supported."},
		{MMCAM_PREREQ_NOT_SUPPORTED, "Prerequisite not supported."},
		{MMCAM_CONTEXT_READ_ERROR, "Context read error."},
		{MMCAM_CONTEXT_WRITE_ERROR, "Context write error."},
		{MMCAM_IMAGE_HEADER_ERROR, "Image header error."},
		{MMCAM_IMAGE_ERROR, "Image error."},
		{MMCAM_EEPROM_WRITE_ERROR, "EEPROM write error."},
		{MMCAM_LOW_JITTER_CANNOT_CHANGE, "Low jitter cannot change."},
		{MMCAM_NOT_SUPPORTED_WITH_HDR, "Not supported with HDR."},
		{MMCAM_CANNOT_SET_THREAD_PRIORITY, "Cannot set thread priority."},
		{MMCAM_NOT_SUPPORTED_WITH_COLORMATRIX_M0, "Not supported with color matrix M0."},
		{MMCAM_NOT_SUPPORTED_FOR_CCD_CAMERAS, "Not supported for CCD cameras."},
		{MMCAM_NOT_SUPPORTED_FOR_EDGE_TRIGGER, "Not supported for edge trigger."},
		{MMCAM_NOT_SUPPORTED_FOR_SOFTWARE_TRIGGER, "Not supported for software trigger."},
		{MMCAM_WHITE_REF_NOT_YET_CACLULATED, "White reference not yet calculated."},
		{MMCAM_PARMETER_SET_BINNING_CONFLICT, "Parameter set conflict: Binning."},
		{MMCAM_HARDWARE_TRIGGER_NOT_SUPPORTED, "Hardware trigger not supported."},
		{MMCAM_NOT_SUPPORTED_FOR_DUAL_PROCESS_MODE, "Not supported for dual process mode."},
		{MMCAM_PREPROCESSING_BUFFER_REINIT_ERROR, "Preprocessing buffer re-initialization error."},
		{MMCAM_PREPROCESSING_INTERNAL_READ_ERROR, "Preprocessing internal read error."},
		{MMCAM_FORCE_8BIT_SET_CANNOT_CHANGE, "Force 8-bit set cannot change."}
	};
}

//////////////////////////////////////////////////
// AxioCam implementation
// ~~~~~~~~~~~~~~~~~~~~~~
AxioCam::AxioCam(int idx) :
	initialized_(false),
	deviceIdx_(idx),
	mcamInfo_(),
	bitsPerPixel_(14),
	binning_(1),
	exposureUs_(100000),
	gain_(0),
	wbR_(1.0),
	wbG_(1.0),
	wbB_(1.0),
	colorProcessing_(true),
	imgWidth_(0),
	imgHeight_(0),
	imgBytesPerPixel_(2),
	snapAllocShorts_(0),
	lastMismatchBpp_(0),
	thd_(nullptr),
	ipContext_(nullptr),
	stopOnOverflow_(false),
	sequenceStartTime_(0),
	imagesInserted_(0),
	lastBufferNumber_(-1),
	sdkTimeBaseValid_(false),
	sdkTimeBase_(0),
	framesDropped_(0),
	framesReceived_(0),
	poolOverflow_(false)
{
	// Call the base class method to set-up default error codes/messages
	InitializeDefaultErrorMessages();
	for (const auto& err : GetSharedAxioCamErrors())
	{
		SetErrorText(err.first, err.second);
	}

	thd_ = new MySequenceThread(this);

	// Parent ID display
	CreateHubIDProperty();
}

AxioCam::~AxioCam()
{
	Shutdown();
	delete thd_;
}

void AxioCam::GetName(char* name) const
{
	std::string deviceName = g_CameraName;
	deviceName.append(std::to_string(deviceIdx_));
	CDeviceUtils::CopyLimitedString(name, deviceName.c_str());
}

int AxioCam::Initialize()
{
	if (initialized_) { return DEVICE_OK; }

	auto pHub = dynamic_cast<AxioCamHub*>(GetParentHub());
	if (pHub == nullptr) { return ERR_HUB_NOT_FOUND; }

	RETURN_ON_MCAM_ERROR(McammInit(deviceIdx_));

	int nRet = InitializeProperties();
	if (nRet != DEVICE_OK)
	{
		McammClose(deviceIdx_);
		return nRet;
	}

	initialized_ = true;
	return DEVICE_OK;
}

int AxioCam::InitializeProperties()
{
	RETURN_ON_MCAM_ERROR(McammInfo(deviceIdx_, &mcamInfo_));

	// Continuous-acquisition callbacks deliver raw frames which are processed with
	// McammExecuteIPFunction. This works whether or not camera buffering is enabled.
	long status = McammSetColorMatrixOptimizationMode(deviceIdx_, mcammNoOptimization);
	if (status != MCAM_NO_ERROR)
		LogMessage("Could not set color matrix optimization mode; error " + std::to_string(status));

	////////////// Property list //////////////
	char name[MM::MaxStrLength];
	GetName(name);
	RETURN_ON_MM_ERROR(CreateStringProperty(MM::g_Keyword_Name, name, true));
	RETURN_ON_MM_ERROR(CreateStringProperty(MM::g_Keyword_Description, "Zeiss AxioCam (USB 3.0) Camera Adapter", true));

	std::string model = "Axiocam " + std::to_string(mcamInfo_.Features);
	RETURN_ON_MM_ERROR(CreateStringProperty(MM::g_Keyword_CameraName, model.c_str(), true));
	RETURN_ON_MM_ERROR(CreateStringProperty(MM::g_Keyword_CameraID, std::to_string(mcamInfo_.SerienNummer).c_str(), true));
	RETURN_ON_MM_ERROR(CreateStringProperty(g_SensorType, mcamInfo_.Type == mcamRGB ? "Color" : "Monochrome", true));

	// Binning
	RETURN_ON_MCAM_ERROR(McammGetCurrentBinning(deviceIdx_, &binning_));
	CPropertyAction* pAct = new CPropertyAction(this, &AxioCam::OnBinning);
	RETURN_ON_MM_ERROR(CreateIntegerProperty(MM::g_Keyword_Binning, binning_, false, pAct));
	RETURN_ON_MM_ERROR(SetAllowedBinning());

	// Bits per pixel
	RETURN_ON_MCAM_ERROR(McammGetCurrentBitsPerPixelEx(deviceIdx_, &bitsPerPixel_));
	pAct = new CPropertyAction(this, &AxioCam::OnPixelType);
	RETURN_ON_MM_ERROR(CreateStringProperty(MM::g_Keyword_PixelType, GetPixelType(bitsPerPixel_), false, pAct));
	RETURN_ON_MM_ERROR(SetAllowedBPP());

	// Exposure time (SDK uses microseconds, Micro-Manager uses milliseconds)
	long exposureMin = 0, exposureMax = 0, exposureInc = 0;
	RETURN_ON_MCAM_ERROR(McammGetCurrentExposure(deviceIdx_, &exposureUs_));
	RETURN_ON_MCAM_ERROR(McammGetExposureRange(deviceIdx_, &exposureMin, &exposureMax, &exposureInc));
	pAct = new CPropertyAction(this, &AxioCam::OnExposure);
	RETURN_ON_MM_ERROR(CreateFloatProperty(MM::g_Keyword_Exposure, exposureUs_ / 1000.0, false, pAct));
	RETURN_ON_MM_ERROR(SetPropertyLimits(MM::g_Keyword_Exposure, exposureMin / 1000.0, exposureMax / 1000.0));

	// Analog gain (only if the camera reports a usable range)
	long gainMin = 0, gainMax = 0;
	if (McammGetAnalogGainRange(deviceIdx_, &gainMin, &gainMax) == MCAM_NO_ERROR && gainMax > gainMin &&
		McammReadAnalogGain(deviceIdx_, &gain_) == MCAM_NO_ERROR)
	{
		pAct = new CPropertyAction(this, &AxioCam::OnGain);
		RETURN_ON_MM_ERROR(CreateIntegerProperty(MM::g_Keyword_Gain, gain_, false, pAct));
		RETURN_ON_MM_ERROR(SetPropertyLimits(MM::g_Keyword_Gain, gainMin, gainMax));
	}

	// Settings not exposed as properties:
	// - camera buffering on: the camera's default, and the state in which color
	//   images were correct (forcing it off coincided with wrongly formatted and
	//   striped images). The SDK header recommends it to minimize image delays.
	// - averaging left at the camera's default.
	// - no frame delay: acquisition intervals are handled by Micro-Manager.
	// The resulting state is logged for diagnosis.
	status = McammSetCameraBuffering(deviceIdx_, true);
	if (status != MCAM_NO_ERROR)
		LogMessage("Could not enable camera buffering; error " + std::to_string(status));
	bool buffering = false;
	BOOL hasAveraging = FALSE, averaging = FALSE;
	std::string state = "Camera settings: buffering ";
	state += McammGetCurrentCameraBuffering(deviceIdx_, &buffering) == MCAM_NO_ERROR ? (buffering ? "on" : "off") : "unknown";
	if (MCammHasAveraging(deviceIdx_, &hasAveraging) == MCAM_NO_ERROR && hasAveraging)
		state += McammIsAveragingEnabled(deviceIdx_, &averaging) == MCAM_NO_ERROR ? (averaging ? ", averaging on" : ", averaging off") : ", averaging unknown";
	LogMessage(state, false);
	RETURN_ON_MCAM_ERROR(McammSetFrameDelay(deviceIdx_, 0));

	// White balance and color processing (color cameras only)
	if (mcamInfo_.Type == mcamRGB)
	{
		RETURN_ON_MM_ERROR(CreateWhiteBalanceProperties());
		RETURN_ON_MM_ERROR(CreateColorProcessingProperties());
		SelectHighColorQuality();
	}

	///// READ ONLY PROPERTIES /////

	// Camera temperature
	pAct = new CPropertyAction(this, &AxioCam::OnTemp);
	RETURN_ON_MM_ERROR(CreateFloatProperty(MM::g_Keyword_CCDTemperature, 0, true, pAct));

	// Readout time
	pAct = new CPropertyAction(this, &AxioCam::OnReadoutTime);
	RETURN_ON_MM_ERROR(CreateFloatProperty(MM::g_Keyword_ReadoutTime, 0, true, pAct));

	// After startup the camera reports the configured pixel type but keeps
	// delivering its power-on format (14 bit mono) until the type really changes
	RETURN_ON_MM_ERROR(ForceBitsPerPixel(bitsPerPixel_));

	RETURN_ON_MM_ERROR(UpdateImageSize());

	// Synchronize all properties
	// --------------------------
	return UpdateStatus();
}

int AxioCam::CreateWhiteBalanceProperties()
{
	RETURN_ON_MCAM_ERROR(McammGetCurrentWhiteBalance(deviceIdx_, &wbR_, &wbG_, &wbB_));

	CPropertyAction* pAct = new CPropertyAction(this, &AxioCam::OnWhiteBalancePreset);
	RETURN_ON_MM_ERROR(CreateStringProperty(g_WBPreset, g_WBCustom, false, pAct));
	AddAllowedValue(g_WBPreset, g_WBCustom);
	AddAllowedValue(g_WBPreset, g_WB3200K);
	AddAllowedValue(g_WBPreset, g_WB5500K);

	pAct = new CPropertyAction(this, &AxioCam::OnWhiteBalanceAuto);
	RETURN_ON_MM_ERROR(CreateStringProperty(g_WBAuto, g_WBAutoIdle, false, pAct));
	AddAllowedValue(g_WBAuto, g_WBAutoIdle);
	AddAllowedValue(g_WBAuto, g_WBAutoRun);

	pAct = new CPropertyAction(this, &AxioCam::OnWhiteBalanceRed);
	RETURN_ON_MM_ERROR(CreateFloatProperty(g_WBRed, wbR_, false, pAct));
	pAct = new CPropertyAction(this, &AxioCam::OnWhiteBalanceGreen);
	RETURN_ON_MM_ERROR(CreateFloatProperty(g_WBGreen, wbG_, false, pAct));
	pAct = new CPropertyAction(this, &AxioCam::OnWhiteBalanceBlue);
	RETURN_ON_MM_ERROR(CreateFloatProperty(g_WBBlue, wbB_, false, pAct));
	return DEVICE_OK;
}

int AxioCam::CreateColorProcessingProperties()
{
	// Color processing transforms raw sensor RGB into sRGB. On by default for
	// accurate color; Off gives the raw sensor color.
	long status = McammEnableColorProcessing(deviceIdx_, TRUE);
	if (status != MCAM_NO_ERROR)
		LogMessage("Could not enable color processing; error " + std::to_string(status));
	BOOL enabled = FALSE;
	RETURN_ON_MCAM_ERROR(McammIsColorProcessingEnabled(deviceIdx_, &enabled));
	colorProcessing_ = enabled != FALSE;
	CPropertyAction* pAct = new CPropertyAction(this, &AxioCam::OnColorProcessing);
	RETURN_ON_MM_ERROR(CreateStringProperty(g_ColorProcessing, colorProcessing_ ? g_On : g_Off, false, pAct));
	AddAllowedValue(g_ColorProcessing, g_Off);
	AddAllowedValue(g_ColorProcessing, g_On);
	return DEVICE_OK;
}

/*
 * Make the camera actually deliver bpp. Setting the value it already reports
 * may be ignored, so switch to another supported format first (preferring one
 * of the same kind, color or mono), then to bpp.
 */
int AxioCam::ForceBitsPerPixel(long bpp)
{
	const long colorFirst[] = { 24, 36, 42, 8, 12, 14 };
	const long monoFirst[] = { 8, 12, 14, 24, 36, 42 };
	for (long other : IsColorBpp(bpp) ? colorFirst : monoFirst)
	{
		BOOL has = FALSE;
		if (other != bpp && McammHasBitsPerPixel(deviceIdx_, other, &has) == MCAM_NO_ERROR && has)
		{
			long status = McammSetBitsPerPixel(deviceIdx_, other);
			if (status != MCAM_NO_ERROR)
				LogMessage("Could not switch to " + std::to_string(other) + " bpp; error " + std::to_string(status));
			break;
		}
	}
	RETURN_ON_MCAM_ERROR(McammSetBitsPerPixel(deviceIdx_, bpp));
	return DEVICE_OK;
}

/*
 * Color cameras use the resolution index to select demosaicing quality
 * (0 = low, 1 = high). Always use high quality, as the Zeiss samples do.
 */
void AxioCam::SelectHighColorQuality()
{
	if (McammGetNumberOfResolutions(deviceIdx_) < 2)
		return;

	long status = McammSetResolution(deviceIdx_, 1);
	if (status != MCAM_NO_ERROR)
		LogMessage("Could not select high quality color; error " + std::to_string(status));
}

int AxioCam::SetAllowedBinning()
{
	std::vector<std::string> binValues;
	for (long bin = 1; bin <= MAX_BINNING; bin++)
	{
		BOOL hasBinning = FALSE;
		RETURN_ON_MCAM_ERROR(McammHasBinning(deviceIdx_, bin, &hasBinning));
		if (hasBinning)
			binValues.push_back(std::to_string(bin));
	}
	return SetAllowedValues(MM::g_Keyword_Binning, binValues);
}

int AxioCam::SetAllowedBPP()
{
	std::vector<std::string> bppValues;
	for (long bpp : {8, 12, 14, 24, 36, 42})
	{
		BOOL hasBPP = FALSE;
		RETURN_ON_MCAM_ERROR(McammHasBitsPerPixel(deviceIdx_, bpp, &hasBPP));
		if (hasBPP)
			bppValues.push_back(GetPixelType(bpp));
	}
	return SetAllowedValues(MM::g_Keyword_PixelType, bppValues);
}

const char* AxioCam::GetPixelType(long bpp) const
{
	switch (bpp)
	{
	case 8: return MM::g_Keyword_PixelType_GRAY8;
	case 12: return g_PixelType_GRAY12;
	case 14: return g_PixelType_GRAY14;
	case 24: return g_PixelType_RGB24;
	case 36: return g_PixelType_RGB36;
	case 42: return g_PixelType_RGB42;
	default: return MM::g_Keyword_PixelType_Unknown;
	}
}

long AxioCam::GetBitsPerPixel(const char* pixelType) const
{
	if (strcmp(pixelType, MM::g_Keyword_PixelType_GRAY8) == 0)
		return 8;
	else if (strcmp(pixelType, g_PixelType_GRAY12) == 0)
		return 12;
	else if (strcmp(pixelType, g_PixelType_GRAY14) == 0)
		return 14;
	else if (strcmp(pixelType, g_PixelType_RGB24) == 0)
		return 24;
	else if (strcmp(pixelType, g_PixelType_RGB36) == 0)
		return 36;
	else if (strcmp(pixelType, g_PixelType_RGB42) == 0)
		return 42;
	else
		return 0;
}

bool AxioCam::IsColorBpp(long bpp) const
{
	return bpp == MCAM_BPP_COLOR_8 || bpp == MCAM_BPP_COLOR_12 || bpp == MCAM_BPP_COLOR;
}

int AxioCam::OnBinning(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }

		long binSize;
		pProp->Get(binSize);
		RETURN_ON_MCAM_ERROR(McammSetBinning(deviceIdx_, binSize));
		RETURN_ON_MCAM_ERROR(McammGetCurrentBinning(deviceIdx_, &binning_));
		return UpdateImageSize();
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(binning_);
	}
	return DEVICE_OK;
}

int AxioCam::OnPixelType(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }

		std::string val;
		pProp->Get(val);
		long bpp = GetBitsPerPixel(val.c_str());
		if (bpp == 0) { return DEVICE_INVALID_PROPERTY_VALUE; }
		RETURN_ON_MCAM_ERROR(McammSetBitsPerPixel(deviceIdx_, bpp));
		return UpdateImageSize();
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(GetPixelType(bitsPerPixel_));
	}
	return DEVICE_OK;
}

int AxioCam::OnExposure(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		double exp_in_ms;
		pProp->Get(exp_in_ms);
		long exposure = static_cast<long>(std::lround(exp_in_ms * 1000.0)); // Convert ms to us
		RETURN_ON_MCAM_ERROR(McammSetExposure(deviceIdx_, exposure));
		RETURN_ON_MCAM_ERROR(McammGetCurrentExposure(deviceIdx_, &exposureUs_));
		OnExposureChanged(exposureUs_ / 1000.0);
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(exposureUs_ / 1000.0); // Convert us to ms
	}
	return DEVICE_OK;
}

int AxioCam::OnGain(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		long gain;
		pProp->Get(gain);
		RETURN_ON_MCAM_ERROR(McammWriteAnalogGain(deviceIdx_, gain));
		RETURN_ON_MCAM_ERROR(McammReadAnalogGain(deviceIdx_, &gain_));
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(gain_);
	}
	return DEVICE_OK;
}

int AxioCam::SetWhiteBalance(double r, double g, double b)
{
	if (r <= 0 || g <= 0 || b <= 0) { return DEVICE_INVALID_PROPERTY_VALUE; }
	RETURN_ON_MCAM_ERROR(McammSetWhiteBalance(deviceIdx_, r, g, b));
	RETURN_ON_MCAM_ERROR(McammGetCurrentWhiteBalance(deviceIdx_, &wbR_, &wbG_, &wbB_));
	return RefreshLiveProcessing();
}

int AxioCam::OnWhiteBalancePreset(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		std::string val;
		pProp->Get(val);
		if (val == g_WBCustom) { return DEVICE_OK; }

		MCammColorTemperature temp = (val == g_WB3200K) ? mcamm3200k : mcamm5500k;
		RETURN_ON_MCAM_ERROR(McammSetPredefinedWhiteBalance(deviceIdx_, temp));
		RETURN_ON_MCAM_ERROR(McammGetCurrentWhiteBalance(deviceIdx_, &wbR_, &wbG_, &wbB_));
		OnPropertyChanged(g_WBRed, CDeviceUtils::ConvertToString(wbR_));
		OnPropertyChanged(g_WBGreen, CDeviceUtils::ConvertToString(wbG_));
		OnPropertyChanged(g_WBBlue, CDeviceUtils::ConvertToString(wbB_));
		return RefreshLiveProcessing();
	}
	else if (eAct == MM::BeforeGet)
	{
		MCammColorTemperature temp = mcammCustomWhitePoint;
		double r, g, b;
		if (McammGetCurrentPredefinedWhiteBalance(deviceIdx_, &temp, &r, &g, &b) != MCAM_NO_ERROR)
			temp = mcammCustomWhitePoint;
		pProp->Set(temp == mcamm3200k ? g_WB3200K : temp == mcamm5500k ? g_WB5500K : g_WBCustom);
	}
	return DEVICE_OK;
}

/*
 * One-push white balance: snaps an image of a neutral (white/gray) field and
 * passes the mean color of the central region to McammSetImageWhiteBalance,
 * like the "pick white" function of the Zeiss MCam sample.
 */
int AxioCam::OnWhiteBalanceAuto(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		std::string val;
		pProp->Get(val);
		if (val != g_WBAutoRun) { return DEVICE_OK; }
		pProp->Set(g_WBAutoIdle);

		if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }
		if (!IsColorBpp(bitsPerPixel_)) { return DEVICE_INVALID_PROPERTY_VALUE; }

		// Never compute white balance from a transfer-corrupted frame: retake it,
		// and leave the coefficients unchanged if no clean frame is obtained
		std::vector<unsigned short> buffer(static_cast<size_t>(snapAllocShorts_));
		const int maxAttempts = 3;
		std::string reason;
		bool clean = false;
		for (int attempt = 1; attempt <= maxAttempts && !clean; ++attempt)
		{
			RETURN_ON_MCAM_ERROR(McammAcquisitionEx(deviceIdx_, buffer.data(), snapAllocShorts_, nullptr, nullptr));
			clean = !HasTransferErrors(buffer.data(), reason);
			if (!clean)
				LogMessage("Auto white balance: transfer errors (" + reason + "), attempt " + std::to_string(attempt) +
					" of " + std::to_string(maxAttempts) + (attempt < maxAttempts ? "; retaking" : "; not applied"), false);
		}
		if (!clean) { return MMCAM_IMAGE_ERROR; }

		const IMAGE_HEADER* header = reinterpret_cast<const IMAGE_HEADER*>(buffer.data());
		const unsigned char* src = reinterpret_cast<const unsigned char*>(buffer.data()) + header->headerSize;
		const long srcBpp = SourceBpp(header);
		if (!IsColorBpp(srcBpp))
		{
			LogMessage("Auto white balance: camera delivered a mono image (" + std::to_string(srcBpp) + " bpp); not applied", false);
			return DEVICE_ERR;
		}
		const bool eightBit = srcBpp == MCAM_BPP_COLOR_8;
		const size_t bytes = static_cast<size_t>(imgWidth_) * imgHeight_ * 3 * (eightBit ? 1 : 2);
		if (header->headerSize > buffer.size() * 2 || buffer.size() * 2 - header->headerSize < bytes)
			return ERR_IMAGE_BUFFER_TOO_SMALL;

		// Mean B, G, R over the central half of the image, skipping saturated pixels
		const unsigned maxValue = eightBit ? 255u : ((1u << (srcBpp / 3)) - 1);
		double sum[3] = { 0, 0, 0 };
		size_t count = 0;
		for (unsigned y = imgHeight_ / 4; y < imgHeight_ * 3 / 4; ++y)
		{
			for (unsigned x = imgWidth_ / 4; x < imgWidth_ * 3 / 4; ++x)
			{
				size_t k = (static_cast<size_t>(y) * imgWidth_ + x) * 3;
				unsigned v[3];
				for (int c = 0; c < 3; ++c)
					v[c] = eightBit ? src[k + c] : reinterpret_cast<const uint16_t*>(src)[k + c];
				if (v[0] >= maxValue || v[1] >= maxValue || v[2] >= maxValue)
					continue;
				for (int c = 0; c < 3; ++c)
					sum[c] += v[c];
				++count;
			}
		}
		if (count == 0)
		{
			LogMessage("Auto white balance: image center is saturated; reduce exposure and retry", false);
			return DEVICE_ERR;
		}

		double b = sum[0] / count, g = sum[1] / count, r = sum[2] / count;
		LogMessage("Auto white balance from mean R/G/B " + std::to_string(r) + "/" + std::to_string(g) + "/" + std::to_string(b), false);
		if (r <= 0 || g <= 0 || b <= 0) { return DEVICE_ERR; }
		RETURN_ON_MCAM_ERROR(McammSetImageWhiteBalance(deviceIdx_, r, g, b));
		RETURN_ON_MCAM_ERROR(McammGetCurrentWhiteBalance(deviceIdx_, &wbR_, &wbG_, &wbB_));
		OnPropertyChanged(g_WBRed, CDeviceUtils::ConvertToString(wbR_));
		OnPropertyChanged(g_WBGreen, CDeviceUtils::ConvertToString(wbG_));
		OnPropertyChanged(g_WBBlue, CDeviceUtils::ConvertToString(wbB_));
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(g_WBAutoIdle);
	}
	return DEVICE_OK;
}

int AxioCam::OnWhiteBalanceRed(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		double r;
		pProp->Get(r);
		return SetWhiteBalance(r, wbG_, wbB_);
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(wbR_);
	}
	return DEVICE_OK;
}

int AxioCam::OnWhiteBalanceGreen(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		double g;
		pProp->Get(g);
		return SetWhiteBalance(wbR_, g, wbB_);
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(wbG_);
	}
	return DEVICE_OK;
}

int AxioCam::OnWhiteBalanceBlue(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		double b;
		pProp->Get(b);
		return SetWhiteBalance(wbR_, wbG_, b);
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(wbB_);
	}
	return DEVICE_OK;
}

int AxioCam::OnColorProcessing(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::AfterSet)
	{
		std::string val;
		pProp->Get(val);
		RETURN_ON_MCAM_ERROR(McammEnableColorProcessing(deviceIdx_, val == g_On ? TRUE : FALSE));
		BOOL enabled = FALSE;
		RETURN_ON_MCAM_ERROR(McammIsColorProcessingEnabled(deviceIdx_, &enabled));
		colorProcessing_ = enabled != FALSE;
		return RefreshLiveProcessing();
	}
	else if (eAct == MM::BeforeGet)
	{
		pProp->Set(colorProcessing_ ? g_On : g_Off);
	}
	return DEVICE_OK;
}

int AxioCam::OnTemp(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::BeforeGet)
	{
		float temp;
		RETURN_ON_MCAM_ERROR(McammGetCurrentSensorTemperature(deviceIdx_, &temp));
		pProp->Set(static_cast<double>(temp));
	}
	return DEVICE_OK;
}

int AxioCam::OnReadoutTime(MM::PropertyBase* pProp, MM::ActionType eAct)
{
	if (eAct == MM::BeforeGet)
	{
		unsigned long readoutUs = 0;
		RETURN_ON_MCAM_ERROR(McammGetCurrentReadouttime(deviceIdx_, &readoutUs));
		pProp->Set(readoutUs / 1000.0); // Convert us to ms
	}
	return DEVICE_OK;
}

/*
 * Refresh image geometry from the SDK. Must be called after any change to
 * binning, ROI or bits per pixel.
 */
int AxioCam::UpdateImageSize()
{
	long width = 0, height = 0;
	RETURN_ON_MCAM_ERROR(McammGetCurrentDataSize(deviceIdx_, &width, &height));
	RETURN_ON_MCAM_ERROR(McammGetCurrentBitsPerPixelEx(deviceIdx_, &bitsPerPixel_));
	long imageBytes = 0;   // processed image incl. header
	RETURN_ON_MCAM_ERROR(McammGetCurrentImageDataSize(deviceIdx_, &imageBytes));
	RETURN_ON_MCAM_ERROR(McammGetImageDataAllocationSize(deviceIdx_, &snapAllocShorts_));
	snapAllocShorts_ = (std::max)(snapAllocShorts_, (imageBytes + 1) / 2);

	switch (bitsPerPixel_)
	{
	case MCAM_BPP_MONO_8: imgBytesPerPixel_ = 1; break;
	case MCAM_BPP_MONO_12:
	case MCAM_BPP_MONO:
	case 16: imgBytesPerPixel_ = 2; break;
	// Micro-Manager Studio only displays 8 bit per channel color (RGB32, BGRA), so
	// 12/14 bit color is scaled down to 8 bit in ConvertImage
	case MCAM_BPP_COLOR_8:
	case MCAM_BPP_COLOR_12:
	case MCAM_BPP_COLOR: imgBytesPerPixel_ = 4; break;
	default: return ERR_UNSUPPORTED_PIXEL_FORMAT;
	}

	imgWidth_ = static_cast<unsigned>(width);
	imgHeight_ = static_cast<unsigned>(height);
	img_.Resize(imgWidth_, imgHeight_, imgBytesPerPixel_);
	return DEVICE_OK;
}

/*
 * Bits per pixel of the data actually in an image, read from its header the way
 * the Zeiss MCam sample does. The camera can deliver a different format than
 * McammGetCurrentBitsPerPixelEx reports (e.g. 12 bit mono while set to RGB36).
 * Falls back to the configured format if the header value is not recognized.
 */
long AxioCam::SourceBpp(const IMAGE_HEADER* header) const
{
	switch (header->bitsPerPixel)
	{
	case MCAM_BPP_MONO_8: case MCAM_BPP_MONO_12: case MCAM_BPP_MONO: case 16:
	case MCAM_BPP_COLOR_8: case MCAM_BPP_COLOR_12: case MCAM_BPP_COLOR:
		return static_cast<long>(header->bitsPerPixel);
	default:
		return bitsPerPixel_;
	}
}

/*
 * Strip the IMAGE_HEADER from a processed SDK image and convert it to the
 * Micro-Manager pixel layout. Color data from the SDK is packed BGR, which is
 * expanded to BGRA as Micro-Manager expects. If the image is in a different
 * format than the one Micro-Manager was told about, it is converted to it.
 */
int AxioCam::ConvertImage(const unsigned short* imageWithHeader, size_t bufferBytes, ImgBuffer& dest) const
{
	if (bufferBytes < sizeof(IMAGE_HEADER)) { return ERR_IMAGE_BUFFER_TOO_SMALL; }

	const IMAGE_HEADER* header = reinterpret_cast<const IMAGE_HEADER*>(imageWithHeader);
	const unsigned char* src = reinterpret_cast<const unsigned char*>(imageWithHeader) + header->headerSize;

	const long srcBpp = SourceBpp(header);
	const size_t nPixels = static_cast<size_t>(imgWidth_) * imgHeight_;
	const bool color = IsColorBpp(srcBpp);
	const size_t srcBytesPerSample = (srcBpp == MCAM_BPP_MONO_8 || srcBpp == MCAM_BPP_COLOR_8) ? 1 : 2;
	const size_t srcBytes = nPixels * srcBytesPerSample * (color ? 3 : 1);
	if (header->headerSize > bufferBytes || bufferBytes - header->headerSize < srcBytes)
		return ERR_IMAGE_BUFFER_TOO_SMALL;

	if (dest.Width() != imgWidth_ || dest.Height() != imgHeight_ || dest.Depth() != imgBytesPerPixel_)
		dest.Resize(imgWidth_, imgHeight_, imgBytesPerPixel_);
	unsigned char* dst = dest.GetPixelsRW();

	if (srcBpp != bitsPerPixel_)
	{
		if (lastMismatchBpp_ != srcBpp)
		{
			lastMismatchBpp_ = srcBpp;
			LogMessage("Camera delivered " + std::to_string(srcBpp) + " bpp while set to " +
				std::to_string(bitsPerPixel_) + " bpp (image #" + std::to_string(header->imageNumber) +
				"); converting", false);
		}
		ConvertMismatched(src, srcBpp, dst);
		return DEVICE_OK;
	}
	lastMismatchBpp_ = 0;

	if (!color)
	{
		memcpy(dst, src, srcBytes);
	}
	else if (srcBytesPerSample == 1)
	{
		for (size_t i = 0; i < nPixels; ++i)
		{
			dst[4 * i + 0] = src[3 * i + 0];
			dst[4 * i + 1] = src[3 * i + 1];
			dst[4 * i + 2] = src[3 * i + 2];
			dst[4 * i + 3] = 0;
		}
	}
	else
	{
		// 12 or 14 bit per channel -> 8 bit per channel
		const unsigned shift = static_cast<unsigned>(bitsPerPixel_ / 3) - 8;
		const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
		for (size_t i = 0; i < nPixels; ++i)
		{
			for (size_t c = 0; c < 3; ++c)
			{
				unsigned v = s[3 * i + c] >> shift;
				dst[4 * i + c] = static_cast<unsigned char>(v > 255 ? 255 : v);
			}
			dst[4 * i + 3] = 0;
		}
	}
	return DEVICE_OK;
}

/*
 * Slow path for an image whose format differs from the configured one: each
 * pixel is rescaled from the source bit depth to the destination bit depth;
 * mono becomes gray RGB, and color becomes the mean of its channels.
 */
void AxioCam::ConvertMismatched(const unsigned char* src, long srcBpp, unsigned char* dst) const
{
	const size_t nPixels = static_cast<size_t>(imgWidth_) * imgHeight_;
	const bool srcColor = IsColorBpp(srcBpp);
	const bool src8 = srcBpp == MCAM_BPP_MONO_8 || srcBpp == MCAM_BPP_COLOR_8;
	const unsigned srcBits = src8 ? 8 : static_cast<unsigned>(srcColor ? srcBpp / 3 : srcBpp);
	const bool dstColor = IsColorBpp(bitsPerPixel_);
	const unsigned dstBits = GetBitDepth();
	const unsigned dstMax = (1u << dstBits) - 1;
	const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);

	auto sample = [&](size_t k) -> unsigned {
		unsigned v = src8 ? src[k] : src16[k];
		v = srcBits >= dstBits ? v >> (srcBits - dstBits) : v << (dstBits - srcBits);
		return v > dstMax ? dstMax : v;
	};

	for (size_t i = 0; i < nPixels; ++i)
	{
		unsigned bgr[3];
		if (srcColor)
		{
			for (size_t c = 0; c < 3; ++c)
				bgr[c] = sample(3 * i + c);
		}
		else
		{
			bgr[0] = bgr[1] = bgr[2] = sample(i);
		}

		if (dstColor)
		{
			for (size_t c = 0; c < 3; ++c)
				dst[4 * i + c] = static_cast<unsigned char>(bgr[c]);
			dst[4 * i + 3] = 0;
		}
		else
		{
			unsigned gray = (bgr[0] + bgr[1] + bgr[2]) / 3;
			if (imgBytesPerPixel_ == 1)
				dst[i] = static_cast<unsigned char>(gray);
			else
				reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(gray);
		}
	}
}

int AxioCam::Shutdown()
{
	if (!initialized_) { return DEVICE_OK; }

	StopSequenceAcquisition();
	McammClose(deviceIdx_);

	initialized_ = false;
	return DEVICE_OK;
}

bool AxioCam::Busy()
{
	return false;
}

unsigned AxioCam::GetNumberOfComponents() const
{
	return IsColorBpp(bitsPerPixel_) ? 4 : 1;
}

const unsigned char* AxioCam::GetImageBuffer()
{
	return img_.GetPixels();
}

unsigned AxioCam::GetImageWidth() const
{
	return img_.Width();
}

unsigned AxioCam::GetImageHeight() const
{
	return img_.Height();
}

unsigned AxioCam::GetImageBytesPerPixel() const
{
	return img_.Depth();
}

unsigned AxioCam::GetBitDepth() const
{
	if (IsColorBpp(bitsPerPixel_))
		return 8; // color is always delivered as RGB32, see UpdateImageSize
	return static_cast<unsigned>(bitsPerPixel_);
}

long AxioCam::GetImageBufferSize() const
{
	return GetImageWidth() * GetImageHeight() * GetImageBytesPerPixel();
}

double AxioCam::GetExposure() const
{
	return exposureUs_ / 1000.0; // Convert us to ms
}

void AxioCam::SetExposure(double exp)
{
	if (SetProperty(MM::g_Keyword_Exposure, CDeviceUtils::ConvertToString(exp)) != DEVICE_OK)
		LogMessage("Failed to set exposure.");
}

int AxioCam::GetBinning() const
{
	return static_cast<int>(binning_);
}

int AxioCam::SetBinning(int binSize)
{
	return SetProperty(MM::g_Keyword_Binning, CDeviceUtils::ConvertToString(binSize));
}

/*
 * The SDK frame (ROI) is in unbinned sensor coordinates with top-left origin;
 * Micro-Manager ROIs are in binned image pixels.
 */
int AxioCam::GetROI(unsigned& x, unsigned& y, unsigned& xSize, unsigned& ySize)
{
	RECT frame;
	RETURN_ON_MCAM_ERROR(McammGetCurrentFrameSize(deviceIdx_, &frame));

	long bin = binning_ > 0 ? binning_ : 1;
	x = static_cast<unsigned>(frame.left / bin);
	y = static_cast<unsigned>(frame.top / bin);
	xSize = imgWidth_;
	ySize = imgHeight_;
	return DEVICE_OK;
}

int AxioCam::SetROI(unsigned x, unsigned y, unsigned xSize, unsigned ySize)
{
	if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }
	if (xSize == 0 && ySize == 0) { return ClearROI(); }

	long bin = binning_ > 0 ? binning_ : 1;
	RECT frame;
	frame.left = static_cast<long>(x) * bin;
	frame.top = static_cast<long>(y) * bin;
	frame.right = static_cast<long>(x + xSize) * bin;
	frame.bottom = static_cast<long>(y + ySize) * bin;

	// The camera snaps the ROI to the closest valid frame; UpdateImageSize reads back the result
	RETURN_ON_MCAM_ERROR(McammSetFrameSize(deviceIdx_, &frame));
	return UpdateImageSize();
}

int AxioCam::ClearROI()
{
	if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }

	RETURN_ON_MCAM_ERROR(McammSetFrameSize(deviceIdx_, nullptr)); // NULL = full frame
	return UpdateImageSize();
}

int AxioCam::IsExposureSequenceable(bool& isSequenceable) const
{
	isSequenceable = true;
	return DEVICE_OK;
}

int AxioCam::GetExposureSequenceMaxLength(long& nrEvents) const
{
	nrEvents = MAX_SEQUENCE_LENGTH;
	return DEVICE_OK;
}

/*
 * Arms the exposure sequence; the core starts the sequence acquisition itself.
 */
int AxioCam::StartExposureSequence()
{
	return SendExposureSequence();
}

int AxioCam::StopExposureSequence()
{
	// Per the SDK docs, reset the sequence length to 1 for subsequent acquisitions
	unsigned long exposure = static_cast<unsigned long>(exposureUs_);
	RETURN_ON_MCAM_ERROR(McammSetExposureSequence(deviceIdx_, 1, &exposure));
	return DEVICE_OK;
}

int AxioCam::ClearExposureSequence()
{
	expSequence_.clear();
	return DEVICE_OK;
}

int AxioCam::AddToExposureSequence(double exposureTime_ms)
{
	if (expSequence_.size() >= MAX_SEQUENCE_LENGTH) { return ERR_EXPOSURE_SEQUENCE_TOO_LONG; }
	expSequence_.push_back(static_cast<unsigned long>(std::lround(exposureTime_ms * 1000.0)));
	return DEVICE_OK;
}

int AxioCam::SendExposureSequence() const
{
	if (expSequence_.empty()) { return ERR_EXPOSURE_SEQUENCE_EMPTY; }
	if (expSequence_.size() > MAX_SEQUENCE_LENGTH) { return ERR_EXPOSURE_SEQUENCE_TOO_LONG; }

	// McammSetExposureSequence does not modify the data
	unsigned long* sequence = const_cast<unsigned long*>(expSequence_.data());
	RETURN_ON_MCAM_ERROR(McammSetExposureSequence(deviceIdx_, static_cast<long>(expSequence_.size()), sequence));
	return DEVICE_OK;
}

bool AxioCam::IsCapturing()
{
	return !thd_->IsStopped();
}

int AxioCam::SnapImage()
{
	if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }

	snapBuffer_.resize(static_cast<size_t>(snapAllocShorts_));
	const size_t bufferBytes = snapBuffer_.size() * sizeof(unsigned short);

	// Retake an unusable frame: one with transfer errors, or one still in the
	// previous format after a format change (e.g. 14 bit mono while set to RGB36)
	const int maxAttempts = 3;
	for (int attempt = 1; attempt <= maxAttempts; ++attempt)
	{
		RETURN_ON_MCAM_ERROR(McammAcquisitionEx(deviceIdx_, snapBuffer_.data(), snapAllocShorts_, nullptr, nullptr));
		LogImageHeader(snapBuffer_.data());

		std::string reason;
		const long srcBpp = SourceBpp(reinterpret_cast<const IMAGE_HEADER*>(snapBuffer_.data()));
		if (srcBpp != bitsPerPixel_)
			reason = "delivered " + std::to_string(srcBpp) + " bpp, set to " + std::to_string(bitsPerPixel_);
		else if (!HasTransferErrors(snapBuffer_.data(), reason))
			break;
		LogMessage("Snap: unusable frame (" + reason + "), attempt " + std::to_string(attempt) +
			" of " + std::to_string(maxAttempts) + (attempt < maxAttempts ? "; retaking" : "; giving up"), false);
	}
	std::string reason;
	if (HasTransferErrors(snapBuffer_.data(), reason))
		return MMCAM_IMAGE_ERROR;
	return ConvertImage(snapBuffer_.data(), bufferBytes, img_);
}

/*
 * True if the camera reported transfer (sync) errors for the image.
 */
bool AxioCam::HasTransferErrors(const unsigned short* imageWithHeader, std::string& reason) const
{
	const IMAGE_HEADER* header = reinterpret_cast<const IMAGE_HEADER*>(imageWithHeader);
	if (header->syncErrorCount == 0)
		return false;
	reason = std::to_string(header->syncErrorCount) + " sync error(s), lines " +
		std::to_string(header->firstSyncErrorLine) + "-" + std::to_string(header->lastSyncErrorLine);
	return true;
}

/*
 * Names of the IMAGE_HEADER imageProcessing flags (MCAM_IP_*), i.e. which
 * processing steps the SDK applied to an image.
 */
std::string AxioCam::DescribeProcessingFlags(unsigned flags)
{
	static const std::pair<unsigned, const char*> names[] = {
		{ MCAM_IP_MIRRORED, "mirrored" }, { MCAM_IP_DEINTERLACED, "deinterlaced" },
		{ MCAM_IP_SWBINNED, "sw-binned" }, { MCAM_IP_TILESADJUSTED, "tiles-adjusted" },
		{ MCAM_IP_BLACKREFAPPLIED, "black-ref" }, { MCAM_IP_WHITEREFAPPLIED, "white-ref" },
		{ MCAM_IP_BLEMISHESCORRECTED, "blemishes-corrected" }, { MCAM_IP_DEMOSAICED_LOWQ, "demosaic-low" },
		{ MCAM_IP_DEMOSAICED_MEDIUMQ, "demosaic-medium" }, { MCAM_IP_DEMOSAICED_HIGHQ, "demosaic-high" },
		{ MCAM_IP_COLORMATRIXAPPLIED, "color-matrix" }, { MCAM_IP_TOMONOCONVERTED, "to-mono" },
		{ MCAM_IP_COLORSUBSAMPLED, "color-subsampled" }, { MCAM_IP_COLORBINNED, "color-binned" },
		{ MCAM_IP_BLEMISHESFILTERED, "blemishes-filtered" }, { MCAM_IP_IP_PREPROCESSED, "preprocessed" },
	};
	std::string out;
	for (const auto& n : names)
	{
		if (flags & n.first)
			out += (out.empty() ? "" : " ") + std::string(n.second);
	}
	return out.empty() ? "none" : out;
}

/*
 * Debug log: the format and processing of a snapped image, from its header.
 */
void AxioCam::LogImageHeader(const unsigned short* imageWithHeader)
{
	const IMAGE_HEADER* header = reinterpret_cast<const IMAGE_HEADER*>(imageWithHeader);
	LogMessage("Snap: " + std::to_string(imgWidth_) + "x" + std::to_string(imgHeight_) +
		", set to " + std::to_string(bitsPerPixel_) + " bpp, delivered " + std::to_string(header->bitsPerPixel) +
		" bpp, exposure " + std::to_string(header->exposureTime) + " us, image #" +
		std::to_string(header->imageNumber) + ", sync errors " + std::to_string(header->syncErrorCount) +
		", processing [" + DescribeProcessingFlags(header->imageProcessing) + "]", true);
}

int AxioCam::StartSequenceAcquisition(double interval_ms)
{
	return StartSequenceAcquisition(LONG_MAX, interval_ms, false);
}

/*
 * interval_ms is not used: the camera runs as fast as exposure and readout allow.
 */
int AxioCam::StartSequenceAcquisition(long numImages, double /*interval_ms*/, bool stopOnOverflow)
{
	if (IsCapturing()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }
	// Called from a core callback on the worker thread (e.g. from AcqFinished):
	// the previous run is still finishing and cannot be joined from here
	if (thd_->OnWorkerThread()) { return DEVICE_CAMERA_BUSY_ACQUIRING; }
	// Let the previous worker, including its AcqFinished callback, exit before
	// the core and the SDK are prepared for the new acquisition
	thd_->Join();

	RETURN_ON_MM_ERROR(GetCoreCallback()->PrepareForAcq(this));
	RETURN_ON_MM_ERROR(UpdateImageSize());

	// Each pool buffer holds one processed image including its header
	size_t bufferShorts = static_cast<size_t>(snapAllocShorts_);
	{
		std::lock_guard<std::mutex> lock(poolMutex_);
		bufferPool_.assign(NUM_BUFFERS, std::vector<unsigned short>(bufferShorts));
		poolAcqTime_.assign(NUM_BUFFERS, MM::MMTime());
		poolSdkFrameTime_.assign(NUM_BUFFERS, 0);
		freeBuffers_.clear();
		filledBuffers_.clear();
		poolOverflow_ = false;
		for (int i = 0; i < NUM_BUFFERS; ++i)
			freeBuffers_.push_back(i);
	}
	seqImg_.Resize(imgWidth_, imgHeight_, imgBytesPerPixel_);

	stopOnOverflow_ = stopOnOverflow;
	imagesInserted_ = 0;
	lastBufferNumber_ = -1;
	sdkTimeBaseValid_ = false;
	framesDropped_ = 0;
	framesReceived_ = 0;

	// For a finite sequence let the camera stop by itself after numImages frames
	bool finite = numImages > 0 && numImages < LONG_MAX;
	long status = McammEnableMultiShot(deviceIdx_, finite, finite ? numImages : 0);
	if (status != MCAM_NO_ERROR)
		LogMessage("McammEnableMultiShot failed, error " + std::to_string(status) + "; stopping by image count instead");

	// The IP context captures the current settings and is needed to process the raw frames
	unsigned long contextBytes = 0, rawImageBytes = 0;
	sequenceStartTime_ = GetCurrentMMTime();
	status = McammGetIPInfo(deviceIdx_, &ipContext_, &contextBytes, ContinuousShotCallback, &rawImageBytes);
	if (status == MCAM_NO_ERROR)
		status = McammStartContinuousAcquisition(deviceIdx_, THREAD_PRIORITY_HIGHEST, this);
	if (status != MCAM_NO_ERROR)
	{
		McammEnableMultiShot(deviceIdx_, false, 0);
		GetCoreCallback()->AcqFinished(this, McamToMM(status));
		LogMessage("Failed to start continuous acquisition, error " + std::to_string(status));
		return McamToMM(status);
	}

	LogMessage("Sequence started: " + std::to_string(imgWidth_) + "x" + std::to_string(imgHeight_) +
		", " + std::to_string(bitsPerPixel_) + " bpp, buffer " + std::to_string(bufferShorts * 2) +
		" bytes, raw frame " + std::to_string(rawImageBytes) + " bytes, images " +
		(finite ? std::to_string(numImages) : std::string("unlimited")), true);
	thd_->Start(finite ? numImages : 0);
	return DEVICE_OK;
}

int AxioCam::StopSequenceAcquisition()
{
	if (!thd_->IsStopped())
		thd_->Stop();
	// Join even when running_ is already false: the worker may still be in its
	// AcqFinished callback. Join() does nothing when called on the worker
	// thread itself (a core callback); the worker then exits on its own.
	thd_->Join();
	return DEVICE_OK;
}

/*
 * Called by the SDK dispatcher thread for every frame. The ring buffer slot is
 * overwritten by later frames, so the raw data is processed into a pool buffer here.
 */
BOOL AxioCam::ContinuousShotCallback(unsigned short* img, long /*byteSize*/, long bufferNumber, LONGLONG frameTime, void* userParam)
{
	static_cast<AxioCam*>(userParam)->OnFrameReceived(img, bufferNumber, frameTime);
	return TRUE;
}

void AxioCam::OnFrameReceived(unsigned short* img, long bufferNumber, LONGLONG frameTime)
{
	// Acquisition time from the SDK frame time (microseconds), anchored to the
	// MM clock at the first frame, so metadata does not depend on how long a
	// frame waits for the core. Re-anchor if the SDK time runs backwards.
	const MM::MMTime arrival = GetCurrentMMTime();
	if (!sdkTimeBaseValid_ || frameTime < sdkTimeBase_)
	{
		sdkTimeBase_ = frameTime;
		sdkTimeBaseMM_ = arrival;
		sdkTimeBaseValid_ = true;
	}
	const MM::MMTime acqTime = sdkTimeBaseMM_ + MM::MMTime(static_cast<double>(frameTime - sdkTimeBase_));
	++framesReceived_;
	if (lastBufferNumber_ >= 0 && bufferNumber > lastBufferNumber_ + 1)
		framesDropped_ += bufferNumber - lastBufferNumber_ - 1;
	lastBufferNumber_ = bufferNumber;

	int bufferIndex = -1;
	bool overflow = false;
	{
		std::lock_guard<std::mutex> lock(poolMutex_);
		if (poolOverflow_)
		{
			// Acquisition is being aborted; let the worker drain what is queued
			++framesDropped_;
			return;
		}
		if (freeBuffers_.empty())
		{
			++framesDropped_;
			if (stopOnOverflow_)
			{
				poolOverflow_ = true;
				overflow = true;
			}
		}
		else
		{
			bufferIndex = freeBuffers_.front();
			freeBuffers_.pop_front();
		}
	}
	if (overflow)
		frameReady_.notify_one();
	if (bufferIndex < 0)
		return;
	poolAcqTime_[bufferIndex] = acqTime;
	poolSdkFrameTime_[bufferIndex] = frameTime;

	long status;
	{
		std::lock_guard<std::mutex> ip(ipMutex_);
		status = McammExecuteIPFunction(ipContext_, bufferPool_[bufferIndex].data(), img);
	}

	{
		std::lock_guard<std::mutex> lock(poolMutex_);
		if (status == MCAM_NO_ERROR)
			filledBuffers_.push_back(bufferIndex);
		else
			freeBuffers_.push_back(bufferIndex);
	}
	if (status == MCAM_NO_ERROR)
		frameReady_.notify_one();
	else
		++framesDropped_;
}

/*
 * Waits up to timeoutMs for a processed frame and inserts it into the core's
 * circular buffer. gotFrame is false if no frame arrived in time.
 */
int AxioCam::ProcessNextFrame(bool& gotFrame, int timeoutMs)
{
	gotFrame = false;
	int bufferIndex = -1;
	{
		std::unique_lock<std::mutex> lock(poolMutex_);
		frameReady_.wait_for(lock, std::chrono::milliseconds(timeoutMs),
			[this] { return !filledBuffers_.empty() || poolOverflow_ || thd_->StopRequested(); });
		if (filledBuffers_.empty())
		{
			// Frames processed before the overflow have been delivered; now report it
			if (poolOverflow_)
			{
				LogMessage("Sequence: frame pool exhausted after " + std::to_string(imagesInserted_) +
					" images, stopping (stop on overflow)", false);
				return DEVICE_BUFFER_OVERFLOW;
			}
			return DEVICE_OK;
		}
		bufferIndex = filledBuffers_.front();
		filledBuffers_.pop_front();
	}
	gotFrame = true;

	const std::vector<unsigned short>& buffer = bufferPool_[bufferIndex];
	std::string reason;
	if (HasTransferErrors(buffer.data(), reason))
	{
		// Never insert a transfer-corrupted frame into the acquisition data:
		// drop it, or stop the acquisition when dropping frames is not permitted
		LogMessage("Sequence: transfer errors at image " + std::to_string(imagesInserted_) + " (" + reason + "), " +
			(stopOnOverflow_ ? "stopping" : "dropping frame"), false);
		{
			std::lock_guard<std::mutex> lock(poolMutex_);
			freeBuffers_.push_back(bufferIndex);
		}
		if (stopOnOverflow_)
			return MMCAM_IMAGE_ERROR;
		++framesDropped_;
		return DEVICE_OK;
	}
	const MM::MMTime acqTime = poolAcqTime_[bufferIndex];
	const LONGLONG sdkFrameTime = poolSdkFrameTime_[bufferIndex];
	int ret = ConvertImage(buffer.data(), buffer.size() * sizeof(unsigned short), seqImg_);
	{
		std::lock_guard<std::mutex> lock(poolMutex_);
		freeBuffers_.push_back(bufferIndex);
	}
	RETURN_ON_MM_ERROR(ret);
	return InsertImage(seqImg_, acqTime, sdkFrameTime);
}

// Raw frame time from the SDK continuous-shot callback, in microseconds
static const char* const g_Keyword_SdkFrameTime = "AxioCam-FrameTime";

/*
 * Inserts Image and MetaData into MMCore circular buffer. acqTime is the
 * frame's acquisition time derived from sdkFrameTime, the SDK's own time stamp.
 */
int AxioCam::InsertImage(const ImgBuffer& img, const MM::MMTime& acqTime, LONGLONG sdkFrameTime)
{
	char label[MM::MaxStrLength];
	GetLabel(label);

	// Image metadata (device interface 75 replaced Metadata with MM::CameraImageMetadata)
	const std::string elapsed = CDeviceUtils::ConvertToString((acqTime - sequenceStartTime_).getMsec());
	const std::string frameTime = std::to_string(sdkFrameTime);
	const std::string imageNumber = CDeviceUtils::ConvertToString(imagesInserted_);
	const std::string binning = CDeviceUtils::ConvertToString(binning_);
#if DEVICE_INTERFACE_VERSION >= 75
	MM::CameraImageMetadata md;
	md.AddTag(MM::g_Keyword_Metadata_CameraLabel, label);
	md.AddTag(MM::g_Keyword_Elapsed_Time_ms, elapsed.c_str());
	md.AddTag(MM::g_Keyword_Metadata_ImageNumber, imageNumber.c_str());
	md.AddTag(MM::g_Keyword_Binning, binning.c_str());
	md.AddTag(g_Keyword_SdkFrameTime, frameTime.c_str());
	const char* serialized = md.Serialize();
#else
	Metadata md;
	md.put(MM::g_Keyword_Metadata_CameraLabel, label);
	md.put(MM::g_Keyword_Elapsed_Time_ms, elapsed.c_str());
	md.put(MM::g_Keyword_Metadata_ImageNumber, imageNumber.c_str());
	md.put(MM::g_Keyword_Binning, binning.c_str());
	md.put(g_Keyword_SdkFrameTime, frameTime.c_str());
	const std::string serializedStr = md.Serialize();
	const char* serialized = serializedStr.c_str();
#endif

	int ret = GetCoreCallback()->InsertImage(this, img.GetPixels(), img.Width(), img.Height(), img.Depth(),
		GetNumberOfComponents(), serialized);
	if (ret == DEVICE_BUFFER_OVERFLOW && !stopOnOverflow_)
	{
		// Drop this frame and keep acquiring
		++framesDropped_;
		return DEVICE_OK;
	}
	if (ret == DEVICE_OK)
		++imagesInserted_;
	return ret;
}

/*
 * Stops the camera (if it has not already stopped on its own after a multi-shot)
 * and restores single-shot settings. Runs on the sequence thread.
 */
void AxioCam::FinishSequence()
{
	std::lock_guard<std::mutex> control(acqControlMutex_);
	BOOL running = TRUE;
	if (McammIsAcquisitionRunning(deviceIdx_, &running) != MCAM_NO_ERROR || running)
	{
		long status = McammStopContinuousAcquisition(deviceIdx_);
		if (status != MCAM_NO_ERROR && status != MCAM_STOP_ERROR)
			LogMessage("McammStopContinuousAcquisition failed, error " + std::to_string(status));
	}
	McammEnableMultiShot(deviceIdx_, false, 0);

	LogMessage("Sequence finished: received " + std::to_string(framesReceived_.load()) +
		", inserted " + std::to_string(imagesInserted_) +
		", dropped " + std::to_string(framesDropped_.load()), true);
}

/*
 * Live frames are processed with the IP context captured when the acquisition
 * started, so color settings (color processing, white balance)
 * changed during Live only take effect once the context is refreshed. This
 * briefly restarts the continuous acquisition to do that. Finite sequences are
 * left alone, since a restart would reset the camera's multi-shot count.
 */
int AxioCam::RefreshLiveProcessing()
{
	if (thd_->IsStopped() || thd_->GetNumImages() > 0) { return DEVICE_OK; }

	std::lock_guard<std::mutex> control(acqControlMutex_);
	if (thd_->IsStopped() || thd_->StopRequested()) { return DEVICE_OK; }

	long status = McammStopContinuousAcquisition(deviceIdx_);
	if (status == MCAM_NO_ERROR || status == MCAM_STOP_ERROR)
	{
		std::lock_guard<std::mutex> ip(ipMutex_);
		unsigned long contextBytes = 0, rawImageBytes = 0;
		status = McammGetIPInfo(deviceIdx_, &ipContext_, &contextBytes, ContinuousShotCallback, &rawImageBytes);
		lastBufferNumber_ = -1; // frame numbering restarts with the acquisition
		sdkTimeBaseValid_ = false; // so may the SDK frame time
	}
	if (status == MCAM_NO_ERROR)
		status = McammStartContinuousAcquisition(deviceIdx_, THREAD_PRIORITY_HIGHEST, this);

	if (status != MCAM_NO_ERROR)
	{
		LogMessage("Restarting live acquisition with new color settings failed, error " + std::to_string(status), false);
		thd_->Stop(); // the sequence thread finishes and reports the acquisition as ended
		return McamToMM(status);
	}
	return DEVICE_OK;
}

void AxioCam::OnThreadExiting(int status) throw()
{
	try
	{
		LogMessage(g_Msg_SEQUENCE_ACQUISITION_THREAD_EXITING);
		if (GetCoreCallback())
			GetCoreCallback()->AcqFinished(this, status);
	}
	catch (...)
	{
		LogMessage(g_Msg_EXCEPTION_IN_ON_THREAD_EXITING, false);
	}
}

//////////////////////////////////////////////////////
// MySequenceThread implementation
// ~~~~~~~~~~~~~~~~~~~~~~

MySequenceThread::MySequenceThread(AxioCam* pCam) :
	cam_(pCam),
	numImages_(0),
	running_(false),
	stopRequested_(false),
	workerId_(std::thread::id())
{
}

MySequenceThread::~MySequenceThread() {}

/*
 * numImages == 0 means acquire until stopped. Must not be called on the worker
 * thread (StartSequenceAcquisition refuses that).
 */
void MySequenceThread::Start(long numImages)
{
	Join();
	numImages_ = numImages;
	stopRequested_ = false;
	running_ = true;
	activate();
}

/*
 * Waits until the worker thread, including its completion callback
 * (OnThreadExiting / AcqFinished), has fully exited. running_ is already false
 * while AcqFinished runs, so this is the only reliable "worker is gone" check.
 * Called on the worker thread itself (from within a core callback) it returns
 * without joining, since a thread cannot join itself.
 */
void MySequenceThread::Join()
{
	if (OnWorkerThread())
		return;
	wait();
	workerId_ = std::thread::id(); // the id may be reused by a later thread
}

void MySequenceThread::Stop()
{
	{
		std::lock_guard<std::mutex> lock(cam_->poolMutex_);
		stopRequested_ = true;
	}
	cam_->frameReady_.notify_all();
}

int MySequenceThread::svc() throw()
{
	workerId_ = std::this_thread::get_id();
	int ret = DEVICE_OK;
	try
	{
		while (!stopRequested_)
		{
			bool gotFrame = false;
			ret = cam_->ProcessNextFrame(gotFrame, SEQUENCE_POLL_MS);
			if (ret != DEVICE_OK)
				break;
			if (numImages_ > 0 && cam_->imagesInserted_ >= numImages_)
				break;
			if (gotFrame)
				continue;

			// No frame in time: finish once the camera stopped by itself (e.g. multi-shot done).
			// The lock keeps a live refresh's brief stop from looking like the end.
			BOOL camRunning = TRUE;
			bool cameraStopped;
			{
				std::lock_guard<std::mutex> control(cam_->acqControlMutex_);
				cameraStopped = McammIsAcquisitionRunning(cam_->deviceIdx_, &camRunning) == MCAM_NO_ERROR && !camRunning;
			}
			if (cameraStopped)
			{
				// Drain frames that arrived just before the camera stopped
				do {
					ret = cam_->ProcessNextFrame(gotFrame, 0);
				} while (ret == DEVICE_OK && gotFrame);
				break;
			}
		}
	}
	catch (...)
	{
		cam_->LogMessage(g_Msg_EXCEPTION_IN_THREAD, false);
		ret = DEVICE_ERR;
	}

	// A finite run that ended by itself (not stopped by the user) with fewer
	// images than requested: frames were dropped or failed processing
	if (ret == DEVICE_OK && numImages_ > 0 && cam_->imagesInserted_ < numImages_ && !stopRequested_)
	{
		cam_->LogMessage("Sequence incomplete: inserted " + std::to_string(cam_->imagesInserted_) +
			" of " + std::to_string(numImages_) + " images", false);
		ret = ERR_SEQUENCE_INCOMPLETE;
	}
	if (ret != DEVICE_OK)
		cam_->LogMessage("Sequence acquisition stopped with error " + std::to_string(ret));

	cam_->FinishSequence();
	running_ = false;
	cam_->OnThreadExiting(ret);
	return ret;
}

//////////////////////////////////////////////////////
// AxioCamHub implementation
// ~~~~~~~~~~~~~~~~~~~~~~

AxioCamHub::AxioCamHub() :
	initialized_(false),
	availableCameras_(0)
{
	InitializeDefaultErrorMessages();
	for (const auto& err : GetSharedAxioCamErrors())
	{
		SetErrorText(err.first, err.second);
	}
}

AxioCamHub::~AxioCamHub()
{
	Shutdown();
}

void AxioCamHub::GetName(char* name) const
{
	CDeviceUtils::CopyLimitedString(name, g_HubName);
}

int AxioCamHub::Initialize()
{
	if (initialized_)
		return DEVICE_OK;

	LogMessage("Initializing hub...");

	// Initialize the AxioCam library (once for all cameras, before McammInit)
	RETURN_ON_MCAM_ERROR(McammLibInit(false));

	availableCameras_ = McamGetNumberofCameras();
	if (availableCameras_ <= 0)
	{
		LogMessage("No cameras found.");
		McammLibTerm();
		return ERR_CAMERA_NOT_FOUND;
	}

	int ret = CreateStringProperty(MM::g_Keyword_Name, g_HubName, true);
	if (ret != DEVICE_OK)
	{
		McammLibTerm();
		return ret;
	}

	initialized_ = true;
	return DEVICE_OK;
}

int AxioCamHub::Shutdown()
{
	if (!initialized_)
		return DEVICE_OK;

	LogMessage("Shutting down hub...");
	McammLibTerm();

	initialized_ = false;
	return DEVICE_OK;
}

int AxioCamHub::DetectInstalledDevices()
{
	ClearInstalledDevices();
	availableCameras_ = McamGetNumberofCameras();
	for (long i = 0; i < availableCameras_; i++)
	{
		std::string devName = g_CameraName + std::to_string(i);
		MM::Device* device = CreateDevice(devName.c_str());
		if (device)
			AddInstalledDevice(device);
	}
	return DEVICE_OK;
}

bool AxioCamHub::Busy()
{
	return false;
}
