#ifndef _UC2HUB_H_
#define _UC2HUB_H_


#include "MMDevice.h"
#include "DeviceBase.h"
#include "UC2Tools.h"
#include "UC2SerialResponseParser.h"
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>
#include <initializer_list>
#include <mutex>


//////////////////////////////////////////////////
///                                            ///
///	Developped by Christian Karras, April 2025 ///
///                                            ///
//////////////////////////////////////////////////

/// <summary>
/// Implemented by devices that want to hear about position changes (from the background reader thread).
/// Called without any hub lock held.
/// </summary>
class UC2PositionListener
{
public:
   virtual ~UC2PositionListener() {}
   virtual void OnUC2PositionsChanged() = 0;
};

class UC2Hub : public HubBase<UC2Hub>
{
public:
   UC2Hub();
   ~UC2Hub();

   // MMDevice API:
   int  Initialize();
   int  Shutdown();
   void GetName(char* pszName) const;
   bool Busy();

   // Hub API:
   bool SupportsDeviceDetection(void);
   MM::DeviceDetectionStatus DetectDevice(void);
   int  DetectInstalledDevices();

   // Action handlers
   int  OnPort(MM::PropertyBase* pProp, MM::ActionType eAct);
   int  OnPositionRefresh(MM::PropertyBase* pProp, MM::ActionType eAct);
   int  OnEmergency(MM::PropertyBase* pProp, MM::ActionType eAct);

   std::string GetPort() { return port_; }

   // ---------------------------------------------------------------------------------------------
   // Communication. Every command gets its own qid; the firmware echoes it in its answers.
   // ---------------------------------------------------------------------------------------------

   /// <summary>
   /// Send a command without waiting for an answer. Returns the qid used in *qid.
   /// </summary>
   int SendJsonCommand(const std::string& jsonCmd, int* qid = nullptr);

   /// <summary>
   /// Send a command and wait (at most timeoutMs) for the answer: a message carrying the command's qid
   /// whose type is one of 'expected' (firmware that does not echo qids: any message of those types
   /// without a qid). A {"return":0,"error":...} answer to the command gives ERR_UC2_COMMAND_FAILED.
   /// All messages received in the meantime are processed.
   /// </summary>
   int SendJsonCommandAndWait(const std::string& jsonCmd, std::initializer_list<returnState> expected,
                              int timeoutMs, returnState* received = nullptr);

   /// <summary>
   /// Read whatever the board has sent and process all complete messages. Never blocks.
   /// </summary>
   int PollSerial();

   // ---------------------------------------------------------------------------------------------
   // Motion
   // ---------------------------------------------------------------------------------------------

   /// <summary>
   /// Move one or more axes with a single /motor_act command and supervise the move.
   /// MoveSpec::target must hold the absolute target in steps.
   /// </summary>
   int Move(const std::vector<MoveSpec>& moves);

   /// <summary>
   /// Start homing of one axis (the firmware homes one axis per command).
   /// </summary>
   int Home(int stepperId, int timeoutMs, int speed, int direction, int polarity);

   /// <summary>
   /// Stop the given axes.
   /// </summary>
   int Stop(const std::vector<int>& stepperIds);

   /// <summary>
   /// Set the firmware's position counters (e.g. 0 for SetOrigin). Waits for the firmware's confirmation.
   /// </summary>
   int SetPositions(const std::vector<std::pair<int, long>>& positions);

   /// <summary>
   /// Processes incoming messages and returns true while any of the given axes is still moving.
   /// Falls back to position polling if the firmware does not report the end of a move.
   /// </summary>
   bool UpdateMotion(const std::vector<int>& stepperIds);

   /// <summary>
   /// Last known position of an axis (processes pending messages first)
   /// </summary>
   long GetPositionSteps(int stepperId);

   /// <summary>
   /// Ask the firmware for all positions (the answer is processed by the next PollSerial / UpdateMotion)
   /// </summary>
   int RequestPositions();

   /// <summary>
   /// Ask the firmware for all positions and wait for the answer.
   /// </summary>
   int QueryPositions();

   bool IsEmergencyActive();

   /// <summary>
   /// Hard limit state of an axis: "Triggered", "OK", "Disabled" or "Unknown" (from the periodic full status)
   /// </summary>
   std::string GetHardLimitState(int stepperId);

   // ---------------------------------------------------------------------------------------------
   // Stage sequencing (firmware coordinate stage scan). The firmware moves steppers 1/2/3 (X/Y/Z)
   // through the points and fires the camera trigger at each one. XY and Z parts started together
   // are sent as one scan, SequenceStartDelayMs after the first start.
   // ---------------------------------------------------------------------------------------------
   bool IsStageSequencingEnabled() const { return sequencingEnabled_; }
   static long MaxSequenceLength() { return 150; }   // keeps the command inside the firmware's 8 kB input buffer
   int StartXYSequence(const std::vector<std::pair<long, long>>& points);
   int StartZSequence(const std::vector<long>& points);
   int StopSequence();

   // ---------------------------------------------------------------------------------------------
   // Lasers
   // ---------------------------------------------------------------------------------------------
   LaserInfo GetLaserInfo(int laserId);
   int SetLaser(int laserId, int value);

   /// -1: unknown (firmware did not report its modules), 0: not present, 1: present
   int HasModule(const std::string& name);

   void AddPositionListener(UC2PositionListener* listener);
   void RemovePositionListener(UC2PositionListener* listener);

private:
   bool        initialized_;
   std::string port_;
   std::recursive_mutex ioMutex_;
   UC2Tools uctool_;
   UC2SerialResponseParser serParser_;
   int nextQid_;
   int positionRefreshMs_;
   std::string emergencyText_;

   std::thread reader_;
   std::atomic<bool> stopReader_;
   std::mutex listenerMutex_;
   std::vector<UC2PositionListener*> listeners_;
   std::vector<long> notifiedPositions_;
   int refreshCount_;

   // stage sequencing
   bool sequencingEnabled_;
   int seqSettleMs_;
   int seqExposureMs_;
   int seqTriggerMs_;
   int seqStartDelayMs_;
   int seqSpeed_;
   int seqAcceleration_;
   bool seqScheduled_;
   std::chrono::steady_clock::time_point seqSendAt_;
   std::vector<std::pair<long, long>> seqXY_;
   std::vector<long> seqZ_;
   bool seqHasXY_;
   bool seqHasZ_;
   std::string seqStatus_;

   int CheckFirmware();
   int QueryOptionalInfo();
   std::string GetPortDtr();
   int ReadAvailable();
   int NewQid();
   // processes all complete messages; returns true if the answer to 'qid' (of an expected type) arrived
   bool ProcessMessages(int qid, std::initializer_list<returnState> expected, returnState* received, bool* failed);
   void StartMotion(int stepperId, int qid, bool hasTarget, long target, int speed);
   void ReaderLoop();
   void NotifyPositionListeners();
   int CheckEmergency();
   void SendScheduledSequence();
   void CreateSequencingProperties();
};

#endif // _UC2HUB_H_
