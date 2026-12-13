#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <array>
#include <atomic>
#include <mutex>
#include <vector>

class DistortedBridgeProcessor : public juce::AudioProcessor
{
public:
    DistortedBridgeProcessor();
    ~DistortedBridgeProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Distorted Bridge"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.5; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    void setCapturing(bool shouldCapture);
    bool isCapturing() const { return capturing.load(); }
    void setAutoCaptureOnPlay(bool enabled) { autoCaptureOnPlay.store(enabled); }
    bool isAutoCaptureOnPlay() const { return autoCaptureOnPlay.load(); }
    void clearCapture();
    double getCapturedSeconds() const;
    float getPeakLevel() const { return currentPeak.load(); }
    float getRmsLevel() const { return currentRms.load(); }
    double getLastDawBpm() const { return lastDawBpm.load(); }
    bool isDawPlaying() const { return dawPlaying.load(); }

    void setPluginMode(int mode) { pluginMode.store(mode); }
    int getPluginMode() const { return pluginMode.load(); }

    void setSignalModeWet(bool wet) { signalModeWet.store(wet); }
    bool isSignalModeWet() const { return signalModeWet.load(); }

    void setChannelName(const juce::String& name);
    juce::String getChannelName() const;
    juce::String getInstanceId() const { return instanceId; }

    void setServerPort(int port) { serverPort.store(port); }
    int getServerPort() const { return serverPort.load(); }

    void setRemoteMixParams(float gainDb, float panVal, float widthVal, float hpfHzVal,
                            float presenceDb = 1.5f, float compAmount = 0.35f, float ceilingDb = -0.5f,
                            float deesserAmt = 0.45f, float boxinessAmt = 0.35f, float airDb = 1.2f,
                            float tubeAmt = 0.30f, float doublerAmt = 0.0f, float spaceAmt = 0.15f,
                            float autoTuneAmt = 0.0f, float formantShiftSt = 0.0f);

    float getParamValue(const juce::String& paramId) const;
    juce::AudioProcessorValueTreeState& getAPVTS() { return apvts; }

    juce::String sendCapturedToStudio();
    void syncTelemetryAndCommands();

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

private:
    struct BiquadState {
        float z1L = 0.0f, z2L = 0.0f, z1R = 0.0f, z2R = 0.0f;
        void reset() { z1L = z2L = z1R = z2R = 0.0f; }
    };

    juce::AudioProcessorValueTreeState apvts;

    juce::String instanceId;
    std::atomic<bool> capturing { false };
    std::atomic<bool> autoCaptureOnPlay { true };
    std::atomic<bool> dawPlaying { false };
    std::atomic<double> lastDawBpm { 0.0 };

    std::atomic<int> pluginMode { 0 };
    std::atomic<bool> signalModeWet { true };
    std::atomic<int> serverPort { 8000 };
    std::atomic<float> currentPeak { 0.0f };
    std::atomic<float> currentRms { 0.0f };
    double currentSampleRate = 48000.0;

    float hpfStateL = 0.0f, hpfStateR = 0.0f;
    float compEnv = 0.0f;
    float deessEnv = 0.0f;
    BiquadState boxBiquad, presBiquad, airBiquad, deessBiquad;

    std::vector<float> dblBufL, dblBufR;
    int dblWriteIdx = 0;

    std::array<std::vector<float>, 4> revCombL, revCombR;
    std::array<int, 4> revIdxL {{ 0, 0, 0, 0 }}, revIdxR {{ 0, 0, 0, 0 }};

    std::vector<float> pitchRingL, pitchRingR;
    int pitchWriteIdx = 0;
    float pitchPhase = 0.0f;

    mutable std::mutex dataMutex;
    juce::String channelName { "Beat Bus" };
    std::vector<float> leftSamples;
    std::vector<float> rightSamples;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DistortedBridgeProcessor)
};
