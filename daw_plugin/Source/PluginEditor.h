#pragma once

#include "PluginProcessor.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>
#include <memory>
#include <vector>

class DistortedKnobLookAndFeel : public juce::LookAndFeel_V4
{
public:
    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPosProportional, float rotaryStartAngle,
                          float rotaryEndAngle, juce::Slider& slider) override;
};

class DistortedBridgeEditor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit DistortedBridgeEditor(DistortedBridgeProcessor&);
    ~DistortedBridgeEditor() override;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;

    DistortedBridgeProcessor& processorRef;
    DistortedKnobLookAndFeel knobLnf;

    juce::Label titleLabel, subLabel, statusLabel, modeLabel, chLabel, sigLabel, portLabel, meterLabel;
    juce::ComboBox modeBox, sigBox;
    juce::TextEditor chInput, portInput;
    juce::TextButton btnCapture, btnSend, btnClear;

    struct KnobUnit {
        juce::String paramId;
        juce::String title;
        juce::String suffix;
        juce::Colour accent;
        juce::Slider slider;
        juce::Label nameLabel;
        juce::Label valLabel;
        std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment;
    };

    std::vector<std::unique_ptr<KnobUnit>> knobs;
    float meterPeakSmooth = 0.0f;
    float meterRmsSmooth = 0.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DistortedBridgeEditor)
};
