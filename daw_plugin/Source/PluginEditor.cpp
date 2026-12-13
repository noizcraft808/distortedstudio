#include "PluginEditor.h"
#include <cmath>

void DistortedKnobLookAndFeel::drawRotarySlider(
    juce::Graphics& g, int x, int y, int width, int height,
    float sliderPos, float rotaryStartAngle, float rotaryEndAngle, juce::Slider& slider)
{
    const float radius = juce::jmin(width, height) * 0.42f;
    const float cx = static_cast<float>(x) + static_cast<float>(width) * 0.5f;
    const float cy = static_cast<float>(y) + static_cast<float>(height) * 0.5f;
    const float angle = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

    const juce::Colour accent = slider.findColour(juce::Slider::rotarySliderFillColourId);

    // Outer recessed track
    juce::Path bgArc;
    bgArc.addCentredArc(cx, cy, radius, radius, 0.0f, rotaryStartAngle, rotaryEndAngle, true);
    g.setColour(juce::Colour(0xff1b2436));
    g.strokePath(bgArc, juce::PathStrokeType(4.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    // Active glowing value arc
    if (sliderPos > 0.005f)
    {
        juce::Path valArc;
        valArc.addCentredArc(cx, cy, radius, radius, 0.0f, rotaryStartAngle, angle, true);
        g.setColour(accent.withAlpha(0.28f));
        g.strokePath(valArc, juce::PathStrokeType(7.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(accent);
        g.strokePath(valArc, juce::PathStrokeType(4.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // Brushed dark aluminum cap
    const float capR = radius * 0.72f;
    juce::ColourGradient grad(juce::Colour(0xff232c3f), cx, cy - capR,
                              juce::Colour(0xff0d121c), cx, cy + capR, false);
    g.setGradientFill(grad);
    g.fillEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f);
    g.setColour(juce::Colour(0xff334155));
    g.drawEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f, 1.2f);

    // Pointer indicator
    juce::Path pointer;
    const float pLen = capR * 0.78f;
    pointer.addRoundedRectangle(-1.6f, -pLen, 3.2f, pLen * 0.52f, 1.5f);
    pointer.applyTransform(juce::AffineTransform::rotation(angle).translated(cx, cy));
    g.setColour(juce::Colours::white);
    g.fillPath(pointer);
}

DistortedBridgeEditor::DistortedBridgeEditor(DistortedBridgeProcessor& p)
    : AudioProcessorEditor(&p), processorRef(p)
{
    setSize(760, 520);

    titleLabel.setText("DISTORTED STUDIO // PRO VOCAL & MIX STRIP", juce::dontSendNotification);
    titleLabel.setFont(juce::Font(15.5f, juce::Font::bold));
    titleLabel.setColour(juce::Label::textColourId, juce::Colour(0xff22d3ee));
    addAndMakeVisible(titleLabel);

    subLabel.setText("0-ms C++ DSP Strip  |  DAW Otomasyonlu  |  Cift Yonlu Studio Bridge", juce::dontSendNotification);
    subLabel.setFont(juce::Font(11.0f));
    subLabel.setColour(juce::Label::textColourId, juce::Colour(0xff94a3b8));
    addAndMakeVisible(subLabel);

    modeLabel.setText("Mod:", juce::dontSendNotification);
    modeLabel.setColour(juce::Label::textColourId, juce::Colour(0xffcbd5e1));
    addAndMakeVisible(modeLabel);
    modeBox.addItem("Beat Bus Hub", 1);
    modeBox.addItem("Channel Sender", 2);
    modeBox.setSelectedId(processorRef.getPluginMode() == 0 ? 1 : 2, juce::dontSendNotification);
    modeBox.onChange = [this] { processorRef.setPluginMode(modeBox.getSelectedId() == 1 ? 0 : 1); };
    addAndMakeVisible(modeBox);

    sigLabel.setText("Sinyal:", juce::dontSendNotification);
    sigLabel.setColour(juce::Label::textColourId, juce::Colour(0xffcbd5e1));
    addAndMakeVisible(sigLabel);
    sigBox.addItem("Wet", 1);
    sigBox.addItem("Dry", 2);
    sigBox.setSelectedId(processorRef.isSignalModeWet() ? 1 : 2, juce::dontSendNotification);
    sigBox.onChange = [this] { processorRef.setSignalModeWet(sigBox.getSelectedId() == 1); };
    addAndMakeVisible(sigBox);

    chLabel.setText("Kanal:", juce::dontSendNotification);
    chLabel.setColour(juce::Label::textColourId, juce::Colour(0xffcbd5e1));
    addAndMakeVisible(chLabel);
    chInput.setText(processorRef.getChannelName(), juce::dontSendNotification);
    chInput.onTextChange = [this] { processorRef.setChannelName(chInput.getText()); };
    addAndMakeVisible(chInput);

    portLabel.setText("Port:", juce::dontSendNotification);
    portLabel.setColour(juce::Label::textColourId, juce::Colour(0xffcbd5e1));
    addAndMakeVisible(portLabel);
    portInput.setText(juce::String(processorRef.getServerPort()), juce::dontSendNotification);
    portInput.onTextChange = [this] {
        int pv = portInput.getText().getIntValue();
        if (pv > 1000 && pv < 65535) processorRef.setServerPort(pv);
    };
    addAndMakeVisible(portInput);

    btnCapture.setButtonText("Yakala / Durdur");
    btnCapture.onClick = [this] { processorRef.setCapturing(!processorRef.isCapturing()); };
    addAndMakeVisible(btnCapture);

    btnSend.setButtonText("Studio'ya Gonder");
    btnSend.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff0891b2));
    btnSend.onClick = [this] {
        statusLabel.setText(processorRef.sendCapturedToStudio(), juce::dontSendNotification);
    };
    addAndMakeVisible(btnSend);

    btnClear.setButtonText("Temizle");
    btnClear.onClick = [this] { processorRef.clearCapture(); };
    addAndMakeVisible(btnClear);

    statusLabel.setText("Hazir (0-ms DSP Aktif)", juce::dontSendNotification);
    statusLabel.setFont(juce::Font(11.0f));
    statusLabel.setColour(juce::Label::textColourId, juce::Colour(0xff34d399));
    addAndMakeVisible(statusLabel);

    meterLabel.setText("-inf dB", juce::dontSendNotification);
    meterLabel.setJustificationType(juce::Justification::centredRight);
    meterLabel.setFont(juce::Font(11.0f, juce::Font::bold));
    meterLabel.setColour(juce::Label::textColourId, juce::Colour(0xff22d3ee));
    addAndMakeVisible(meterLabel);

    struct Spec { const char* id; const char* title; const char* suffix; juce::uint32 col; };
    const std::array<Spec, 15> specs {{
        // Row 1: Tone & Clean
        { "hpf_hz",      "HPF Cut",     " Hz", 0xff38bdf8 },
        { "boxiness",    "Boxiness",    "%",   0xff38bdf8 },
        { "presence_db", "Presence",    " dB", 0xff22d3ee },
        { "air_db",      "Silk Air",    " dB", 0xff22d3ee },
        { "deesser",     "De-Esser",    "%",   0xfff59e0b },
        // Row 2: Dynamics & Color
        { "comp",        "Opto/FET",    "%",   0xffa78bfa },
        { "tube",        "Tube Drive",  "%",   0xfff97316 },
        { "doubler",     "Doubler",     "%",   0xffc084fc },
        { "space",       "Plate Rev",   "%",   0xff818cf8 },
        { "width",       "Width",       "x",   0xff34d399 },
        // Row 3: Pitch, Output & Master
        { "autotune",    "Auto-Tune",   "%",   0xfff43f5e },
        { "formant_st",  "Formant",     " st", 0xfff43f5e },
        { "pan",         "Pan",         "",    0xff34d399 },
        { "gain_db",     "Output Gain", " dB", 0xff10b981 },
        { "ceiling_db",  "Ceiling",     " dB", 0xffef4444 },
    }};

    for (const auto& sp : specs)
    {
        auto u = std::make_unique<KnobUnit>();
        u->paramId = sp.id;
        u->title = sp.title;
        u->suffix = sp.suffix;
        u->accent = juce::Colour(sp.col);

        u->slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        u->slider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        u->slider.setLookAndFeel(&knobLnf);
        u->slider.setColour(juce::Slider::rotarySliderFillColourId, u->accent);
        u->slider.setDoubleClickReturnValue(true, sp.id == juce::String("width") ? 1.0 :
            (sp.id == juce::String("hpf_hz") ? 20.0 :
            (sp.id == juce::String("ceiling_db") ? -0.5 : 0.0)));
        addAndMakeVisible(u->slider);

        u->nameLabel.setText(sp.title, juce::dontSendNotification);
        u->nameLabel.setJustificationType(juce::Justification::centred);
        u->nameLabel.setFont(juce::Font(11.0f, juce::Font::bold));
        u->nameLabel.setColour(juce::Label::textColourId, juce::Colour(0xffcbd5e1));
        addAndMakeVisible(u->nameLabel);

        u->valLabel.setJustificationType(juce::Justification::centred);
        u->valLabel.setFont(juce::Font(10.5f));
        u->valLabel.setColour(juce::Label::textColourId, u->accent);
        addAndMakeVisible(u->valLabel);

        u->attachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
            processorRef.getAPVTS(), u->paramId, u->slider);

        knobs.push_back(std::move(u));
    }

    startTimerHz(25);
}

DistortedBridgeEditor::~DistortedBridgeEditor()
{
    stopTimer();
    for (auto& k : knobs)
        k->slider.setLookAndFeel(nullptr);
}

void DistortedBridgeEditor::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour(0xff070a12));

    // Header bar
    g.setColour(juce::Colour(0xff0f172a));
    g.fillRoundedRectangle(10.0f, 8.0f, static_cast<float>(getWidth() - 20), 54.0f, 10.0f);
    g.setColour(juce::Colour(0xff1e293b));
    g.drawRoundedRectangle(10.0f, 8.0f, static_cast<float>(getWidth() - 20), 54.0f, 10.0f, 1.0f);

    // Live Stereo Peak/RMS Meter Bar in Header
    const float mX = static_cast<float>(getWidth() - 210);
    const float mY = 38.0f;
    const float mW = 186.0f;
    g.setColour(juce::Colour(0xff020617));
    g.fillRoundedRectangle(mX, mY, mW, 10.0f, 4.0f);
    const float normP = juce::jlimit(0.0f, 1.0f, meterPeakSmooth);
    const float normR = juce::jlimit(0.0f, 1.0f, meterRmsSmooth);
    g.setColour(juce::Colour(0xff10b981).withAlpha(0.55f));
    g.fillRoundedRectangle(mX, mY, mW * normP, 10.0f, 4.0f);
    g.setColour(normP > 0.92f ? juce::Colour(0xfff43f5e) : juce::Colour(0xff22d3ee));
    g.fillRoundedRectangle(mX, mY + 2.0f, mW * normR, 6.0f, 3.0f);

    // Section panels for the 3 knob rows
    const std::array<const char*, 3> rowTitles {{
        "TON & TEMIZLIK (EQ / DE-ESSER)",
        "DINAMIK, RENK & ALAN (COMP / TUBE / REVERB)",
        "PERDE, PAN & CIKIS (AUTO-TUNE / MASTER)"
    }};
    for (int r = 0; r < 3; ++r)
    {
        const float py = 148.0f + static_cast<float>(r) * 116.0f;
        g.setColour(juce::Colour(0xff0b1120));
        g.fillRoundedRectangle(10.0f, py, static_cast<float>(getWidth() - 20), 108.0f, 10.0f);
        g.setColour(juce::Colour(0xff1e293b));
        g.drawRoundedRectangle(10.0f, py, static_cast<float>(getWidth() - 20), 108.0f, 10.0f, 1.0f);

        g.setColour(juce::Colour(0xff64748b));
        g.setFont(juce::Font(9.5f, juce::Font::bold));
        g.drawText(rowTitles[static_cast<size_t>(r)], 20, static_cast<int>(py) + 4, 380, 14, juce::Justification::left);
    }
}

void DistortedBridgeEditor::resized()
{
    titleLabel.setBounds(20, 12, 460, 22);
    subLabel.setBounds(20, 34, 460, 16);
    meterLabel.setBounds(getWidth() - 210, 14, 186, 18);

    // Bridge bar
    modeLabel.setBounds(14, 70, 36, 24);
    modeBox.setBounds(50, 70, 130, 24);
    sigLabel.setBounds(190, 70, 44, 24);
    sigBox.setBounds(234, 70, 70, 24);
    chLabel.setBounds(314, 70, 44, 24);
    chInput.setBounds(358, 70, 125, 24);
    portLabel.setBounds(492, 70, 36, 24);
    portInput.setBounds(528, 70, 62, 24);

    btnCapture.setBounds(14, 104, 130, 28);
    btnSend.setBounds(152, 104, 150, 28);
    btnClear.setBounds(310, 104, 90, 28);
    statusLabel.setBounds(412, 106, getWidth() - 426, 24);

    // 5x3 Knob Grid
    const int cols = 5;
    const int cellW = (getWidth() - 36) / cols;
    for (size_t i = 0; i < knobs.size(); ++i)
    {
        const int r = static_cast<int>(i) / cols;
        const int c = static_cast<int>(i) % cols;
        const int kx = 18 + c * cellW;
        const int ky = 166 + r * 116;
        knobs[i]->nameLabel.setBounds(kx, ky, cellW, 14);
        knobs[i]->slider.setBounds(kx + (cellW - 62) / 2, ky + 14, 62, 58);
        knobs[i]->valLabel.setBounds(kx, ky + 71, cellW, 14);
    }
}

void DistortedBridgeEditor::timerCallback()
{
    processorRef.syncTelemetryAndCommands();

    const float pk = processorRef.getPeakLevel();
    const float rm = processorRef.getRmsLevel();
    meterPeakSmooth = pk > meterPeakSmooth ? pk : meterPeakSmooth * 0.86f;
    meterRmsSmooth = rm > meterRmsSmooth ? rm : meterRmsSmooth * 0.86f;

    const float pkDb = pk > 1e-5f ? 20.0f * std::log10(pk) : -90.0f;
    meterLabel.setText(pkDb <= -89.0f ? "-inf dB" : juce::String(pkDb, 1) + " dB", juce::dontSendNotification);

    for (auto& k : knobs)
    {
        const float v = processorRef.getParamValue(k->paramId);
        juce::String txt;
        if (k->suffix == "%")
            txt = juce::String(static_cast<int>(std::round(v * 100.0f))) + "%";
        else if (k->suffix == " Hz")
            txt = juce::String(static_cast<int>(std::round(v))) + " Hz";
        else if (k->paramId == "pan")
            txt = std::abs(v) < 0.02f ? "C" : (v < 0.0f ? "L" + juce::String(static_cast<int>(-v * 100)) : "R" + juce::String(static_cast<int>(v * 100)));
        else
            txt = juce::String(v, 1) + k->suffix;
        k->valLabel.setText(txt, juce::dontSendNotification);
    }

    if (processorRef.isCapturing())
        statusLabel.setText("Yakalanıyor (" + juce::String(processorRef.getCapturedSeconds(), 1) + " sn)", juce::dontSendNotification);

    repaint(getWidth() - 220, 32, 204, 24);
}
