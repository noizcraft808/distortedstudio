#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <cmath>

juce::AudioProcessorValueTreeState::ParameterLayout DistortedBridgeProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;
    params.push_back(std::make_unique<juce::AudioParameterFloat>("gain_db", "Gain (dB)", juce::NormalisableRange<float>(-24.0f, 12.0f, 0.1f), 0.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("pan", "Pan", juce::NormalisableRange<float>(-1.0f, 1.0f, 0.01f), 0.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("width", "Stereo Width", juce::NormalisableRange<float>(0.0f, 2.0f, 0.01f), 1.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("hpf_hz", "HPF (Hz)", juce::NormalisableRange<float>(20.0f, 300.0f, 1.0f, 0.5f), 20.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("boxiness", "Boxiness Cut", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.35f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("presence_db", "Presence (3.2k)", juce::NormalisableRange<float>(-6.0f, 6.0f, 0.1f), 1.5f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("air_db", "Silk Air (11.5k)", juce::NormalisableRange<float>(-6.0f, 6.0f, 0.1f), 1.2f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("deesser", "De-Esser", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("comp", "Opto/FET Comp", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.35f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("tube", "Tube Warmth", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.30f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("doubler", "Haas Doubler", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("space", "Plate Reverb", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.15f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("autotune", "Auto-Tune", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("formant_st", "Formant (st)", juce::NormalisableRange<float>(-12.0f, 12.0f, 0.1f), 0.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>("ceiling_db", "Ceiling (dB)", juce::NormalisableRange<float>(-6.0f, -0.1f, 0.1f), -0.5f));
    return { params.begin(), params.end() };
}

DistortedBridgeProcessor::DistortedBridgeProcessor()
    : AudioProcessor(BusesProperties()
          .withInput("Input", juce::AudioChannelSet::stereo(), true)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "DistortedParams", createParameterLayout())
{
    instanceId = juce::Uuid().toString().substring(0, 8);
}

DistortedBridgeProcessor::~DistortedBridgeProcessor() = default;

void DistortedBridgeProcessor::prepareToPlay(double sampleRate, int)
{
    currentSampleRate = sampleRate > 0.0 ? sampleRate : 48000.0;
    hpfStateL = hpfStateR = 0.0f;
    compEnv = 0.0f;
    deessEnv = 0.0f;
    boxBiquad.reset();
    presBiquad.reset();
    airBiquad.reset();
    deessBiquad.reset();

    const int dblSize = static_cast<int>(currentSampleRate * 0.050) + 64;
    dblBufL.assign(static_cast<size_t>(dblSize), 0.0f);
    dblBufR.assign(static_cast<size_t>(dblSize), 0.0f);
    dblWriteIdx = 0;

    const std::array<double, 4> combMsL {{ 29.7, 37.1, 41.1, 43.7 }};
    const std::array<double, 4> combMsR {{ 31.3, 38.9, 42.3, 45.1 }};
    for (size_t c = 0; c < 4; ++c)
    {
        revCombL[c].assign(static_cast<size_t>(currentSampleRate * combMsL[c] * 0.001) + 16, 0.0f);
        revCombR[c].assign(static_cast<size_t>(currentSampleRate * combMsR[c] * 0.001) + 16, 0.0f);
        revIdxL[c] = 0;
        revIdxR[c] = 0;
    }

    const int pSize = static_cast<int>(currentSampleRate * 0.060) + 128;
    pitchRingL.assign(static_cast<size_t>(pSize), 0.0f);
    pitchRingR.assign(static_cast<size_t>(pSize), 0.0f);
    pitchWriteIdx = 0;
    pitchPhase = 0.0f;
}

void DistortedBridgeProcessor::releaseResources() {}

bool DistortedBridgeProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::mono()
        && layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;
    return layouts.getMainOutputChannelSet() == layouts.getMainInputChannelSet();
}

float DistortedBridgeProcessor::getParamValue(const juce::String& paramId) const
{
    if (auto* p = apvts.getRawParameterValue(paramId))
        return p->load();
    return 0.0f;
}

void DistortedBridgeProcessor::setRemoteMixParams(
    float gainDb, float panVal, float widthVal, float hpfHzVal,
    float presenceDb, float compAmount, float ceilingDb,
    float deesserAmt, float boxinessAmt, float airDb,
    float tubeAmt, float doublerAmt, float spaceAmt,
    float autoTuneAmt, float formantShiftSt)
{
    auto setP = [&](const char* pid, float val) {
        if (auto* p = apvts.getParameter(pid))
            p->setValueNotifyingHost(p->convertTo0to1(val));
    };
    setP("gain_db", gainDb);
    setP("pan", panVal);
    setP("width", widthVal);
    setP("hpf_hz", hpfHzVal);
    setP("presence_db", presenceDb);
    setP("comp", compAmount);
    setP("ceiling_db", ceilingDb);
    setP("deesser", deesserAmt);
    setP("boxiness", boxinessAmt);
    setP("air_db", airDb);
    setP("tube", tubeAmt);
    setP("doubler", doublerAmt);
    setP("space", spaceAmt);
    setP("autotune", autoTuneAmt);
    setP("formant_st", formantShiftSt);
}

namespace {
struct BiquadCoeffs {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
};

inline BiquadCoeffs makePeaking(float freq, float dbGain, float Q, float dt)
{
    BiquadCoeffs c;
    const float A = std::pow(10.0f, dbGain / 40.0f);
    const float w0 = 2.0f * juce::MathConstants<float>::pi * freq * dt;
    const float alpha = std::sin(w0) / (2.0f * Q);
    const float cosW0 = std::cos(w0);
    const float a0 = 1.0f + alpha / A;
    c.b0 = (1.0f + alpha * A) / a0;
    c.b1 = (-2.0f * cosW0) / a0;
    c.b2 = (1.0f - alpha * A) / a0;
    c.a1 = c.b1;
    c.a2 = (1.0f - alpha / A) / a0;
    return c;
}

inline BiquadCoeffs makeHighShelf(float freq, float dbGain, float dt)
{
    BiquadCoeffs c;
    const float A = std::pow(10.0f, dbGain / 40.0f);
    const float w0 = 2.0f * juce::MathConstants<float>::pi * freq * dt;
    const float cosW0 = std::cos(w0);
    const float sinW0 = std::sin(w0);
    const float sqrtA = std::sqrt(A);
    const float alpha = sinW0 * 0.5f * std::sqrt(2.0f);
    const float a0 = (A + 1.0f) - (A - 1.0f) * cosW0 + 2.0f * sqrtA * alpha;
    c.b0 = (A * ((A + 1.0f) + (A - 1.0f) * cosW0 + 2.0f * sqrtA * alpha)) / a0;
    c.b1 = (-2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosW0)) / a0;
    c.b2 = (A * ((A + 1.0f) + (A - 1.0f) * cosW0 - 2.0f * sqrtA * alpha)) / a0;
    c.a1 = (2.0f * ((A - 1.0f) - (A + 1.0f) * cosW0)) / a0;
    c.a2 = ((A + 1.0f) - (A - 1.0f) * cosW0 - 2.0f * sqrtA * alpha) / a0;
    return c;
}

inline BiquadCoeffs makeBandpass(float freq, float Q, float dt)
{
    BiquadCoeffs c;
    const float w0 = 2.0f * juce::MathConstants<float>::pi * freq * dt;
    const float alpha = std::sin(w0) / (2.0f * Q);
    const float a0 = 1.0f + alpha;
    c.b0 = alpha / a0;
    c.b1 = 0.0f;
    c.b2 = -alpha / a0;
    c.a1 = (-2.0f * std::cos(w0)) / a0;
    c.a2 = (1.0f - alpha) / a0;
    return c;
}
} // namespace

void DistortedBridgeProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    const int numSamples = buffer.getNumSamples();
    const int numCh = buffer.getNumChannels();

    if (auto* ph = getPlayHead())
    {
        if (auto pos = ph->getPosition())
        {
            bool playing = pos->getIsPlaying();
            bool prevPlaying = dawPlaying.exchange(playing);
            if (auto bpm = pos->getBpm())
                lastDawBpm.store(*bpm);
            if (autoCaptureOnPlay.load())
            {
                if (playing && !prevPlaying)
                {
                    clearCapture();
                    capturing.store(true);
                }
                else if (!playing && prevPlaying)
                {
                    capturing.store(false);
                }
            }
        }
    }

    if (capturing.load() && numSamples > 0 && numCh > 0)
    {
        const float* inL = buffer.getReadPointer(0);
        const float* inR = numCh > 1 ? buffer.getReadPointer(1) : inL;
        std::lock_guard<std::mutex> lock(dataMutex);
        if (leftSamples.size() < static_cast<size_t>(currentSampleRate * 600.0))
        {
            leftSamples.insert(leftSamples.end(), inL, inL + numSamples);
            rightSamples.insert(rightSamples.end(), inR, inR + numSamples);
        }
    }

    const float sr = static_cast<float>(currentSampleRate > 0.0 ? currentSampleRate : 48000.0);
    const float dt = 1.0f / sr;
    const float gainLin = std::pow(10.0f, getParamValue("gain_db") / 20.0f);
    const float pan = getParamValue("pan");
    const float width = getParamValue("width");
    const float hpfHz = getParamValue("hpf_hz");
    const bool applyHpf = hpfHz > 22.0f;
    const float rc = 1.0f / (2.0f * juce::MathConstants<float>::pi * hpfHz);
    const float alphaHpf = rc / (rc + dt);

    if (numCh >= 2 && numSamples > 0)
    {
        float* l = buffer.getWritePointer(0);
        float* r = buffer.getWritePointer(1);
        const float panL = pan <= 0.0f ? 1.0f : (1.0f - pan);
        const float panR = pan >= 0.0f ? 1.0f : (1.0f + pan);
        float prevInL = 0.0f, prevInR = 0.0f;

        const float boxAmt = getParamValue("boxiness");
        const bool applyBox = boxAmt > 0.02f;
        const BiquadCoeffs boxC = makePeaking(juce::jmin(320.0f, 0.42f * sr), -3.5f * boxAmt, 1.4f, dt);

        const float presDb = getParamValue("presence_db");
        const bool applyPres = std::abs(presDb) > 0.05f;
        const BiquadCoeffs presC = makePeaking(juce::jmin(3200.0f, 0.42f * sr), presDb, 1.1f, dt);

        const float airDb = getParamValue("air_db");
        const bool applyAir = std::abs(airDb) > 0.05f;
        const BiquadCoeffs airC = makeHighShelf(juce::jmin(11500.0f, 0.44f * sr), airDb, dt);

        const float deessAmt = getParamValue("deesser");
        const bool applyDeess = deessAmt > 0.02f;
        const BiquadCoeffs deessC = makeBandpass(juce::jmin(6800.0f, 0.43f * sr), 1.6f, dt);
        const float deessAtt = std::exp(-dt / 0.0015f);
        const float deessRel = std::exp(-dt / 0.045f);

        const float compAmt = getParamValue("comp");
        const float att = std::exp(-dt / 0.006f);
        const float rel = std::exp(-dt / 0.090f);
        const float tubeAmt = getParamValue("tube");
        const float dblAmt = getParamValue("doubler");
        const float spaceAmt = getParamValue("space");
        const float ceilLin = std::pow(10.0f, getParamValue("ceiling_db") / 20.0f);

        const float atAmt = getParamValue("autotune");
        const float fmtSt = getParamValue("formant_st");
        const bool applyPitchShift = (atAmt > 0.02f || std::abs(fmtSt) > 0.05f) && !pitchRingL.empty();
        float pitchRatio = std::pow(2.0f, fmtSt / 12.0f);
        if (atAmt > 0.02f && numSamples >= 128)
        {
            const int minLag = juce::jmax(16, static_cast<int>(sr / 450.0f));
            const int maxLag = juce::jmin(numSamples / 2, static_cast<int>(sr / 75.0f));
            int bestLag = 0;
            float bestCorr = 0.0f;
            for (int lag = minLag; lag < maxLag; ++lag)
            {
                float c = 0.0f;
                for (int k = 0; k < numSamples - lag; k += 2)
                    c += l[k] * l[k + lag];
                if (c > bestCorr) { bestCorr = c; bestLag = lag; }
            }
            if (bestLag > 0)
            {
                const float f0 = sr / static_cast<float>(bestLag);
                const float midi = 69.0f + 12.0f * std::log2(juce::jmax(20.0f, f0) / 440.0f);
                const float targetMidi = std::round(midi);
                const float snappedSt = (targetMidi - midi) * atAmt;
                pitchRatio *= std::pow(2.0f, snappedSt / 12.0f);
            }
        }
        const int pRingN = static_cast<int>(pitchRingL.size());
        const int dblN = static_cast<int>(dblBufL.size());
        const int dblDelayL = juce::jmin(dblN - 2, static_cast<int>(0.011f * sr));
        const int dblDelayR = juce::jmin(dblN - 2, static_cast<int>(0.016f * sr));

        for (int i = 0; i < numSamples; ++i)
        {
            float sL = l[i], sR = r[i];

            if (applyHpf)
            {
                hpfStateL = alphaHpf * (hpfStateL + sL - prevInL);
                hpfStateR = alphaHpf * (hpfStateR + sR - prevInR);
                prevInL = sL; prevInR = sR;
                sL = hpfStateL; sR = hpfStateR;
            }

            if (applyPitchShift && pRingN > 256)
            {
                pitchRingL[static_cast<size_t>(pitchWriteIdx)] = sL;
                pitchRingR[static_cast<size_t>(pitchWriteIdx)] = sR;
                const float grainLen = 0.032f * sr;
                const float rateDelta = (1.0f - pitchRatio) / grainLen;
                pitchPhase += rateDelta;
                pitchPhase -= std::floor(pitchPhase);

                const float d1 = pitchPhase * grainLen;
                const float ph2 = pitchPhase + 0.5f - std::floor(pitchPhase + 0.5f);
                const float d2 = ph2 * grainLen;
                const float w1 = 0.5f * (1.0f - std::cos(2.0f * juce::MathConstants<float>::pi * pitchPhase));
                const float w2 = 1.0f - w1;

                auto readTap = [&](const std::vector<float>& ring, float d) {
                    float idx = static_cast<float>(pitchWriteIdx) - d;
                    while (idx < 0.0f) idx += static_cast<float>(pRingN);
                    const int i0 = static_cast<int>(idx) % pRingN;
                    const int i1 = (i0 + 1) % pRingN;
                    const float frac = idx - std::floor(idx);
                    return ring[static_cast<size_t>(i0)] * (1.0f - frac) + ring[static_cast<size_t>(i1)] * frac;
                };
                sL = readTap(pitchRingL, d1) * w1 + readTap(pitchRingL, d2) * w2;
                sR = readTap(pitchRingR, d1) * w1 + readTap(pitchRingR, d2) * w2;
                pitchWriteIdx = (pitchWriteIdx + 1) % pRingN;
            }

            if (applyBox)
            {
                const float yL = boxC.b0 * sL + boxBiquad.z1L;
                boxBiquad.z1L = boxC.b1 * sL - boxC.a1 * yL + boxBiquad.z2L;
                boxBiquad.z2L = boxC.b2 * sL - boxC.a2 * yL;
                sL = yL;
                const float yR = boxC.b0 * sR + boxBiquad.z1R;
                boxBiquad.z1R = boxC.b1 * sR - boxC.a1 * yR + boxBiquad.z2R;
                boxBiquad.z2R = boxC.b2 * sR - boxC.a2 * yR;
                sR = yR;
            }

            if (applyDeess)
            {
                const float sibL = deessC.b0 * sL + deessBiquad.z1L;
                deessBiquad.z1L = deessC.b1 * sL - deessC.a1 * sibL + deessBiquad.z2L;
                deessBiquad.z2L = deessC.b2 * sL - deessC.a2 * sibL;
                const float sibR = deessC.b0 * sR + deessBiquad.z1R;
                deessBiquad.z1R = deessC.b1 * sR - deessC.a1 * sibR + deessBiquad.z2R;
                deessBiquad.z2R = deessC.b2 * sR - deessC.a2 * sibR;

                const float sibDet = juce::jmax(std::abs(sibL), std::abs(sibR));
                deessEnv = sibDet > deessEnv ? (deessAtt * deessEnv + (1.0f - deessAtt) * sibDet)
                                            : (deessRel * deessEnv + (1.0f - deessRel) * sibDet);
                const float thrSib = 0.09f - 0.05f * deessAmt;
                if (deessEnv > thrSib)
                {
                    const float gSib = juce::jlimit(0.28f, 1.0f, thrSib / (deessEnv + 1e-6f));
                    sL = (sL - sibL) + sibL * gSib;
                    sR = (sR - sibR) + sibR * gSib;
                }
            }

            const float det = juce::jmax(std::abs(sL), std::abs(sR));
            compEnv = det > compEnv ? (att * compEnv + (1.0f - att) * det)
                                    : (rel * compEnv + (1.0f - rel) * det);
            float compGain = 1.0f;
            if (compAmt > 0.01f && compEnv > 0.12f)
                compGain = std::pow(compEnv / 0.12f, -0.45f * compAmt);
            sL *= compGain;
            sR *= compGain;

            if (tubeAmt > 0.02f)
            {
                const float drv = 1.0f + 1.4f * tubeAmt;
                const float tL = std::tanh(sL * drv + 0.05f * tubeAmt) - 0.04f * tubeAmt;
                const float tR = std::tanh(sR * drv + 0.05f * tubeAmt) - 0.04f * tubeAmt;
                sL = sL * (1.0f - 0.35f * tubeAmt) + tL * (0.35f * tubeAmt);
                sR = sR * (1.0f - 0.35f * tubeAmt) + tR * (0.35f * tubeAmt);
            }

            if (applyPres)
            {
                const float yL = presC.b0 * sL + presBiquad.z1L;
                presBiquad.z1L = presC.b1 * sL - presC.a1 * yL + presBiquad.z2L;
                presBiquad.z2L = presC.b2 * sL - presC.a2 * yL;
                sL = yL;
                const float yR = presC.b0 * sR + presBiquad.z1R;
                presBiquad.z1R = presC.b1 * sR - presC.a1 * yR + presBiquad.z2R;
                presBiquad.z2R = presC.b2 * sR - presC.a2 * yR;
                sR = yR;
            }
            if (applyAir)
            {
                const float yL = airC.b0 * sL + airBiquad.z1L;
                airBiquad.z1L = airC.b1 * sL - airC.a1 * yL + airBiquad.z2L;
                airBiquad.z2L = airC.b2 * sL - airC.a2 * yL;
                sL = yL;
                const float yR = airC.b0 * sR + airBiquad.z1R;
                airBiquad.z1R = airC.b1 * sR - airC.a1 * yR + airBiquad.z2R;
                airBiquad.z2R = airC.b2 * sR - airC.a2 * yR;
                sR = yR;
            }

            if (dblAmt > 0.02f && dblN > dblDelayR + 2)
            {
                dblBufL[static_cast<size_t>(dblWriteIdx)] = sL;
                dblBufR[static_cast<size_t>(dblWriteIdx)] = sR;
                const int rL = (dblWriteIdx - dblDelayL + dblN) % dblN;
                const int rR = (dblWriteIdx - dblDelayR + dblN) % dblN;
                sL += dblBufL[static_cast<size_t>(rL)] * (0.28f * dblAmt);
                sR += dblBufR[static_cast<size_t>(rR)] * (0.28f * dblAmt);
                dblWriteIdx = (dblWriteIdx + 1) % dblN;
            }

            if (spaceAmt > 0.02f && !revCombL[0].empty())
            {
                float wetL = 0.0f, wetR = 0.0f;
                const float fb = 0.72f + 0.14f * spaceAmt;
                for (size_t c = 0; c < 4; ++c)
                {
                    auto& cL = revCombL[c];
                    auto& cR = revCombR[c];
                    const float outCL = cL[static_cast<size_t>(revIdxL[c])];
                    const float outCR = cR[static_cast<size_t>(revIdxR[c])];
                    cL[static_cast<size_t>(revIdxL[c])] = sL * 0.25f + outCL * fb;
                    cR[static_cast<size_t>(revIdxR[c])] = sR * 0.25f + outCR * fb;
                    revIdxL[c] = (revIdxL[c] + 1) % static_cast<int>(cL.size());
                    revIdxR[c] = (revIdxR[c] + 1) % static_cast<int>(cR.size());
                    wetL += outCL;
                    wetR += outCR;
                }
                sL += wetL * (0.14f * spaceAmt);
                sR += wetR * (0.14f * spaceAmt);
            }

            const float mid = 0.5f * (sL + sR);
            const float side = 0.5f * (sL - sR) * width;
            float outL = (mid + side) * gainLin * panL;
            float outR = (mid - side) * gainLin * panR;
            outL = std::tanh(outL / ceilLin) * ceilLin;
            outR = std::tanh(outR / ceilLin) * ceilLin;
            l[i] = outL;
            r[i] = outR;
        }
    }
    else if (numCh == 1 && numSamples > 0)
    {
        buffer.applyGain(0, 0, numSamples, gainLin);
    }

    float peak = 0.0f;
    float rmsSum = 0.0f;
    for (int ch = 0; ch < numCh; ++ch)
    {
        peak = juce::jmax(peak, buffer.getMagnitude(ch, 0, numSamples));
        rmsSum += buffer.getRMSLevel(ch, 0, numSamples);
    }
    currentPeak.store(peak);
    currentRms.store(numCh > 0 ? rmsSum / static_cast<float>(numCh) : 0.0f);
}

void DistortedBridgeProcessor::setCapturing(bool shouldCapture) { capturing.store(shouldCapture); }

void DistortedBridgeProcessor::clearCapture()
{
    std::lock_guard<std::mutex> lock(dataMutex);
    leftSamples.clear();
    rightSamples.clear();
}

double DistortedBridgeProcessor::getCapturedSeconds() const
{
    std::lock_guard<std::mutex> lock(dataMutex);
    if (currentSampleRate <= 0.0) return 0.0;
    return static_cast<double>(leftSamples.size()) / currentSampleRate;
}

void DistortedBridgeProcessor::setChannelName(const juce::String& name)
{
    std::lock_guard<std::mutex> lock(dataMutex);
    channelName = name.isNotEmpty() ? name : "Beat Bus";
}

juce::String DistortedBridgeProcessor::getChannelName() const
{
    std::lock_guard<std::mutex> lock(dataMutex);
    return channelName;
}

void DistortedBridgeProcessor::syncTelemetryAndCommands()
{
    juce::DynamicObject::Ptr obj = new juce::DynamicObject();
    obj->setProperty("instance_id", instanceId);
    obj->setProperty("channel_name", getChannelName());
    obj->setProperty("plugin_mode", pluginMode.load() == 0 ? "bus_hub" : "channel_sender");
    obj->setProperty("signal_mode", signalModeWet.load() ? "wet" : "dry");
    obj->setProperty("peak", currentPeak.load());
    obj->setProperty("rms", currentRms.load());
    obj->setProperty("bpm", lastDawBpm.load());
    obj->setProperty("is_playing", dawPlaying.load());
    obj->setProperty("captured_sec", getCapturedSeconds());
    obj->setProperty("gain_db", getParamValue("gain_db"));
    obj->setProperty("pan", getParamValue("pan"));
    obj->setProperty("width", getParamValue("width"));

    juce::String jsonBody = juce::JSON::toString(juce::var(obj.get()));
    juce::URL url("http://127.0.0.1:" + juce::String(serverPort.load()) + "/api/daw/plugin_telemetry");
    url = url.withPOSTData(jsonBody);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders("Content-Type: application/json\r\n")
                       .withConnectionTimeoutMs(300)
                       .withStatusCode(&statusCode);
    std::unique_ptr<juce::InputStream> stream(url.createInputStream(options));
    if (stream && statusCode == 200)
    {
        juce::var resp = juce::JSON::parse(stream->readEntireStreamAsString());
        if (auto* cmd = resp.getProperty("command", juce::var()).getDynamicObject())
        {
            auto getF = [&](const char* k, float def) {
                return cmd->hasProperty(k) ? static_cast<float>(cmd->getProperty(k)) : def;
            };
            setRemoteMixParams(
                getF("gain_db", getParamValue("gain_db")),
                getF("pan", getParamValue("pan")),
                getF("width", getParamValue("width")),
                getF("hpf_hz", getParamValue("hpf_hz")),
                getF("presence_db", getParamValue("presence_db")),
                getF("comp_amount", getParamValue("comp")),
                getF("ceiling_db", getParamValue("ceiling_db")),
                getF("deesser_amount", getParamValue("deesser")),
                getF("boxiness_clean", getParamValue("boxiness")),
                getF("air_db", getParamValue("air_db")),
                getF("tube_amount", getParamValue("tube")),
                getF("doubler_amount", getParamValue("doubler")),
                getF("space_amount", getParamValue("space")),
                getF("autotune_amount", getParamValue("autotune")),
                getF("formant_shift_st", getParamValue("formant_st"))
            );
        }
    }
}

juce::String DistortedBridgeProcessor::sendCapturedToStudio()
{
    std::vector<float> capL, capR;
    juce::String chName;
    {
        std::lock_guard<std::mutex> lock(dataMutex);
        capL = leftSamples;
        capR = rightSamples;
        chName = channelName;
    }

    if (capL.empty())
        return "Henuz ses yakalanmadi. DAW'da Play'e basin veya 'Kayit / Yakala'yi acin.";

    juce::AudioBuffer<float> outBuf(2, static_cast<int>(capL.size()));
    outBuf.copyFrom(0, 0, capL.data(), static_cast<int>(capL.size()));
    outBuf.copyFrom(1, 0, capR.data(), static_cast<int>(capR.size()));

    juce::MemoryBlock wavBlock;
    {
        auto* memStream = new juce::MemoryOutputStream(wavBlock, false);
        juce::WavAudioFormat wavFmt;
        std::unique_ptr<juce::AudioFormatWriter> writer(
            wavFmt.createWriterFor(memStream, currentSampleRate, 2, 24, {}, 0));
        if (!writer)
        {
            delete memStream;
            return "WAV kodlama hatasi.";
        }
        writer->writeFromAudioSampleBuffer(outBuf, 0, outBuf.getNumSamples());
    }

    juce::String safeName = chName.retainCharacters("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- ");
    if (safeName.isEmpty()) safeName = "Beat_Bus";
    safeName = safeName.replace(" ", "_");

    juce::String modeStr = pluginMode.load() == 0 ? "bus_hub" : "channel_sender";
    juce::String sigStr = signalModeWet.load() ? "wet" : "dry";

    juce::String boundary = "----DistortedBridgeBoundary7e2a";
    juce::MemoryBlock body;
    auto appendField = [&](const juce::String& k, const juce::String& v) {
        juce::String part = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + k + "\"\r\n\r\n" + v + "\r\n";
        body.append(part.toRawUTF8(), part.getNumBytesAsUTF8());
    };
    appendField("channel_name", chName);
    appendField("plugin_mode", modeStr);
    appendField("signal_mode", sigStr);
    appendField("daw_bpm", juce::String(lastDawBpm.load(), 2));

    juce::String fileHdr = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" + safeName + ".wav\"\r\nContent-Type: audio/wav\r\n\r\n";
    body.append(fileHdr.toRawUTF8(), fileHdr.getNumBytesAsUTF8());
    body.append(wavBlock.getData(), wavBlock.getSize());
    juce::String tail = "\r\n--" + boundary + "--\r\n";
    body.append(tail.toRawUTF8(), tail.getNumBytesAsUTF8());

    juce::URL url("http://127.0.0.1:" + juce::String(serverPort.load()) + "/api/daw/plugin_ingest");
    url = url.withPOSTData(body);

    juce::String extraHeaders = "Content-Type: multipart/form-data; boundary=" + boundary + "\r\n";
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders(extraHeaders)
                       .withConnectionTimeoutMs(8000)
                       .withStatusCode(&statusCode);

    std::unique_ptr<juce::InputStream> stream(url.createInputStream(options));
    if (!stream || statusCode < 200 || statusCode >= 300)
        return "Distorted Studio'ya baglanilamadi (Port " + juce::String(serverPort.load()) + ").";

    return "Gonderildi: " + chName + " (" + juce::String(getCapturedSeconds(), 1) + " sn)";
}

void DistortedBridgeProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    state.setProperty("pluginMode", pluginMode.load(), nullptr);
    state.setProperty("signalModeWet", signalModeWet.load(), nullptr);
    state.setProperty("autoCaptureOnPlay", autoCaptureOnPlay.load(), nullptr);
    state.setProperty("serverPort", serverPort.load(), nullptr);
    state.setProperty("channelName", getChannelName(), nullptr);
    std::unique_ptr<juce::XmlElement> xml(state.createXml());
    copyXmlToBinary(*xml, destData);
}

void DistortedBridgeProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState(getXmlFromBinary(data, sizeInBytes));
    if (xmlState != nullptr && xmlState->hasTagName(apvts.state.getType()))
    {
        auto tree = juce::ValueTree::fromXml(*xmlState);
        apvts.replaceState(tree);
        pluginMode.store(static_cast<int>(tree.getProperty("pluginMode", 0)));
        signalModeWet.store(static_cast<bool>(tree.getProperty("signalModeWet", true)));
        autoCaptureOnPlay.store(static_cast<bool>(tree.getProperty("autoCaptureOnPlay", true)));
        serverPort.store(static_cast<int>(tree.getProperty("serverPort", 8000)));
        setChannelName(tree.getProperty("channelName", "Beat Bus").toString());
    }
}

juce::AudioProcessorEditor* DistortedBridgeProcessor::createEditor()
{
    return new DistortedBridgeEditor(*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new DistortedBridgeProcessor();
}
