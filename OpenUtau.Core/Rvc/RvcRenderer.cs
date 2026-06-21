using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using NAudio.Wave;
using OpenUtau.Core.DiffSinger;
using OpenUtau.Core.Format;
using OpenUtau.Core.Render;
using OpenUtau.Core.SignalChain;
using OpenUtau.Core.Ustx;
using OpenUtau.Core.Util;
using Serilog;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// Renderer for RVC v2 voicebanks.
    ///
    /// Pipeline (per phrase):
    ///   1. Base synthesis via the inherited DiffSinger acoustic + vocoder
    ///      (delegated to <see cref="DiffSingerRenderer"/>) -> 44.1 kHz base audio.
    ///   2. Resample base audio to 16 kHz and run ContentVec/HuBERT -> features.
    ///   3. Optional faiss-style KNN retrieval blended by index_rate.
    ///   4. Optional protection of unvoiced frames.
    ///   5. NSF-HiFiGAN generator (net_g) conditioned on features + f0 -> waveform.
    ///   6. Resample to 44.1 kHz.
    ///
    /// Every conversion step fails *soft*: if any RVC asset is missing or its ONNX
    /// I/O is incompatible, the renderer returns the base DiffSinger audio instead
    /// of crashing the render. This keeps low-end Android renders robust.
    /// </summary>
    public class RvcRenderer : IRenderer {
        const float headMs = DiffSingerUtils.headMs;
        const float tailMs = DiffSingerUtils.tailMs;
        const int OutputRate = 44100;

        // Delegate base synthesis and expression metadata to the DiffSinger renderer.
        readonly DiffSingerRenderer baseRenderer = new DiffSingerRenderer();

        static readonly object lockObj = new object();

        public USingerType SingerType => USingerType.Rvc;

        public bool SupportsRenderPitch => baseRenderer.SupportsRenderPitch;

        public bool SupportsRealCurve => baseRenderer.SupportsRealCurve;

        public bool SupportsExpression(UExpressionDescriptor descriptor)
            => baseRenderer.SupportsExpression(descriptor);

        public RenderResult Layout(RenderPhrase phrase) => baseRenderer.Layout(phrase);

        public Task<RenderResult> Render(RenderPhrase phrase, Progress progress, int trackNo, CancellationTokenSource cancellation, bool isPreRender) {
            return Task.Run(() => {
                lock (lockObj) {
                    if (cancellation.IsCancellationRequested) {
                        return new RenderResult();
                    }
                    var singer = (RvcSinger)phrase.singer;

                    double indexRate = Preferences.Default.RvcIndexRate;
                    double protect = Preferences.Default.RvcProtect;
                    int pitchShift = Preferences.Default.RvcPitchShift;

                    // Cache key includes all RVC parameters so changing a slider re-renders.
                    var wavName = $"rvc-{phrase.hash:x16}-ir{indexRate:f2}-pr{protect:f2}-ps{pitchShift}.wav";
                    var wavPath = Path.Join(PathManager.Inst.CachePath, wavName);
                    phrase.AddCacheFile(wavPath);
                    var result = Layout(phrase);
                    string progressInfo =
                        $"Track {trackNo + 1}: {this} index_rate={indexRate:f2} \"{string.Join(" ", phrase.phones.Select(p => p.phoneme))}\"";

                    if (File.Exists(wavPath)) {
                        try {
                            using var waveStream = Wave.OpenFile(wavPath);
                            result.samples = Wave.GetSamples(waveStream.ToSampleProvider().ToMono(1, 0));
                        } catch (Exception e) {
                            Log.Error(e, "Failed to read RVC cache.");
                        }
                    }

                    if (result.samples == null) {
                        // Step 1: base synthesis. DiffSingerRenderer already applies
                        // dynamics and reports progress, so we don't repeat either.
                        var baseResult = baseRenderer
                            .Render(phrase, progress, trackNo, cancellation, isPreRender)
                            .Result;
                        if (cancellation.IsCancellationRequested || baseResult.samples == null) {
                            return baseResult;
                        }

                        float[]? converted;
                        try {
                            converted = Convert(singer, phrase, baseResult.samples, indexRate, protect, pitchShift, cancellation);
                        } catch (Exception e) {
                            Log.Error(e, "RVC conversion failed; using base audio.");
                            converted = baseResult.samples;
                        }
                        result.samples = converted ?? baseResult.samples;

                        if (result.samples != null && !cancellation.IsCancellationRequested) {
                            var source = new WaveSource(0, 0, 0, 1);
                            source.SetSamples(result.samples);
                            WaveFileWriter.CreateWaveFile16(wavPath, new ExportAdapter(source).ToMono(1, 0));
                        }

                        if (Preferences.Default.RvcLowMemoryMode) {
                            singer.FreeMemory();
                        }
                        // Base render already called progress.Complete.
                        return result;
                    }

                    progress.Complete(phrase.phones.Length, progressInfo);
                    return result;
                }
            });
        }

        /// <summary>
        /// The RVC voice-conversion stage. Returns null to signal "fall back to base".
        /// </summary>
        float[]? Convert(RvcSinger singer, RenderPhrase phrase, float[] baseSamples, double indexRate, double protect, int pitchShift, CancellationTokenSource cancellation) {
            var contentVec = singer.GetContentVec();
            var generator = singer.GetGenerator();
            var cfg = singer.rvcConfig;

            // Step 2: 44.1 kHz base audio -> 16 kHz for ContentVec.
            var audio16k = RvcUtils.Resample(baseSamples, OutputRate, RvcContentVec.SampleRate);
            var extracted = contentVec.Extract(audio16k);
            if (extracted == null) {
                return null;
            }
            var (features, frames) = extracted.Value;
            int dim = features.Length / Math.Max(1, frames);
            if (cancellation.IsCancellationRequested) {
                return null;
            }

            // Keep a copy of the raw (pre-retrieval) features for unvoiced protection.
            float[]? rawFeatures = protect < 0.5 ? (float[])features.Clone() : null;

            // Step 3: KNN retrieval blended by index_rate.
            var index = singer.GetIndex();
            if (index != null && indexRate > 0 && index.Dim == dim) {
                index.Retrieve(features, frames, indexRate);
            }

            // Step 4 + 5 inputs: f0 aligned to the feature frame count.
            // We reuse the score pitch (+ user pitch shift). "score" is the only f0
            // method implemented today.
            // TODO: add on-device f0 estimation (rmvpe/harvest) reading from base audio
            // when Preferences.RvcF0Method != "score".
            float totalMs = headMs + (float)phrase.durationMs + tailMs;
            float frameMs = totalMs / Math.Max(1, frames);
            float[] f0 = DiffSingerUtils.SampleCurve(
                    phrase, phrase.pitches, 0, frameMs, frames, 0, 0,
                    x => MusicMath.ToneToFreq(x * 0.01))
                .Select(f => (float)f).ToArray();
            // Apply per-frame score tone shift (vibrato/portamento bends), then the
            // global RVC pitch shift.
            var toneShift = DiffSingerUtils.SampleCurve(
                phrase, phrase.toneShift, 0, frameMs, frames, 0, 0, x => x);
            for (int i = 0; i < frames; i++) {
                if (f0[i] > 0) {
                    f0[i] *= (float)Math.Pow(2, toneShift[i] / 1200);
                }
            }
            f0 = RvcUtils.ShiftF0(f0, pitchShift);
            var coarsePitch = RvcUtils.ToCoarsePitch(f0);

            // Step 4: protect unvoiced frames from over-conversion (RVC convention).
            if (rawFeatures != null) {
                float p = (float)protect;
                for (int t = 0; t < frames; t++) {
                    if (f0[t] > 0) {
                        continue; // voiced -> full conversion
                    }
                    int off = t * dim;
                    for (int j = 0; j < dim; j++) {
                        features[off + j] = p * features[off + j] + (1f - p) * rawFeatures[off + j];
                    }
                }
            }

            // Step 5: generator.
            var wave = generator.Infer(features, frames, dim, coarsePitch, f0, cfg.speakerId);
            if (wave == null) {
                return null;
            }

            // Step 6: resample generator output to 44.1 kHz.
            return RvcUtils.Resample(wave, cfg.sampleRate, OutputRate);
        }

        public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase)
            => baseRenderer.LoadRenderedPitch(phrase);

        public List<RenderRealCurveResult> LoadRenderedRealCurves(RenderPhrase phrase)
            => baseRenderer.LoadRenderedRealCurves(phrase);

        public UExpressionDescriptor[] GetSuggestedExpressions(USinger singer, URenderSettings renderSettings)
            => baseRenderer.GetSuggestedExpressions(singer, renderSettings);

        public override string ToString() => Renderers.RVC;
    }
}
